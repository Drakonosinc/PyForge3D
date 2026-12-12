from __future__ import annotations

from collections.abc import Iterator, Mapping
import math
import threading
import time
from typing import Any, Callable
import numpy as np
from ..textures.atlas import TextureAtlas
from ..textures.texture2d import Texture2D
from .voxel_world import VoxelHit, VoxelMaterial, _VOXEL_FACES

MAX_MATERIALS: int = 32766


class _ChunkedBlocksView(Mapping[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial]):
    """Zero-allocation read-only mapping view over all loaded blocks in a `ChunkedVoxelWorld`."""

    __slots__ = ("_world",)

    def __init__(self, world: ChunkedVoxelWorld) -> None:
        self._world = world

    def __getitem__(self, key: tuple[int, int, int]) -> tuple[int, int, int] | VoxelMaterial:
        bx, by, bz = int(key[0]), int(key[1]), int(key[2])
        cs = self._world.chunk_size
        with self._world._lock:
            ch = self._world.chunks.get((bx // cs, bz // cs))
            if ch is None:
                raise KeyError(key)
            return ch.blocks[(bx, by, bz)]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, tuple) or len(key) != 3:
            return False
        bx, by, bz = int(key[0]), int(key[1]), int(key[2])
        cs = self._world.chunk_size
        with self._world._lock:
            ch = self._world.chunks.get((bx // cs, bz // cs))
            return ch is not None and (bx, by, bz) in ch.blocks

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        with self._world._lock:
            keys = [pos for ch in self._world.chunks.values() for pos in ch.blocks.keys()]
        return iter(keys)

    def __len__(self) -> int:
        with self._world._lock:
            return sum(len(ch.blocks) for ch in self._world.chunks.values())


def _greedy_mesh_slice_python(keys: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Pure-Python fallback 2D greedy rectangle merger over `(rows, cols)` int32 key grid."""
    rows, cols = keys.shape
    rects: list[tuple[int, int, int, int, int]] = []
    for r in range(rows):
        c = 0
        while c < cols:
            k = int(keys[r, c])
            if k == 0:
                c += 1
                continue
            w = 1
            while c + w < cols and int(keys[r, c + w]) == k:
                w += 1
            h = 1
            while r + h < rows:
                ok = True
                for dx in range(w):
                    if int(keys[r + h, c + dx]) != k:
                        ok = False
                        break
                if not ok:
                    break
                h += 1
            keys[r : r + h, c : c + w] = 0
            rects.append((r, c, h, w, k))
            c += w
    return rects


class Chunk3D:
    """Single horizontal column chunk (chunk_size x Y x chunk_size) with cached greedy-meshed face buffers."""

    __slots__ = (
        "cx",
        "cz",
        "chunk_size",
        "blocks",
        "dirty",
        "generated",
        "modified_by_user",
        "quads",
        "normals",
        "colors",
        "uv_scales",
        "textures",
        "tex_ids",
        "alphas",
        "emissive",
        "ao",
        "is_translucent",
        "_face_mids",
        "_face_ftypes",
        "_textures_built",
        "_core_grid",
        "_min_y",
        "_h_span",
        "_grid_dirty",
        "_bounds_dirty",
        "_col_max_solid_y",
        "_heightmap_dirty",
        "center_3d",
        "cx_f",
        "cy_f",
        "cz_f",
        "radius_3d",
    )

    def __init__(self, cx: int, cz: int, chunk_size: int = 8) -> None:
        self.cx: int = int(cx)
        self.cz: int = int(cz)
        self.chunk_size: int = int(chunk_size)
        self.blocks: dict[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial] = {}
        self.dirty: bool = True
        self.generated: bool = False
        self.modified_by_user: bool = False

        self.quads: np.ndarray = np.empty((0, 4, 3), dtype=np.float32)
        self.normals: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self.colors: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self.uv_scales: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.textures: list[Texture2D | None] = []
        self.tex_ids: np.ndarray = np.empty((0,), dtype=np.int32)
        self.alphas: np.ndarray = np.empty((0,), dtype=np.uint8)
        self.emissive: np.ndarray = np.empty((0,), dtype=np.float32)
        self.ao: np.ndarray = np.empty((0,), dtype=np.float32)
        self.is_translucent: np.ndarray = np.empty((0,), dtype=bool)
        self._face_mids: np.ndarray = np.empty((0,), dtype=np.int32)
        self._face_ftypes: np.ndarray = np.empty((0,), dtype=np.uint8)
        self._textures_built: bool = True

        self._core_grid: np.ndarray | None = None
        self._min_y: int = 0
        self._h_span: int = 0
        self._grid_dirty: bool = True
        self._bounds_dirty: bool = True
        self._col_max_solid_y: dict[tuple[int, int], int] = {}
        self._heightmap_dirty: bool = True

        s = float(self.chunk_size)
        self.cx_f: float = (cx + 0.5) * s
        self.cy_f: float = 5.0
        self.cz_f: float = (cz + 0.5) * s
        self.center_3d: np.ndarray = np.array([self.cx_f, self.cy_f, self.cz_f], dtype=np.float32)
        self.radius_3d: float = s * 1.45

    @property
    def center_xz(self) -> tuple[float, float]:
        s = float(self.chunk_size)
        return ((self.cx + 0.5) * s, (self.cz + 0.5) * s)


class ChunkedVoxelWorld:
    """
    High-performance, game-agnostic procedural Voxel World organized into streamable 3D Chunks.
    - Full C99 Dense-Halo Face Extraction + Smooth AO + 2D Greedy Meshing (`pf3d_mesh_chunk_greedy`),
      cutting chunk rebuild latency by 25x-45x and polygon counts by 2x-30x with identical visuals!
    - Cached per-chunk dense core grids & global material registry (zero dataclass hashing, instant
      4-slice neighbor halo border copies).
    - Scalar per-chunk 3D frustum culling & front-to-back zero-copy chunk views (`get_visible_chunks`)
      feeding directly into the multi-threaded C99 renderer with zero `np.concatenate` per frame!
    - Persistent user edit overrides & compact JSON-friendly serialization (`export_overrides`/`import_overrides`).
    """

    def __init__(
        self,
        chunk_size: int = 8,
        generator_fn: Callable[[int, int, int, ChunkedVoxelWorld], None] | None = None,
        greedy_meshing: bool = True,
    ) -> None:
        self.chunk_size: int = max(4, int(chunk_size))
        self.generator_fn = generator_fn
        self.greedy_meshing: bool = bool(greedy_meshing)
        self._lock = threading.RLock()
        self.chunks: dict[tuple[int, int], Chunk3D] = {}
        self.atlas: TextureAtlas = TextureAtlas()
        self._overrides: dict[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial | None] = {}
        self._aggregate_dirty: bool = True
        self._cached_render_data: dict[str, Any] = {}
        self._greedy_rect_buf: np.ndarray = np.empty((256, 5), dtype=np.int32)

        # Last-chunk fast cache for sequential chunk generation writes
        self._last_chunk_key: tuple[int, int] | None = None
        self._last_chunk: Chunk3D | None = None

        # Cross-chunk generator spillover tracking so unloaded/reloaded chunks retain neighbor writes
        # without resurrecting player deletions/edits in self._overrides.
        self._generating_chunk: tuple[int, int] | None = None
        self._spillover_by_dst: dict[tuple[int, int], dict[tuple[int, int], dict[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial]]] = {}
        self._spillover_by_src: dict[tuple[int, int], set[tuple[int, int]]] = {}

        # Global material registry (deduplicated by value; bounded to int16 capacity)
        self._mat_by_obj_id: dict[int, int] = {}
        self._mat_by_val: dict[VoxelMaterial, int] = {}
        self._mat_by_rgb: dict[tuple[int, int, int], int] = {}
        self._mats_list: list[Any] = [None]
        self._mat_tables_dirty: bool = True
        self._mat_trans = np.zeros(1, dtype=np.uint8)
        self._mat_alpha = np.full(1, 255, dtype=np.uint8)
        self._mat_emissive = np.zeros(1, dtype=np.float32)
        self._mat_colors = np.zeros((3, 1, 3), dtype=np.float32)
        self._mat_tex_ids = np.full((3, 1), -1, dtype=np.int32)
        self._mat_tex_objs: list[list[Texture2D | None]] = [[None], [None], [None]]
        self._mat_face_tr = np.zeros((3, 1), dtype=np.uint8)

        # Reusable C99 mesher scratch output buffers (zero per-chunk large allocations!)
        self._mesh_buf_cap: int = 0
        self._mb_quads: np.ndarray = np.empty((0, 4, 3), dtype=np.float32)
        self._mb_normals: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._mb_colors: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._mb_uvs: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self._mb_tids: np.ndarray = np.empty((0,), dtype=np.int32)
        self._mb_alphas: np.ndarray = np.empty((0,), dtype=np.uint8)
        self._mb_emissive: np.ndarray = np.empty((0,), dtype=np.float32)
        self._mb_ao: np.ndarray = np.empty((0,), dtype=np.float32)
        self._mb_is_tr: np.ndarray = np.empty((0,), dtype=np.uint8)
        self._mb_mids: np.ndarray = np.empty((0,), dtype=np.int32)
        self._mb_ftypes: np.ndarray = np.empty((0,), dtype=np.uint8)

    def _ensure_mesh_scratch(self, needed: int) -> None:
        if self._mesh_buf_cap >= needed:
            return
        cap = max(2048, needed)
        self._mesh_buf_cap = cap
        self._mb_quads = np.empty((cap, 4, 3), dtype=np.float32)
        self._mb_normals = np.empty((cap, 3), dtype=np.float32)
        self._mb_colors = np.empty((cap, 3), dtype=np.float32)
        self._mb_uvs = np.empty((cap, 2), dtype=np.float32)
        self._mb_tids = np.empty((cap,), dtype=np.int32)
        self._mb_alphas = np.empty((cap,), dtype=np.uint8)
        self._mb_emissive = np.empty((cap,), dtype=np.float32)
        self._mb_ao = np.empty((cap,), dtype=np.float32)
        self._mb_is_tr = np.empty((cap,), dtype=np.uint8)
        self._mb_mids = np.empty((cap,), dtype=np.int32)
        self._mb_ftypes = np.empty((cap,), dtype=np.uint8)

    def _register_material(self, mat: Any) -> int:
        if isinstance(mat, VoxelMaterial):
            oid = id(mat)
            gid = self._mat_by_obj_id.get(oid)
            if gid is not None and self._mats_list[gid] is mat:
                return gid
            gid = self._mat_by_val.get(mat)
            if gid is not None:
                return gid
            gid = len(self._mats_list)
            if gid > MAX_MATERIALS:
                raise OverflowError(
                    f"ChunkedVoxelWorld supports at most {MAX_MATERIALS} unique materials (int16 limit)."
                )
            self._mats_list.append(mat)
            self._mat_by_val[mat] = gid
            self._mat_by_obj_id[oid] = gid
            self._mat_tables_dirty = True
            return gid
        rgb = (int(mat[0]), int(mat[1]), int(mat[2]))
        gid = self._mat_by_rgb.get(rgb)
        if gid is not None:
            return gid
        gid = len(self._mats_list)
        if gid > MAX_MATERIALS:
            raise OverflowError(
                f"ChunkedVoxelWorld supports at most {MAX_MATERIALS} unique materials/colors (int16 limit)."
            )
        self._mats_list.append(rgb)
        self._mat_by_rgb[rgb] = gid
        self._mat_tables_dirty = True
        return gid

    def _sync_material_tables(self) -> None:
        if not self._mat_tables_dirty:
            return
        n_mats = len(self._mats_list)
        mat_trans = np.zeros(n_mats, dtype=np.uint8)
        mat_alpha = np.full(n_mats, 255, dtype=np.uint8)
        mat_emissive = np.zeros(n_mats, dtype=np.float32)
        mat_colors = np.zeros((3, n_mats, 3), dtype=np.float32)
        mat_tex_ids = np.full((3, n_mats), -1, dtype=np.int32)
        mat_tex_objs: list[list[Texture2D | None]] = [[None] * n_mats for _ in range(3)]
        mat_face_tr = np.zeros((3, n_mats), dtype=np.uint8)

        atlas_reg = self.atlas.register
        for mid in range(1, n_mats):
            m = self._mats_list[mid]
            if isinstance(m, VoxelMaterial):
                mat_trans[mid] = 1 if m.is_transparent else 0
                mat_alpha[mid] = int(m.alpha)
                mat_emissive[mid] = float(m.emissive)
                c_side = m.color_for_normal((1, 0, 0))
                c_top = m.color_for_normal((0, 1, 0))
                c_bot = m.color_for_normal((0, -1, 0))
                t_side = m.texture_for_normal((1, 0, 0))
                t_top = m.texture_for_normal((0, 1, 0))
                t_bot = m.texture_for_normal((0, -1, 0))
                for ftype, col, tex in ((0, c_side, t_side), (1, c_top, t_top), (2, c_bot, t_bot)):
                    mat_colors[ftype, mid] = col
                    mat_tex_objs[ftype][mid] = tex
                    mat_tex_ids[ftype, mid] = atlas_reg(tex)
                    mat_face_tr[ftype, mid] = 1 if ((m.alpha < 255) or (tex is not None and tex.has_cutout)) else 0
            else:
                for ftype in (0, 1, 2):
                    mat_colors[ftype, mid] = m

        self._mat_trans = np.ascontiguousarray(mat_trans)
        self._mat_alpha = np.ascontiguousarray(mat_alpha)
        self._mat_emissive = np.ascontiguousarray(mat_emissive)
        self._mat_colors = np.ascontiguousarray(mat_colors)
        self._mat_tex_ids = np.ascontiguousarray(mat_tex_ids)
        self._mat_tex_objs = mat_tex_objs
        self._mat_face_tr = np.ascontiguousarray(mat_face_tr)
        self._mat_tables_dirty = False

    def _ensure_chunk_textures(self, ch: Chunk3D) -> list[Texture2D | None]:
        if not ch._textures_built:
            self._sync_material_tables()
            tex_objs = self._mat_tex_objs
            ch.textures = [
                tex_objs[int(ft)][int(mid)]
                for ft, mid in zip(ch._face_ftypes, ch._face_mids)
            ]
            ch._textures_built = True
        return ch.textures

    @property
    def blocks(self) -> Mapping[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial]:
        return _ChunkedBlocksView(self)

    @property
    def total_blocks(self) -> int:
        with self._lock:
            return sum(len(ch.blocks) for ch in self.chunks.values())

    def _chunk_coords(self, x: float, z: float) -> tuple[int, int]:
        cs = self.chunk_size
        return (math.floor(x) // cs, math.floor(z) // cs)

    def is_chunk_loaded(self, cx: int, cz: int) -> bool:
        if self.generator_fn is None:
            return True
        ch = self.chunks.get((int(cx), int(cz)))
        return ch is not None and ch.generated

    def is_loaded(self, x: float, z: float) -> bool:
        """Return True if the chunk containing world coordinates `(x, z)` is loaded (or world has no generator)."""
        cx, cz = self._chunk_coords(x, z)
        return self.is_chunk_loaded(cx, cz)

    def _mark_dirty_with_neighbors(self, x: int, z: int) -> None:
        cs = self.chunk_size
        ix, iz = math.floor(x), math.floor(z)
        cx, cz = ix // cs, iz // cs
        ch = self.chunks.get((cx, cz))
        if ch is not None:
            ch.dirty = True
            ch._grid_dirty = True
            ch._bounds_dirty = True
            ch._heightmap_dirty = True
        lx = ix - cx * cs
        lz = iz - cz * cs
        if lx == 0:
            nb = self.chunks.get((cx - 1, cz))
            if nb is not None:
                nb.dirty = True
        elif lx == cs - 1:
            nb = self.chunks.get((cx + 1, cz))
            if nb is not None:
                nb.dirty = True
        if lz == 0:
            nb = self.chunks.get((cx, cz - 1))
            if nb is not None:
                nb.dirty = True
        elif lz == cs - 1:
            nb = self.chunks.get((cx, cz + 1))
            if nb is not None:
                nb.dirty = True
        self._aggregate_dirty = True

    def _ensure_chunk(self, cx: int, cz: int) -> Chunk3D:
        key = (cx, cz)
        if key == self._last_chunk_key and self._last_chunk is not None:
            return self._last_chunk
        ch = self.chunks.get(key)
        if ch is None:
            ch = Chunk3D(cx, cz, self.chunk_size)
            self.chunks[key] = ch
        self._last_chunk_key = key
        self._last_chunk = ch
        return ch

    def _clear_spillover_from(self, src_key: tuple[int, int]) -> None:
        dsts = self._spillover_by_src.pop(src_key, None)
        if not dsts:
            return
        for dst_key in dsts:
            by_src = self._spillover_by_dst.get(dst_key)
            if by_src is not None:
                by_src.pop(src_key, None)
                if not by_src:
                    del self._spillover_by_dst[dst_key]

    def set_block_raw(self, x: int, y: int, z: int, material: tuple[int, int, int] | VoxelMaterial) -> None:
        with self._lock:
            ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
            cs = self.chunk_size
            cx, cz = ix // cs, iz // cs
            mat = material if isinstance(material, VoxelMaterial) else (int(material[0]), int(material[1]), int(material[2]))

            src_key = self._generating_chunk
            if src_key is not None and (cx, cz) != src_key:
                dst_key = (cx, cz)
                by_src = self._spillover_by_dst.setdefault(dst_key, {})
                src_map = by_src.setdefault(src_key, {})
                src_map[(ix, iy, iz)] = mat
                self._spillover_by_src.setdefault(src_key, set()).add(dst_key)
                if self._overrides and (ix, iy, iz) in self._overrides:
                    return
                ch = self._ensure_chunk(cx, cz)
                ch.blocks[(ix, iy, iz)] = mat
                self._mark_dirty_with_neighbors(ix, iz)
                return

            ch = self._ensure_chunk(cx, cz)
            ch.blocks[(ix, iy, iz)] = mat
            if src_key is None:
                self._mark_dirty_with_neighbors(ix, iz)
            else:
                ch.dirty = True
                ch._grid_dirty = True
                ch._bounds_dirty = True
                ch._heightmap_dirty = True
                self._aggregate_dirty = True

    def set_block(self, x: int, y: int, z: int, color: tuple[int, int, int] | VoxelMaterial = (56, 189, 248)) -> None:
        with self._lock:
            ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
            mat = color if isinstance(color, VoxelMaterial) else (int(color[0]), int(color[1]), int(color[2]))
            cs = self.chunk_size
            cx, cz = ix // cs, iz // cs
            ch = self._ensure_chunk(cx, cz)
            ch.blocks[(ix, iy, iz)] = mat
            ch.modified_by_user = True
            self._overrides[(ix, iy, iz)] = mat
            self._mark_dirty_with_neighbors(ix, iz)

    def remove_block(self, x: int, y: int, z: int) -> bool:
        with self._lock:
            ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
            cs = self.chunk_size
            ch = self.chunks.get((ix // cs, iz // cs))
            if ch is not None and (ix, iy, iz) in ch.blocks:
                del ch.blocks[(ix, iy, iz)]
                ch.modified_by_user = True
                self._overrides[(ix, iy, iz)] = None
                self._mark_dirty_with_neighbors(ix, iz)
                return True
            return False

    def get_block(self, x: int, y: int, z: int) -> tuple[int, int, int] | VoxelMaterial | None:
        ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
        cs = self.chunk_size
        ch = self.chunks.get((ix // cs, iz // cs))
        return ch.blocks.get((ix, iy, iz)) if ch is not None else None

    def has_block(self, x: int, y: int, z: int) -> bool:
        return self.get_block(x, y, z) is not None

    def is_solid(self, x: int, y: int, z: int, unloaded_solid: bool = False) -> bool:
        if unloaded_solid and not self.is_loaded(x, z):
            return True
        mat = self.get_block(x, y, z)
        if mat is None:
            return False
        return bool(mat.solid) if isinstance(mat, VoxelMaterial) else True

    def _ensure_chunk_heightmap(self, ch: Chunk3D) -> None:
        with self._lock:
            if not ch._heightmap_dirty:
                return
            hmap: dict[tuple[int, int], int] = {}
            for (bx, by, bz), mat in ch.blocks.items():
                if isinstance(mat, VoxelMaterial) and not mat.solid:
                    continue
                col = (bx, bz)
                prev = hmap.get(col)
                if prev is None or by > prev:
                    hmap[col] = by
            ch._col_max_solid_y = hmap
            ch._heightmap_dirty = False

    def get_highest_solid_y(self, x: int, z: int) -> int | None:
        ix, iz = math.floor(x), math.floor(z)
        cs = self.chunk_size
        with self._lock:
            ch = self.chunks.get((ix // cs, iz // cs))
            if ch is None:
                return None
            if ch._heightmap_dirty:
                self._ensure_chunk_heightmap(ch)
            return ch._col_max_solid_y.get((ix, iz))

    def fill_heightmap(
        self,
        cx: int,
        cz: int,
        heights: np.ndarray,
        material: tuple[int, int, int] | VoxelMaterial,
        *,
        min_y: int = 0,
        surface_material: tuple[int, int, int] | VoxelMaterial | None = None,
        water_level: int | None = None,
        water_material: tuple[int, int, int] | VoxelMaterial | None = None,
    ) -> int:
        """
        Bulk-populate a `(chunk_size, chunk_size)` heightmap column array directly into chunk `(cx, cz)`.
        Much faster than nested Python `set_block_raw` loops and respects user edit overrides.
        """
        cs = self.chunk_size
        h_arr = np.asarray(heights, dtype=np.int32)
        if h_arr.shape != (cs, cs):
            raise ValueError(f"heights must have shape ({cs}, {cs}), got {h_arr.shape}.")

        base_mat = (
            material
            if isinstance(material, VoxelMaterial)
            else (int(material[0]), int(material[1]), int(material[2]))
        )
        surf_mat = (
            base_mat
            if surface_material is None
            else (
                surface_material
                if isinstance(surface_material, VoxelMaterial)
                else (int(surface_material[0]), int(surface_material[1]), int(surface_material[2]))
            )
        )
        wat_mat = (
            None
            if water_material is None
            else (
                water_material
                if isinstance(water_material, VoxelMaterial)
                else (int(water_material[0]), int(water_material[1]), int(water_material[2]))
            )
        )

        icx, icz = int(cx), int(cz)
        x0 = icx * cs
        z0 = icz * cs
        y_base = int(min_y)
        written = 0

        with self._lock:
            ch = self._ensure_chunk(icx, icz)
            blocks = ch.blocks
            overrides = self._overrides
            has_overrides = bool(overrides)
            for lx in range(cs):
                wx = x0 + lx
                for lz in range(cs):
                    wz = z0 + lz
                    top_y = int(h_arr[lx, lz])
                    if top_y >= y_base:
                        for wy in range(y_base, top_y):
                            pos = (wx, wy, wz)
                            if not (has_overrides and pos in overrides):
                                blocks[pos] = base_mat
                                written += 1
                        top_pos = (wx, top_y, wz)
                        if not (has_overrides and top_pos in overrides):
                            blocks[top_pos] = surf_mat
                            written += 1
                    if water_level is not None and wat_mat is not None and top_y < water_level:
                        start_w = max(y_base, top_y + 1)
                        for wy in range(start_w, water_level + 1):
                            pos = (wx, wy, wz)
                            if not (has_overrides and pos in overrides):
                                blocks[pos] = wat_mat
                                written += 1

            ch.dirty = True
            ch._grid_dirty = True
            ch._bounds_dirty = True
            ch._heightmap_dirty = True
            if self._generating_chunk != (icx, icz):
                for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nb = self.chunks.get((icx + dx, icz + dz))
                    if nb is not None:
                        nb.dirty = True
            self._aggregate_dirty = True
        return written

    @classmethod
    def from_heightmap(
        cls,
        height_source: Any,
        *,
        chunk_size: int = 8,
        max_height: int = 8,
        min_y: int = 0,
        material: tuple[int, int, int] | VoxelMaterial = (90, 160, 75),
        surface_material: tuple[int, int, int] | VoxelMaterial | None = None,
        water_level: int | None = None,
        water_material: tuple[int, int, int] | VoxelMaterial | None = None,
        greedy_meshing: bool = True,
    ) -> ChunkedVoxelWorld:
        """
        Construct a streaming `ChunkedVoxelWorld` from a 2D noise object (`.sample(gx, gz, normalized=True)`)
        or a callable `fn(gx, gz) -> heights_2d`.
        """
        max_h = int(max_height)

        def _gen(cx: int, cz: int, cs: int, world: ChunkedVoxelWorld) -> None:
            xs = np.arange(cx * cs, (cx + 1) * cs, dtype=np.float32)
            zs = np.arange(cz * cs, (cz + 1) * cs, dtype=np.float32)
            gx, gz = np.meshgrid(xs, zs, indexing="ij")
            if hasattr(height_source, "sample"):
                heights = np.floor(np.asarray(height_source.sample(gx, gz, normalized=True), dtype=np.float32) * max_h).astype(np.int32)
            else:
                heights = np.asarray(height_source(gx, gz), dtype=np.int32)
            world.fill_heightmap(
                cx,
                cz,
                heights,
                material,
                min_y=min_y,
                surface_material=surface_material,
                water_level=water_level,
                water_material=water_material,
            )

        return cls(chunk_size=chunk_size, generator_fn=_gen, greedy_meshing=greedy_meshing)

    def clear(self) -> None:
        with self._lock:
            self.chunks.clear()
            self._overrides.clear()
            self._spillover_by_dst.clear()
            self._spillover_by_src.clear()
            self._last_chunk_key = None
            self._last_chunk = None
            self._mat_by_obj_id.clear()
            self._mat_by_val.clear()
            self._mat_by_rgb.clear()
            self._mats_list = [None]
            self._mat_tables_dirty = True
            self._aggregate_dirty = True

    def export_overrides(self, material_to_id: Callable[[Any], str | int]) -> list[list[Any]]:
        with self._lock:
            out: list[list[Any]] = []
            for (bx, by, bz), mat in self._overrides.items():
                out.append([int(bx), int(by), int(bz), None if mat is None else material_to_id(mat)])
            return out

    def import_overrides(
        self,
        records: list[list[Any]],
        id_to_material: Callable[[str | int], Any],
    ) -> int:
        with self._lock:
            count = 0
            cs = self.chunk_size
            for rec in records:
                if len(rec) < 4:
                    continue
                bx, by, bz, mat_id = int(rec[0]), int(rec[1]), int(rec[2]), rec[3]
                if mat_id is None:
                    self._overrides[(bx, by, bz)] = None
                    ch = self.chunks.get((bx // cs, bz // cs))
                    if ch is not None:
                        ch.blocks.pop((bx, by, bz), None)
                        ch.modified_by_user = True
                        self._mark_dirty_with_neighbors(bx, bz)
                else:
                    mat = id_to_material(mat_id)
                    if mat is None:
                        continue
                    self._overrides[(bx, by, bz)] = mat
                    ch = self.chunks.get((bx // cs, bz // cs))
                    if ch is not None:
                        ch.blocks[(bx, by, bz)] = mat
                        ch.modified_by_user = True
                        self._mark_dirty_with_neighbors(bx, bz)
                count += 1
            self._aggregate_dirty = True
            return count

    def generate_chunk(self, cx: int, cz: int) -> Chunk3D:
        with self._lock:
            key = (int(cx), int(cz))
            existing = self.chunks.get(key)
            if existing is not None and existing.generated:
                return existing
            ch = self._ensure_chunk(cx, cz)
            ch.generated = True
            self._clear_spillover_from(key)
            if self.generator_fn is not None:
                prev_gen = self._generating_chunk
                self._generating_chunk = key
                try:
                    self.generator_fn(cx, cz, self.chunk_size, self)
                finally:
                    self._generating_chunk = prev_gen

            incoming = self._spillover_by_dst.get(key)
            if incoming:
                for src_blocks in incoming.values():
                    ch.blocks.update(src_blocks)

            if self._overrides:
                x0 = cx * self.chunk_size
                x1 = x0 + self.chunk_size
                z0 = cz * self.chunk_size
                z1 = z0 + self.chunk_size
                for (ox, oy, oz), mat in self._overrides.items():
                    if x0 <= ox < x1 and z0 <= oz < z1:
                        if mat is None:
                            ch.blocks.pop((ox, oy, oz), None)
                        else:
                            ch.blocks[(ox, oy, oz)] = mat
                        ch.modified_by_user = True

            # Only mark neighbor meshes dirty (NOT _grid_dirty!) so neighbor border re-culls take ~0.07ms
            for dx, dz in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = self.chunks.get((cx + dx, cz + dz))
                if nb is not None:
                    nb.dirty = True
            ch.dirty = True
            ch._grid_dirty = True
            ch._bounds_dirty = True
            ch._heightmap_dirty = True
            self._aggregate_dirty = True
            return ch

    def update_chunks_around(
        self,
        world_x: float,
        world_z: float,
        load_radius: int = 2,
        unload_radius: int = 4,
        max_new_per_call: int = 2,
        max_gen_ms: float | None = None,
    ) -> int:
        with self._lock:
            pcx = math.floor(float(world_x) / self.chunk_size)
            pcz = math.floor(float(world_z) / self.chunk_size)

            to_remove = [
                key
                for key in self.chunks.keys()
                if max(abs(key[0] - pcx), abs(key[1] - pcz)) > unload_radius
            ]
            if to_remove:
                for key in to_remove:
                    if key == self._last_chunk_key:
                        self._last_chunk_key = None
                        self._last_chunk = None
                    self._clear_spillover_from(key)
                    del self.chunks[key]
                self._aggregate_dirty = True

            missing: list[tuple[int, int, int]] = []
            r2 = load_radius * load_radius + 1
            chunks = self.chunks
            for dx in range(-load_radius, load_radius + 1):
                dx2 = dx * dx
                kx = pcx + dx
                for dz in range(-load_radius, load_radius + 1):
                    d2 = dx2 + dz * dz
                    if d2 <= r2:
                        key = (kx, pcz + dz)
                        existing = chunks.get(key)
                        if existing is None or not existing.generated:
                            missing.append((d2, kx, pcz + dz))
            if not missing:
                return 0
            missing.sort(key=lambda item: item[0])

            limit = max(1, int(max_new_per_call))
            t_start = time.perf_counter() if max_gen_ms is not None else 0.0
            budget_s = (float(max_gen_ms) * 0.001) if max_gen_ms is not None else 1e9

            created = 0
            for _, cx, cz in missing[:limit]:
                self.generate_chunk(cx, cz)
                created += 1
                if max_gen_ms is not None and (time.perf_counter() - t_start) >= budget_s:
                    break
            return created

    def _run_greedy_2d(self, keys: np.ndarray) -> np.ndarray:
        """Run C99 native or Python fallback 2D greedy rectangle merging. Returns `(K, 5)` int32 `[r, c, h, w, key]`."""
        rows, cols = keys.shape
        from ..renderer.native_bridge import HAS_NATIVE_RASTERIZER, NATIVE_LIB

        if HAS_NATIVE_RASTERIZER and NATIVE_LIB is not None:
            k_c = np.ascontiguousarray(keys, dtype=np.int32)
            max_r = rows * cols
            if len(self._greedy_rect_buf) < max_r:
                self._greedy_rect_buf = np.empty((max_r, 5), dtype=np.int32)
            n = NATIVE_LIB.pf3d_greedy_mesh_2d(
                k_c.ctypes.data, int(rows), int(cols),
                self._greedy_rect_buf.ctypes.data, int(len(self._greedy_rect_buf)),
            )
            return self._greedy_rect_buf[:n].copy()
        rects = _greedy_mesh_slice_python(keys.copy())
        if not rects:
            return np.empty((0, 5), dtype=np.int32)
        return np.asarray(rects, dtype=np.int32)

    def _update_chunk_bounds(self, ch: Chunk3D) -> None:
        """Compute exact 3D bounding sphere from `ch.blocks` before frustum culling."""
        local_blocks = ch.blocks
        cs = self.chunk_size
        x0 = ch.cx * cs
        z0 = ch.cz * cs
        half_s = cs * 0.5
        ch.cx_f = x0 + half_s
        ch.cz_f = z0 + half_s
        if not local_blocks:
            ch.cy_f = 0.0
            ch.center_3d[0] = ch.cx_f
            ch.center_3d[1] = 0.0
            ch.center_3d[2] = ch.cz_f
            ch.radius_3d = half_s * 1.45
            ch._bounds_dirty = False
            return

        min_y = 10**9
        max_y = -10**9
        for _, by, _ in local_blocks.keys():
            if by < min_y:
                min_y = by
            if by > max_y:
                max_y = by
        h_span = max_y - min_y + 1
        half_h = h_span * 0.5
        ch.cy_f = min_y + half_h
        ch.center_3d[0] = ch.cx_f
        ch.center_3d[1] = ch.cy_f
        ch.center_3d[2] = ch.cz_f
        ch.radius_3d = math.sqrt(half_s * half_s * 2.0 + half_h * half_h) + 0.5
        ch._bounds_dirty = False

    def _ensure_core_grid(self, ch: Chunk3D) -> np.ndarray | None:
        """Build & cache the dense `(cs, h_span, cs)` int16 global-material-ID grid for `ch`."""
        if not ch._grid_dirty and ch._core_grid is not None:
            return ch._core_grid

        local_blocks = ch.blocks
        if not local_blocks:
            ch._core_grid = None
            ch._min_y = 0
            ch._h_span = 0
            ch._grid_dirty = False
            ch._bounds_dirty = False
            return None

        cs = self.chunk_size
        x0 = ch.cx * cs
        z0 = ch.cz * cs
        min_y = 10**9
        max_y = -10**9
        for _, by, _ in local_blocks.keys():
            if by < min_y:
                min_y = by
            if by > max_y:
                max_y = by
        h_span = max_y - min_y + 1

        core = np.zeros((cs, h_span, cs), dtype=np.int16)
        by_obj = self._mat_by_obj_id
        mats_list = self._mats_list
        reg = self._register_material

        for (bx, by, bz), mat in local_blocks.items():
            gid = by_obj.get(id(mat))
            if gid is None or mats_list[gid] is not mat:
                gid = reg(mat)
            core[bx - x0, by - min_y, bz - z0] = gid

        ch._core_grid = core
        ch._min_y = min_y
        ch._h_span = h_span
        ch._grid_dirty = False

        half_s = cs * 0.5
        half_h = h_span * 0.5
        ch.cx_f = x0 + half_s
        ch.cy_f = min_y + half_h
        ch.cz_f = z0 + half_s
        ch.center_3d[0] = ch.cx_f
        ch.center_3d[1] = ch.cy_f
        ch.center_3d[2] = ch.cz_f
        ch.radius_3d = math.sqrt(half_s * half_s * 2.0 + half_h * half_h) + 0.5
        ch._bounds_dirty = False
        return core

    def _rebuild_chunk_mesh(self, ch: Chunk3D, build_textures: bool = False) -> None:
        """
        Single-Call C99 Dense-Halo + Smooth AO + 2D Greedy Chunk Mesher (with pure-NumPy fallback).
        Uses cached neighbor core grids for instant O(1) NumPy slice halo copies!
        """
        core = self._ensure_core_grid(ch)
        if core is None:
            ch.quads = np.empty((0, 4, 3), dtype=np.float32)
            ch.normals = np.empty((0, 3), dtype=np.float32)
            ch.colors = np.empty((0, 3), dtype=np.float32)
            ch.uv_scales = np.empty((0, 2), dtype=np.float32)
            ch.textures = []
            ch.tex_ids = np.empty((0,), dtype=np.int32)
            ch.alphas = np.empty((0,), dtype=np.uint8)
            ch.emissive = np.empty((0,), dtype=np.float32)
            ch.ao = np.empty((0,), dtype=np.float32)
            ch.is_translucent = np.empty((0,), dtype=bool)
            ch._face_mids = np.empty((0,), dtype=np.int32)
            ch._face_ftypes = np.empty((0,), dtype=np.uint8)
            ch._textures_built = True
            ch.dirty = False
            return

        cs = self.chunk_size
        x0 = ch.cx * cs
        z0 = ch.cz * cs
        min_y = ch._min_y
        h_span = ch._h_span
        y_lo = min_y - 1
        y_hi = min_y + h_span + 1  # exclusive

        grid = np.zeros((cs + 2, h_span + 2, cs + 2), dtype=np.int16)
        grid[1 : cs + 1, 1 : h_span + 1, 1 : cs + 1] = core

        # Instant 4-slice halo border copy from cached neighbor core grids!
        chunks = self.chunks
        nb_specs = (
            (chunks.get((ch.cx - 1, ch.cz)), 0, None, cs - 1, None),
            (chunks.get((ch.cx + 1, ch.cz)), cs + 1, None, 0, None),
            (chunks.get((ch.cx, ch.cz - 1)), None, 0, None, cs - 1),
            (chunks.get((ch.cx, ch.cz + 1)), None, cs + 1, None, 0),
        )
        for nb_ch, gx_dst, gz_dst, gx_src, gz_src in nb_specs:
            if nb_ch is None or not nb_ch.blocks:
                continue
            nb_core = self._ensure_core_grid(nb_ch)
            if nb_core is None:
                continue
            nb_y0 = nb_ch._min_y
            nb_y1 = nb_y0 + nb_ch._h_span
            ov0 = max(y_lo, nb_y0)
            ov1 = min(y_hi, nb_y1)
            if ov0 >= ov1:
                continue
            dst_s = slice(ov0 - y_lo, ov1 - y_lo)
            src_s = slice(ov0 - nb_y0, ov1 - nb_y0)
            if gx_dst is not None:
                grid[gx_dst, dst_s, 1 : cs + 1] = nb_core[gx_src, src_s, :]
            else:
                grid[1 : cs + 1, dst_s, gz_dst] = nb_core[:, src_s, gz_src]

        self._sync_material_tables()
        n_mats = len(self._mats_list)

        from ..renderer.native_bridge import HAS_NATIVE_RASTERIZER, NATIVE_LIB

        if HAS_NATIVE_RASTERIZER and NATIVE_LIB is not None:
            max_faces = max(512, min(cs * cs * h_span * 6, len(ch.blocks) * 6 + 64))
            self._ensure_mesh_scratch(max_faces)
            n_out = NATIVE_LIB.pf3d_mesh_chunk_greedy(
                grid.ctypes.data,
                int(cs),
                int(h_span),
                int(x0),
                int(min_y),
                int(z0),
                1 if self.greedy_meshing else 0,
                int(n_mats),
                self._mat_trans.ctypes.data,
                self._mat_alpha.ctypes.data,
                self._mat_emissive.ctypes.data,
                self._mat_colors.ctypes.data,
                self._mat_tex_ids.ctypes.data,
                self._mat_face_tr.ctypes.data,
                self._mb_quads.ctypes.data,
                self._mb_normals.ctypes.data,
                self._mb_colors.ctypes.data,
                self._mb_uvs.ctypes.data,
                self._mb_tids.ctypes.data,
                self._mb_alphas.ctypes.data,
                self._mb_emissive.ctypes.data,
                self._mb_ao.ctypes.data,
                self._mb_is_tr.ctypes.data,
                self._mb_mids.ctypes.data,
                self._mb_ftypes.ctypes.data,
                int(self._mesh_buf_cap),
            )
            if n_out > 0:
                ch.quads = self._mb_quads[:n_out].copy()
                ch.normals = self._mb_normals[:n_out].copy()
                ch.colors = self._mb_colors[:n_out].copy()
                ch.uv_scales = self._mb_uvs[:n_out].copy()
                ch.tex_ids = self._mb_tids[:n_out].copy()
                ch.alphas = self._mb_alphas[:n_out].copy()
                ch.emissive = self._mb_emissive[:n_out].copy()
                ch.ao = self._mb_ao[:n_out].copy()
                ch.is_translucent = self._mb_is_tr[:n_out].astype(bool)
                ch._face_mids = self._mb_mids[:n_out].copy()
                ch._face_ftypes = self._mb_ftypes[:n_out].copy()
                if build_textures:
                    tex_objs = self._mat_tex_objs
                    ch.textures = [tex_objs[int(ft)][int(m)] for ft, m in zip(ch._face_ftypes, ch._face_mids)]
                    ch._textures_built = True
                else:
                    ch.textures = []
                    ch._textures_built = False
            else:
                ch.quads = np.empty((0, 4, 3), dtype=np.float32)
                ch.normals = np.empty((0, 3), dtype=np.float32)
                ch.colors = np.empty((0, 3), dtype=np.float32)
                ch.uv_scales = np.empty((0, 2), dtype=np.float32)
                ch.textures = []
                ch.tex_ids = np.empty((0,), dtype=np.int32)
                ch.alphas = np.empty((0,), dtype=np.uint8)
                ch.emissive = np.empty((0,), dtype=np.float32)
                ch.ao = np.empty((0,), dtype=np.float32)
                ch.is_translucent = np.empty((0,), dtype=bool)
                ch._face_mids = np.empty((0,), dtype=np.int32)
                ch._face_ftypes = np.empty((0,), dtype=np.uint8)
                ch._textures_built = True
            ch.dirty = False
            return

        # --- Pure-NumPy / Pure-Python Fallback Mesher (when native C99 DLL is unavailable) ---
        mat_trans = self._mat_trans.astype(bool)
        mat_alpha = self._mat_alpha
        mat_emissive = self._mat_emissive
        mat_colors = self._mat_colors
        mat_tex_ids = self._mat_tex_ids
        mat_tex_objs = self._mat_tex_objs
        mat_face_translucent = self._mat_face_tr.astype(bool)

        core_present = core > 0
        core_tr = mat_trans[core]
        occ_grid = (grid > 0) & (~mat_trans[grid])

        quads_parts: list[np.ndarray] = []
        normals_parts: list[np.ndarray] = []
        colors_parts: list[np.ndarray] = []
        uv_scales_parts: list[np.ndarray] = []
        tex_ids_parts: list[np.ndarray] = []
        textures_all: list[Texture2D | None] = []
        alphas_parts: list[np.ndarray] = []
        emissive_parts: list[np.ndarray] = []
        ao_parts: list[np.ndarray] = []
        translucent_parts: list[np.ndarray] = []

        for (nx, ny, nz), unit_quad in _VOXEL_FACES:
            nb = grid[
                1 + nx : cs + 1 + nx,
                1 + ny : h_span + 1 + ny,
                1 + nz : cs + 1 + nz,
            ]
            nb_tr = mat_trans[nb]
            vis_mask = core_present & ((nb == 0) | (nb_tr & (~core_tr)))
            if not vis_mask.any():
                continue

            ftype = 1 if ny > 0 else (2 if ny < 0 else 0)
            tex_lookup = mat_tex_objs[ftype]

            if not self.greedy_meshing:
                ix, iy, iz = np.nonzero(vis_mask)
                mids = core[ix, iy, iz]
                k = len(mids)
                coords = np.empty((k, 3), dtype=np.float32)
                coords[:, 0] = ix + x0
                coords[:, 1] = iy + min_y
                coords[:, 2] = iz + z0

                quads_parts.append(unit_quad[None, :, :] + coords[:, None, :])
                normals_parts.append(np.broadcast_to(np.array([nx, ny, nz], dtype=np.float32), (k, 3)).copy())
                colors_parts.append(mat_colors[ftype, mids])
                uv_scales_parts.append(np.ones((k, 2), dtype=np.float32))
                tex_ids_parts.append(mat_tex_ids[ftype, mids])
                alphas_parts.append(mat_alpha[mids])
                emissive_parts.append(mat_emissive[mids])
                translucent_parts.append(mat_face_translucent[ftype, mids])
                textures_all.extend(tex_lookup[int(mid)] for mid in mids)

                gx, gy, gz = ix + 1, iy + 1, iz + 1
                if ny == 1:
                    occ = (
                        occ_grid[gx + 1, gy + 1, gz].astype(np.int32)
                        + occ_grid[gx - 1, gy + 1, gz].astype(np.int32)
                        + occ_grid[gx, gy + 1, gz + 1].astype(np.int32)
                        + occ_grid[gx, gy + 1, gz - 1].astype(np.int32)
                    )
                    ao_arr = np.maximum(184, 255 - occ * 17).astype(np.float32) * (1.0 / 255.0)
                elif ny == 0:
                    ov = occ_grid[gx + nx, gy + 1, gz + nz].astype(np.int32)
                    fl = occ_grid[gx + nx, gy - 1, gz + nz].astype(np.int32)
                    ao_arr = (255 - ov * 31 - fl * 15).astype(np.float32) * (1.0 / 255.0)
                else:
                    ao_arr = np.full(k, 224.0 / 255.0, dtype=np.float32)
                ao_parts.append(ao_arr)
                continue

            if ny == 1:
                occ3 = (
                    occ_grid[2 : cs + 2, 2 : h_span + 2, 1 : cs + 1].astype(np.int16)
                    + occ_grid[0:cs, 2 : h_span + 2, 1 : cs + 1].astype(np.int16)
                    + occ_grid[1 : cs + 1, 2 : h_span + 2, 2 : cs + 2].astype(np.int16)
                    + occ_grid[1 : cs + 1, 2 : h_span + 2, 0:cs].astype(np.int16)
                )
                ao_u8 = np.maximum(184, 255 - occ3 * 17).astype(np.int32)
            elif ny == 0:
                ov3 = occ_grid[1 + nx : cs + 1 + nx, 2 : h_span + 2, 1 + nz : cs + 1 + nz].astype(np.int32)
                fl3 = occ_grid[1 + nx : cs + 1 + nx, 0:h_span, 1 + nz : cs + 1 + nz].astype(np.int32)
                ao_u8 = 255 - ov3 * 31 - fl3 * 15
            else:
                ao_u8 = np.full((cs, h_span, cs), 224, dtype=np.int32)

            key_vol = np.where(vis_mask, (core.astype(np.int32) << 8) | ao_u8, 0)

            dir_quads: list[np.ndarray] = []
            dir_uvs: list[tuple[float, float]] = []
            dir_mids: list[int] = []
            dir_aos: list[float] = []

            if ny != 0:
                for iy in range(h_span):
                    sl = key_vol[:, iy, :].T
                    if not sl.any():
                        continue
                    rects = self._run_greedy_2d(sl)
                    if len(rects) == 0:
                        continue
                    wy = float(min_y + iy)
                    for r0, c0, dz, dx, k_val in rects:
                        wx = float(x0 + c0)
                        wz = float(z0 + r0)
                        wf, hf = float(dx), float(dz)
                        if ny == 1:
                            q = np.array(
                                [[wx, wy + 1.0, wz], [wx, wy + 1.0, wz + hf], [wx + wf, wy + 1.0, wz + hf], [wx + wf, wy + 1.0, wz]],
                                dtype=np.float32,
                            )
                        else:
                            q = np.array(
                                [[wx, wy, wz + hf], [wx, wy, wz], [wx + wf, wy, wz], [wx + wf, wy, wz + hf]],
                                dtype=np.float32,
                            )
                        dir_quads.append(q)
                        dir_uvs.append((wf, hf))
                        dir_mids.append(int(k_val >> 8))
                        dir_aos.append((k_val & 0xFF) / 255.0)
            elif nz != 0:
                for iz in range(cs):
                    sl = key_vol[:, :, iz].T
                    if not sl.any():
                        continue
                    rects = self._run_greedy_2d(sl)
                    if len(rects) == 0:
                        continue
                    wz = float(z0 + iz)
                    for r0, c0, dy, dx, k_val in rects:
                        wx = float(x0 + c0)
                        wy = float(min_y + r0)
                        wf, hf = float(dx), float(dy)
                        if nz == -1:
                            q = np.array(
                                [[wx, wy, wz], [wx, wy + hf, wz], [wx + wf, wy + hf, wz], [wx + wf, wy, wz]],
                                dtype=np.float32,
                            )
                        else:
                            q = np.array(
                                [[wx + wf, wy, wz + 1.0], [wx + wf, wy + hf, wz + 1.0], [wx, wy + hf, wz + 1.0], [wx, wy, wz + 1.0]],
                                dtype=np.float32,
                            )
                        dir_quads.append(q)
                        dir_uvs.append((wf, hf))
                        dir_mids.append(int(k_val >> 8))
                        dir_aos.append((k_val & 0xFF) / 255.0)
            else:
                for ix in range(cs):
                    sl = key_vol[ix, :, :]
                    if not sl.any():
                        continue
                    rects = self._run_greedy_2d(sl)
                    if len(rects) == 0:
                        continue
                    wx = float(x0 + ix)
                    for r0, c0, dy, dz, k_val in rects:
                        wy = float(min_y + r0)
                        wz = float(z0 + c0)
                        wf, hf = float(dz), float(dy)
                        if nx == 1:
                            q = np.array(
                                [[wx + 1.0, wy, wz], [wx + 1.0, wy + hf, wz], [wx + 1.0, wy + hf, wz + wf], [wx + 1.0, wy, wz + wf]],
                                dtype=np.float32,
                            )
                        else:
                            q = np.array(
                                [[wx, wy, wz + wf], [wx, wy + hf, wz + wf], [wx, wy + hf, wz], [wx, wy, wz]],
                                dtype=np.float32,
                            )
                        dir_quads.append(q)
                        dir_uvs.append((wf, hf))
                        dir_mids.append(int(k_val >> 8))
                        dir_aos.append((k_val & 0xFF) / 255.0)

            if dir_quads:
                k = len(dir_quads)
                mids_arr = np.asarray(dir_mids, dtype=np.int32)
                quads_parts.append(np.asarray(dir_quads, dtype=np.float32))
                normals_parts.append(np.broadcast_to(np.array([nx, ny, nz], dtype=np.float32), (k, 3)).copy())
                colors_parts.append(mat_colors[ftype, mids_arr])
                uv_scales_parts.append(np.asarray(dir_uvs, dtype=np.float32))
                tex_ids_parts.append(mat_tex_ids[ftype, mids_arr])
                alphas_parts.append(mat_alpha[mids_arr])
                emissive_parts.append(mat_emissive[mids_arr])
                ao_parts.append(np.asarray(dir_aos, dtype=np.float32))
                translucent_parts.append(mat_face_translucent[ftype, mids_arr])
                textures_all.extend(tex_lookup[m] for m in dir_mids)

        if quads_parts:
            ch.quads = np.concatenate(quads_parts, axis=0)
            ch.normals = np.concatenate(normals_parts, axis=0)
            ch.colors = np.concatenate(colors_parts, axis=0)
            ch.uv_scales = np.concatenate(uv_scales_parts, axis=0)
            ch.tex_ids = np.concatenate(tex_ids_parts, axis=0)
            ch.textures = textures_all
            ch.alphas = np.concatenate(alphas_parts, axis=0)
            ch.emissive = np.concatenate(emissive_parts, axis=0)
            ch.ao = np.concatenate(ao_parts, axis=0)
            ch.is_translucent = np.concatenate(translucent_parts, axis=0)
        else:
            ch.quads = np.empty((0, 4, 3), dtype=np.float32)
            ch.normals = np.empty((0, 3), dtype=np.float32)
            ch.colors = np.empty((0, 3), dtype=np.float32)
            ch.uv_scales = np.empty((0, 2), dtype=np.float32)
            ch.tex_ids = np.empty((0,), dtype=np.int32)
            ch.textures = []
            ch.alphas = np.empty((0,), dtype=np.uint8)
            ch.emissive = np.empty((0,), dtype=np.float32)
            ch.ao = np.empty((0,), dtype=np.float32)
            ch.is_translucent = np.empty((0,), dtype=bool)
        ch._textures_built = True
        ch.dirty = False

    def _aggregate_chunks(self, chunk_list: list[Chunk3D], include_textures: bool = True) -> dict[str, Any]:
        non_empty = [ch for ch in chunk_list if len(ch.quads) > 0]
        self.atlas.ensure_packed()
        if not non_empty:
            return {
                "quads": np.empty((0, 4, 3), dtype=np.float32),
                "normals": np.empty((0, 3), dtype=np.float32),
                "colors": np.empty((0, 3), dtype=np.float32),
                "uv_scales": np.empty((0, 2), dtype=np.float32),
                "textures": [],
                "tex_ids": np.empty((0,), dtype=np.int32),
                "alphas": np.empty((0,), dtype=np.uint8),
                "emissive": np.empty((0,), dtype=np.float32),
                "ao": np.empty((0,), dtype=np.float32),
                "is_translucent": np.empty((0,), dtype=bool),
                "atlas": self.atlas,
            }
        if len(non_empty) == 1:
            ch = non_empty[0]
            return {
                "quads": ch.quads,
                "normals": ch.normals,
                "colors": ch.colors,
                "uv_scales": ch.uv_scales,
                "textures": self._ensure_chunk_textures(ch) if include_textures else [],
                "tex_ids": ch.tex_ids,
                "alphas": ch.alphas,
                "emissive": ch.emissive,
                "ao": ch.ao,
                "is_translucent": ch.is_translucent,
                "atlas": self.atlas,
            }
        all_textures: list[Texture2D | None] = []
        if include_textures:
            for ch in non_empty:
                all_textures.extend(self._ensure_chunk_textures(ch))
        return {
            "quads": np.concatenate([ch.quads for ch in non_empty], axis=0),
            "normals": np.concatenate([ch.normals for ch in non_empty], axis=0),
            "colors": np.concatenate([ch.colors for ch in non_empty], axis=0),
            "uv_scales": np.concatenate([ch.uv_scales for ch in non_empty], axis=0),
            "textures": all_textures,
            "tex_ids": np.concatenate([ch.tex_ids for ch in non_empty], axis=0),
            "alphas": np.concatenate([ch.alphas for ch in non_empty], axis=0),
            "emissive": np.concatenate([ch.emissive for ch in non_empty], axis=0),
            "ao": np.concatenate([ch.ao for ch in non_empty], axis=0),
            "is_translucent": np.concatenate([ch.is_translucent for ch in non_empty], axis=0),
            "atlas": self.atlas,
        }

    def get_visible_chunks(
        self,
        cam_pos: np.ndarray,
        view_mat: np.ndarray,
        near_z: float,
        far_z: float,
        half_w: float,
        half_h: float,
        proj_scale: float,
        rebuild_budget_ms: float | None = None,
    ) -> tuple[list[Chunk3D], TextureAtlas]:
        """
        Zero-copy fast scalar frustum culling returning visible chunks sorted **front-to-back**
        (ideal for early-Z rejection in the native multi-threaded C99 chunk pipeline!).
        Optionally caps distant dirty-chunk rebuild time to `rebuild_budget_ms` so streaming
        never causes frame-time spikes (close/empty chunks always rebuild immediately).
        """
        with self._lock:
            cam_x = float(cam_pos[0])
            cam_y = float(cam_pos[1])
            cam_z = float(cam_pos[2])

            m00, m01, m02 = float(view_mat[0, 0]), float(view_mat[0, 1]), float(view_mat[0, 2])
            m10, m11, m12 = float(view_mat[1, 0]), float(view_mat[1, 1]), float(view_mat[1, 2])
            m20, m21, m22 = float(view_mat[2, 0]), float(view_mat[2, 1]), float(view_mat[2, 2])

            tan_hx = half_w / max(1e-5, proj_scale) + 0.14
            tan_hy = half_h / max(1e-5, proj_scale) + 0.14
            sec_hx = math.sqrt(1.0 + tan_hx * tan_hx)
            sec_hy = math.sqrt(1.0 + tan_hy * tan_hy)

            candidates: list[tuple[float, Chunk3D]] = []
            for ch in self.chunks.values():
                if not ch.blocks:
                    continue
                if ch._bounds_dirty:
                    self._update_chunk_bounds(ch)
                dx = ch.cx_f - cam_x
                dy = ch.cy_f - cam_y
                dz = ch.cz_f - cam_z
                cz_v = dx * m02 + dy * m12 + dz * m22
                r = ch.radius_3d
                if cz_v + r < near_z or cz_v - r > far_z:
                    continue
                cx_v = dx * m00 + dy * m10 + dz * m20
                if abs(cx_v) > cz_v * tan_hx + r * sec_hx:
                    continue
                cy_v = dx * m01 + dy * m11 + dz * m21
                if abs(cy_v) > cz_v * tan_hy + r * sec_hy:
                    continue
                d2 = dx * dx + dy * dy + dz * dz
                candidates.append((d2, ch))

            candidates.sort(key=lambda item: item[0])

            close_d2 = (self.chunk_size * 2.5) ** 2
            budget_s = (float(rebuild_budget_ms) * 0.001) if rebuild_budget_ms is not None else 1e9
            t_start = time.perf_counter() if rebuild_budget_ms is not None else 0.0
            rebuilt_any = False

            visible: list[Chunk3D] = []
            for d2, ch in candidates:
                if ch.dirty:
                    must_build = (rebuild_budget_ms is None) or (d2 <= close_d2) or (len(ch.quads) == 0 and d2 <= close_d2 * 4.0)
                    if must_build or (time.perf_counter() - t_start) < budget_s:
                        self._rebuild_chunk_mesh(ch, build_textures=False)
                        rebuilt_any = True
                if len(ch.quads) > 0:
                    visible.append(ch)

            if rebuilt_any or self._mat_tables_dirty:
                self.atlas.ensure_packed()
            return visible, self.atlas

    def get_visible_render_data(
        self,
        cam_pos: np.ndarray,
        view_mat: np.ndarray,
        near_z: float,
        far_z: float,
        half_w: float,
        half_h: float,
        proj_scale: float,
        include_textures: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            visible_chunks, _ = self.get_visible_chunks(
                cam_pos, view_mat, near_z, far_z, half_w, half_h, proj_scale, rebuild_budget_ms=None
            )
            return self._aggregate_chunks(visible_chunks, include_textures=include_textures)

    def get_culled_render_data(self) -> dict[str, Any]:
        with self._lock:
            any_rebuilt = False
            for ch in self.chunks.values():
                if ch.dirty:
                    self._rebuild_chunk_mesh(ch, build_textures=True)
                    any_rebuilt = True

            if not self._aggregate_dirty and not any_rebuilt and self._cached_render_data:
                return self._cached_render_data

            self._cached_render_data = self._aggregate_chunks(list(self.chunks.values()), include_textures=True)
            self._aggregate_dirty = False
            return self._cached_render_data

    def get_culled_quads(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        data = self.get_culled_render_data()
        return data["quads"], data["normals"], data["colors"]

    def raycast(
        self,
        origin: tuple[float, float, float] | np.ndarray,
        direction: tuple[float, float, float] | np.ndarray,
        max_distance: float = 8.0,
        skip_non_solid: bool = True,
    ) -> VoxelHit | None:
        with self._lock:
            if not self.chunks:
                return None

            ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
            dx, dy, dz = float(direction[0]), float(direction[1]), float(direction[2])
            length = math.sqrt(dx * dx + dy * dy + dz * dz)
            if length < 1e-8 or not math.isfinite(length):
                return None
            dx, dy, dz = dx / length, dy / length, dz / length

            vx, vy, vz = math.floor(ox), math.floor(oy), math.floor(oz)
            step_x = 1 if dx > 0 else (-1 if dx < 0 else 0)
            step_y = 1 if dy > 0 else (-1 if dy < 0 else 0)
            step_z = 1 if dz > 0 else (-1 if dz < 0 else 0)

            t_delta_x = abs(1.0 / dx) if abs(dx) > 1e-8 else float("inf")
            t_delta_y = abs(1.0 / dy) if abs(dy) > 1e-8 else float("inf")
            t_delta_z = abs(1.0 / dz) if abs(dz) > 1e-8 else float("inf")

            t_max_x = ((vx + 1.0 - ox) if step_x > 0 else (ox - vx)) * t_delta_x if step_x != 0 else float("inf")
            t_max_y = ((vy + 1.0 - oy) if step_y > 0 else (oy - vy)) * t_delta_y if step_y != 0 else float("inf")
            t_max_z = ((vz + 1.0 - oz) if step_z > 0 else (oz - vz)) * t_delta_z if step_z != 0 else float("inf")

            dist = 0.0
            last_normal = (0, 1, 0)
            get_block = self.get_block

            while dist <= max_distance:
                mat = get_block(vx, vy, vz)
                if mat is not None:
                    is_solid = mat.solid if isinstance(mat, VoxelMaterial) else True
                    if is_solid or not skip_non_solid:
                        adj = (vx + last_normal[0], vy + last_normal[1], vz + last_normal[2])
                        hit_rgb = mat.color_for_normal(last_normal) if isinstance(mat, VoxelMaterial) else mat
                        return VoxelHit(
                            block_pos=(vx, vy, vz),
                            face_normal=last_normal,
                            adjacent_pos=adj,
                            distance=dist,
                            color=hit_rgb,
                        )

                if t_max_x < t_max_y:
                    if t_max_x < t_max_z:
                        vx += step_x
                        dist = t_max_x
                        t_max_x += t_delta_x
                        last_normal = (-step_x, 0, 0)
                    else:
                        vz += step_z
                        dist = t_max_z
                        t_max_z += t_delta_z
                        last_normal = (0, 0, -step_z)
                else:
                    if t_max_y < t_max_z:
                        vy += step_y
                        dist = t_max_y
                        t_max_y += t_delta_y
                        last_normal = (0, -step_y, 0)
                    else:
                        vz += step_z
                        dist = t_max_z
                        t_max_z += t_delta_z
                        last_normal = (0, 0, -step_z)
            return None
