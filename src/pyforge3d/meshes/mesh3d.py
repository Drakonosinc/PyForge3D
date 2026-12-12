from __future__ import annotations

import math
import os
from typing import Sequence
import numpy as np
from ..math.transforms import Transform3D
from ..textures.texture2d import Texture2D


_CANONICAL_QUAD_UV = np.array(
    [
        [0.0, 1.0],
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ],
    dtype=np.float32,
)


class Mesh3D:
    """
    Represents a 3D polygonal mesh with local vertices (V, 3), polygonal faces (triangles or quads),
    per-face RGB colors, optional per-face Texture2D + UVs, alpha translucency, and a Transform3D.
    """

    def __init__(
        self,
        vertices: np.ndarray | Sequence[Sequence[float]],
        faces: Sequence[Sequence[int]],
        face_colors: Sequence[tuple[int, int, int]] | tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
        wireframe: bool = False,
        outline_color: tuple[int, int, int] | None = None,
        backface_culling: bool = True,
        face_textures: Sequence[Texture2D | None] | Texture2D | None = None,
        face_uvs: Sequence[np.ndarray | Sequence[Sequence[float]] | None] | None = None,
        alpha: int = 255,
    ) -> None:
        self._vertices: np.ndarray = np.empty((0, 3), dtype=np.float32)
        self._local_radius: float = 0.0
        self._local_max_abs: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._set_vertices(vertices)

        self.faces: list[tuple[int, ...]] = [tuple(int(idx) for idx in f) for f in faces if len(f) >= 3]
        num_faces = len(self.faces)

        if num_faces == 0:
            self.face_colors = np.empty((0, 3), dtype=np.float32)
        elif (
            isinstance(face_colors, (tuple, list))
            and len(face_colors) == 3
            and isinstance(face_colors[0], (int, float))
            and isinstance(face_colors[1], (int, float))
            and isinstance(face_colors[2], (int, float))
        ):
            rgb = (int(face_colors[0]), int(face_colors[1]), int(face_colors[2]))
            self.face_colors = np.tile(np.array(rgb, dtype=np.float32), (num_faces, 1))
        else:
            colors_list: list[tuple[int, int, int]] = []
            for item in face_colors:
                if isinstance(item, (tuple, list, np.ndarray)) and len(item) >= 3:
                    colors_list.append((int(item[0]), int(item[1]), int(item[2])))
            if len(colors_list) < num_faces:
                default_c = colors_list[-1] if colors_list else (56, 189, 248)
                colors_list.extend([default_c] * (num_faces - len(colors_list)))
            self.face_colors = np.asarray(colors_list[:num_faces], dtype=np.float32)

        self.transform = Transform3D(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
            rotation_x=float(rotation[0]),
            rotation_y=float(rotation[1]),
            rotation_z=float(rotation[2]),
        )
        self.transform.scale = scale
        self.wireframe: bool = bool(wireframe)
        self.outline_color: tuple[int, int, int] | None = outline_color
        self.backface_culling: bool = bool(backface_culling)
        self.visible: bool = True
        self.alpha: int = max(0, min(255, int(alpha)))

        if isinstance(face_textures, Texture2D):
            self.face_textures: list[Texture2D | None] = [face_textures] * num_faces
        elif face_textures is not None:
            ft_list = list(face_textures)
            if len(ft_list) < num_faces:
                ft_list.extend([None] * (num_faces - len(ft_list)))
            self.face_textures = ft_list[:num_faces]
        else:
            self.face_textures = [None] * num_faces

        if face_uvs is not None:
            uv_list: list[np.ndarray | None] = [
                np.asarray(u, dtype=np.float32) if u is not None else None for u in face_uvs
            ]
            if len(uv_list) < num_faces:
                uv_list.extend([None] * (num_faces - len(uv_list)))
            self.face_uvs: list[np.ndarray | None] = uv_list[:num_faces]
        else:
            self.face_uvs = [
                _CANONICAL_QUAD_UV if (self.face_textures[i] is not None and len(self.faces[i]) == 4) else None
                for i in range(num_faces)
            ]

    def _set_vertices(self, value: np.ndarray | Sequence[Sequence[float]]) -> None:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("Mesh3D vertices must have shape (N, 3).")
        self._vertices = arr
        self.update_bounds()

    @property
    def vertices(self) -> np.ndarray:
        return self._vertices

    @vertices.setter
    def vertices(self, value: np.ndarray | Sequence[Sequence[float]]) -> None:
        self._set_vertices(value)

    def update_bounds(self) -> None:
        """Recompute cached local bounding sphere radius and axis-aligned extents."""
        if len(self._vertices) > 0:
            self._local_radius = float(np.sqrt(np.max(np.sum(self._vertices * self._vertices, axis=1))))
            abs_v = np.abs(self._vertices)
            self._local_max_abs = (
                float(abs_v[:, 0].max()),
                float(abs_v[:, 1].max()),
                float(abs_v[:, 2].max()),
            )
        else:
            self._local_radius = 0.0
            self._local_max_abs = (0.0, 0.0, 0.0)

    def get_world_bounding_radius(self) -> float:
        """Compute conservative world-space bounding sphere radius from scaled local vertices."""
        sx = abs(self.transform.scale_x)
        sy = abs(self.transform.scale_y)
        sz = abs(self.transform.scale_z)
        r_iso = max(sx, sy, sz) * self._local_radius
        mx, my, mz = self._local_max_abs
        r_box = math.sqrt((mx * sx) ** 2 + (my * sy) ** 2 + (mz * sz) ** 2)
        return min(r_iso, r_box)

    def get_world_vertices(self) -> np.ndarray:
        """Return (V, 3) vertices transformed into world space."""
        return self.transform.apply_to_vertices(self._vertices)

    def set_color(self, color: tuple[int, int, int]) -> None:
        rgb = np.array([int(color[0]), int(color[1]), int(color[2])], dtype=np.float32)
        self.face_colors = np.tile(rgb, (len(self.faces), 1))

    @classmethod
    def from_obj(
        cls,
        path_or_text: str | os.PathLike[str],
        color: tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
    ) -> Mesh3D:
        """Load a Wavefront .obj file from disk path or raw OBJ string."""
        return OBJLoader.load(path_or_text, color=color, position=position, scale=scale)


def _triangulate_polygon(
    verts_3d: list[tuple[float, float, float]],
    v_indices: list[int],
    uv_indices: list[int | None],
) -> list[tuple[tuple[int, int, int], tuple[int | None, int | None, int | None]]]:
    """Triangulate a 3D polygon (N >= 3) via 2D projected ear-clipping, preserving winding."""
    n = len(v_indices)
    if n < 3:
        return []
    if n == 3:
        return [((v_indices[0], v_indices[1], v_indices[2]), (uv_indices[0], uv_indices[1], uv_indices[2]))]

    # Compute Newell normal to find best 2D projection plane
    nx = ny = nz = 0.0
    for i in range(n):
        x0, y0, z0 = verts_3d[v_indices[i]]
        x1, y1, z1 = verts_3d[v_indices[(i + 1) % n]]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)

    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if ax < 1e-12 and ay < 1e-12 and az < 1e-12:
        # Degenerate polygon: safe fan fallback
        return [
            ((v_indices[0], v_indices[i], v_indices[i + 1]), (uv_indices[0], uv_indices[i], uv_indices[i + 1]))
            for i in range(1, n - 1)
        ]

    if ax >= ay and ax >= az:
        pts_2d = [(verts_3d[vi][1], verts_3d[vi][2]) for vi in v_indices]
        area_sign = 1.0 if nx > 0.0 else -1.0
    elif ay >= ax and ay >= az:
        pts_2d = [(verts_3d[vi][2], verts_3d[vi][0]) for vi in v_indices]
        area_sign = 1.0 if ny > 0.0 else -1.0
    else:
        pts_2d = [(verts_3d[vi][0], verts_3d[vi][1]) for vi in v_indices]
        area_sign = 1.0 if nz > 0.0 else -1.0

    # Verify actual 2D signed area agrees with area_sign
    signed_area = 0.0
    for i in range(n):
        px0, py0 = pts_2d[i]
        px1, py1 = pts_2d[(i + 1) % n]
        signed_area += px0 * py1 - px1 * py0
    orient = 1.0 if signed_area >= 0.0 else -1.0
    if abs(signed_area) < 1e-12:
        orient = area_sign

    def _cross(ax0: float, ay0: float, bx0: float, by0: float, cx0: float, cy0: float) -> float:
        return ((bx0 - ax0) * (cy0 - ay0) - (by0 - ay0) * (cx0 - ax0)) * orient

    def _pt_in_tri(px: float, py: float, ax0: float, ay0: float, bx0: float, by0: float, cx0: float, cy0: float) -> bool:
        c1 = _cross(ax0, ay0, bx0, by0, px, py)
        c2 = _cross(bx0, by0, cx0, cy0, px, py)
        c3 = _cross(cx0, cy0, ax0, ay0, px, py)
        return c1 >= -1e-7 and c2 >= -1e-7 and c3 >= -1e-7

    rem = list(range(n))
    tris: list[tuple[tuple[int, int, int], tuple[int | None, int | None, int | None]]] = []
    guard = 0
    while len(rem) > 3 and guard < n * n:
        guard += 1
        clipped = False
        m = len(rem)
        for k in range(m):
            ip = rem[(k - 1) % m]
            ic = rem[k]
            inx = rem[(k + 1) % m]
            ax0, ay0 = pts_2d[ip]
            bx0, by0 = pts_2d[ic]
            cx0, cy0 = pts_2d[inx]
            if _cross(ax0, ay0, bx0, by0, cx0, cy0) <= 1e-8:
                continue
            has_inside = False
            for o in rem:
                if o in (ip, ic, inx):
                    continue
                ox, oy = pts_2d[o]
                if _pt_in_tri(ox, oy, ax0, ay0, bx0, by0, cx0, cy0):
                    has_inside = True
                    break
            if not has_inside:
                tris.append(((v_indices[ip], v_indices[ic], v_indices[inx]), (uv_indices[ip], uv_indices[ic], uv_indices[inx])))
                del rem[k]
                clipped = True
                break
        if not clipped:
            break

    if len(rem) == 3:
        i0, i1, i2 = rem
        tris.append(((v_indices[i0], v_indices[i1], v_indices[i2]), (uv_indices[i0], uv_indices[i1], uv_indices[i2])))
    elif len(rem) > 3:
        i0 = rem[0]
        for k in range(1, len(rem) - 1):
            i1, i2 = rem[k], rem[k + 1]
            tris.append(((v_indices[i0], v_indices[i1], v_indices[i2]), (uv_indices[i0], uv_indices[i1], uv_indices[i2])))
    return tris


def _parse_mtl_file(mtl_path: str) -> dict[str, tuple[tuple[int, int, int] | None, Texture2D | None]]:
    """Parse a Wavefront .mtl file for diffuse `Kd` colors and `map_Kd` textures."""
    materials: dict[str, tuple[tuple[int, int, int] | None, Texture2D | None]] = {}
    mtl_dir = os.path.dirname(os.path.abspath(mtl_path))
    cur_name: str | None = None
    cur_col: tuple[int, int, int] | None = None
    cur_tex: Texture2D | None = None

    with open(mtl_path, "r", encoding="utf-8-sig", errors="replace") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            key = parts[0].lower()
            if key == "newmtl" and len(parts) >= 2:
                if cur_name is not None:
                    materials[cur_name] = (cur_col, cur_tex)
                cur_name = line[len(parts[0]) :].strip()
                cur_col = None
                cur_tex = None
            elif key == "kd" and len(parts) >= 4 and cur_name is not None:
                r = max(0, min(255, int(round(float(parts[1]) * 255.0))))
                g = max(0, min(255, int(round(float(parts[2]) * 255.0))))
                b = max(0, min(255, int(round(float(parts[3]) * 255.0))))
                cur_col = (r, g, b)
            elif key == "map_kd" and len(parts) >= 2 and cur_name is not None:
                tex_rel = line[len(parts[0]) :].strip()
                tex_path = tex_rel if os.path.isabs(tex_rel) else os.path.join(mtl_dir, tex_rel)
                if not os.path.isfile(tex_path) and len(parts) > 2:
                    alt_rel = parts[-1]
                    alt_path = alt_rel if os.path.isabs(alt_rel) else os.path.join(mtl_dir, alt_rel)
                    if os.path.isfile(alt_path):
                        tex_path = alt_path
                if os.path.isfile(tex_path):
                    try:
                        cur_tex = Texture2D.from_file(tex_path)
                    except Exception:
                        cur_tex = None
    if cur_name is not None:
        materials[cur_name] = (cur_col, cur_tex)
    return materials


class OBJLoader:
    """Pure-Python Wavefront .obj parser supporting triangular/polygonal faces, UVs, and MTL materials."""

    @staticmethod
    def _resolve_index(raw_idx: int, total: int, line_no: int, kind: str) -> int:
        if raw_idx == 0:
            raise ValueError(f"Invalid OBJ {kind} index 0 on line {line_no} (OBJ indices are 1-based).")
        resolved = total + raw_idx if raw_idx < 0 else raw_idx - 1
        if resolved < 0 or resolved >= total:
            raise ValueError(
                f"OBJ {kind} index {raw_idx} out of range (1..{total}) on line {line_no}."
            )
        return resolved

    @classmethod
    def parse_obj_text(
        cls,
        obj_text: str,
        color: tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
        base_dir: str | None = None,
        triangulate: bool = True,
    ) -> Mesh3D:
        text = obj_text.lstrip("\ufeff")
        vertices: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        faces: list[tuple[int, ...]] = []
        face_colors: list[tuple[int, int, int]] = []
        face_textures: list[Texture2D | None] = []
        face_uvs: list[np.ndarray | None] = []

        materials: dict[str, tuple[tuple[int, int, int] | None, Texture2D | None]] = {}
        active_color: tuple[int, int, int] = color
        active_tex: Texture2D | None = None
        any_mtl_data = False

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            prefix = parts[0].lower()
            if prefix == "v" and len(parts) >= 4:
                vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
                    raise ValueError(f"Non-finite OBJ vertex coordinate on line {line_no}.")
                vertices.append((vx, vy, vz))
            elif prefix == "vt" and len(parts) >= 3:
                u = float(parts[1])
                v = 1.0 - float(parts[2])
                if not (math.isfinite(u) and math.isfinite(v)):
                    raise ValueError(f"Non-finite OBJ texcoord on line {line_no}.")
                uvs.append((u, v))
            elif prefix == "mtllib" and len(parts) >= 2 and base_dir is not None:
                mtl_rel = line[len(parts[0]) :].strip()
                mtl_path = mtl_rel if os.path.isabs(mtl_rel) else os.path.join(base_dir, mtl_rel)
                if os.path.isfile(mtl_path):
                    materials.update(_parse_mtl_file(mtl_path))
            elif prefix == "usemtl" and len(parts) >= 2:
                mtl_name = line[len(parts[0]) :].strip()
                mat_entry = materials.get(mtl_name)
                if mat_entry is not None:
                    m_col, m_tex = mat_entry
                    active_color = m_col if m_col is not None else color
                    active_tex = m_tex
                    any_mtl_data = True
                else:
                    active_color = color
                    active_tex = None
            elif prefix == "f" and len(parts) >= 4:
                v_indices: list[int] = []
                uv_indices: list[int | None] = []
                for token in parts[1:]:
                    segs = token.split("/")
                    v_raw = int(segs[0])
                    v_indices.append(cls._resolve_index(v_raw, len(vertices), line_no, "vertex"))
                    if len(segs) >= 2 and segs[1]:
                        vt_raw = int(segs[1])
                        uv_indices.append(cls._resolve_index(vt_raw, len(uvs), line_no, "texcoord"))
                    else:
                        uv_indices.append(None)

                poly_entries: list[tuple[tuple[int, ...], tuple[int | None, ...]]]
                if triangulate and len(v_indices) > 3:
                    poly_entries = list(_triangulate_polygon(vertices, v_indices, uv_indices))
                else:
                    poly_entries = [(tuple(v_indices), tuple(uv_indices))]

                for f_v, f_uv in poly_entries:
                    faces.append(f_v)
                    face_colors.append(active_color)
                    face_textures.append(active_tex)
                    resolved_uvs: list[tuple[float, float]] = []
                    for ui in f_uv:
                        if ui is not None:
                            resolved_uvs.append(uvs[ui])
                    if len(resolved_uvs) == len(f_uv):
                        face_uvs.append(np.array(resolved_uvs, dtype=np.float32))
                        any_mtl_data = True
                    else:
                        face_uvs.append(None)

        if not vertices:
            raise ValueError("OBJ data contains no valid 'v' vertices.")
        return Mesh3D(
            vertices=vertices,
            faces=faces,
            face_colors=face_colors if any_mtl_data else color,
            position=position,
            scale=scale,
            face_textures=face_textures if any_mtl_data else None,
            face_uvs=face_uvs if any_mtl_data else None,
        )

    @classmethod
    def load(
        cls,
        path_or_text: str | os.PathLike[str],
        color: tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
    ) -> Mesh3D:
        if isinstance(path_or_text, os.PathLike):
            fs_path = os.fspath(path_or_text)
            with open(fs_path, "r", encoding="utf-8-sig") as f:
                return cls.parse_obj_text(
                    f.read(),
                    color=color,
                    position=position,
                    scale=scale,
                    base_dir=os.path.dirname(os.path.abspath(fs_path)),
                )
        if "\n" not in path_or_text and os.path.isfile(path_or_text):
            with open(path_or_text, "r", encoding="utf-8-sig") as f:
                return cls.parse_obj_text(
                    f.read(),
                    color=color,
                    position=position,
                    scale=scale,
                    base_dir=os.path.dirname(os.path.abspath(path_or_text)),
                )
        if "\n" in path_or_text or path_or_text.lstrip("\ufeff \t").startswith(("v ", "#", "mtllib ", "o ", "g ")):
            return cls.parse_obj_text(path_or_text, color=color, position=position, scale=scale)
        with open(path_or_text, "r", encoding="utf-8-sig") as f:
            return cls.parse_obj_text(
                f.read(),
                color=color,
                position=position,
                scale=scale,
                base_dir=os.path.dirname(os.path.abspath(path_or_text)),
            )


class Primitives:
    """Factory methods for standard 3D geometric primitives with consistent outward-facing normals."""

    @staticmethod
    def cube(
        size: float | tuple[float, float, float] = 1.0,
        color: tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        outline_color: tuple[int, int, int] | None = None,
    ) -> Mesh3D:
        if isinstance(size, (int, float)):
            hx = hy = hz = float(size) * 0.5
        else:
            hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5

        vertices = np.array(
            [
                [-hx, -hy, -hz],  # 0: bottom-left-front
                [-hx, +hy, -hz],  # 1: top-left-front
                [+hx, +hy, -hz],  # 2: top-right-front
                [+hx, -hy, -hz],  # 3: bottom-right-front
                [-hx, -hy, +hz],  # 4: bottom-left-back
                [-hx, +hy, +hz],  # 5: top-left-back
                [+hx, +hy, +hz],  # 6: top-right-back
                [+hx, -hy, +hz],  # 7: bottom-right-back
            ],
            dtype=np.float32,
        )
        faces = [
            (0, 1, 2, 3),  # Front (-Z)
            (7, 6, 5, 4),  # Back (+Z)
            (3, 2, 6, 7),  # Right (+X)
            (4, 5, 1, 0),  # Left (-X)
            (1, 5, 6, 2),  # Top (+Y)
            (4, 0, 3, 7),  # Bottom (-Y)
        ]
        return Mesh3D(
            vertices=vertices,
            faces=faces,
            face_colors=color,
            position=position,
            rotation=rotation,
            outline_color=outline_color,
        )

    @staticmethod
    def textured_cube(
        size: float | tuple[float, float, float] = 1.0,
        top_texture: Texture2D | None = None,
        side_texture: Texture2D | None = None,
        bottom_texture: Texture2D | None = None,
        color: tuple[int, int, int] | None = None,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        alpha: int = 255,
    ) -> Mesh3D:
        """Create a 6-face textured 3D cube mesh (e.g. rotating props, pickups, dropped blocks, crates)."""
        s_tex = side_texture if side_texture is not None else top_texture
        b_tex = bottom_texture if bottom_texture is not None else s_tex
        t_tex = top_texture if top_texture is not None else s_tex

        fallback_col = (
            color
            if color is not None
            else (t_tex.avg_color if t_tex is not None else (200, 200, 200))
        )
        mesh = Primitives.cube(size=size, color=fallback_col, position=position, rotation=rotation)
        # Face order in Primitives.cube: Front(-Z), Back(+Z), Right(+X), Left(-X), Top(+Y), Bottom(-Y)
        mesh.face_textures = [s_tex, s_tex, s_tex, s_tex, t_tex, b_tex]
        mesh.face_uvs = [_CANONICAL_QUAD_UV] * 6
        mesh.alpha = max(0, min(255, int(alpha)))
        return mesh

    @staticmethod
    def textured_box(
        width: float = 1.0,
        height: float = 1.0,
        depth: float = 1.0,
        front_texture: Texture2D | None = None,
        back_texture: Texture2D | None = None,
        right_texture: Texture2D | None = None,
        left_texture: Texture2D | None = None,
        top_texture: Texture2D | None = None,
        bottom_texture: Texture2D | None = None,
        side_texture: Texture2D | None = None,
        color: tuple[int, int, int] | None = None,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pivot_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        alpha: int = 255,
    ) -> Mesh3D:
        """
        Create a rectangular 6-face textured 3D box with independent per-face textures and an
        optional local `pivot_offset` (ideal for articulated characters, limbs, props, or vehicles).
        """
        default_side = side_texture if side_texture is not None else (front_texture or top_texture)
        f_tex = front_texture if front_texture is not None else default_side
        bk_tex = back_texture if back_texture is not None else default_side
        r_tex = right_texture if right_texture is not None else default_side
        l_tex = left_texture if left_texture is not None else default_side
        t_tex = top_texture if top_texture is not None else default_side
        bt_tex = bottom_texture if bottom_texture is not None else default_side

        fallback_col = (
            color
            if color is not None
            else (f_tex.avg_color if f_tex is not None else (200, 200, 200))
        )
        mesh = Primitives.cube(
            size=(float(width), float(height), float(depth)),
            color=fallback_col,
            position=position,
            rotation=rotation,
        )
        if pivot_offset != (0.0, 0.0, 0.0):
            off = np.array(pivot_offset, dtype=np.float32)
            mesh.vertices = mesh.vertices + off[None, :]
        # Face order in Primitives.cube: Front(-Z), Back(+Z), Right(+X), Left(-X), Top(+Y), Bottom(-Y)
        mesh.face_textures = [f_tex, bk_tex, r_tex, l_tex, t_tex, bt_tex]
        mesh.face_uvs = [_CANONICAL_QUAD_UV] * 6
        mesh.alpha = max(0, min(255, int(alpha)))
        return mesh

    @staticmethod
    def pyramid(
        base_size: float = 1.0,
        height: float = 1.2,
        color: tuple[int, int, int] = (255, 199, 51),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        outline_color: tuple[int, int, int] | None = None,
    ) -> Mesh3D:
        h = float(base_size) * 0.5
        hy = float(height) * 0.5
        vertices = np.array(
            [
                [-h, -hy, -h],  # 0: front-left
                [+h, -hy, -h],  # 1: front-right
                [+h, -hy, +h],  # 2: back-right
                [-h, -hy, +h],  # 3: back-left
                [0.0, +hy, 0.0],  # 4: apex
            ],
            dtype=np.float32,
        )
        faces = [
            (0, 4, 1),  # Front
            (1, 4, 2),  # Right
            (2, 4, 3),  # Back
            (3, 4, 0),  # Left
            (3, 0, 1, 2),  # Bottom
        ]
        return Mesh3D(
            vertices=vertices,
            faces=faces,
            face_colors=color,
            position=position,
            outline_color=outline_color,
        )

    @staticmethod
    def plane(
        width: float = 4.0,
        depth: float = 4.0,
        subdivisions_x: int = 2,
        subdivisions_z: int = 2,
        color: tuple[int, int, int] = (34, 197, 94),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        double_sided: bool = True,
    ) -> Mesh3D:
        nx = max(1, int(subdivisions_x))
        nz = max(1, int(subdivisions_z))
        xs = np.linspace(-width * 0.5, width * 0.5, nx + 1, dtype=np.float32)
        zs = np.linspace(-depth * 0.5, depth * 0.5, nz + 1, dtype=np.float32)

        vertices: list[tuple[float, float, float]] = []
        for z in zs:
            for x in xs:
                vertices.append((float(x), 0.0, float(z)))

        faces: list[tuple[int, ...]] = []
        stride = nx + 1
        for iz in range(nz):
            for ix in range(nx):
                i0 = iz * stride + ix
                i1 = i0 + 1
                i2 = (iz + 1) * stride + ix + 1
                i3 = (iz + 1) * stride + ix
                faces.append((i0, i3, i2, i1))  # Top (+Y)

        return Mesh3D(
            vertices=vertices,
            faces=faces,
            face_colors=color,
            position=position,
            backface_culling=not double_sided,
        )

    @staticmethod
    def sphere(
        radius: float = 1.0,
        rings: int = 8,
        sectors: int = 12,
        color: tuple[int, int, int] = (168, 85, 247),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Mesh3D:
        r = float(radius)
        n_rings = max(3, int(rings))
        n_sectors = max(4, int(sectors))

        vertices: list[tuple[float, float, float]] = []
        for i in range(n_rings + 1):
            phi = math.pi * i / n_rings
            y = r * math.cos(phi)
            sin_phi = math.sin(phi)
            for j in range(n_sectors):
                theta = math.tau * j / n_sectors
                x = r * sin_phi * math.cos(theta)
                z = r * sin_phi * math.sin(theta)
                vertices.append((x, y, z))

        faces: list[tuple[int, ...]] = []
        for i in range(n_rings):
            for j in range(n_sectors):
                next_j = (j + 1) % n_sectors
                i0 = i * n_sectors + j
                i1 = i * n_sectors + next_j
                i2 = (i + 1) * n_sectors + next_j
                i3 = (i + 1) * n_sectors + j
                if i == 0:
                    faces.append((i0, i2, i3))
                elif i == n_rings - 1:
                    faces.append((i0, i1, i2))
                else:
                    faces.append((i0, i1, i2, i3))

        return Mesh3D(vertices=vertices, faces=faces, face_colors=color, position=position)

    @staticmethod
    def cylinder(
        radius: float = 0.6,
        height: float = 1.5,
        segments: int = 12,
        color: tuple[int, int, int] = (56, 189, 248),
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Mesh3D:
        r = float(radius)
        hy = float(height) * 0.5
        n_seg = max(4, int(segments))

        vertices: list[tuple[float, float, float]] = []
        for j in range(n_seg):
            theta = math.tau * j / n_seg
            vertices.append((r * math.cos(theta), -hy, r * math.sin(theta)))
        for j in range(n_seg):
            theta = math.tau * j / n_seg
            vertices.append((r * math.cos(theta), +hy, r * math.sin(theta)))

        faces: list[tuple[int, ...]] = []
        for j in range(n_seg):
            nj = (j + 1) % n_seg
            b0, b1 = j, nj
            t0, t1 = n_seg + j, n_seg + nj
            faces.append((b0, t0, t1, b1))

        # Top & bottom caps (outward-facing winding)
        top_ring = tuple(n_seg + j for j in reversed(range(n_seg)))
        bot_ring = tuple(j for j in range(n_seg))
        faces.append(top_ring)
        faces.append(bot_ring)

        return Mesh3D(vertices=vertices, faces=faces, face_colors=color, position=position)
