from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, TYPE_CHECKING
import numpy as np
from ..textures.atlas import TextureAtlas
from ..textures.texture2d import Texture2D

if TYPE_CHECKING:
    from .chunked_world import Chunk3D


@dataclass(frozen=True)
class VoxelMaterial:
    """
    Multi-face color & optional 2D texture definition for voxel blocks
    (distinct top, side, and bottom colors/textures, optional alpha translucency, solidity, and emissive boost).
    """

    top: tuple[int, int, int] | None = None
    side: tuple[int, int, int] | None = None
    bottom: tuple[int, int, int] | None = None
    top_texture: Texture2D | None = None
    side_texture: Texture2D | None = None
    bottom_texture: Texture2D | None = None
    alpha: int = 255
    solid: bool = True
    emissive: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.top is not None:
            top_rgb = (int(self.top[0]), int(self.top[1]), int(self.top[2]))
        else:
            col = self.top_texture.avg_color if self.top_texture is not None else (
                self.side_texture.avg_color if self.side_texture is not None else (180, 180, 180)
            )
            top_rgb = (int(col[0]), int(col[1]), int(col[2]))
        object.__setattr__(self, "top", top_rgb)

        if self.side is not None:
            side_rgb = (int(self.side[0]), int(self.side[1]), int(self.side[2]))
        else:
            col = self.side_texture.avg_color if self.side_texture is not None else top_rgb
            side_rgb = (int(col[0]), int(col[1]), int(col[2]))
        object.__setattr__(self, "side", side_rgb)

        if self.bottom is not None:
            object.__setattr__(self, "bottom", (int(self.bottom[0]), int(self.bottom[1]), int(self.bottom[2])))
        elif self.bottom_texture is not None:
            col = self.bottom_texture.avg_color
            object.__setattr__(self, "bottom", (int(col[0]), int(col[1]), int(col[2])))

    @property
    def is_transparent(self) -> bool:
        if self.alpha < 255:
            return True
        for tex in (self.top_texture, self.side_texture, self.bottom_texture):
            if tex is not None and tex.has_cutout:
                return True
        return False

    def color_for_normal(self, normal: tuple[int, int, int]) -> tuple[int, int, int]:
        ny = normal[1]
        top_rgb = self.top if self.top is not None else (180, 180, 180)
        side_rgb = self.side if self.side is not None else top_rgb
        if ny > 0:
            return top_rgb
        if ny < 0:
            return self.bottom if self.bottom is not None else side_rgb
        return side_rgb

    def texture_for_normal(self, normal: tuple[int, int, int]) -> Texture2D | None:
        ny = normal[1]
        if ny > 0:
            return self.top_texture
        if ny < 0:
            return self.bottom_texture if self.bottom_texture is not None else self.side_texture
        return self.side_texture


@dataclass(frozen=True)
class VoxelHit:
    """Result of a 3D DDA voxel raycast query."""

    block_pos: tuple[int, int, int]
    face_normal: tuple[int, int, int]
    adjacent_pos: tuple[int, int, int]
    distance: float
    color: tuple[int, int, int]


# Unit cube face definitions on [0, 1]^3 with outward normals
_VOXEL_FACES: list[tuple[tuple[int, int, int], np.ndarray]] = [
    (
        (0, 0, -1),  # Front (-Z)
        np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
    ),
    (
        (0, 0, +1),  # Back (+Z)
        np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32),
    ),
    (
        (+1, 0, 0),  # Right (+X)
        np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32),
    ),
    (
        (-1, 0, 0),  # Left (-X)
        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
    ),
    (
        (0, +1, 0),  # Top (+Y)
        np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float32),
    ),
    (
        (0, -1, 0),  # Bottom (-Y)
        np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]], dtype=np.float32),
    ),
]


class VoxelWorld:
    """
    Minecraft-style 3D Voxel block manager backed by `ChunkedVoxelWorld` (single unified meshing,
    AO, raycasting, and physics path) with O(1) incremental chunk updates, procedural terrain
    generation, and 3D DDA Raycasting.
    Each block at integer coordinate (bx, by, bz) occupies [bx, bx+1] x [by, by+1] x [bz, bz+1].
    """

    def __init__(self, chunk_size: int = 16) -> None:
        from .chunked_world import ChunkedVoxelWorld

        self._chunked = ChunkedVoxelWorld(
            chunk_size=max(4, int(chunk_size)),
            generator_fn=None,
            greedy_meshing=False,
        )
        self.blocks: dict[tuple[int, int, int], tuple[int, int, int] | VoxelMaterial] = {}
        self.atlas: TextureAtlas = self._chunked.atlas
        self._lock = self._chunked._lock

    @property
    def _dirty(self) -> bool:
        return any(ch.dirty for ch in self._chunked.chunks.values())

    @staticmethod
    def _coerce_material(color: tuple[int, int, int] | VoxelMaterial) -> tuple[int, int, int] | VoxelMaterial:
        if isinstance(color, VoxelMaterial):
            return color
        return (int(color[0]), int(color[1]), int(color[2]))

    def set_block(self, x: int, y: int, z: int, color: tuple[int, int, int] | VoxelMaterial = (56, 189, 248)) -> None:
        pos = (math.floor(x), math.floor(y), math.floor(z))
        mat = self._coerce_material(color)
        with self._lock:
            if self.blocks.get(pos) != mat:
                self.blocks[pos] = mat
                self._chunked.set_block_raw(pos[0], pos[1], pos[2], mat)

    def remove_block(self, x: int, y: int, z: int) -> bool:
        pos = (math.floor(x), math.floor(y), math.floor(z))
        with self._lock:
            if pos in self.blocks:
                del self.blocks[pos]
                self._chunked.remove_block(pos[0], pos[1], pos[2])
                self._chunked._overrides.pop(pos, None)
                return True
            return False

    def has_block(self, x: int, y: int, z: int) -> bool:
        return (math.floor(x), math.floor(y), math.floor(z)) in self.blocks

    def is_loaded(self, x: float, z: float) -> bool:
        del x, z
        return True

    def is_solid(self, x: int, y: int, z: int) -> bool:
        mat = self.blocks.get((math.floor(x), math.floor(y), math.floor(z)))
        if mat is None:
            return False
        return bool(mat.solid) if isinstance(mat, VoxelMaterial) else True

    def get_block(self, x: int, y: int, z: int) -> tuple[int, int, int] | VoxelMaterial | None:
        return self.blocks.get((math.floor(x), math.floor(y), math.floor(z)))

    def get_highest_solid_y(self, x: int, z: int) -> int | None:
        """Return the highest solid block Y index at column (x, z), or None if empty."""
        return self._chunked.get_highest_solid_y(x, z)

    def place_tree(
        self,
        x: int,
        base_y: int,
        z: int,
        trunk_color: tuple[int, int, int] | VoxelMaterial = VoxelMaterial((175, 138, 92), (112, 74, 42), (175, 138, 92)),
        leaf_color: tuple[int, int, int] | VoxelMaterial = (34, 175, 85),
        height: int = 4,
    ) -> None:
        """Place a Minecraft-style voxel tree with trunk and layered leaf canopy."""
        tx, ty, tz = math.floor(x), math.floor(base_y), math.floor(z)
        h = max(2, int(height))
        for dy in range(h):
            self.set_block(tx, ty + dy, tz, trunk_color)
        crown_base = ty + h - 1
        for dy in (0, 1):
            radius = 2 if dy == 0 else 1
            for dx in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    if dy == 0 and abs(dx) == 2 and abs(dz) == 2:
                        continue
                    if dx == 0 and dz == 0 and dy == 0:
                        continue
                    self.set_block(tx + dx, crown_base + dy, tz + dz, leaf_color)
        self.set_block(tx, crown_base + 2, tz, leaf_color)

    def clear(self) -> None:
        with self._lock:
            self.blocks.clear()
            self._chunked.clear()

    def export_blocks(self, material_to_id: Callable[[Any], str | int]) -> list[list[Any]]:
        """Export all blocks as JSON-friendly `[x, y, z, material_id]` records."""
        return [[int(x), int(y), int(z), material_to_id(mat)] for (x, y, z), mat in self.blocks.items()]

    def import_blocks(self, records: list[list[Any]], id_to_material: Callable[[str | int], Any]) -> int:
        """Load blocks from `export_blocks()` records, returning the number of imported blocks."""
        with self._lock:
            self.clear()
            count = 0
            for rec in records:
                if len(rec) < 4:
                    continue
                mat = id_to_material(rec[3])
                if mat is not None:
                    pos = (int(rec[0]), int(rec[1]), int(rec[2]))
                    coerced = self._coerce_material(mat)
                    self.blocks[pos] = coerced
                    self._chunked.set_block_raw(pos[0], pos[1], pos[2], coerced)
                    count += 1
            return count

    def generate_flat_terrain(
        self,
        width: int = 8,
        depth: int = 8,
        y_level: int = 0,
        ground_color: tuple[int, int, int] = (34, 197, 94),
        alt_color: tuple[int, int, int] | None = (22, 163, 74),
    ) -> None:
        """Populate a flat terrain grid of blocks on y = y_level."""
        for x in range(int(width)):
            for z in range(int(depth)):
                col = ground_color if (alt_color is None or (x + z) % 2 == 0) else alt_color
                self.set_block(x, y_level, z, col)

    def generate_hills_terrain(
        self,
        width: int = 10,
        depth: int = 10,
        max_height: int = 3,
        palette: list[tuple[int, int, int]] | None = None,
    ) -> None:
        """Populate a multi-layer stepped hills voxel terrain."""
        if not palette:
            palette = [
                (30, 64, 175),   # Deep layer
                (22, 163, 74),   # Grass layer
                (34, 197, 94),   # Upper grass
                (255, 199, 51),  # Peak gold
            ]
        for x in range(int(width)):
            for z in range(int(depth)):
                wave = 0.5 * (math.sin(x * 0.65) + math.cos(z * 0.65))
                h = max(0, min(int(max_height), int(round((wave + 1.0) * 0.5 * max_height))))
                for y in range(h + 1):
                    col = palette[min(y, len(palette) - 1)]
                    self.set_block(x, y, z, col)

    def get_culled_quads(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return cached `(quad_vertices (M, 4, 3), quad_normals (M, 3), quad_colors (M, 3))`
        containing ONLY exposed faces whose neighboring voxel cell is empty or transparent.
        """
        return self._chunked.get_culled_quads()

    def get_culled_render_data(self) -> dict[str, Any]:
        """Return full culled render batch including textures, atlas IDs, alphas, emissive boost, and AO."""
        return self._chunked.get_culled_render_data()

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
        return self._chunked.get_visible_chunks(
            cam_pos,
            view_mat,
            near_z,
            far_z,
            half_w,
            half_h,
            proj_scale,
            rebuild_budget_ms=rebuild_budget_ms,
        )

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
        return self._chunked.get_visible_render_data(
            cam_pos,
            view_mat,
            near_z,
            far_z,
            half_w,
            half_h,
            proj_scale,
            include_textures=include_textures,
        )

    def raycast(
        self,
        origin: tuple[float, float, float] | np.ndarray,
        direction: tuple[float, float, float] | np.ndarray,
        max_distance: float = 8.0,
        skip_non_solid: bool = True,
    ) -> VoxelHit | None:
        """
        Fast 3D DDA Voxel Raycast (Amanatides & Woo algorithm).
        Finds the first solid voxel block intersected by the ray `origin + t * direction` within `max_distance`.
        """
        return self._chunked.raycast(
            origin,
            direction,
            max_distance=max_distance,
            skip_non_solid=skip_non_solid,
        )
