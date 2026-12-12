from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol
import numpy as np


class _VoxelWorldLike(Protocol):
    @property
    def blocks(self) -> object: ...

    def is_solid(self, x: int, y: int, z: int) -> bool: ...


@dataclass
class AABB3D:
    """3D Axis-Aligned Bounding Box defined by center (x, y, z) and full dimensions (width, height, depth)."""

    x: float
    y: float
    z: float
    width: float = 0.6
    height: float = 1.7
    depth: float = 0.6

    @property
    def min_x(self) -> float:
        return self.x - self.width * 0.5

    @property
    def max_x(self) -> float:
        return self.x + self.width * 0.5

    @property
    def min_y(self) -> float:
        return self.y - self.height * 0.5

    @property
    def max_y(self) -> float:
        return self.y + self.height * 0.5

    @property
    def min_z(self) -> float:
        return self.z - self.depth * 0.5

    @property
    def max_z(self) -> float:
        return self.z + self.depth * 0.5

    def intersects(self, other: AABB3D) -> bool:
        return (
            self.min_x < other.max_x
            and self.max_x > other.min_x
            and self.min_y < other.max_y
            and self.max_y > other.min_y
            and self.min_z < other.max_z
            and self.max_z > other.min_z
        )

    def intersects_voxel(self, bx: int, by: int, bz: int) -> bool:
        """Check whether this AABB overlaps the unit voxel cell [bx, bx+1] x [by, by+1] x [bz, bz+1]."""
        return (
            self.min_x < bx + 1.0
            and self.max_x > bx
            and self.min_y < by + 1.0
            and self.max_y > by
            and self.min_z < bz + 1.0
            and self.max_z > bz
        )


class VoxelPhysicsBody:
    """
    3D physics character body with gravity, jumping, and per-axis sliding collision resolution
    against a VoxelWorld so players or AI agents can walk and jump across 3D voxel terrain.
    """

    def __init__(
        self,
        position: tuple[float, float, float] = (2.5, 4.0, 2.5),
        width: float = 0.6,
        height: float = 1.7,
        depth: float = 0.6,
        gravity: float = 20.0,
        jump_speed: float = 7.5,
        eye_offset_y: float = 0.65,
        max_fall_speed: float = 50.0,
    ) -> None:
        self.aabb = AABB3D(
            x=float(position[0]),
            y=float(position[1]),
            z=float(position[2]),
            width=float(width),
            height=float(height),
            depth=float(depth),
        )
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.vz: float = 0.0
        self.gravity: float = float(gravity)
        self.jump_speed: float = float(jump_speed)
        self.eye_offset_y: float = float(eye_offset_y)
        self.max_fall_speed: float = max(1.0, float(max_fall_speed))
        self.on_ground: bool = False

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.aabb.x, self.aabb.y, self.aabb.z)

    @position.setter
    def position(self, value: tuple[float, float, float] | list[float] | np.ndarray) -> None:
        self.aabb.x, self.aabb.y, self.aabb.z = float(value[0]), float(value[1]), float(value[2])

    @property
    def eye_position(self) -> tuple[float, float, float]:
        return (self.aabb.x, self.aabb.y + self.eye_offset_y, self.aabb.z)

    def jump(self) -> bool:
        if self.on_ground:
            self.vy = self.jump_speed
            self.on_ground = False
            return True
        return False

    def intersects_block(self, bx: int, by: int, bz: int) -> bool:
        """Return True if placing a block at (bx, by, bz) would intersect this physics body."""
        return self.aabb.intersects_voxel(int(bx), int(by), int(bz))

    def _colliding_bounds(self, world: _VoxelWorldLike) -> tuple[int, int, int, int, int, int] | None:
        eps = 1e-4
        x0 = math.floor(self.aabb.min_x + eps)
        x1 = math.floor(self.aabb.max_x - eps)
        y0 = math.floor(self.aabb.min_y + eps)
        y1 = math.floor(self.aabb.max_y - eps)
        z0 = math.floor(self.aabb.min_z + eps)
        z1 = math.floor(self.aabb.max_z - eps)

        is_solid_fn = getattr(world, "is_solid", None)
        hit = False
        min_bx = 10**9
        max_bx = -10**9
        min_by = 10**9
        max_by = -10**9
        min_bz = 10**9
        max_bz = -10**9
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    solid = is_solid_fn(bx, by, bz) if is_solid_fn is not None else ((bx, by, bz) in world.blocks)  # type: ignore[operator]
                    if solid:
                        hit = True
                        if bx < min_bx:
                            min_bx = bx
                        if bx > max_bx:
                            max_bx = bx
                        if by < min_by:
                            min_by = by
                        if by > max_by:
                            max_by = by
                        if bz < min_bz:
                            min_bz = bz
                        if bz > max_bz:
                            max_bz = bz
        if not hit:
            return None
        return (min_bx, max_bx, min_by, max_by, min_bz, max_bz)

    def _overlaps_unloaded_chunk(self, world: _VoxelWorldLike) -> bool:
        is_loaded_fn = getattr(world, "is_loaded", None)
        if is_loaded_fn is None:
            return False
        eps = 1e-4
        x0 = math.floor(self.aabb.min_x + eps)
        x1 = math.floor(self.aabb.max_x - eps)
        z0 = math.floor(self.aabb.min_z + eps)
        z1 = math.floor(self.aabb.max_z - eps)
        for bx in range(x0, x1 + 1):
            for bz in range(z0, z1 + 1):
                if not is_loaded_fn(bx, bz):
                    return True
        return False

    def _collides_with_world(self, world: _VoxelWorldLike) -> bool:
        return self._colliding_bounds(world) is not None

    def step(self, world: _VoxelWorldLike, dt: float, move_x: float = 0.0, move_z: float = 0.0) -> tuple[float, float, float]:
        """Advance physics by dt seconds with substepping, flush voxel snapping, and per-axis collision resolution."""
        dt_f = float(dt)
        mx = float(move_x)
        mz = float(move_z)
        if not (math.isfinite(dt_f) and math.isfinite(mx) and math.isfinite(mz)):
            return self.position
        dt = max(0.0, min(0.1, dt_f))
        if dt == 0.0:
            return self.position

        if self._overlaps_unloaded_chunk(world):
            self.vx = 0.0
            self.vy = 0.0
            self.vz = 0.0
            return self.position

        half_w = self.aabb.width * 0.5
        half_h = self.aabb.height * 0.5
        half_d = self.aabb.depth * 0.5
        max_v = max(abs(mx), abs(mz), min(self.max_fall_speed, abs(self.vy) + self.gravity * dt))
        n_sub = max(1, int(math.ceil((max_v * dt) / 0.4)))
        sub_dt = dt / n_sub

        on_ground_any = False
        for _ in range(n_sub):
            self.vx = mx
            self.vz = mz
            self.vy = max(-self.max_fall_speed, self.vy - self.gravity * sub_dt)

            # Resolve X axis
            dx = self.vx * sub_dt
            if dx != 0.0:
                prev_x = self.aabb.x
                self.aabb.x += dx
                if self._overlaps_unloaded_chunk(world):
                    self.aabb.x = prev_x
                    self.vx = 0.0
                else:
                    bounds = self._colliding_bounds(world)
                    if bounds is not None:
                        if dx > 0.0:
                            self.aabb.x = bounds[0] - half_w
                        else:
                            self.aabb.x = bounds[1] + 1.0 + half_w
                        self.vx = 0.0

            # Resolve Z axis
            dz = self.vz * sub_dt
            if dz != 0.0:
                prev_z = self.aabb.z
                self.aabb.z += dz
                if self._overlaps_unloaded_chunk(world):
                    self.aabb.z = prev_z
                    self.vz = 0.0
                else:
                    bounds = self._colliding_bounds(world)
                    if bounds is not None:
                        if dz > 0.0:
                            self.aabb.z = bounds[4] - half_d
                        else:
                            self.aabb.z = bounds[5] + 1.0 + half_d
                        self.vz = 0.0

            # Resolve Y axis
            dy = self.vy * sub_dt
            on_ground_sub = False
            if dy != 0.0:
                self.aabb.y += dy
                bounds = self._colliding_bounds(world)
                if bounds is not None:
                    if dy < 0.0:
                        self.aabb.y = bounds[3] + 1.0 + half_h
                        on_ground_sub = True
                    else:
                        self.aabb.y = bounds[2] - half_h
                    self.vy = 0.0
            on_ground_any = on_ground_any or on_ground_sub

        self.on_ground = on_ground_any
        return self.position
