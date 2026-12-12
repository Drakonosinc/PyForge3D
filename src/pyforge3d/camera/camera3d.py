from __future__ import annotations

import math
from typing import Any
import numpy as np
import pygame
from ..math.transforms import Matrix4


class Camera3D:
    """Perspective 3D camera supporting Yaw/Pitch/Roll orientation, view transformation, and screen projection."""

    def __init__(
        self,
        position: tuple[float, float, float] = (0.0, 2.0, -5.0),
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        fov: float = 70.0,
        near: float = 0.15,
        far: float = 80.0,
    ) -> None:
        self.x: float = float(position[0])
        self.y: float = float(position[1])
        self.z: float = float(position[2])
        self.yaw: float = float(yaw)
        self.pitch: float = float(pitch)
        self.roll: float = float(roll)
        self._fov: float = 70.0
        self._near: float = 0.15
        self._far: float = 80.0
        self.fov = fov
        self.near = near
        self.far = far

    @property
    def fov(self) -> float:
        return self._fov

    @fov.setter
    def fov(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("Camera3D.fov must be finite.")
        self._fov = max(20.0, min(140.0, v))

    @property
    def near(self) -> float:
        return self._near

    @near.setter
    def near(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("Camera3D.near must be finite.")
        self._near = max(0.05, v)
        if self._far < self._near + 1.0:
            self._far = self._near + 1.0

    @property
    def far(self) -> float:
        return self._far

    @far.setter
    def far(self, value: float) -> None:
        v = float(value)
        if not math.isfinite(v):
            raise ValueError("Camera3D.far must be finite.")
        self._far = max(self._near + 1.0, v)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)

    @position.setter
    def position(self, value: tuple[float, float, float] | list[float] | np.ndarray) -> None:
        self.x, self.y, self.z = float(value[0]), float(value[1]), float(value[2])

    @property
    def forward(self) -> np.ndarray:
        """Unit forward direction vector in world space."""
        cp = math.cos(self.pitch)
        return np.array(
            [
                math.sin(self.yaw) * cp,
                math.sin(self.pitch),
                math.cos(self.yaw) * cp,
            ],
            dtype=np.float32,
        )

    @property
    def forward_flat(self) -> np.ndarray:
        """Horizontal forward vector on the XZ plane (useful for FPS walking)."""
        return np.array([math.sin(self.yaw), 0.0, math.cos(self.yaw)], dtype=np.float32)

    @property
    def right(self) -> np.ndarray:
        """Unit right direction vector on the XZ plane."""
        return np.array([math.cos(self.yaw), 0.0, -math.sin(self.yaw)], dtype=np.float32)

    @property
    def up(self) -> np.ndarray:
        """Unit up direction vector in world space."""
        r = self.right
        f = self.forward
        u = np.cross(f, r)
        norm = float(np.linalg.norm(u))
        return u / norm if norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def look_at(self, target: tuple[float, float, float] | np.ndarray) -> None:
        """Orient the camera's yaw and pitch toward a 3D world point."""
        dx = float(target[0]) - self.x
        dy = float(target[1]) - self.y
        dz = float(target[2]) - self.z
        horiz = math.hypot(dx, dz)
        self.yaw = math.atan2(dx, dz)
        self.pitch = math.atan2(dy, max(1e-6, horiz))

    def get_view_matrix_3x3(self) -> np.ndarray:
        return Matrix4.view_rotation_3x3(self.yaw, self.pitch, self.roll)

    def world_to_camera(self, vertices_world: np.ndarray) -> np.ndarray:
        """Transform (N, 3) world-space vertices into camera space."""
        rel = np.asarray(vertices_world, dtype=np.float32) - self.position
        return rel @ self.get_view_matrix_3x3()

    def project_camera_vertices(
        self,
        vertices_cam: np.ndarray,
        screen_width: int,
        screen_height: int,
    ) -> np.ndarray:
        """
        Project (N, 3) camera-space vertices (with z >= near) into 2D screen coordinates (N, 2).
        """
        pts = np.asarray(vertices_cam, dtype=np.float32)
        focal = 1.0 / math.tan(math.radians(self.fov) * 0.5)
        half_w = screen_width * 0.5
        half_h = screen_height * 0.5
        scale = focal * half_h

        z_safe = np.maximum(pts[:, 2], self.near * 0.5)
        sx = half_w + (pts[:, 0] / z_safe) * scale
        sy = half_h - (pts[:, 1] / z_safe) * scale
        return np.column_stack((sx, sy))

    def project_world_point(
        self,
        point_world: tuple[float, float, float] | np.ndarray,
        screen_width: int,
        screen_height: int,
    ) -> tuple[int, int, float] | None:
        """Project a single 3D world point to (screen_x, screen_y, depth), or None if behind near plane."""
        pt = np.asarray(point_world, dtype=np.float32).reshape(1, 3)
        pt_c = self.world_to_camera(pt)
        z = float(pt_c[0, 2])
        if z < self.near:
            return None
        pt_2d = self.project_camera_vertices(pt_c, screen_width, screen_height)
        return (int(round(float(pt_2d[0, 0]))), int(round(float(pt_2d[0, 1]))), z)


class FirstPersonController:
    """Plug-and-play FPS / Minecraft camera controller supporting WASD movement, mouse look, and flying/walking."""

    def __init__(
        self,
        camera: Camera3D,
        move_speed: float = 6.0,
        mouse_sensitivity: float = 0.0025,
        turn_speed: float = 2.2,
        max_pitch: float = 1.48,
        max_mouse_delta: int = 250,
        key_forward: int = pygame.K_w,
        key_backward: int = pygame.K_s,
        key_left: int = pygame.K_a,
        key_right: int = pygame.K_d,
        key_up: int = pygame.K_SPACE,
        key_down: int = pygame.K_LSHIFT,
        key_down_alt: tuple[int, ...] = (pygame.K_RSHIFT, pygame.K_c),
        key_turn_left: int = pygame.K_LEFT,
        key_turn_right: int = pygame.K_RIGHT,
        key_look_up: int = pygame.K_UP,
        key_look_down: int = pygame.K_DOWN,
    ) -> None:
        self.camera = camera
        self.move_speed = float(move_speed)
        self.mouse_sensitivity = float(mouse_sensitivity)
        self.turn_speed = float(turn_speed)
        self.max_pitch = float(max_pitch)
        self.max_mouse_delta = max(1, int(max_mouse_delta))
        self.key_forward = int(key_forward)
        self.key_backward = int(key_backward)
        self.key_left = int(key_left)
        self.key_right = int(key_right)
        self.key_up = int(key_up)
        self.key_down = int(key_down)
        self.key_down_alt = tuple(int(k) for k in key_down_alt)
        self.key_turn_left = int(key_turn_left)
        self.key_turn_right = int(key_turn_right)
        self.key_look_up = int(key_look_up)
        self.key_look_down = int(key_look_down)
        self.mouse_captured: bool = False

    def set_mouse_capture(self, captured: bool) -> None:
        """Enable or disable mouse lock & relative motion for 3D first-person look."""
        self.mouse_captured = bool(captured)
        try:
            pygame.event.set_grab(self.mouse_captured)
            pygame.mouse.set_visible(not self.mouse_captured)
            if self.mouse_captured:
                pygame.mouse.get_rel()
        except Exception:
            pass

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process MOUSEMOTION events when mouse is captured (or while holding right/middle mouse button)."""
        if event.type == pygame.MOUSEMOTION:
            if self.mouse_captured or pygame.mouse.get_pressed()[2] or pygame.mouse.get_pressed()[1]:
                rel_x, rel_y = event.rel
                # Ignore initial jump spike when grabbing mouse
                if abs(rel_x) < self.max_mouse_delta and abs(rel_y) < self.max_mouse_delta:
                    self.handle_mouse_motion(rel_x, rel_y)
                    return True
        return False

    def rotate(self, delta_yaw: float, delta_pitch: float) -> None:
        self.camera.yaw = (self.camera.yaw + delta_yaw) % math.tau
        self.camera.pitch = max(-self.max_pitch, min(self.max_pitch, self.camera.pitch + delta_pitch))

    def handle_mouse_motion(self, rel_x: int, rel_y: int) -> None:
        self.rotate(rel_x * self.mouse_sensitivity, -rel_y * self.mouse_sensitivity)

    def look(
        self,
        dt: float,
        keys: Any = None,
        key_turn_left: int | None = None,
        key_turn_right: int | None = None,
        key_look_up: int | None = None,
        key_look_down: int | None = None,
    ) -> tuple[float, float]:
        """Apply keyboard look rotation from arrow/configured keys and return `(delta_yaw, delta_pitch)`."""
        dt_f = float(dt)
        if not math.isfinite(dt_f):
            return (0.0, 0.0)
        if keys is None:
            keys = pygame.key.get_pressed()
        k_tl = self.key_turn_left if key_turn_left is None else key_turn_left
        k_tr = self.key_turn_right if key_turn_right is None else key_turn_right
        k_lu = self.key_look_up if key_look_up is None else key_look_up
        k_ld = self.key_look_down if key_look_down is None else key_look_down

        yaw_input = float(bool(keys[k_tr])) - float(bool(keys[k_tl]))
        pitch_input = float(bool(keys[k_lu])) - float(bool(keys[k_ld]))
        dyaw = yaw_input * self.turn_speed * dt_f
        dpitch = pitch_input * self.turn_speed * dt_f
        if dyaw != 0.0 or dpitch != 0.0:
            self.rotate(dyaw, dpitch)
        return (dyaw, dpitch)

    def get_desired_velocity(
        self,
        dt: float = 0.0,
        keys: Any = None,
        key_forward: int | None = None,
        key_backward: int | None = None,
        key_left: int | None = None,
        key_right: int | None = None,
        key_up: int | None = None,
        key_down: int | None = None,
        key_down_alt: tuple[int, ...] | None = None,
    ) -> tuple[float, float, float]:
        """Compute desired `(vx, vy, vz)` velocity from keyboard state without mutating camera orientation."""
        del dt  # kept for backwards-compatible signature
        if keys is None:
            keys = pygame.key.get_pressed()

        kf = self.key_forward if key_forward is None else key_forward
        kb = self.key_backward if key_backward is None else key_backward
        kl = self.key_left if key_left is None else key_left
        kr = self.key_right if key_right is None else key_right
        ku = self.key_up if key_up is None else key_up
        kd = self.key_down if key_down is None else key_down
        kd_alt = self.key_down_alt if key_down_alt is None else key_down_alt

        fwd_input = float(bool(keys[kf])) - float(bool(keys[kb]))
        right_input = float(bool(keys[kr])) - float(bool(keys[kl]))
        down_pressed = bool(keys[kd]) or any(bool(keys[k]) for k in kd_alt)
        up_input = float(bool(keys[ku])) - float(down_pressed)

        move_vec = self.camera.forward_flat * fwd_input + self.camera.right * right_input
        horiz_norm = float(np.linalg.norm(move_vec))
        if horiz_norm > 1e-6:
            move_vec = move_vec / horiz_norm

        return (
            float(move_vec[0] * self.move_speed),
            float(up_input * self.move_speed),
            float(move_vec[2] * self.move_speed),
        )

    def update(self, dt: float, keys: Any = None, fly_mode: bool = True) -> np.ndarray:
        """
        Process keyboard input (WASD for movement, Arrow keys for camera rotation, Space/LShift for vertical).
        Returns the world-space displacement vector applied to the camera.
        """
        dt_f = float(dt)
        if not math.isfinite(dt_f):
            return np.zeros(3, dtype=np.float32)
        if keys is None:
            keys = pygame.key.get_pressed()
        self.look(dt_f, keys=keys)
        vx, vy, vz = self.get_desired_velocity(dt_f, keys=keys)
        displacement = np.array([vx * dt_f, (vy * dt_f) if fly_mode else 0.0, vz * dt_f], dtype=np.float32)
        self.camera.position = self.camera.position + displacement
        return displacement


class OrbitCamera:
    """Orbital controller rotating a Camera3D smoothly around a 3D target point."""

    def __init__(
        self,
        camera: Camera3D,
        target: tuple[float, float, float] = (0.0, 0.0, 0.0),
        distance: float = 8.0,
        azimuth: float = 0.0,
        elevation: float = 0.45,
    ) -> None:
        self.camera = camera
        self.target = np.array(target, dtype=np.float32)
        self.distance = max(0.5, float(distance))
        self.azimuth = float(azimuth)
        self.elevation = max(-1.45, min(1.45, float(elevation)))
        self.sync_camera()

    def orbit(self, delta_azimuth: float, delta_elevation: float = 0.0, delta_distance: float = 0.0) -> None:
        self.azimuth = (self.azimuth + delta_azimuth) % math.tau
        self.elevation = max(-1.45, min(1.45, self.elevation + delta_elevation))
        self.distance = max(0.5, self.distance + delta_distance)
        self.sync_camera()

    def sync_camera(self) -> None:
        ce = math.cos(self.elevation)
        offset = np.array(
            [
                -math.sin(self.azimuth) * ce * self.distance,
                math.sin(self.elevation) * self.distance,
                -math.cos(self.azimuth) * ce * self.distance,
            ],
            dtype=np.float32,
        )
        self.camera.position = self.target + offset
        self.camera.look_at(self.target)
