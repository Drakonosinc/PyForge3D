from __future__ import annotations

import math
import random
from typing import Any, TypedDict
import numpy as np
import pygame
from ..camera.camera3d import Camera3D
from ..math.transforms import clip_polygon_near_plane, normalize_vectors
from .lights import DirectionalLight, Fog3D


class AtmospherePalette(TypedDict):
    zenith: tuple[int, int, int]
    horizon: tuple[int, int, int]
    ground: tuple[int, int, int]
    fog: tuple[int, int, int]
    cloud: tuple[int, int, int]
    day_factor: float
    night_factor: float


def _lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


class SkyDome3D:
    """
    Game-agnostic 3D atmospheric sky dome with continuous day/night cycle (`time_of_day` in [0, 1)),
    orbiting square Sun & Moon, twinkling night stars, drifting 3D flat clouds, and automatic
    DirectionalLight + Fog3D synchronization.
    """

    def __init__(
        self,
        time_of_day: float = 0.25,
        day_speed: float = 0.004,
        cloud_height: float = 22.0,
        cloud_count: int = 18,
        seed: int = 7,
    ) -> None:
        self.time_of_day: float = float(time_of_day) % 1.0  # 0.0=dawn, 0.25=noon, 0.5=sunset, 0.75=midnight
        self.day_speed: float = float(day_speed)
        self.cloud_height: float = float(cloud_height)
        self._cloud_drift: float = 0.0

        rng = random.Random(seed)
        # Deterministic stars on the upper sky hemisphere
        self._stars: list[tuple[float, float, float, float]] = []
        for _ in range(70):
            az = rng.uniform(0.0, math.tau)
            el = rng.uniform(0.12, 1.45)
            ce = math.cos(el)
            self._stars.append((math.sin(az) * ce, math.sin(el), math.cos(az) * ce, rng.uniform(0.5, 1.0)))

        # Drifting flat rectangular clouds in world offsets around camera
        self._clouds: list[tuple[float, float, float, float]] = []
        for _ in range(int(cloud_count)):
            cx = rng.uniform(-45.0, 45.0)
            cz = rng.uniform(-45.0, 45.0)
            cw = rng.uniform(4.5, 10.5)
            cd = rng.uniform(3.0, 7.5)
            self._clouds.append((cx, cz, cw, cd))

        self._sky_cache_key: tuple[Any, ...] | None = None
        self._sky_cache_surf: pygame.Surface | None = None
        self._cloud_surf_size: tuple[int, int] | None = None
        self._cloud_surf: pygame.Surface | None = None
        self._elapsed_time: float = 0.0
        self._glow_cache: dict[tuple[int, tuple[int, int, int]], pygame.Surface] = {}

    def update(self, dt: float) -> None:
        dt = max(0.0, float(dt))
        self._elapsed_time += dt
        self.time_of_day = (self.time_of_day + self.day_speed * dt) % 1.0
        self._cloud_drift = (self._cloud_drift + 1.2 * dt) % 90.0

    def get_sun_direction(self) -> np.ndarray:
        """Unit direction vector pointing FROM origin TOWARD the Sun."""
        angle = self.time_of_day * math.tau
        return normalize_vectors(np.array([math.cos(angle), math.sin(angle), 0.28], dtype=np.float32))

    def get_atmosphere_palette(self) -> AtmospherePalette:
        """Return current zenith, horizon, ground, cloud, fog colors, and daylight factor [0..1]."""
        sun_y = math.sin(self.time_of_day * math.tau)  # +1 at noon, -1 at midnight
        day_t = max(0.0, min(1.0, (sun_y + 0.15) / 0.85))
        sunset_t = max(0.0, 1.0 - abs(sun_y) * 3.8)

        night_zenith = (8, 13, 32)
        day_zenith = (82, 148, 245)
        zenith = _lerp_rgb(night_zenith, day_zenith, day_t)

        night_horizon = (18, 28, 56)
        day_horizon = (174, 214, 255)
        sunset_horizon = (242, 128, 76)
        horizon = _lerp_rgb(night_horizon, day_horizon, day_t)
        horizon = _lerp_rgb(horizon, sunset_horizon, sunset_t * 0.78)

        ground = _lerp_rgb((8, 12, 22), (76, 114, 152), day_t)
        cloud_col = _lerp_rgb((68, 78, 108), (248, 252, 255), day_t)
        cloud_col = _lerp_rgb(cloud_col, (255, 186, 142), sunset_t * 0.55)

        return {
            "zenith": zenith,
            "horizon": horizon,
            "ground": ground,
            "fog": horizon,
            "cloud": cloud_col,
            "day_factor": day_t,
            "night_factor": max(0.0, min(1.0, (-sun_y - 0.05) / 0.55)),
        }

    def sync_lighting(self, light: DirectionalLight, fog: Fog3D | None = None) -> AtmospherePalette:
        """Synchronize a DirectionalLight and Fog3D to the current sky time of day."""
        pal = self.get_atmosphere_palette()
        sun_dir = self.get_sun_direction()
        day_t = float(pal["day_factor"])
        # Smooth twilight interpolation along a constant-radius arc from moonlight (-sun_dir) through zenith to sunlight (+sun_dir)
        sun_y = float(sun_dir[1])
        if sun_y >= 0.25:
            active_to_light = sun_dir
        elif sun_y <= -0.25:
            active_to_light = -sun_dir
        else:
            t = (sun_y + 0.25) / 0.50
            s = t * t * (3.0 - 2.0 * t)
            mix_sign = 2.0 * s - 1.0
            zenith_w = math.sqrt(max(0.0, 1.0 - mix_sign * mix_sign))
            blended = sun_dir * mix_sign + np.array([0.0, zenith_w, 0.0], dtype=np.float32)
            active_to_light = normalize_vectors(blended)
        light.to_light_dir = normalize_vectors(active_to_light)
        light.ambient = 0.24 + 0.24 * day_t
        light.diffuse = 0.30 + 0.44 * day_t
        if fog is not None:
            fog_rgb = pal["fog"]
            fog.color = np.array([fog_rgb[0], fog_rgb[1], fog_rgb[2]], dtype=np.float32)
        return pal

    def draw(self, screen: pygame.Surface, camera: Camera3D) -> None:
        """Render the dynamic gradient sky, night stars, square Sun & Moon, and drifting 3D clouds onto `screen`."""
        w, h = screen.get_size()
        pal = self.get_atmosphere_palette()
        zenith = pal["zenith"]
        horizon = pal["horizon"]
        ground = pal["ground"]

        view_mat = camera.get_view_matrix_3x3()
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        half_w = w * 0.5
        half_h = h * 0.5
        scale = focal * half_h

        pitch_c = max(-1.52, min(1.52, camera.pitch))
        horizon_y = int(round(half_h + math.tan(pitch_c) * scale))
        horizon_y = max(-4 * h, min(5 * h, horizon_y))

        roll_rad = float(camera.roll)
        has_roll = abs(roll_rad) >= 1e-3
        roll_key = int(round(roll_rad * 100.0)) if has_roll else 0

        cache_key = (w, h, horizon_y // 4, roll_key, zenith, horizon, ground)
        if self._sky_cache_key != cache_key or self._sky_cache_surf is None:
            if not has_roll:
                surf = pygame.Surface((w, h))
                step = 4
                for y in range(0, h, step):
                    if y <= horizon_y:
                        t = max(0.0, min(1.0, (horizon_y - y) / max(1.0, h * 0.65)))
                        c = _lerp_rgb(horizon, zenith, t)
                    else:
                        t = max(0.0, min(1.0, (y - horizon_y) / max(1.0, h * 0.45)))
                        c = _lerp_rgb(horizon, ground, t)
                    pygame.draw.rect(surf, c, (0, y, w, step))
            else:
                diag = int(math.ceil(math.hypot(w, h))) + 4
                grad = pygame.Surface((diag, diag))
                h_rel = int(round(diag * 0.5 + (horizon_y - half_h)))
                step = 4
                for y in range(0, diag, step):
                    if y <= h_rel:
                        t = max(0.0, min(1.0, (h_rel - y) / max(1.0, h * 0.65)))
                        c = _lerp_rgb(horizon, zenith, t)
                    else:
                        t = max(0.0, min(1.0, (y - h_rel) / max(1.0, h * 0.45)))
                        c = _lerp_rgb(horizon, ground, t)
                    pygame.draw.rect(grad, c, (0, y, diag, step))
                rot = pygame.transform.rotate(grad, -math.degrees(roll_rad))
                surf = pygame.Surface((w, h))
                rw_r, rh_r = rot.get_size()
                surf.blit(rot, ((w - rw_r) // 2, (h - rh_r) // 2))
            self._sky_cache_key = cache_key
            self._sky_cache_surf = surf
        screen.blit(self._sky_cache_surf, (0, 0))

        # 1. Twinkling stars at night
        night_f = float(pal["night_factor"])
        if night_f > 0.05:
            star_dirs = np.array([[s[0], s[1], s[2]] for s in self._stars], dtype=np.float32)
            star_cam = star_dirs @ view_mat
            in_front_idx = np.flatnonzero(star_cam[:, 2] > 0.15)
            if len(in_front_idx) > 0:
                sc = star_cam[in_front_idx]
                sx = half_w + (sc[:, 0] / sc[:, 2]) * scale
                sy = half_h - (sc[:, 1] / sc[:, 2]) * scale
                phase_base = self._elapsed_time * 3.2 + self.time_of_day * 60.0
                for idx_local, star_idx in enumerate(in_front_idx):
                    ix, iy = int(sx[idx_local]), int(sy[idx_local])
                    if 0 <= ix < w and 0 <= iy < h:
                        base_bri = self._stars[int(star_idx)][3]
                        twinkle = 0.65 + 0.35 * math.sin(phase_base + int(star_idx) * 1.73)
                        bri = max(40, min(255, int((90 + 165 * night_f) * base_bri * twinkle)))
                        star_col = (bri, bri, min(255, bri + 20))
                        pygame.draw.rect(screen, star_col, (ix, iy, 2, 2))

        # 2. Square Sun & Moon celestial bodies
        sun_dir = self.get_sun_direction()
        for body_dir, body_col, glow_col, sz in (
            (sun_dir, (255, 248, 195), (255, 210, 100), max(14, int(h * 0.065))),
            (-sun_dir, (226, 236, 255), (140, 170, 225), max(11, int(h * 0.052))),
        ):
            bc = body_dir @ view_mat
            if float(bc[2]) > 0.15:
                bx = int(half_w + (float(bc[0]) / float(bc[2])) * scale)
                by = int(half_h - (float(bc[1]) / float(bc[2])) * scale)
                if -sz * 2 < bx < w + sz * 2 and -sz * 2 < by < h + sz * 2:
                    glow_key = (sz, glow_col)
                    glow_s = self._glow_cache.get(glow_key)
                    if glow_s is None:
                        glow_s = pygame.Surface((sz * 3, sz * 3), pygame.SRCALPHA)
                        pygame.draw.rect(glow_s, (*glow_col, 70), (sz // 2, sz // 2, sz * 2, sz * 2))
                        self._glow_cache[glow_key] = glow_s
                    screen.blit(glow_s, (bx - int(sz * 1.5), by - int(sz * 1.5)))
                    pygame.draw.rect(screen, body_col, (bx - sz // 2, by - sz // 2, sz, sz))

        # 3. Drifting flat 3D blocky clouds overhead (direct blended RGB polygon draw — zero full-screen alpha blit!)
        cloud_col = _lerp_rgb(zenith, pal["cloud"], 0.78)
        cloud_y_rel = self.cloud_height - camera.y
        cam_x, cam_z = camera.x, camera.z
        near_z = 0.5
        m00, m01, m02 = float(view_mat[0, 0]), float(view_mat[0, 1]), float(view_mat[0, 2])
        m10, m11, m12 = float(view_mat[1, 0]), float(view_mat[1, 1]), float(view_mat[1, 2])
        m20, m21, m22 = float(view_mat[2, 0]), float(view_mat[2, 1]), float(view_mat[2, 2])
        my0, my1, my2 = cloud_y_rel * m10, cloud_y_rel * m11, cloud_y_rel * m12
        drift = self._cloud_drift

        for ox, oz, cw, cd in self._clouds:
            rx = ((ox + drift - cam_x + 45.0) % 90.0) - 45.0
            rz = ((oz - cam_z + 45.0) % 90.0) - 45.0
            hw = cw * 0.5
            hd = cd * 0.5
            x0, x1 = rx - hw, rx + hw
            z0, z1 = rz - hd, rz + hd
            # Transform 4 cloud corners in pure scalar floats (zero per-cloud NumPy allocations!)
            c0z = x0 * m02 + my2 + z0 * m22
            c1z = x1 * m02 + my2 + z0 * m22
            c2z = x1 * m02 + my2 + z1 * m22
            c3z = x0 * m02 + my2 + z1 * m22
            max_cz = max(c0z, c1z, c2z, c3z)
            if max_cz < near_z:
                continue
            c0x = x0 * m00 + my0 + z0 * m20
            c1x = x1 * m00 + my0 + z0 * m20
            c2x = x1 * m00 + my0 + z1 * m20
            c3x = x0 * m00 + my0 + z1 * m20
            c0y = x0 * m01 + my1 + z0 * m21
            c1y = x1 * m01 + my1 + z0 * m21
            c2y = x1 * m01 + my1 + z1 * m21
            c3y = x0 * m01 + my1 + z1 * m21

            pts: list[tuple[int, int]]
            if min(c0z, c1z, c2z, c3z) >= near_z:
                pts = [
                    (int(half_w + (c0x / c0z) * scale), int(half_h - (c0y / c0z) * scale)),
                    (int(half_w + (c1x / c1z) * scale), int(half_h - (c1y / c1z) * scale)),
                    (int(half_w + (c2x / c2z) * scale), int(half_h - (c2y / c2z) * scale)),
                    (int(half_w + (c3x / c3z) * scale), int(half_h - (c3y / c3z) * scale)),
                ]
            else:
                quad_c = np.array(
                    ((c0x, c0y, c0z), (c1x, c1y, c1z), (c2x, c2y, c2z), (c3x, c3y, c3z)),
                    dtype=np.float32,
                )
                quad_c = clip_polygon_near_plane(quad_c, near_z)
                if len(quad_c) < 3:
                    continue
                pts = [
                    (
                        int(half_w + (float(p[0]) / float(p[2])) * scale),
                        int(half_h - (float(p[1]) / float(p[2])) * scale),
                    )
                    for p in quad_c
                ]
            pygame.draw.polygon(screen, cloud_col, pts)
