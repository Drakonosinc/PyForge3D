from __future__ import annotations

from contextlib import nullcontext
import math
import threading
from typing import Any, Sequence
import weakref
import numpy as np
import pygame
from ..camera.camera3d import Camera3D
from ..lighting.lights import DirectionalLight, Fog3D, PointLight
from ..lighting.sky_dome import SkyDome3D
from ..math.transforms import clip_polygon_near_plane, compute_face_normals
from ..meshes.mesh3d import Mesh3D
from ..textures.atlas import TextureAtlas
from ..textures.texture2d import Texture2D
from ..voxels.chunked_world import ChunkedVoxelWorld
from ..voxels.voxel_world import VoxelHit, VoxelWorld, _VOXEL_FACES
from .native_bridge import HAS_NATIVE_RASTERIZER, NATIVE_LIB
from .rasterizer import CANONICAL_QUAD_UV, SoftwareTexturedRasterizer, clip_textured_polygon_near_plane


class Scene3D:
    """Container holding 3D meshes for a 3D scene."""

    def __init__(self) -> None:
        self.meshes: list[Mesh3D] = []

    def add_mesh(self, *meshes: Mesh3D) -> None:
        for m in meshes:
            if m not in self.meshes:
                self.meshes.append(m)

    def remove_mesh(self, mesh: Mesh3D) -> None:
        if mesh in self.meshes:
            self.meshes.remove(mesh)

    def clear(self) -> None:
        self.meshes.clear()


class Renderer3D:
    """
    High-performance Dual-Backend Software 3D Renderer for Pygame.
    Supports:
    1. **Textured Z-Buffer Pipeline (`textured=True`)**:
       - Automatically engages the compiled zero-copy C99 scanline Z-Buffer backend when available
         (100+ FPS at crisp HD resolution with 1/Z occlusion, perspective-correct UV mapping, AO, fog,
         and translucent Water/Glass blending).
       - Seamlessly falls back to the pure-NumPy vectorized planar Z-Buffer backend if native C99 is unavailable
         or disabled via `use_native=False`.
    2. **Solid Polygon Pipeline (`textured=False`)**: Fast Painter's Algorithm polygons.
    Works seamlessly with `VoxelWorld`, infinite `ChunkedVoxelWorld` (with per-chunk 3D frustum culling),
    `Scene3D` meshes, and `SkyDome3D`.
    """

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        light: DirectionalLight | PointLight | None = None,
        fog: Fog3D | None = None,
        voxel_outline_color: tuple[int, int, int] | None = (18, 28, 48),
        textured: bool = True,
        render_scale: float = 0.65,
        texture_lod_distance: float = 28.0,
        use_native: bool = True,
    ) -> None:
        self._render_lock = threading.RLock()
        self._native_ctx: int | None = None
        self._ctx_finalizer: weakref.finalize | None = None

        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.light: DirectionalLight | PointLight = light if light is not None else DirectionalLight()
        self.fog: Fog3D = fog if fog is not None else Fog3D(enabled=True)
        self.voxel_outline_color: tuple[int, int, int] | None = voxel_outline_color
        self.textured: bool = bool(textured)
        self.render_scale: float = max(0.2, min(1.0, float(render_scale)))
        self.texture_lod_distance: float = max(4.0, float(texture_lod_distance))
        self.use_native: bool = bool(use_native)
        if self.native_active:
            self._ensure_native_ctx()
        self.chunk_rebuild_budget_ms: float | None = None
        self.dynamic_lights: list[PointLight] = []
        self._dyn_light_buf: np.ndarray = np.empty((32, 9), dtype=np.float32)
        self.last_rendered_faces: int = 0
        self._sky_cache_key: tuple[Any, ...] | None = None
        self._sky_cache_surf: pygame.Surface | None = None
        self._rasterizer: SoftwareTexturedRasterizer | None = None
        self._empty_atlas: TextureAtlas = TextureAtlas()
        self._empty_atlas.ensure_packed()
        self._ptr_cap: int = 0
        self._c_quads: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_normals: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_colors: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_uvs: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_tids: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_alphas: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_emissive: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_ao: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_is_tr: np.ndarray = np.empty((0,), dtype=np.uintp)
        self._c_counts: np.ndarray = np.empty((0,), dtype=np.int32)

    def _ensure_native_ctx(self) -> int | None:
        if self._native_ctx is not None:
            return self._native_ctx
        if HAS_NATIVE_RASTERIZER and NATIVE_LIB is not None and hasattr(NATIVE_LIB, "pf3d_context_create"):
            ctx = NATIVE_LIB.pf3d_context_create()
            if ctx:
                self._native_ctx = int(ctx)
                self._ctx_finalizer = weakref.finalize(self, NATIVE_LIB.pf3d_context_destroy, ctx)
        return self._native_ctx

    def close(self) -> None:
        """Release any native C99 rendering context held by this Renderer3D instance."""
        with self._render_lock:
            if self._ctx_finalizer is not None:
                self._ctx_finalizer()
                self._ctx_finalizer = None
            self._native_ctx = None

    def _sync_viewport(self, screen: pygame.Surface) -> tuple[int, int]:
        scr_w, scr_h = screen.get_size()
        self.width = max(1, int(scr_w))
        self.height = max(1, int(scr_h))
        return self.width, self.height

    def _ensure_chunk_ptr_bufs(self, n: int) -> None:
        if self._ptr_cap >= n:
            return
        cap = max(64, n * 2)
        self._ptr_cap = cap
        self._c_quads = np.empty((cap,), dtype=np.uintp)
        self._c_normals = np.empty((cap,), dtype=np.uintp)
        self._c_colors = np.empty((cap,), dtype=np.uintp)
        self._c_uvs = np.empty((cap,), dtype=np.uintp)
        self._c_tids = np.empty((cap,), dtype=np.uintp)
        self._c_alphas = np.empty((cap,), dtype=np.uintp)
        self._c_emissive = np.empty((cap,), dtype=np.uintp)
        self._c_ao = np.empty((cap,), dtype=np.uintp)
        self._c_is_tr = np.empty((cap,), dtype=np.uintp)
        self._c_counts = np.empty((cap,), dtype=np.int32)

    @property
    def native_active(self) -> bool:
        return bool(self.use_native and HAS_NATIVE_RASTERIZER and NATIVE_LIB is not None)

    def _get_rasterizer(self, screen_w: int, screen_h: int) -> SoftwareTexturedRasterizer:
        rw = max(64, int(round(screen_w * self.render_scale)))
        rh = max(48, int(round(screen_h * self.render_scale)))
        if self._rasterizer is None:
            self._rasterizer = SoftwareTexturedRasterizer(rw, rh)
        else:
            self._rasterizer.resize(rw, rh)
        return self._rasterizer

    def draw_sky_gradient(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        zenith_color: tuple[int, int, int] = (14, 24, 54),
        horizon_color: tuple[int, int, int] = (48, 88, 148),
        ground_color: tuple[int, int, int] = (10, 16, 28),
    ) -> None:
        """Draw a dynamic 3D sky & horizon gradient that shifts smoothly with camera.pitch."""
        w, h = screen.get_size()
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        pitch_c = max(-1.52, min(1.52, camera.pitch))
        horizon_y = int(round(h * 0.5 + math.tan(pitch_c) * focal * (h * 0.5)))
        horizon_y = max(-4 * h, min(5 * h, horizon_y))

        cache_key = (w, h, horizon_y // 4, zenith_color, horizon_color, ground_color)
        if self._sky_cache_key != cache_key or self._sky_cache_surf is None:
            surf = pygame.Surface((w, h))
            step = 4
            for y in range(0, h, step):
                if y <= horizon_y:
                    t = max(0.0, min(1.0, (horizon_y - y) / max(1.0, h * 0.65)))
                    c = (
                        int(horizon_color[0] + (zenith_color[0] - horizon_color[0]) * t),
                        int(horizon_color[1] + (zenith_color[1] - horizon_color[1]) * t),
                        int(horizon_color[2] + (zenith_color[2] - horizon_color[2]) * t),
                    )
                else:
                    t = max(0.0, min(1.0, (y - horizon_y) / max(1.0, h * 0.45)))
                    c = (
                        int(horizon_color[0] + (ground_color[0] - horizon_color[0]) * t),
                        int(horizon_color[1] + (ground_color[1] - horizon_color[1]) * t),
                        int(horizon_color[2] + (ground_color[2] - horizon_color[2]) * t),
                    )
                pygame.draw.rect(surf, c, (0, y, w, step))
            self._sky_cache_key = cache_key
            self._sky_cache_surf = surf
        screen.blit(self._sky_cache_surf, (0, 0))

    def _project_point_list(
        self,
        poly_cam: np.ndarray,
        scale: float,
        half_w: float,
        half_h: float,
        near_z: float,
    ) -> list[tuple[int, int]]:
        z_safe = np.maximum(poly_cam[:, 2], near_z * 0.5)
        sx = half_w + (poly_cam[:, 0] / z_safe) * scale
        sy = half_h - (poly_cam[:, 1] / z_safe) * scale
        return [(int(round(float(x))), int(round(float(y)))) for x, y in zip(sx, sy)]

    def _project_point_list_invz(
        self,
        poly_cam: np.ndarray,
        scale: float,
        half_w: float,
        half_h: float,
        near_z: float,
    ) -> list[tuple[float, float, float]]:
        z_safe = np.maximum(poly_cam[:, 2], near_z * 0.5)
        inv_z = 1.0 / z_safe
        sx = half_w + poly_cam[:, 0] * inv_z * scale
        sy = half_h - poly_cam[:, 1] * inv_z * scale
        return [(float(x), float(y), float(iz)) for x, y, iz in zip(sx, sy, inv_z)]

    def _pack_dynamic_lights(
        self,
        cam_pos: np.ndarray,
        dynamic_lights: list[PointLight] | None = None,
    ) -> tuple[int, np.ndarray]:
        lights = dynamic_lights if dynamic_lights is not None else self.dynamic_lights
        if not lights:
            return 0, self._dyn_light_buf
        if len(lights) > 32:
            cx, cy, cz = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
            lights = sorted(
                lights,
                key=lambda pl: (float(pl.position[0]) - cx) ** 2 + (float(pl.position[1]) - cy) ** 2 + (float(pl.position[2]) - cz) ** 2,
            )[:32]
        n = 0
        buf = self._dyn_light_buf
        for pl in lights:
            px = float(pl.position[0])
            py = float(pl.position[1])
            pz = float(pl.position[2])
            inten = float(pl.intensity)
            rad_raw = float(getattr(pl, "radius", 14.0))
            atten = float(pl.attenuation)
            if not (
                math.isfinite(px)
                and math.isfinite(py)
                and math.isfinite(pz)
                and math.isfinite(inten)
                and math.isfinite(rad_raw)
                and math.isfinite(atten)
            ):
                continue
            col = getattr(pl, "color", (255, 255, 255))
            cr, cg, cb = float(col[0]), float(col[1]), float(col[2])
            if not (math.isfinite(cr) and math.isfinite(cg) and math.isfinite(cb)):
                continue
            buf[n, 0] = px
            buf[n, 1] = py
            buf[n, 2] = pz
            buf[n, 3] = inten
            r = max(0.5, rad_raw)
            buf[n, 4] = r * r
            buf[n, 5] = atten
            buf[n, 6] = cr / 255.0
            buf[n, 7] = cg / 255.0
            buf[n, 8] = cb / 255.0
            n += 1
        return n, buf

    @staticmethod
    def _sample_dynamic_lights_rgb(
        cx: float,
        cy: float,
        cz: float,
        nx: float,
        ny: float,
        nz: float,
        n_dyn: int,
        dyn_buf: np.ndarray,
    ) -> tuple[float, float, float]:
        if n_dyn <= 0:
            return (0.0, 0.0, 0.0)
        br = bg = bb = 0.0
        for i in range(n_dyn):
            dlx = float(dyn_buf[i, 0]) - cx
            dly = float(dyn_buf[i, 1]) - cy
            dlz = float(dyn_buf[i, 2]) - cz
            dist2 = dlx * dlx + dly * dly + dlz * dlz
            r2 = float(dyn_buf[i, 4])
            if dist2 >= r2:
                continue
            falloff = 1.0 - (dist2 / r2)
            att = 1.0 / (1.0 + float(dyn_buf[i, 5]) * dist2)
            inv_d = 1.0 / (math.sqrt(dist2) + 1e-4)
            nd = max(0.0, (nx * dlx + ny * dly + nz * dlz) * inv_d)
            b_val = float(dyn_buf[i, 3]) * falloff * att * (0.45 + 0.55 * nd)
            br += b_val * float(dyn_buf[i, 6])
            bg += b_val * float(dyn_buf[i, 7])
            bb += b_val * float(dyn_buf[i, 8])
        return (br, bg, bb)

    def render_scene(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        scene: Scene3D | None = None,
        voxel_world: VoxelWorld | ChunkedVoxelWorld | None = None,
        highlight_hit: VoxelHit | None = None,
        sky_dome: SkyDome3D | None = None,
        block_overlays: dict[tuple[int, int, int], Texture2D] | None = None,
        dynamic_lights: list[PointLight] | None = None,
    ) -> int:
        """
        Render both a `VoxelWorld` / `ChunkedVoxelWorld` and a `Scene3D` of `Mesh3D` instances onto `screen`.
        `self.width` and `self.height` automatically track `screen.get_size()`.
        Optional `block_overlays` maps `(bx, by, bz) -> Texture2D` for Z-buffered voxel decals (e.g. damage cracks).
        Optional `dynamic_lights` supplies local `PointLight` emitters (e.g. torches, lanterns, lava) in addition to `self.light`.
        """
        if not (
            math.isfinite(camera.x)
            and math.isfinite(camera.y)
            and math.isfinite(camera.z)
            and math.isfinite(camera.yaw)
            and math.isfinite(camera.pitch)
            and math.isfinite(camera.roll)
            and math.isfinite(camera.fov)
            and math.isfinite(camera.near)
            and math.isfinite(camera.far)
        ):
            self.last_rendered_faces = 0
            return 0

        world_lock = getattr(voxel_world, "_lock", None) if voxel_world is not None else None
        with self._render_lock, (world_lock if world_lock is not None else nullcontext()):
            if self.textured:
                if self.native_active:
                    return self._render_scene_textured_native(
                        screen,
                        camera,
                        scene=scene,
                        voxel_world=voxel_world,
                        highlight_hit=highlight_hit,
                        sky_dome=sky_dome,
                        block_overlays=block_overlays,
                        dynamic_lights=dynamic_lights,
                    )
                return self._render_scene_textured_numpy(
                    screen,
                    camera,
                    scene=scene,
                    voxel_world=voxel_world,
                    highlight_hit=highlight_hit,
                    sky_dome=sky_dome,
                    block_overlays=block_overlays,
                    dynamic_lights=dynamic_lights,
                )
            if sky_dome is not None:
                sky_dome.draw(screen, camera)
            return self._render_scene_solid_painter(
                screen,
                camera,
                scene=scene,
                voxel_world=voxel_world,
                highlight_hit=highlight_hit,
                dynamic_lights=dynamic_lights,
            )

    def _fetch_voxel_data(
        self,
        voxel_world: VoxelWorld | ChunkedVoxelWorld,
        cam_pos: np.ndarray,
        view_mat: np.ndarray,
        near_z: float,
        far_z: float,
        half_w: float,
        half_h: float,
        proj_scale: float,
        include_textures: bool = True,
    ) -> dict:
        if hasattr(voxel_world, "get_visible_render_data"):
            return voxel_world.get_visible_render_data(
                cam_pos, view_mat, near_z, far_z, half_w, half_h, proj_scale, include_textures=include_textures
            )
        return voxel_world.get_culled_render_data()

    def _extract_light_params(self) -> tuple[int, float, float, float, float, float, float, float, float, float]:
        if isinstance(self.light, PointLight):
            col = getattr(self.light, "color", (255, 255, 255))
            vals = (
                float(self.light.position[0]),
                float(self.light.position[1]),
                float(self.light.position[2]),
                float(self.light.ambient),
                float(self.light.intensity),
                float(self.light.attenuation),
                float(col[0]) / 255.0,
                float(col[1]) / 255.0,
                float(col[2]) / 255.0,
            )
            if all(math.isfinite(v) for v in vals):
                return (1, *vals)
            return (0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 1.0, 1.0, 1.0)
        tl = self.light.to_light_dir
        vals = (
            float(tl[0]),
            float(tl[1]),
            float(tl[2]),
            float(self.light.ambient),
            float(self.light.diffuse),
            0.0,
            1.0,
            1.0,
            1.0,
        )
        if all(math.isfinite(v) for v in vals):
            return (0, *vals)
        return (0, 0.0, 1.0, 0.0, 0.35, 0.0, 0.0, 1.0, 1.0, 1.0)

    def _fog_params(self) -> tuple[bool, float, float, float, float, float]:
        if (
            self.fog.enabled
            and math.isfinite(self.fog.near)
            and math.isfinite(self.fog.far)
            and math.isfinite(float(self.fog.color[0]))
            and math.isfinite(float(self.fog.color[1]))
            and math.isfinite(float(self.fog.color[2]))
        ):
            fog_span = max(1e-5, float(self.fog.far) - float(self.fog.near))
            return (
                True,
                float(self.fog.near),
                1.0 / fog_span,
                float(self.fog.color[0]),
                float(self.fog.color[1]),
                float(self.fog.color[2]),
            )
        return (False, 0.0, 1.0, 0.0, 0.0, 0.0)

    def _prepare_scene_and_overlays(
        self,
        scene: Scene3D | None,
        block_overlays: dict[tuple[int, int, int], Texture2D] | None,
        cam_pos: np.ndarray,
        view_mat: np.ndarray,
        near_z: float,
        far_z: float,
        half_w: float,
        half_h: float,
        proj_scale: float,
        rw: int,
        rh: int,
        n_dyn_lights: int,
        dyn_buf: np.ndarray,
        atlas: TextureAtlas | None = None,
        painter_mode: bool = False,
    ) -> tuple[list[tuple], list[tuple], list[tuple], int]:
        opaque_polys: list[tuple] = []
        tr_polys: list[tuple] = []
        line_entries: list[tuple] = []
        total_faces = 0

        light_type, lx, ly, lz, l_ambient, l_diffuse, l_atten, l_cr, l_cg, l_cb = self._extract_light_params()
        fog_enabled, fog_near, fog_inv_span, fog_r, fog_g, fog_b = self._fog_params()
        near_safe = near_z * 0.5

        if scene is not None and scene.meshes:
            cam_xf, cam_yf, cam_zf = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
            vm00, vm01, vm02 = float(view_mat[0, 0]), float(view_mat[0, 1]), float(view_mat[0, 2])
            vm10, vm11, vm12 = float(view_mat[1, 0]), float(view_mat[1, 1]), float(view_mat[1, 2])
            vm20, vm21, vm22 = float(view_mat[2, 0]), float(view_mat[2, 1]), float(view_mat[2, 2])
            tan_hx_m = half_w / max(1e-5, proj_scale) + 0.25
            tan_hy_m = half_h / max(1e-5, proj_scale) + 0.25
            sec_hx_m = math.sqrt(1.0 + tan_hx_m * tan_hx_m)
            sec_hy_m = math.sqrt(1.0 + tan_hy_m * tan_hy_m)

            for mesh in scene.meshes:
                if not mesh.visible or len(mesh.faces) == 0:
                    continue
                tr_m = mesh.transform
                mdx = tr_m.x - cam_xf
                mdy = tr_m.y - cam_yf
                mdz = tr_m.z - cam_zf
                m_rad = mesh.get_world_bounding_radius() + 0.05
                mcz = mdx * vm02 + mdy * vm12 + mdz * vm22
                if mcz + m_rad < near_z or mcz - m_rad > far_z:
                    continue
                mcx = mdx * vm00 + mdy * vm10 + mdz * vm20
                if abs(mcx) > mcz * tan_hx_m + m_rad * sec_hx_m:
                    continue
                mcy = mdx * vm01 + mdy * vm11 + mdz * vm21
                if abs(mcy) > mcz * tan_hy_m + m_rad * sec_hy_m:
                    continue

                verts_w = mesh.get_world_vertices()
                if not np.all(np.isfinite(verts_w)):
                    continue
                verts_c = (verts_w - cam_pos[None, :]) @ view_mat
                if float(verts_c[:, 2].max()) < near_z or float(verts_c[:, 2].min()) > far_z:
                    continue

                mesh_alp = int(getattr(mesh, "alpha", 255))
                face_textures = getattr(mesh, "face_textures", None) if not painter_mode else None
                face_uvs = getattr(mesh, "face_uvs", None) if not painter_mode else None
                do_bfc = mesh.backface_culling and not mesh.wireframe
                is_wire = bool(mesh.wireframe)
                outline_c = mesh.outline_color
                vw_list = verts_w.tolist()
                vc_list = verts_c.tolist()
                fcols = mesh.face_colors

                faces_seq = mesh.faces
                use_vec = False
                normals_w_list: list[list[float]] = []
                centers_w_list: list[list[float]] = []
                active_indices: Sequence[int]
                if len(faces_seq) >= 32:
                    try:
                        faces_arr = np.asarray(faces_seq, dtype=np.int32)
                        if faces_arr.ndim == 2 and faces_arr.shape[1] >= 3:
                            p0 = verts_w[faces_arr[:, 0]]
                            p1 = verts_w[faces_arr[:, 1]]
                            p2 = verts_w[faces_arr[:, 2]]
                            normals_w = compute_face_normals(p0, p1, p2)
                            centers_w = verts_w[faces_arr].mean(axis=1)
                            zc_all = verts_c[:, 2][faces_arr]
                            vis_mask = (zc_all.max(axis=1) >= near_z) & (zc_all.min(axis=1) <= far_z)
                            if do_bfc:
                                vis_mask &= np.einsum("ij,ij->i", normals_w, centers_w - cam_pos[None, :]) < 0.0
                            active_indices = np.flatnonzero(vis_mask).tolist()
                            normals_w_list = normals_w.tolist()
                            centers_w_list = centers_w.tolist()
                            use_vec = True
                        else:
                            active_indices = range(len(faces_seq))
                    except ValueError:
                        active_indices = range(len(faces_seq))
                else:
                    active_indices = range(len(faces_seq))

                for f_idx in active_indices:
                    face = faces_seq[f_idx]
                    nf = len(face)
                    if nf < 3:
                        continue
                    if use_vec:
                        nx, ny, nz = normals_w_list[f_idx]
                        cw_x, cw_y, cw_z = centers_w_list[f_idx]
                    else:
                        i0, i1, i2 = face[0], face[1], face[2]
                        p0x, p0y, p0z = vw_list[i0]
                        p1x, p1y, p1z = vw_list[i1]
                        p2x, p2y, p2z = vw_list[i2]
                        e1x, e1y, e1z = p1x - p0x, p1y - p0y, p1z - p0z
                        e2x, e2y, e2z = p2x - p0x, p2y - p0y, p2z - p0z
                        nx = e1y * e2z - e1z * e2y
                        ny = e1z * e2x - e1x * e2z
                        nz = e1x * e2y - e1y * e2x
                        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                        if nlen > 1e-8:
                            inv_n = 1.0 / nlen
                            nx *= inv_n
                            ny *= inv_n
                            nz *= inv_n
                        else:
                            nx, ny, nz = 0.0, 1.0, 0.0

                        cw_x = cw_y = cw_z = 0.0
                        for vi in face:
                            vx_w, vy_w, vz_w = vw_list[vi]
                            cw_x += vx_w
                            cw_y += vy_w
                            cw_z += vz_w
                        inv_nf = 1.0 / nf
                        cw_x *= inv_nf
                        cw_y *= inv_nf
                        cw_z *= inv_nf

                        if do_bfc and (nx * (cw_x - cam_xf) + ny * (cw_y - cam_yf) + nz * (cw_z - cam_zf)) >= 0.0:
                            continue

                    min_zc = 1e30
                    max_zc = -1e30
                    cc_x = cc_y = cc_z = 0.0
                    for vi in face:
                        vx_c, vy_c, vz_c = vc_list[vi]
                        if vz_c < min_zc:
                            min_zc = vz_c
                        if vz_c > max_zc:
                            max_zc = vz_c
                        cc_x += vx_c
                        cc_y += vy_c
                        cc_z += vz_c
                    if max_zc < near_z or min_zc > far_z:
                        continue

                    f_tex = face_textures[f_idx] if face_textures is not None else None
                    f_uv = face_uvs[f_idx] if face_uvs is not None else None
                    if f_tex is not None and f_uv is None and nf == 4:
                        f_uv = CANONICAL_QUAD_UV

                    if min_zc < near_z:
                        poly_c = verts_c[list(face)]
                        if f_tex is not None and f_uv is not None:
                            poly_c, f_uv = clip_textured_polygon_near_plane(poly_c, f_uv, near_z)
                        else:
                            poly_c = clip_polygon_near_plane(poly_c, near_z)
                        nv_out = len(poly_c)
                        if nv_out < 3:
                            continue
                        d_val = float(np.linalg.norm(poly_c.mean(axis=0)))
                        z_s = np.maximum(poly_c[:, 2], near_safe)
                        iz_a = (1.0 / z_s).astype(np.float32)
                        px_a = (half_w + poly_c[:, 0] * iz_a * proj_scale).astype(np.float32)
                        py_a = (half_h - poly_c[:, 1] * iz_a * proj_scale).astype(np.float32)
                        if float(px_a.max()) < 0.0 or float(px_a.min()) >= rw or float(py_a.max()) < 0.0 or float(py_a.min()) >= rh:
                            continue
                    else:
                        inv_nf = 1.0 / nf
                        cc_x *= inv_nf
                        cc_y *= inv_nf
                        cc_z *= inv_nf
                        d_val = math.sqrt(cc_x * cc_x + cc_y * cc_y + cc_z * cc_z)
                        px_l = [0.0] * nf
                        py_l = [0.0] * nf
                        iz_l = [0.0] * nf
                        for k_i, vi in enumerate(face):
                            vx_c, vy_c, vz_c = vc_list[vi]
                            inv_z = 1.0 / (vz_c if vz_c > near_safe else near_safe)
                            px_l[k_i] = half_w + vx_c * inv_z * proj_scale
                            py_l[k_i] = half_h - vy_c * inv_z * proj_scale
                            iz_l[k_i] = inv_z
                        if max(px_l) < 0.0 or min(px_l) >= rw or max(py_l) < 0.0 or min(py_l) >= rh:
                            continue
                        px_a = np.asarray(px_l, dtype=np.float32)
                        py_a = np.asarray(py_l, dtype=np.float32)
                        iz_a = np.asarray(iz_l, dtype=np.float32)
                        nv_out = nf

                    if light_type == 0:
                        dot_l = nx * lx + ny * ly + nz * lz
                        diff_l = l_diffuse * (dot_l if dot_l > 0.0 else 0.0)
                        ir = min(1.15, l_ambient + diff_l * l_cr)
                        ig = min(1.15, l_ambient + diff_l * l_cg)
                        ib = min(1.15, l_ambient + diff_l * l_cb)
                    else:
                        dlx, dly, dlz = lx - cw_x, ly - cw_y, lz - cw_z
                        dist2 = dlx * dlx + dly * dly + dlz * dlz
                        dot_l = max(0.0, (nx * dlx + ny * dly + nz * dlz) / (math.sqrt(dist2) + 1e-6))
                        diff_l = l_diffuse * dot_l / (1.0 + l_atten * dist2)
                        ir = min(1.2, l_ambient + diff_l * l_cr)
                        ig = min(1.2, l_ambient + diff_l * l_cg)
                        ib = min(1.2, l_ambient + diff_l * l_cb)

                    if n_dyn_lights > 0:
                        dbr, dbg, dbb = self._sample_dynamic_lights_rgb(
                            cw_x, cw_y, cw_z, nx, ny, nz, n_dyn_lights, dyn_buf
                        )
                        ir = min(1.45, ir + dbr)
                        ig = min(1.45, ig + dbg)
                        ib = min(1.45, ib + dbb)

                    fog_f_m = min(1.0, max(0.0, (d_val - fog_near) * fog_inv_span)) if fog_enabled else 0.0
                    one_m_ff = 1.0 - fog_f_m
                    br, bg, bb = float(fcols[f_idx, 0]), float(fcols[f_idx, 1]), float(fcols[f_idx, 2])
                    sr_m = max(0, min(255, int(br * ir * one_m_ff + fog_r * fog_f_m)))
                    sg_m = max(0, min(255, int(bg * ig * one_m_ff + fog_g * fog_f_m)))
                    sb_m = max(0, min(255, int(bb * ib * one_m_ff + fog_b * fog_f_m)))

                    if not painter_mode and (is_wire or outline_c is not None):
                        er, eg, eb = outline_c if outline_c is not None else (sr_m, sg_m, sb_m)
                        px_list = px_a.tolist()
                        py_list = py_a.tolist()
                        iz_list = iz_a.tolist()
                        for k_e in range(nv_out):
                            kn = k_e + 1 if k_e + 1 < nv_out else 0
                            line_entries.append((
                                px_list[k_e], py_list[k_e], iz_list[k_e],
                                px_list[kn], py_list[kn], iz_list[kn],
                                er, eg, eb,
                            ))

                    if not painter_mode and is_wire:
                        total_faces += 1
                        continue

                    if f_tex is not None and f_uv is not None:
                        tid_m = atlas.register(f_tex) if atlas is not None else -1
                        u_a = np.ascontiguousarray(f_uv[:, 0], dtype=np.float32)
                        v_a = np.ascontiguousarray(f_uv[:, 1], dtype=np.float32)
                        is_tr_m = (mesh_alp < 255) or f_tex.has_cutout
                        entry_tex: tuple[Any, ...] = (
                            d_val,
                            px_a,
                            py_a,
                            iz_a,
                            u_a,
                            v_a,
                            f_tex,
                            tid_m,
                            max(0.25, min(1.35, ir * 1.05)),
                            max(0.25, min(1.35, ig * 1.05)),
                            max(0.25, min(1.35, ib * 1.05)),
                            fog_f_m,
                            sr_m,
                            sg_m,
                            sb_m,
                            mesh_alp,
                            outline_c,
                            is_wire,
                        )
                        if is_tr_m:
                            tr_polys.append(entry_tex)
                        else:
                            opaque_polys.append(entry_tex)
                    else:
                        entry_solid: tuple[Any, ...] = (
                            d_val,
                            px_a,
                            py_a,
                            iz_a,
                            None,
                            None,
                            None,
                            -1,
                            1.0,
                            1.0,
                            1.0,
                            0.0,
                            sr_m,
                            sg_m,
                            sb_m,
                            mesh_alp,
                            outline_c,
                            is_wire,
                        )
                        if mesh_alp < 255 and not painter_mode:
                            tr_polys.append(entry_solid)
                        else:
                            opaque_polys.append(entry_solid)
                    total_faces += 1

        if block_overlays and not painter_mode:
            pad = 0.008
            for (bx, by, bz), ov_tex in block_overlays.items():
                if ov_tex is None:
                    continue
                tid_ov = atlas.register(ov_tex) if atlas is not None else -1
                base_off = np.array([float(bx), float(by), float(bz)], dtype=np.float32)
                for (nx, ny, nz), unit_quad in _VOXEL_FACES:
                    n_vec = np.array([float(nx), float(ny), float(nz)], dtype=np.float32)
                    q_w = unit_quad + base_off[None, :] + n_vec[None, :] * pad
                    cent_w = q_w.mean(axis=0)
                    if float(np.dot(n_vec, cent_w - cam_pos)) >= -1e-5:
                        continue
                    q_c = (q_w - cam_pos[None, :]) @ view_mat
                    z_c = q_c[:, 2]
                    if float(np.max(z_c)) < near_z or float(np.min(z_c)) > far_z:
                        continue
                    ov_uv = CANONICAL_QUAD_UV
                    if float(np.min(z_c)) < near_z:
                        q_c, ov_uv = clip_textured_polygon_near_plane(q_c, ov_uv, near_z)
                        if len(q_c) < 3:
                            continue
                    d_val = float(np.linalg.norm(q_c.mean(axis=0)))
                    z_s = np.maximum(q_c[:, 2], near_safe)
                    iz_a = (1.0 / z_s).astype(np.float32)
                    px_a = (half_w + q_c[:, 0] * iz_a * proj_scale).astype(np.float32)
                    py_a = (half_h - q_c[:, 1] * iz_a * proj_scale).astype(np.float32)
                    if float(px_a.max()) < 0.0 or float(px_a.min()) >= rw or float(py_a.max()) < 0.0 or float(py_a.min()) >= rh:
                        continue
                    tr_polys.append((
                        d_val,
                        np.ascontiguousarray(px_a),
                        np.ascontiguousarray(py_a),
                        np.ascontiguousarray(iz_a),
                        np.ascontiguousarray(ov_uv[:, 0], dtype=np.float32),
                        np.ascontiguousarray(ov_uv[:, 1], dtype=np.float32),
                        ov_tex,
                        tid_ov,
                        1.0,
                        1.0,
                        1.0,
                        0.0,
                        255,
                        255,
                        255,
                        255,
                        None,
                        False,
                    ))
                    total_faces += 1

        return opaque_polys, tr_polys, line_entries, total_faces

    def _render_scene_textured_native(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        scene: Scene3D | None = None,
        voxel_world: VoxelWorld | ChunkedVoxelWorld | None = None,
        highlight_hit: VoxelHit | None = None,
        sky_dome: SkyDome3D | None = None,
        block_overlays: dict[tuple[int, int, int], Texture2D] | None = None,
        dynamic_lights: list[PointLight] | None = None,
    ) -> int:
        """
        Zero-copy SDL + Single-Call C99 Batched Scanline Z-Buffer Pipeline.
        Eliminates all per-face Python loops and all full-screen array3d/blit_array transposes!
        """
        assert NATIVE_LIB is not None
        scr_w, scr_h = self._sync_viewport(screen)
        rast = self._get_rasterizer(scr_w, scr_h)
        rw, rh = rast.width, rast.height
        surf = rast.surface

        # 1. Draw sky directly onto the 32-bit SDL surface (zero array3d copy!)
        if sky_dome is not None:
            sky_dome.draw(surf, camera)
        else:
            if screen.get_size() != (rw, rh):
                pygame.transform.scale(screen, (rw, rh), surf)
            else:
                surf.blit(screen, (0, 0))

        half_w = rw * 0.5
        half_h = rh * 0.5
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        proj_scale = focal * half_h

        cam_pos = camera.position
        view_mat = np.ascontiguousarray(camera.get_view_matrix_3x3(), dtype=np.float32)
        near_z = camera.near
        far_z = camera.far
        fog_enabled, fog_near, fog_inv_span, fog_r, fog_g, fog_b = self._fog_params()
        lod_dist = self.texture_lod_distance

        shifts = surf.get_shifts()
        r_off = int(shifts[0]) >> 3
        g_off = int(shifts[1]) >> 3
        b_off = int(shifts[2]) >> 3
        pitch = int(surf.get_pitch())
        z_ptr = rast.z_buf.ctypes.data

        atlas: TextureAtlas = self._empty_atlas
        total_faces = 0

        # Collect visible voxel chunks with ZERO np.concatenate & ZERO per-quad NumPy allocations!
        n_chunks = 0
        _keep_refs: list[Any] = []
        if voxel_world is not None:
            if hasattr(voxel_world, "get_visible_chunks"):
                vis_chunks, atlas = voxel_world.get_visible_chunks(
                    cam_pos,
                    view_mat,
                    near_z,
                    far_z,
                    half_w,
                    half_h,
                    proj_scale,
                    rebuild_budget_ms=self.chunk_rebuild_budget_ms,
                )
                n_chunks = len(vis_chunks)
                if n_chunks > 0:
                    self._ensure_chunk_ptr_bufs(n_chunks)
                    cq = self._c_quads
                    cn = self._c_normals
                    cc = self._c_colors
                    cu = self._c_uvs
                    ct = self._c_tids
                    ca = self._c_alphas
                    ce = self._c_emissive
                    cao = self._c_ao
                    ctr = self._c_is_tr
                    cnt = self._c_counts
                    for idx_c, ch in enumerate(vis_chunks):
                        _keep_refs.extend((
                            ch.quads, ch.normals, ch.colors, ch.uv_scales,
                            ch.tex_ids, ch.alphas, ch.emissive, ch.ao, ch.is_translucent,
                        ))
                        cq[idx_c] = ch.quads.ctypes.data
                        cn[idx_c] = ch.normals.ctypes.data
                        cc[idx_c] = ch.colors.ctypes.data
                        cu[idx_c] = ch.uv_scales.ctypes.data
                        ct[idx_c] = ch.tex_ids.ctypes.data
                        ca[idx_c] = ch.alphas.ctypes.data
                        ce[idx_c] = ch.emissive.ctypes.data
                        cao[idx_c] = ch.ao.ctypes.data
                        ctr[idx_c] = ch.is_translucent.ctypes.data
                        cnt[idx_c] = len(ch.quads)
            else:
                data = voxel_world.get_culled_render_data()
                atlas = data.get("atlas", self._empty_atlas)
                quads_w = data["quads"]
                if len(quads_w) > 0:
                    self._ensure_chunk_ptr_bufs(1)
                    n_chunks = 1
                    q_c = np.ascontiguousarray(quads_w, dtype=np.float32)
                    n_c = np.ascontiguousarray(data["normals"], dtype=np.float32)
                    c_c = np.ascontiguousarray(data["colors"], dtype=np.float32)
                    uv_raw = data.get("uv_scales")
                    uv_c = np.ascontiguousarray(uv_raw, dtype=np.float32) if uv_raw is not None else None
                    t_c = np.ascontiguousarray(data["tex_ids"], dtype=np.int32)
                    a_c = np.ascontiguousarray(data["alphas"], dtype=np.uint8)
                    e_c = np.ascontiguousarray(data["emissive"], dtype=np.float32)
                    ao_c = np.ascontiguousarray(data["ao"], dtype=np.float32)
                    tr_c = np.ascontiguousarray(data["is_translucent"], dtype=np.uint8)
                    _keep_refs.extend((q_c, n_c, c_c, uv_c, t_c, a_c, e_c, ao_c, tr_c))
                    self._c_quads[0] = q_c.ctypes.data
                    self._c_normals[0] = n_c.ctypes.data
                    self._c_colors[0] = c_c.ctypes.data
                    self._c_uvs[0] = uv_c.ctypes.data if uv_c is not None else 0
                    self._c_tids[0] = t_c.ctypes.data
                    self._c_alphas[0] = a_c.ctypes.data
                    self._c_emissive[0] = e_c.ctypes.data
                    self._c_ao[0] = ao_c.ctypes.data
                    self._c_is_tr[0] = tr_c.ctypes.data
                    self._c_counts[0] = len(q_c)

        light_type, lx, ly, lz, l_ambient, l_diffuse, l_atten, l_cr, l_cg, l_cb = self._extract_light_params()
        n_dyn_lights, dyn_buf = self._pack_dynamic_lights(cam_pos, dynamic_lights)

        mesh_polys, straddle_tr, line_entries, scene_faces = self._prepare_scene_and_overlays(
            scene,
            block_overlays,
            cam_pos,
            view_mat,
            near_z,
            far_z,
            half_w,
            half_h,
            proj_scale,
            rw,
            rh,
            n_dyn_lights,
            dyn_buf,
            atlas=atlas,
            painter_mode=False,
        )
        total_faces += scene_faces

        # 2. Lock SDL pixel memory directly and execute C99 native passes!
        atlas.ensure_packed()
        a_rgb_ptr = atlas.rgb_flat.ctypes.data
        a_alp_ptr = atlas.alpha_flat.ctypes.data
        a_off_ptr = atlas.offsets.ctypes.data
        a_w_ptr = atlas.widths.ctypes.data
        a_h_ptr = atlas.heights.ctypes.data
        a_cut_ptr = atlas.has_cutout.ctypes.data
        n_textures = int(len(atlas.widths))
        native_ctx = self._ensure_native_ctx()

        surf_buf = surf.get_buffer()
        fb_arr = np.frombuffer(surf_buf, dtype=np.uint8)
        fb_ptr = fb_arr.ctypes.data
        try:
            has_scene_draw = bool(mesh_polys or straddle_tr or line_entries)

            # Pass 1: Visible Voxel Chunks (opaque pass only if Scene3D/decals are present)
            if n_chunks > 0:
                chunk_call_args: tuple[Any, ...]
                if native_ctx is not None:
                    render_chunks_fn = (
                        NATIVE_LIB.pf3d_render_voxel_chunks_opaque_ctx
                        if has_scene_draw
                        else NATIVE_LIB.pf3d_render_voxel_chunks_ctx
                    )
                    chunk_call_args = (native_ctx,)
                else:
                    render_chunks_fn = (
                        NATIVE_LIB.pf3d_render_voxel_chunks_opaque
                        if has_scene_draw
                        else NATIVE_LIB.pf3d_render_voxel_chunks
                    )
                    chunk_call_args = ()
                drawn_voxels = render_chunks_fn(
                    *chunk_call_args,
                    fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                    int(n_chunks),
                    self._c_quads.ctypes.data,
                    self._c_normals.ctypes.data,
                    self._c_colors.ctypes.data,
                    self._c_uvs.ctypes.data,
                    self._c_tids.ctypes.data,
                    self._c_alphas.ctypes.data,
                    self._c_emissive.ctypes.data,
                    self._c_ao.ctypes.data,
                    self._c_is_tr.ctypes.data,
                    self._c_counts.ctypes.data,
                    float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]),
                    view_mat.ctypes.data,
                    float(near_z), float(far_z),
                    float(half_w), float(half_h), float(proj_scale),
                    float(lod_dist),
                    int(light_type),
                    lx, ly, lz,
                    l_ambient, l_diffuse, l_atten,
                    l_cr, l_cg, l_cb,
                    1 if fog_enabled else 0, float(fog_near), float(fog_inv_span),
                    fog_r, fog_g, fog_b,
                    a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr,
                    n_textures,
                    1,  # parallel Z-buffer clear across threads!
                    int(n_dyn_lights),
                    dyn_buf.ctypes.data if n_dyn_lights > 0 else 0,
                )
                total_faces += int(drawn_voxels)
            else:
                NATIVE_LIB.pf3d_clear_zbuf(z_ptr, rast.z_buf.size)

            # Pass 2: Scene3D Opaque Meshes (batched single C99 call when >= 2 polys)
            if mesh_polys:
                mesh_polys.sort(key=lambda e: e[0])
                self._submit_native_poly_batch(
                    mesh_polys, fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                    fog_r, fog_g, fog_b,
                    a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr, n_textures,
                )

            # Pass 3: Translucent Voxels, Translucent Meshes & Voxel Block Overlays (interleaved far-to-near)
            if n_chunks > 0 and has_scene_draw:
                tr_cursor = 0
                tr_prefix: tuple[Any, ...]
                if native_ctx is not None:
                    tr_fn = NATIVE_LIB.pf3d_render_voxel_translucent_range_ctx
                    tr_prefix = (native_ctx,)
                else:
                    tr_fn = NATIVE_LIB.pf3d_render_voxel_translucent_range
                    tr_prefix = ()
                if straddle_tr:
                    straddle_tr.sort(key=lambda e: e[0], reverse=True)
                    for d_val, px_a, py_a, iz_a, u_a, v_a, _, tid, sh_r, sh_g, sh_b, ff, sr, sg, sb, alp, _, _ in straddle_tr:
                        tr_cursor = int(
                            tr_fn(
                                *tr_prefix,
                                fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                                a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr,
                                tr_cursor, float(d_val),
                            )
                        )
                        NATIVE_LIB.pf3d_rasterize_polygon(
                            fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                            px_a.ctypes.data, py_a.ctypes.data, iz_a.ctypes.data,
                            u_a.ctypes.data if u_a is not None else 0,
                            v_a.ctypes.data if v_a is not None else 0,
                            len(px_a), tid, sh_r, sh_g, sh_b, ff,
                            fog_r, fog_g, fog_b, sr, sg, sb, alp,
                            a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr,
                            n_textures,
                        )
                tr_fn(
                    *tr_prefix,
                    fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                    a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr,
                    tr_cursor, -1.0,
                )
            elif straddle_tr:
                straddle_tr.sort(key=lambda e: e[0], reverse=True)
                self._submit_native_poly_batch(
                    straddle_tr, fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                    fog_r, fog_g, fog_b,
                    a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr, n_textures,
                )

            # Pass 4: Z-tested mesh wireframes & outline edges (batched single C99 call)
            if line_entries:
                n_lines = len(line_entries)
                if n_lines == 1:
                    x0, y0, iz0, x1, y1, iz1, er, eg, eb = line_entries[0]
                    NATIVE_LIB.pf3d_draw_line_z(
                        fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                        float(x0), float(y0), float(iz0),
                        float(x1), float(y1), float(iz1),
                        int(er), int(eg), int(eb),
                        0.004, 1e-4,
                    )
                else:
                    lines_arr = np.empty((n_lines, 6), dtype=np.float32)
                    cols_arr = np.empty((n_lines, 3), dtype=np.uint8)
                    for i, (x0, y0, iz0, x1, y1, iz1, er, eg, eb) in enumerate(line_entries):
                        lines_arr[i, 0] = x0
                        lines_arr[i, 1] = y0
                        lines_arr[i, 2] = iz0
                        lines_arr[i, 3] = x1
                        lines_arr[i, 4] = y1
                        lines_arr[i, 5] = iz1
                        cols_arr[i, 0] = er
                        cols_arr[i, 1] = eg
                        cols_arr[i, 2] = eb
                    NATIVE_LIB.pf3d_draw_lines_z_batch(
                        fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                        n_lines, lines_arr.ctypes.data, cols_arr.ctypes.data,
                        0.004, 1e-4,
                    )
        finally:
            del fb_arr
            del surf_buf

        # 3. Direct SDL blit/scale (zero surfarray transpose!)
        if (rw, rh) == (scr_w, scr_h):
            screen.blit(surf, (0, 0))
        else:
            pygame.transform.scale(surf, (scr_w, scr_h), screen)

        if highlight_hit is not None:
            self.draw_voxel_highlight(screen, camera, highlight_hit.block_pos)

        self.last_rendered_faces = total_faces
        return total_faces

    def _submit_native_poly_batch(
        self,
        polys: list[tuple],
        fb_ptr: int,
        pitch: int,
        z_ptr: int,
        rw: int,
        rh: int,
        r_off: int,
        g_off: int,
        b_off: int,
        fog_r: float,
        fog_g: float,
        fog_b: float,
        a_rgb_ptr: int,
        a_alp_ptr: int,
        a_off_ptr: int,
        a_w_ptr: int,
        a_h_ptr: int,
        a_cut_ptr: int,
        n_textures: int,
    ) -> None:
        assert NATIVE_LIB is not None
        n_polys = len(polys)
        if n_polys == 0:
            return
        if n_polys == 1:
            _, px_a, py_a, iz_a, u_a, v_a, _, tid, sh_r, sh_g, sh_b, ff, sr, sg, sb, alp, _, _ = polys[0]
            NATIVE_LIB.pf3d_rasterize_polygon(
                fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
                px_a.ctypes.data, py_a.ctypes.data, iz_a.ctypes.data,
                u_a.ctypes.data if u_a is not None else 0,
                v_a.ctypes.data if v_a is not None else 0,
                len(px_a), tid, sh_r, sh_g, sh_b, ff,
                fog_r, fog_g, fog_b, sr, sg, sb, alp,
                a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr,
                n_textures,
            )
            return

        total_verts = sum(len(p[1]) for p in polys)
        px_all = np.empty((total_verts,), dtype=np.float32)
        py_all = np.empty((total_verts,), dtype=np.float32)
        iz_all = np.empty((total_verts,), dtype=np.float32)
        u_all = np.zeros((total_verts,), dtype=np.float32)
        v_all = np.zeros((total_verts,), dtype=np.float32)
        vert_offsets = np.empty((n_polys,), dtype=np.int32)
        vert_counts = np.empty((n_polys,), dtype=np.int32)
        tids = np.empty((n_polys,), dtype=np.int32)
        has_uv = np.zeros((n_polys,), dtype=np.uint8)
        shades_rgb = np.empty((n_polys, 3), dtype=np.float32)
        fog_fs = np.empty((n_polys,), dtype=np.float32)
        solid_rgb = np.empty((n_polys, 3), dtype=np.uint8)
        alphas = np.empty((n_polys,), dtype=np.uint8)

        cursor = 0
        for i, (_, px_a, py_a, iz_a, u_a, v_a, _, tid, sh_r, sh_g, sh_b, ff, sr, sg, sb, alp, _, _) in enumerate(polys):
            nv = len(px_a)
            end = cursor + nv
            px_all[cursor:end] = px_a
            py_all[cursor:end] = py_a
            iz_all[cursor:end] = iz_a
            if u_a is not None and v_a is not None:
                u_all[cursor:end] = u_a
                v_all[cursor:end] = v_a
                has_uv[i] = 1
            vert_offsets[i] = cursor
            vert_counts[i] = nv
            tids[i] = tid
            shades_rgb[i, 0] = sh_r
            shades_rgb[i, 1] = sh_g
            shades_rgb[i, 2] = sh_b
            fog_fs[i] = ff
            solid_rgb[i, 0] = sr
            solid_rgb[i, 1] = sg
            solid_rgb[i, 2] = sb
            alphas[i] = alp
            cursor = end

        NATIVE_LIB.pf3d_rasterize_polygons_batch(
            fb_ptr, pitch, z_ptr, rw, rh, r_off, g_off, b_off,
            n_polys,
            px_all.ctypes.data, py_all.ctypes.data, iz_all.ctypes.data,
            u_all.ctypes.data, v_all.ctypes.data,
            vert_offsets.ctypes.data, vert_counts.ctypes.data, tids.ctypes.data, has_uv.ctypes.data,
            shades_rgb.ctypes.data, fog_fs.ctypes.data,
            fog_r, fog_g, fog_b,
            solid_rgb.ctypes.data, alphas.ctypes.data,
            a_rgb_ptr, a_alp_ptr, a_off_ptr, a_w_ptr, a_h_ptr, a_cut_ptr,
            n_textures,
        )

    def _render_scene_textured_numpy(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        scene: Scene3D | None = None,
        voxel_world: VoxelWorld | ChunkedVoxelWorld | None = None,
        highlight_hit: VoxelHit | None = None,
        sky_dome: SkyDome3D | None = None,
        block_overlays: dict[tuple[int, int, int], Texture2D] | None = None,
        dynamic_lights: list[PointLight] | None = None,
    ) -> int:
        """100% Pure-NumPy portable fallback Z-Buffer textured pipeline (used when C99 binary is unavailable/disabled)."""
        scr_w, scr_h = self._sync_viewport(screen)
        rast = self._get_rasterizer(scr_w, scr_h)
        rw, rh = rast.width, rast.height

        if sky_dome is not None:
            sky_dome.draw(rast.surface, camera)
            rast.begin_frame(bg_surface=rast.surface)
        else:
            rast.begin_frame(bg_surface=screen)

        half_w = rw * 0.5
        half_h = rh * 0.5
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        proj_scale = focal * half_h

        cam_pos = camera.position
        view_mat = camera.get_view_matrix_3x3()
        near_z = camera.near
        far_z = camera.far
        fog_enabled = self.fog.enabled
        fog_near = self.fog.near
        fog_span = max(1e-5, self.fog.far - self.fog.near)
        fog_color = self.fog.color
        lod_dist = self.texture_lod_distance

        opaque_items: list[tuple] = []
        translucent_items: list[tuple] = []

        if voxel_world is not None:
            data = self._fetch_voxel_data(
                voxel_world, cam_pos, view_mat, near_z, far_z, half_w, half_h, proj_scale
            )
            quads_w = data["quads"]
            if len(quads_w) > 0 and np.all(np.isfinite(quads_w)):
                normals_w = data["normals"]
                colors_w = data["colors"]
                textures_w = data["textures"]
                alphas_w = data["alphas"]
                emissive_w = data["emissive"]
                ao_w = data["ao"]

                centers_w = quads_w.mean(axis=1)
                to_face = centers_w - cam_pos[None, :]
                front_idx = np.flatnonzero(np.einsum("ij,ij->i", normals_w, to_face) < -1e-5)

                if len(front_idx) > 0:
                    q_vis = quads_w[front_idx]
                    n_vis = normals_w[front_idx]
                    c_vis = colors_w[front_idx]
                    cent_vis = centers_w[front_idx]
                    a_vis = alphas_w[front_idx]
                    em_vis = emissive_w[front_idx]
                    ao_vis = ao_w[front_idx]

                    k_vis = len(q_vis)
                    q_cam = ((q_vis.reshape(-1, 3) - cam_pos[None, :]) @ view_mat).reshape(k_vis, 4, 3)

                    z_vals = q_cam[:, :, 2]
                    max_z = np.max(z_vals, axis=1)
                    min_z = np.min(z_vals, axis=1)
                    x_vals = q_cam[:, :, 0]
                    y_vals = q_cam[:, :, 1]
                    max_z_pos = np.maximum(max_z, 1.0)
                    max_x_allow = max_z_pos * ((half_w / proj_scale) + 0.55) + 1.4
                    max_y_allow = max_z_pos * ((half_h / proj_scale) + 0.55) + 1.4
                    keep_sub = np.flatnonzero(
                        (max_z >= near_z)
                        & (min_z <= far_z)
                        & (np.min(x_vals, axis=1) <= max_x_allow)
                        & (np.max(x_vals, axis=1) >= -max_x_allow)
                        & (np.min(y_vals, axis=1) <= max_y_allow)
                        & (np.max(y_vals, axis=1) >= -max_y_allow)
                    )

                    if len(keep_sub) > 0:
                        orig_indices = front_idx[keep_sub]
                        q_cam = q_cam[keep_sub]
                        n_vis = n_vis[keep_sub]
                        c_vis = c_vis[keep_sub]
                        cent_vis = cent_vis[keep_sub]
                        a_vis = a_vis[keep_sub]
                        em_vis = em_vis[keep_sub]
                        ao_vis = ao_vis[keep_sub]
                        min_z = min_z[keep_sub]

                        depths = np.linalg.norm(q_cam.mean(axis=1), axis=1)
                        rgb_int = self.light.compute_rgb_intensities(n_vis, cent_vis).copy()
                        n_dyn_np, dyn_buf_np = self._pack_dynamic_lights(cam_pos, dynamic_lights)
                        if n_dyn_np > 0:
                            q_min = np.min(quads_w[orig_indices], axis=1)
                            q_max = np.max(quads_w[orig_indices], axis=1)
                            for li in range(n_dyn_np):
                                lp = dyn_buf_np[li, :3]
                                samp = 0.5 * (cent_vis + np.clip(lp[None, :], q_min, q_max))
                                dv = lp[None, :] - samp
                                d2 = np.einsum("ij,ij->i", dv, dv)
                                r2 = float(dyn_buf_np[li, 4])
                                active = d2 < r2
                                if np.any(active):
                                    d2_a = d2[active]
                                    fall = 1.0 - d2_a / r2
                                    att = 1.0 / (1.0 + float(dyn_buf_np[li, 5]) * d2_a)
                                    inv_d = 1.0 / (np.sqrt(d2_a) + 1e-4)
                                    nd = np.maximum(0.0, np.einsum("ij,ij->i", n_vis[active], dv[active]) * inv_d)
                                    b_arr = float(dyn_buf_np[li, 3]) * fall * att * (0.45 + 0.55 * nd)
                                    rgb_int[active] += b_arr[:, None] * dyn_buf_np[li, 6:9][None, :]
                        face_bias = np.where(
                            n_vis[:, 1] > 0.5,
                            1.06,
                            np.where(
                                n_vis[:, 1] < -0.5,
                                0.64,
                                np.where(np.abs(n_vis[:, 0]) > 0.5, 0.84, 0.94),
                            ),
                        ).astype(np.float32)
                        shades_rgb = np.clip(rgb_int * face_bias[:, None] * ao_vis[:, None] + em_vis[:, None], 0.15, 1.45)
                        fog_factors = (
                            np.clip((depths - fog_near) / fog_span, 0.0, 1.0)
                            if fog_enabled
                            else np.zeros_like(depths)
                        )
                        lit_colors = c_vis * shades_rgb
                        final_colors = self.fog.apply_to_colors(lit_colors, depths).astype(np.int32)

                        all_in_front = min_z >= near_z
                        fast_sub = np.flatnonzero(all_in_front)
                        if len(fast_sub) > 0:
                            q_fast = q_cam[fast_sub]
                            inv_z_fast = 1.0 / np.maximum(q_fast[:, :, 2], near_z * 0.5)
                            sx_fast = half_w + q_fast[:, :, 0] * inv_z_fast * proj_scale
                            sy_fast = half_h - q_fast[:, :, 1] * inv_z_fast * proj_scale

                            valid_fast = np.flatnonzero(
                                (np.max(sx_fast, axis=1) >= 0.0)
                                & (np.min(sx_fast, axis=1) < rw)
                                & (np.max(sy_fast, axis=1) >= 0.0)
                                & (np.min(sy_fast, axis=1) < rh)
                            )
                            uv_list = [(0.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]

                            uv_scales_w = data.get("uv_scales")
                            for k in valid_fast:
                                local_i = fast_sub[k]
                                orig_i = orig_indices[local_i]
                                d_val = float(depths[local_i])
                                tex = textures_w[orig_i] if d_val <= lod_dist else None
                                alp = int(a_vis[local_i])
                                uvs_pair = (float(uv_scales_w[orig_i, 0]), float(uv_scales_w[orig_i, 1])) if uv_scales_w is not None else (1.0, 1.0)
                                pts_invz = [
                                    (float(sx_fast[k, 0]), float(sy_fast[k, 0]), float(inv_z_fast[k, 0])),
                                    (float(sx_fast[k, 1]), float(sy_fast[k, 1]), float(inv_z_fast[k, 1])),
                                    (float(sx_fast[k, 2]), float(sy_fast[k, 2]), float(inv_z_fast[k, 2])),
                                    (float(sx_fast[k, 3]), float(sy_fast[k, 3]), float(inv_z_fast[k, 3])),
                                ]
                                rgb = (
                                    int(final_colors[local_i, 0]),
                                    int(final_colors[local_i, 1]),
                                    int(final_colors[local_i, 2]),
                                )
                                sh_t = (float(shades_rgb[local_i, 0]), float(shades_rgb[local_i, 1]), float(shades_rgb[local_i, 2]))
                                item = (
                                    d_val, pts_invz, uv_list if tex is not None else None,
                                    tex, rgb, sh_t, float(fog_factors[local_i]), alp, tex is not None, uvs_pair,
                                )
                                if alp < 255 or (tex is not None and tex.has_cutout):
                                    translucent_items.append(item)
                                else:
                                    opaque_items.append(item)

                        straddle_sub = np.flatnonzero(~all_in_front)
                        uv_scales_w = data.get("uv_scales")
                        for local_i in straddle_sub:
                            orig_i = orig_indices[local_i]
                            scaled_uv = CANONICAL_QUAD_UV * uv_scales_w[orig_i][None, :] if uv_scales_w is not None else CANONICAL_QUAD_UV
                            clipped_p, clipped_uv = clip_textured_polygon_near_plane(
                                q_cam[local_i], scaled_uv, near_z
                            )
                            if len(clipped_p) < 3:
                                continue
                            pts_invz = self._project_point_list_invz(clipped_p, proj_scale, half_w, half_h, near_z)
                            xs = [p[0] for p in pts_invz]
                            ys = [p[1] for p in pts_invz]
                            if max(xs) < 0.0 or min(xs) >= rw or max(ys) < 0.0 or min(ys) >= rh:
                                continue
                            d_val = float(depths[local_i])
                            tex = textures_w[orig_i] if d_val <= lod_dist else None
                            alp = int(a_vis[local_i])
                            uv_l = [(float(u[0]), float(u[1])) for u in clipped_uv] if tex is not None else None
                            rgb = (
                                int(final_colors[local_i, 0]),
                                int(final_colors[local_i, 1]),
                                int(final_colors[local_i, 2]),
                            )
                            sh_t = (float(shades_rgb[local_i, 0]), float(shades_rgb[local_i, 1]), float(shades_rgb[local_i, 2]))
                            item = (
                                d_val, pts_invz, uv_l, tex, rgb,
                                sh_t, float(fog_factors[local_i]), alp, False, (1.0, 1.0),
                            )
                            if alp < 255 or (tex is not None and tex.has_cutout):
                                translucent_items.append(item)
                            else:
                                opaque_items.append(item)

        n_dyn_lights, dyn_buf = self._pack_dynamic_lights(cam_pos, dynamic_lights)
        sc_op, sc_tr, line_entries, scene_faces = self._prepare_scene_and_overlays(
            scene,
            block_overlays,
            cam_pos,
            view_mat,
            near_z,
            far_z,
            half_w,
            half_h,
            proj_scale,
            rw,
            rh,
            n_dyn_lights,
            dyn_buf,
            atlas=None,
            painter_mode=False,
        )
        for d_val, px_a, py_a, iz_a, u_a, v_a, f_tex, _, sh_r, sh_g, sh_b, ff, sr, sg, sb, alp, _, _ in sc_op:
            pts_invz = list(zip(px_a.tolist(), py_a.tolist(), iz_a.tolist()))
            uv_l = list(zip(u_a.tolist(), v_a.tolist())) if (f_tex is not None and u_a is not None and v_a is not None) else None
            opaque_items.append((d_val, pts_invz, uv_l, f_tex, (sr, sg, sb), (sh_r, sh_g, sh_b), ff, alp, False, (1.0, 1.0)))
        for d_val, px_a, py_a, iz_a, u_a, v_a, f_tex, _, sh_r, sh_g, sh_b, ff, sr, sg, sb, alp, _, _ in sc_tr:
            pts_invz = list(zip(px_a.tolist(), py_a.tolist(), iz_a.tolist()))
            uv_l = list(zip(u_a.tolist(), v_a.tolist())) if (f_tex is not None and u_a is not None and v_a is not None) else None
            translucent_items.append((d_val, pts_invz, uv_l, f_tex, (sr, sg, sb), (sh_r, sh_g, sh_b), ff, alp, False, (1.0, 1.0)))

        draw_poly = rast.draw_planar_polygon
        opaque_items.sort(key=lambda it: it[0])
        for _, pts_invz, uvs, tex, rgb, shade, fog_f, alp, is_canon, uvs_pair in opaque_items:
            draw_poly(
                pts_invz, uvs=uvs, texture=tex, solid_color=rgb,
                shade=shade, fog_factor=fog_f, fog_color=fog_color, alpha=255, canonical_uv=is_canon, uv_scale=uvs_pair,
            )

        translucent_items.sort(key=lambda it: it[0], reverse=True)
        for _, pts_invz, uvs, tex, rgb, shade, fog_f, alp, is_canon, uvs_pair in translucent_items:
            draw_poly(
                pts_invz, uvs=uvs, texture=tex, solid_color=rgb,
                shade=shade, fog_factor=fog_f, fog_color=fog_color, alpha=alp, canonical_uv=is_canon, uv_scale=uvs_pair,
            )

        if line_entries:
            draw_line_z = rast.draw_line_z
            for x0, y0, iz0, x1, y1, iz1, er, eg, eb in line_entries:
                draw_line_z((x0, y0, iz0), (x1, y1, iz1), (er, eg, eb))

        rast.blit_to_screen(screen)

        if highlight_hit is not None:
            self.draw_voxel_highlight(screen, camera, highlight_hit.block_pos)

        self.last_rendered_faces = len(opaque_items) + len(translucent_items) + (
            scene_faces - len(sc_op) - len(sc_tr)
        )
        return self.last_rendered_faces

    def _render_scene_solid_painter(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        scene: Scene3D | None = None,
        voxel_world: VoxelWorld | ChunkedVoxelWorld | None = None,
        highlight_hit: VoxelHit | None = None,
        dynamic_lights: list[PointLight] | None = None,
    ) -> int:
        scr_w, scr_h = self._sync_viewport(screen)
        half_w = scr_w * 0.5
        half_h = scr_h * 0.5
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        proj_scale = focal * half_h

        cam_pos = camera.position
        view_mat = camera.get_view_matrix_3x3()
        near_z = camera.near
        far_z = camera.far

        render_queue: list[tuple[float, list[tuple[int, int]], tuple[int, int, int], tuple[int, int, int] | None, bool]] = []
        n_dyn_lights, dyn_buf = self._pack_dynamic_lights(cam_pos, dynamic_lights)

        if voxel_world is not None:
            data = self._fetch_voxel_data(
                voxel_world, cam_pos, view_mat, near_z, far_z, half_w, half_h, proj_scale
            )
            quads_w, normals_w, colors_w = data["quads"], data["normals"], data["colors"]
            emissive_w = data.get("emissive")
            ao_w = data.get("ao")
            if len(quads_w) > 0:
                centers_w = quads_w.mean(axis=1)
                to_face = centers_w - cam_pos[None, :]
                front_mask = np.einsum("ij,ij->i", normals_w, to_face) < -1e-5

                if np.any(front_mask):
                    q_vis = quads_w[front_mask]
                    n_vis = normals_w[front_mask]
                    c_vis = colors_w[front_mask]
                    em_vis = emissive_w[front_mask] if emissive_w is not None else np.zeros(len(q_vis), dtype=np.float32)
                    ao_vis = ao_w[front_mask] if ao_w is not None else np.ones(len(q_vis), dtype=np.float32)
                    cent_vis = centers_w[front_mask]

                    k_vis = len(q_vis)
                    q_cam = ((q_vis.reshape(-1, 3) - cam_pos[None, :]) @ view_mat).reshape(k_vis, 4, 3)

                    z_vals = q_cam[:, :, 2]
                    max_z = np.max(z_vals, axis=1)
                    min_z = np.min(z_vals, axis=1)
                    x_vals = q_cam[:, :, 0]
                    max_x_allow = np.maximum(max_z, 1.0) * ((half_w / proj_scale) + 0.6) + 1.5
                    in_horiz = (np.min(x_vals, axis=1) <= max_x_allow) & (np.max(x_vals, axis=1) >= -max_x_allow)
                    depth_mask = (max_z >= near_z) & (min_z <= far_z) & in_horiz

                    if np.any(depth_mask):
                        q_cam = q_cam[depth_mask]
                        n_vis = n_vis[depth_mask]
                        c_vis = c_vis[depth_mask]
                        em_vis = em_vis[depth_mask]
                        ao_vis = ao_vis[depth_mask]
                        cent_vis = cent_vis[depth_mask]
                        min_z = min_z[depth_mask]

                        cam_centers = q_cam.mean(axis=1)
                        depths = np.linalg.norm(cam_centers, axis=1)

                        rgb_int = self.light.compute_rgb_intensities(n_vis, cent_vis).copy()
                        if n_dyn_lights > 0:
                            q_min = np.min(q_vis[depth_mask], axis=1)
                            q_max = np.max(q_vis[depth_mask], axis=1)
                            for li in range(n_dyn_lights):
                                lp = dyn_buf[li, :3]
                                samp = 0.5 * (cent_vis + np.clip(lp[None, :], q_min, q_max))
                                dv = lp[None, :] - samp
                                d2 = np.einsum("ij,ij->i", dv, dv)
                                r2 = float(dyn_buf[li, 4])
                                active = d2 < r2
                                if np.any(active):
                                    d2_a = d2[active]
                                    fall = 1.0 - d2_a / r2
                                    att = 1.0 / (1.0 + float(dyn_buf[li, 5]) * d2_a)
                                    inv_d = 1.0 / (np.sqrt(d2_a) + 1e-4)
                                    nd = np.maximum(0.0, np.einsum("ij,ij->i", n_vis[active], dv[active]) * inv_d)
                                    b_arr = float(dyn_buf[li, 3]) * fall * att * (0.45 + 0.55 * nd)
                                    rgb_int[active] += b_arr[:, None] * dyn_buf[li, 6:9][None, :]
                        face_bias = np.where(
                            n_vis[:, 1] > 0.5,
                            1.06,
                            np.where(
                                n_vis[:, 1] < -0.5,
                                0.64,
                                np.where(np.abs(n_vis[:, 0]) > 0.5, 0.84, 0.94),
                            ),
                        ).astype(np.float32)
                        shades_rgb = np.clip(rgb_int * face_bias[:, None] * ao_vis[:, None] + em_vis[:, None], 0.15, 1.45)
                        lit_colors = c_vis * shades_rgb
                        final_colors = self.fog.apply_to_colors(lit_colors, depths).astype(np.int32)

                        all_in_front = min_z >= near_z
                        if np.any(all_in_front):
                            q_fast = q_cam[all_in_front]
                            d_fast = depths[all_in_front]
                            col_fast = final_colors[all_in_front]

                            z_safe = np.maximum(q_fast[:, :, 2], max(1e-4, near_z * 0.5))
                            sx = np.rint(half_w + (q_fast[:, :, 0] / z_safe) * proj_scale).astype(np.int32)
                            sy = np.rint(half_h - (q_fast[:, :, 1] / z_safe) * proj_scale).astype(np.int32)

                            on_screen = (
                                (np.max(sx, axis=1) >= 0)
                                & (np.min(sx, axis=1) < scr_w)
                                & (np.max(sy, axis=1) >= 0)
                                & (np.min(sy, axis=1) < scr_h)
                            )
                            sx = sx[on_screen]
                            sy = sy[on_screen]
                            d_fast = d_fast[on_screen]
                            col_fast = col_fast[on_screen]

                            outline_c = self.voxel_outline_color
                            for i in range(len(d_fast)):
                                pts = [
                                    (int(sx[i, 0]), int(sy[i, 0])),
                                    (int(sx[i, 1]), int(sy[i, 1])),
                                    (int(sx[i, 2]), int(sy[i, 2])),
                                    (int(sx[i, 3]), int(sy[i, 3])),
                                ]
                                rgb = (int(col_fast[i, 0]), int(col_fast[i, 1]), int(col_fast[i, 2]))
                                render_queue.append((float(d_fast[i]), pts, rgb, outline_c, False))

                        straddle_indices = np.flatnonzero(~all_in_front)
                        for idx in straddle_indices:
                            clipped = clip_polygon_near_plane(q_cam[idx], near_z)
                            if len(clipped) >= 3:
                                pts = self._project_point_list(clipped, proj_scale, half_w, half_h, near_z)
                                xs = [p[0] for p in pts]
                                ys = [p[1] for p in pts]
                                if max(xs) >= 0 and min(xs) < scr_w and max(ys) >= 0 and min(ys) < scr_h:
                                    rgb = (
                                        int(final_colors[idx, 0]),
                                        int(final_colors[idx, 1]),
                                        int(final_colors[idx, 2]),
                                    )
                                    render_queue.append((float(depths[idx]), pts, rgb, self.voxel_outline_color, False))

        sc_op, _, _, _ = self._prepare_scene_and_overlays(
            scene,
            None,
            cam_pos,
            view_mat,
            near_z,
            far_z,
            half_w,
            half_h,
            proj_scale,
            scr_w,
            scr_h,
            n_dyn_lights,
            dyn_buf,
            atlas=None,
            painter_mode=True,
        )
        for d_val, px_a, py_a, _, _, _, _, _, _, _, _, _, sr, sg, sb, _, outline_c, is_wire in sc_op:
            if not (np.all(np.isfinite(px_a)) and np.all(np.isfinite(py_a))):
                continue
            pts = [
                (int(round(px)), int(round(py)))
                for px, py in zip(px_a.tolist(), py_a.tolist())
            ]
            render_queue.append((d_val, pts, (sr, sg, sb), outline_c, is_wire))

        render_queue.sort(key=lambda item: item[0], reverse=True)

        for _, pts, fill_rgb, outline_rgb, is_wireframe in render_queue:
            if is_wireframe:
                pygame.draw.polygon(screen, outline_rgb or fill_rgb, pts, 1)
            else:
                pygame.draw.polygon(screen, fill_rgb, pts)
                if outline_rgb is not None:
                    pygame.draw.polygon(screen, outline_rgb, pts, 1)

        if highlight_hit is not None:
            self.draw_voxel_highlight(screen, camera, highlight_hit.block_pos)

        self.last_rendered_faces = len(render_queue)
        return self.last_rendered_faces

    def draw_voxel_highlight(
        self,
        screen: pygame.Surface,
        camera: Camera3D,
        block_pos: tuple[int, int, int],
        color: tuple[int, int, int] = (20, 20, 20),
        width: int = 2,
    ) -> None:
        """Draws a crisp 3D wireframe bounding box around a targeted voxel block at (bx, by, bz)."""
        bx, by, bz = float(block_pos[0]), float(block_pos[1]), float(block_pos[2])
        pad = 0.006
        x0, x1 = bx - pad, bx + 1.0 + pad
        y0, y1 = by - pad, by + 1.0 + pad
        z0, z1 = bz - pad, bz + 1.0 + pad

        corners_w = np.array(
            [
                [x0, y0, z0],
                [x0, y1, z0],
                [x1, y1, z0],
                [x1, y0, z0],
                [x0, y0, z1],
                [x0, y1, z1],
                [x1, y1, z1],
                [x1, y0, z1],
            ],
            dtype=np.float32,
        )
        corners_c = camera.world_to_camera(corners_w)
        near_z = camera.near
        if float(np.max(corners_c[:, 2])) < near_z:
            return
        scr_w, scr_h = screen.get_size()
        focal = 1.0 / math.tan(math.radians(camera.fov) * 0.5)
        half_w = scr_w * 0.5
        half_h = scr_h * 0.5
        scale = focal * half_h
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for i0, i1 in edges:
            p0 = corners_c[i0]
            p1 = corners_c[i1]
            z0 = float(p0[2])
            z1 = float(p1[2])
            if z0 < near_z and z1 < near_z:
                continue
            if z0 < near_z:
                t = (near_z - z0) / max(1e-7, z1 - z0)
                p0 = p0 + t * (p1 - p0)
                z0 = near_z
            elif z1 < near_z:
                t = (near_z - z1) / max(1e-7, z0 - z1)
                p1 = p1 + t * (p0 - p1)
                z1 = near_z
            sx0 = half_w + (float(p0[0]) / z0) * scale
            sy0 = half_h - (float(p0[1]) / z0) * scale
            sx1 = half_w + (float(p1[0]) / z1) * scale
            sy1 = half_h - (float(p1[1]) / z1) * scale
            if not (math.isfinite(sx0) and math.isfinite(sy0) and math.isfinite(sx1) and math.isfinite(sy1)):
                continue
            # 2D Liang-Barsky screen clipping prevents overflow on extreme near-plane angles
            ldx = sx1 - sx0
            ldy = sy1 - sy0
            lt0, lt1 = 0.0, 1.0
            max_sx = float(max(0, scr_w - 1))
            max_sy = float(max(0, scr_h - 1))
            clipped_out = False
            for lp, lq in ((-ldx, sx0), (ldx, max_sx - sx0), (-ldy, sy0), (ldy, max_sy - sy0)):
                if abs(lp) < 1e-9:
                    if lq < 0.0:
                        clipped_out = True
                        break
                else:
                    lr = lq / lp
                    if lp < 0.0:
                        if lr > lt1:
                            clipped_out = True
                            break
                        if lr > lt0:
                            lt0 = lr
                    else:
                        if lr < lt0:
                            clipped_out = True
                            break
                        if lr < lt1:
                            lt1 = lr
            if clipped_out:
                continue
            cx0 = sx0 + lt0 * ldx
            cy0 = sy0 + lt0 * ldy
            cx1 = sx0 + lt1 * ldx
            cy1 = sy0 + lt1 * ldy
            s0 = (int(round(cx0)), int(round(cy0)))
            s1 = (int(round(cx1)), int(round(cy1)))
            pygame.draw.line(screen, color, s0, s1, width)
