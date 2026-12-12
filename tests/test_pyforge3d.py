from collections import defaultdict
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pygame
from pyforge3d import (
    AABB3D,
    CANONICAL_QUAD_UV,
    Camera3D,
    ChunkedVoxelWorld,
    DirectionalLight,
    FirstPersonController,
    Fog3D,
    FractalNoise2D,
    Matrix4,
    Mesh3D,
    OBJLoader,
    OrbitCamera,
    PerlinNoise2D,
    PointLight,
    Primitives,
    Renderer3D,
    Scene3D,
    SkyDome3D,
    SoftwareTexturedRasterizer,
    Texture2D,
    Transform3D,
    VoxelPhysicsBody,
    VoxelMaterial,
    VoxelWorld,
    clip_polygon_near_plane,
    clip_textured_polygon_near_plane,
    compute_face_normals,
    hash_2d,
)


class TestPyForge3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()
        cls.screen = pygame.display.set_mode((800, 600))

    @classmethod
    def tearDownClass(cls) -> None:
        pygame.quit()

    def test_01_transforms_and_near_plane_clipping(self) -> None:
        t = Transform3D(x=2.0, y=3.0, z=4.0, rotation_y=math.pi * 0.5, scale_x=2.0, scale_y=2.0, scale_z=2.0)
        verts = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        world_v = t.apply_to_vertices(verts)
        self.assertEqual(world_v.shape, (1, 3))
        self.assertAlmostEqual(float(world_v[0, 1]), 3.0, places=4)

        # Polygon straddling near plane z = 0.2
        straddling = np.array(
            [
                [-1.0, -1.0, -0.5],
                [-1.0, +1.0, +1.0],
                [+1.0, +1.0, +1.0],
                [+1.0, -1.0, -0.5],
            ],
            dtype=np.float32,
        )
        clipped = clip_polygon_near_plane(straddling, near_z=0.2)
        self.assertGreaterEqual(len(clipped), 3)
        self.assertTrue(np.all(clipped[:, 2] >= 0.1999))

    def test_02_camera_and_orbit_controllers(self) -> None:
        cam = Camera3D(position=(0.0, 2.0, -5.0), fov=75.0)
        cam.look_at((0.0, 2.0, 0.0))
        self.assertAlmostEqual(cam.yaw, 0.0, places=4)
        self.assertAlmostEqual(cam.pitch, 0.0, places=4)

        pts_w = np.array([[0.0, 2.0, 0.0], [1.0, 3.0, 2.0]], dtype=np.float32)
        pts_c = cam.world_to_camera(pts_w)
        self.assertAlmostEqual(float(pts_c[0, 2]), 5.0, places=4)
        pts_2d = cam.project_camera_vertices(pts_c, 800, 600)
        self.assertAlmostEqual(float(pts_2d[0, 0]), 400.0, places=2)
        self.assertAlmostEqual(float(pts_2d[0, 1]), 300.0, places=2)

        orbit = OrbitCamera(cam, target=(0.0, 0.0, 0.0), distance=10.0, azimuth=0.0, elevation=0.0)
        self.assertAlmostEqual(float(np.linalg.norm(cam.position)), 10.0, places=3)
        orbit.orbit(delta_azimuth=0.5, delta_elevation=0.2, delta_distance=-2.0)
        self.assertAlmostEqual(float(np.linalg.norm(cam.position)), 8.0, places=3)

        fps = FirstPersonController(cam, move_speed=5.0)
        fps.handle_mouse_motion(20, -10)

    def test_03_primitives_and_obj_loader(self) -> None:
        cube = Primitives.cube(size=2.0, position=(0.0, 0.0, 5.0))
        pyr = Primitives.pyramid(base_size=1.5, height=2.0)
        sph = Primitives.sphere(radius=1.0, rings=6, sectors=8)
        cyl = Primitives.cylinder(radius=0.5, height=1.5, segments=8)
        pln = Primitives.plane(width=4.0, depth=4.0)

        self.assertEqual(len(cube.faces), 6)
        self.assertEqual(len(pyr.faces), 5)
        self.assertGreater(len(sph.faces), 20)
        self.assertEqual(len(cyl.faces), 10)
        self.assertEqual(len(pln.faces), 4)

        # Verify all 6 cube face normals point outward from center
        verts_w = cube.get_world_vertices()
        center = verts_w.mean(axis=0)
        for face in cube.faces:
            fv = verts_w[list(face)]
            n = compute_face_normals(fv[0], fv[1], fv[2])
            face_center = fv.mean(axis=0)
            self.assertGreater(float(np.dot(n, face_center - center)), 0.0)

        obj_str = """
        # Simple tetrahedron OBJ
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.5 1.0 0.0
        v 0.5 0.5 1.0
        f 1 3 2
        f 1 2 4
        f 2 3 4
        f 3 1 4
        """
        obj_mesh = Mesh3D.from_obj(obj_str, color=(255, 199, 51))
        self.assertEqual(len(obj_mesh.vertices), 4)
        self.assertEqual(len(obj_mesh.faces), 4)

    def test_04_voxel_world_neighbor_face_culling_and_raycast(self) -> None:
        world = VoxelWorld()
        # A single isolated block has 6 exposed faces
        world.set_block(0, 0, 0, color=(56, 189, 248))
        quads, normals, colors = world.get_culled_quads()
        self.assertEqual(len(quads), 6)

        # Placing an adjacent block at (1, 0, 0) must cull the 2 shared internal faces (6 + 6 - 2 = 10 faces)
        world.set_block(1, 0, 0, color=(168, 85, 247))
        quads2, _, _ = world.get_culled_quads()
        self.assertEqual(len(quads2), 10)

        # A 3x3x3 solid cube of 27 blocks has 27*6 = 162 total faces, but only 9*6 = 54 external faces!
        world.clear()
        for x in range(3):
            for y in range(3):
                for z in range(3):
                    world.set_block(x, y, z)
        quads_3x3, _, _ = world.get_culled_quads()
        self.assertEqual(len(quads_3x3), 54)

        # Raycast from (1.5, 1.5, -3.0) looking toward +Z (0, 0, 1) must hit block (1, 1, 0) on its -Z face
        hit = world.raycast(origin=(1.5, 1.5, -3.0), direction=(0.0, 0.0, 1.0), max_distance=10.0)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.block_pos, (1, 1, 0))
        self.assertEqual(hit.face_normal, (0, 0, -1))
        self.assertEqual(hit.adjacent_pos, (1, 1, -1))

    def test_05_aabb_physics_and_voxel_collisions(self) -> None:
        box_a = AABB3D(x=1.5, y=1.5, z=1.5, width=0.8, height=1.8, depth=0.8)
        box_b = AABB3D(x=1.8, y=1.5, z=1.5, width=0.8, height=1.8, depth=0.8)
        box_far = AABB3D(x=5.0, y=1.5, z=1.5, width=0.8, height=1.8, depth=0.8)
        self.assertTrue(box_a.intersects(box_b))
        self.assertFalse(box_a.intersects(box_far))
        self.assertTrue(box_a.intersects_voxel(1, 1, 1))
        self.assertFalse(box_a.intersects_voxel(4, 1, 1))

        world = VoxelWorld()
        world.generate_flat_terrain(width=6, depth=6, y_level=0)
        body = VoxelPhysicsBody(position=(2.5, 2.2, 2.5), height=1.6)

        # Simulate falling onto the y=0 voxel floor (top surface at y=1.0)
        for _ in range(45):
            body.step(world, dt=1.0 / 60.0)
        self.assertTrue(body.on_ground)
        self.assertAlmostEqual(body.aabb.min_y, 1.0, delta=0.08)

        # Jump from the ground
        self.assertTrue(body.jump())
        body.step(world, dt=1.0 / 60.0)
        self.assertFalse(body.on_ground)
        self.assertGreater(body.vy, 0.0)

    def test_06_renderer_lighting_fog_and_scene(self) -> None:
        cam = Camera3D(position=(4.0, 5.0, -5.0), yaw=0.0, pitch=-0.35, fov=70.0)
        light = DirectionalLight(direction=(-0.4, -1.0, -0.3), ambient=0.35)
        pt_light = PointLight(position=(4.0, 8.0, 4.0))
        fog = Fog3D(color=(14, 20, 36), near=8.0, far=28.0)

        renderer = Renderer3D(width=800, height=600, light=light, fog=fog)
        world = VoxelWorld()
        world.generate_hills_terrain(width=6, depth=6, max_height=2)

        scene = Scene3D()
        cube = Primitives.cube(size=1.2, color=(255, 199, 51), position=(3.0, 4.0, 3.0), outline_color=(255, 255, 255))
        wire_sphere = Primitives.sphere(radius=0.8, rings=5, sectors=8, position=(1.5, 4.0, 2.5))
        wire_sphere.wireframe = True
        scene.add_mesh(cube, wire_sphere)

        hit = world.raycast(cam.position, cam.forward, max_distance=15.0)
        faces_drawn = renderer.render_scene(self.screen, cam, scene=scene, voxel_world=world, highlight_hit=hit)
        self.assertGreater(faces_drawn, 10)

        # Also test with PointLight
        renderer.light = pt_light
        faces_drawn_pt = renderer.render_scene(self.screen, cam, scene=scene, voxel_world=world)
        self.assertEqual(faces_drawn_pt, faces_drawn)

    def test_07_voxel_material_trees_sky_and_projection(self) -> None:
        world = VoxelWorld()
        grass = VoxelMaterial(top=(56, 189, 78), side=(130, 92, 58), bottom=(105, 72, 42))
        world.set_block(2, 0, 2, grass)
        world.place_tree(2, 1, 2, height=3)
        self.assertGreaterEqual(world.get_highest_solid_y(2, 2), 4)

        cam = Camera3D(position=(2.5, 4.0, -4.0), yaw=0.0, pitch=-0.2)
        proj = cam.project_world_point((2.5, 1.5, 2.5), 800, 600)
        self.assertIsNotNone(proj)
        assert proj is not None
        self.assertGreater(proj[2], 0.5)

        body = VoxelPhysicsBody(position=(2.5, 2.0, 2.5))
        self.assertTrue(body.intersects_block(2, 2, 2))
        self.assertFalse(body.intersects_block(5, 5, 5))

        renderer = Renderer3D(800, 600)
        renderer.draw_sky_gradient(self.screen, cam)
        drawn = renderer.render_scene(self.screen, cam, voxel_world=world)
        self.assertGreater(drawn, 5)

    def test_08_procedural_perlin_and_fractal_noise(self) -> None:
        p1 = PerlinNoise2D(seed=42)
        p2 = PerlinNoise2D(seed=42)
        xs = np.linspace(-10.0, 10.0, 32, dtype=np.float32)
        zs = np.linspace(-10.0, 10.0, 32, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs)

        v1 = p1.sample(gx, gz)
        v2 = p2.sample(gx, gz)
        self.assertEqual(v1.shape, (32, 32))
        self.assertTrue(np.allclose(v1, v2))
        self.assertGreaterEqual(float(v1.min()), -1.05)
        self.assertLessEqual(float(v1.max()), 1.05)

        fbm = FractalNoise2D(seed=99, octaves=4, persistence=0.5, lacunarity=2.0, scale=14.0)
        f_vals = fbm.sample(gx, gz, normalized=True)
        self.assertGreaterEqual(float(f_vals.min()), 0.0)
        self.assertLessEqual(float(f_vals.max()), 1.0)
        # Scalar query matches array query
        self.assertAlmostEqual(
            float(fbm.sample(float(xs[5]), float(zs[7]), normalized=True)),
            float(f_vals[7, 5]),
            places=4,
        )

        h1 = hash_2d(12, -7, seed=1337)
        h2 = hash_2d(12, -7, seed=1337)
        self.assertEqual(h1, h2)
        self.assertGreaterEqual(h1, 0.0)
        self.assertLess(h1, 1.0)

    def test_09_texture2d_and_material_transparency(self) -> None:
        rgb_arr = np.full((16, 16, 3), (60, 180, 90), dtype=np.uint8)
        tex_opaque = Texture2D(rgb_arr)
        self.assertFalse(tex_opaque.has_cutout)
        self.assertEqual(tex_opaque.avg_color, (60, 180, 90))
        surf = tex_opaque.to_surface((32, 32))
        self.assertEqual(surf.get_size(), (32, 32))

        rgba_arr = np.full((16, 16, 4), (180, 220, 255, 110), dtype=np.uint8)
        rgba_arr[0, :, 3] = 255  # opaque border
        tex_glass = Texture2D(rgba_arr)
        self.assertTrue(tex_glass.has_cutout)
        self.assertIsNotNone(tex_glass.alpha)

        from_s = Texture2D.from_surface(surf)
        self.assertEqual(from_s.width, 32)
        self.assertEqual(from_s.height, 32)

        water_mat = VoxelMaterial(
            top=(40, 120, 220),
            side=(35, 110, 210),
            bottom=(30, 95, 195),
            top_texture=tex_opaque,
            alpha=165,
            solid=False,
            name="Water",
        )
        self.assertTrue(water_mat.is_transparent)
        self.assertIs(water_mat.texture_for_normal((0, 1, 0)), tex_opaque)

    def test_10_chunked_voxel_world_streaming_overrides_and_raycast(self) -> None:
        solid_mat = VoxelMaterial(top=(80, 160, 80), side=(120, 90, 60), bottom=(100, 70, 50), solid=True, name="Terrain")
        water_mat = VoxelMaterial(top=(40, 110, 220), side=(40, 110, 220), bottom=(30, 90, 200), alpha=160, solid=False, name="Water")

        def simple_gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
            x0, z0 = cx * cs, cz * cs
            for lx in range(cs):
                for lz in range(cs):
                    wx, wz = x0 + lx, z0 + lz
                    w.set_block_raw(wx, 0, wz, solid_mat)
                    if lx == cs - 1 and lz == 2:
                        # Cross-chunk spillover write into adjacent chunk (cx+1, cz) before it generates
                        w.set_block_raw(wx + 1, 3, wz, solid_mat)
            w.set_block_raw(x0 + 2, 1, z0 + 2, water_mat)

        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=simple_gen)
        created = world.update_chunks_around(0.0, 0.0, load_radius=1, unload_radius=2, max_new_per_call=16)
        self.assertGreaterEqual(created, 5)
        self.assertTrue(world.has_block(0, 0, 0))
        self.assertTrue(world.is_solid(0, 0, 0))
        # Adjacent chunk (1, 0) must still have generated full ground even after spillover write at (8, 3, 2)
        self.assertTrue(world.has_block(8, 0, 0))
        self.assertTrue(world.has_block(8, 3, 2))
        # Water block is non-solid
        self.assertTrue(world.has_block(2, 1, 2))
        self.assertFalse(world.is_solid(2, 1, 2))

        # User edit persists across chunk unload & reload!
        custom_mat = VoxelMaterial(top=(255, 210, 40), side=(255, 210, 40), bottom=(255, 210, 40), name="Gold")
        world.set_block(1, 2, 1, custom_mat)
        world.remove_block(1, 0, 1)
        # Move far away to unload chunk (0, 0)
        world.update_chunks_around(80.0, 80.0, load_radius=1, unload_radius=2, max_new_per_call=16)
        self.assertNotIn((0, 0), world.chunks)
        # Return to (0, 0) and confirm overrides survived
        world.update_chunks_around(0.0, 0.0, load_radius=1, unload_radius=2, max_new_per_call=16)
        self.assertIn((0, 0), world.chunks)
        self.assertEqual(world.get_block(1, 2, 1), custom_mat)
        self.assertFalse(world.has_block(1, 0, 1))

        # Raycast skips non-solid water by default and hits solid ground beneath
        hit_solid = world.raycast(origin=(2.5, 4.0, 2.5), direction=(0.0, -1.0, 0.0), max_distance=8.0, skip_non_solid=True)
        self.assertIsNotNone(hit_solid)
        assert hit_solid is not None
        self.assertEqual(hit_solid.block_pos, (2, 0, 2))

        # Raycast with skip_non_solid=False hits the water at y=1
        hit_water = world.raycast(origin=(2.5, 4.0, 2.5), direction=(0.0, -1.0, 0.0), max_distance=8.0, skip_non_solid=False)
        self.assertIsNotNone(hit_water)
        assert hit_water is not None
        self.assertEqual(hit_water.block_pos, (2, 1, 2))

        # Physics body passes through non-solid water and lands on solid ground y=0 (top at 1.0)
        body = VoxelPhysicsBody(position=(2.5, 2.8, 2.5), height=1.6)
        for _ in range(45):
            body.step(world, dt=1.0 / 60.0)
        self.assertTrue(body.on_ground)
        self.assertAlmostEqual(body.aabb.min_y, 1.0, delta=0.08)

    def test_11_skydome_day_night_cycle_and_sync(self) -> None:
        sky = SkyDome3D(time_of_day=0.25, day_speed=0.1)
        light = DirectionalLight()
        fog = Fog3D(enabled=True)
        cam = Camera3D(position=(0.0, 5.0, 0.0), yaw=0.0, pitch=0.2)

        pal_noon = sky.sync_lighting(light, fog)
        self.assertGreater(float(pal_noon["day_factor"]), 0.8)
        sky.draw(self.screen, cam)

        sky.time_of_day = 0.75  # midnight
        pal_night = sky.sync_lighting(light, fog)
        self.assertGreater(float(pal_night["night_factor"]), 0.8)
        sky.draw(self.screen, cam)

        sky.update(0.5)
        self.assertAlmostEqual(sky.time_of_day, 0.80, places=4)

    def test_12_textured_zbuffer_renderer_and_clipping(self) -> None:
        # Textured polygon near-plane clipping preserves valid UVs
        poly_c = np.array([[-1.0, -1.0, -0.4], [-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, -1.0, -0.4]], dtype=np.float32)
        cp, cuv = clip_textured_polygon_near_plane(poly_c, CANONICAL_QUAD_UV, near_z=0.2)
        self.assertGreaterEqual(len(cp), 3)
        self.assertEqual(len(cp), len(cuv))
        self.assertTrue(np.all(cp[:, 2] >= 0.1999))
        self.assertTrue(np.all((cuv >= -1e-4) & (cuv <= 1.0001)))

        # Z-buffer occlusion check: draw FAR red triangle AFTER NEAR blue triangle -> NEAR blue wins!
        rast = SoftwareTexturedRasterizer(64, 64)
        rast.begin_frame(clear_color=(0, 0, 0))
        rast.draw_triangle((10.0, 10.0, 0.5), (50.0, 10.0, 0.5), (30.0, 50.0, 0.5), solid_color=(0, 0, 240))
        rast.draw_triangle((10.0, 10.0, 0.2), (50.0, 10.0, 0.2), (30.0, 50.0, 0.2), solid_color=(240, 0, 0))
        center_px = tuple(int(c) for c in rast.color_buf[25, 30])
        self.assertEqual(center_px, (0, 0, 240))

        # Full textured Renderer3D with ChunkedVoxelWorld + SkyDome3D + transparent glass + Mesh3D
        tex_arr = np.zeros((16, 16, 3), dtype=np.uint8)
        tex_arr[:, :] = (90, 175, 70)
        tex_arr[::2, ::2] = (65, 140, 50)
        tex_grass = Texture2D(tex_arr)
        glass_rgba = np.full((16, 16, 4), (170, 225, 255, 95), dtype=np.uint8)
        glass_rgba[0, :, 3] = 255
        glass_rgba[-1, :, 3] = 255
        glass_rgba[:, 0, 3] = 255
        glass_rgba[:, -1, 3] = 255
        tex_glass = Texture2D(glass_rgba)

        grass_mat = VoxelMaterial(top_texture=tex_grass, side_texture=tex_grass, bottom_texture=tex_grass, name="Grass")
        glass_mat = VoxelMaterial(top_texture=tex_glass, side_texture=tex_glass, bottom_texture=tex_glass, alpha=200, name="Glass")

        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(4):
            for z in range(4):
                world.set_block(x, 0, z, grass_mat)
        world.set_block(2, 1, 2, glass_mat)

        scene = Scene3D()
        scene.add_mesh(Primitives.cube(size=0.8, color=(255, 199, 51), position=(1.0, 2.0, 2.0)))

        cam = Camera3D(position=(2.0, 3.2, -3.5), yaw=0.0, pitch=-0.35, fov=72.0)
        sky = SkyDome3D(time_of_day=0.25)
        renderer = Renderer3D(800, 600, textured=True, render_scale=0.45, texture_lod_distance=20.0)
        sky.sync_lighting(renderer.light, renderer.fog)

        drawn = renderer.render_scene(self.screen, cam, scene=scene, voxel_world=world, sky_dome=sky)
        self.assertGreater(drawn, 4)

    def test_13_native_and_numpy_backend_parity_and_frustum_culling(self) -> None:
        from pyforge3d import HAS_NATIVE_RASTERIZER, TextureAtlas

        tex_arr = np.zeros((16, 16, 3), dtype=np.uint8)
        tex_arr[:, :] = (82, 170, 62)
        tex_arr[0:4, :] = (110, 200, 75)
        tex = Texture2D(tex_arr)
        atlas = TextureAtlas()
        tid = atlas.register(tex)
        self.assertEqual(tid, 0)
        self.assertEqual(atlas.register(tex), 0)
        atlas.ensure_packed()
        self.assertEqual(len(atlas), 1)

        mat = VoxelMaterial(top_texture=tex, side_texture=tex, bottom_texture=tex, name="Block")
        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(-12, 16):
            for z in range(-12, 16):
                world.set_block_raw(x, 0, z, mat)
        world.get_culled_render_data()

        cam = Camera3D(position=(2.0, 4.0, 2.0), yaw=0.0, pitch=-0.25, fov=72.0, far=24.0)
        sky = SkyDome3D(time_of_day=0.25)

        surf_numpy = pygame.Surface((400, 240), depth=32)
        r_numpy = Renderer3D(400, 240, textured=True, render_scale=0.5, use_native=False)
        sky.sync_lighting(r_numpy.light, r_numpy.fog)
        n_np = r_numpy.render_scene(surf_numpy, cam, voxel_world=world, sky_dome=sky)
        self.assertGreater(n_np, 4)

        if not HAS_NATIVE_RASTERIZER:
            self.skipTest("Native C99 rasterizer not available")

        surf_native = pygame.Surface((400, 240), depth=32)
        r_native = Renderer3D(400, 240, textured=True, render_scale=0.5, use_native=True)
        sky.sync_lighting(r_native.light, r_native.fog)
        n_nat = r_native.render_scene(surf_native, cam, voxel_world=world, sky_dome=sky)
        self.assertEqual(n_nat, n_np)

        # Verify pixel parity between native C99 and Pure-NumPy fallback!
        arr_nat = pygame.surfarray.array3d(surf_native).astype(np.int16)
        arr_np = pygame.surfarray.array3d(surf_numpy).astype(np.int16)
        mean_diff = float(np.abs(arr_nat - arr_np).mean())
        self.assertLess(mean_diff, 4.0)

    def test_14_textured_mesh_voxel_overlays_and_serialization(self) -> None:
        # 1. Textured Mesh3D (Primitives.textured_cube) & Voxel Block Overlays in BOTH C99 and NumPy backends
        top_tex = Texture2D(np.full((16, 16, 3), (80, 185, 70), dtype=np.uint8))
        side_tex = Texture2D(np.full((16, 16, 3), (140, 100, 65), dtype=np.uint8))
        crack_rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        crack_rgba[4:12, 7:9] = (15, 15, 15, 210)
        crack_rgba[7:9, 4:12] = (15, 15, 15, 210)
        crack_tex = Texture2D(crack_rgba)
        self.assertTrue(crack_tex.has_cutout)

        mini_cube = Primitives.textured_cube(size=0.35, top_texture=top_tex, side_texture=side_tex, position=(1.5, 1.8, 2.5))
        self.assertEqual(len(mini_cube.face_textures), 6)
        scene = Scene3D()
        scene.add_mesh(mini_cube)

        mat = VoxelMaterial(top_texture=top_tex, side_texture=side_tex, bottom_texture=side_tex, name="Block")
        world = ChunkedVoxelWorld(chunk_size=8)
        world.set_block(1, 0, 2, mat)
        world.set_block(2, 0, 2, mat)
        world.remove_block(2, 0, 2)

        cam = Camera3D(position=(0.2, 2.4, -1.2), fov=72.0)
        cam.look_at((1.5, 1.0, 2.5))
        overlays = {(1, 0, 2): crack_tex}
        surfs = []
        for use_native in (True, False):
            surf = pygame.Surface((320, 200), depth=32)
            rend = Renderer3D(320, 200, textured=True, render_scale=0.5, use_native=use_native)
            faces = rend.render_scene(surf, cam, scene=scene, voxel_world=world, block_overlays=overlays)
            self.assertGreaterEqual(faces, 7)
            surfs.append(pygame.surfarray.array3d(surf).astype(np.int16))
        self.assertLess(float(np.abs(surfs[0] - surfs[1]).mean()), 4.0)

        # 2. ChunkedVoxelWorld override export / import round-trip
        records = world.export_overrides(lambda m: m.name)
        self.assertEqual(len(records), 2)

        world2 = ChunkedVoxelWorld(chunk_size=8)
        restored = world2.import_overrides(records, lambda name: mat if name == "Block" else None)
        self.assertEqual(restored, 2)
        world2.generate_chunk(0, 0)
        self.assertEqual(world2.get_block(1, 0, 2), mat)
        self.assertFalse(world2.has_block(2, 0, 2))

    def test_15_greedy_meshing_polygon_reduction_and_tiled_parity(self) -> None:
        # Build a textured 8x8 flat floor + 4x3 wall in two worlds: greedy vs non-greedy!
        tex_arr = np.zeros((16, 16, 3), dtype=np.uint8)
        tex_arr[:, :] = (90, 170, 62)
        tex_arr[0:4, :] = (120, 200, 80)
        tex_arr[12:16, 12:16] = (40, 80, 35)
        tex = Texture2D(tex_arr)
        mat = VoxelMaterial(top_texture=tex, side_texture=tex, bottom_texture=tex, name="Tiled")

        w_greedy = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=True)
        w_naive = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=False)
        for x in range(8):
            for z in range(8):
                w_greedy.set_block_raw(x, 0, z, mat)
                w_naive.set_block_raw(x, 0, z, mat)
        for x in range(2, 6):
            for y in range(1, 4):
                w_greedy.set_block_raw(x, y, 5, mat)
                w_naive.set_block_raw(x, y, 5, mat)

        d_greedy = w_greedy.get_culled_render_data()
        d_naive = w_naive.get_culled_render_data()
        # Greedy meshing must slash face count by > 4x!
        self.assertLess(len(d_greedy["quads"]) * 4, len(d_naive["quads"]))

        # Visually compare rendered pixels between greedy-tiled and un-merged (must match closely!)
        cam = Camera3D(position=(4.0, 4.2, -3.5), yaw=0.0, pitch=-0.35, fov=72.0)
        for use_native in (True, False):
            s_g = pygame.Surface((320, 200), depth=32)
            s_n = pygame.Surface((320, 200), depth=32)
            r_g = Renderer3D(320, 200, textured=True, render_scale=0.5, use_native=use_native)
            r_n = Renderer3D(320, 200, textured=True, render_scale=0.5, use_native=use_native)
            r_g.fog.enabled = False
            r_n.fog.enabled = False
            r_g.render_scene(s_g, cam, voxel_world=w_greedy)
            r_n.render_scene(s_n, cam, voxel_world=w_naive)
            arr_g = pygame.surfarray.array3d(s_g).astype(np.int16)
            arr_n = pygame.surfarray.array3d(s_n).astype(np.int16)
            self.assertLess(float(np.abs(arr_g - arr_n).mean()), 4.5)

    def test_16_multithreaded_c99_chunk_pipeline_and_native_mesher_parity(self) -> None:
        # 1. Scalar vs NumPy array hash_2d exact parity
        xs = np.array([0, 17, -42, 1024], dtype=np.int64)
        zs = np.array([5, -9, 313, -777], dtype=np.int64)
        arr_h = hash_2d(xs, zs, seed=99)
        for i in range(len(xs)):
            self.assertAlmostEqual(float(hash_2d(int(xs[i]), int(zs[i]), seed=99)), float(arr_h[i]), places=6)

        # 2. Multi-chunk world: 1-thread vs N-thread C99 chunk pipeline must be 100% bit-exact!
        tex_arr = np.zeros((16, 16, 3), dtype=np.uint8)
        tex_arr[:, :] = (82, 162, 68)
        tex_arr[0:3, :] = (115, 200, 82)
        tex = Texture2D(tex_arr)
        mat = VoxelMaterial(top_texture=tex, side_texture=tex, bottom_texture=tex, name="Terrain")
        water = VoxelMaterial(
            top=(45, 130, 225),
            side=(45, 130, 225),
            bottom=(45, 130, 225),
            alpha=150,
            solid=False,
            name="Water",
        )

        def gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
            for ix in range(cs):
                wx = cx * cs + ix
                for iz in range(cs):
                    wz = cz * cs + iz
                    h = 2 + ((wx * 3 + wz * 5) & 3)
                    for y in range(h):
                        w.set_block_raw(wx, y, wz, mat)
                    if h == 2:
                        w.set_block_raw(wx, 2, wz, water)

        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=gen, greedy_meshing=True)
        world.update_chunks_around(0.0, 0.0, load_radius=2, unload_radius=4, max_new_per_call=99, max_gen_ms=200.0)

        cam = Camera3D(position=(2.0, 7.5, -8.0), yaw=0.2, pitch=-0.38, fov=75.0, near=0.08, far=60.0)
        from pyforge3d.renderer.native_bridge import HAS_NATIVE_RASTERIZER, NATIVE_LIB

        if HAS_NATIVE_RASTERIZER and NATIVE_LIB is not None:
            orig_t = NATIVE_LIB.pf3d_get_num_threads()
            try:
                s1 = pygame.Surface((480, 270), depth=32)
                s_mt = pygame.Surface((480, 270), depth=32)
                r1 = Renderer3D(480, 270, textured=True, render_scale=1.0, use_native=True)
                r_mt = Renderer3D(480, 270, textured=True, render_scale=1.0, use_native=True)
                r1.chunk_rebuild_budget_ms = 5.0
                r_mt.chunk_rebuild_budget_ms = 5.0

                NATIVE_LIB.pf3d_set_num_threads(1)
                f1 = r1.render_scene(s1, cam, voxel_world=world)

                NATIVE_LIB.pf3d_set_num_threads(orig_t)
                f_mt = r_mt.render_scene(s_mt, cam, voxel_world=world)

                self.assertEqual(f1, f_mt)
                self.assertGreater(f1, 10)
                a1 = pygame.surfarray.array3d(s1)
                amt = pygame.surfarray.array3d(s_mt)
                self.assertTrue(np.array_equal(a1, amt))
            finally:
                NATIVE_LIB.pf3d_set_num_threads(orig_t)

    def test_17_3d_perlin_dynamic_lights_animated_atlas_and_textured_box(self) -> None:
        from pyforge3d import FractalNoise3D, PerlinNoise3D, hash_3d

        # 1. 3D hash scalar == array parity & 3D Perlin / Fractal noise range
        xs = np.array([1, -7, 15], dtype=np.int64)
        ys = np.array([2, 4, 9], dtype=np.int64)
        zs = np.array([-3, 8, 22], dtype=np.int64)
        h_arr = hash_3d(xs, ys, zs, seed=42)
        for i in range(3):
            self.assertAlmostEqual(float(hash_3d(int(xs[i]), int(ys[i]), int(zs[i]), seed=42)), float(h_arr[i]), places=6)

        gx, gy, gz = np.meshgrid(np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float32), indexing="ij")
        p3 = PerlinNoise3D(seed=7).sample(gx * 0.25, gy * 0.25, gz * 0.25)
        f3 = FractalNoise3D(seed=7, octaves=2, scale=8.0).sample(gx, gy, gz, normalized=True)
        self.assertEqual(p3.shape, (4, 4, 4))
        self.assertTrue(np.all((p3 >= -1.0) & (p3 <= 1.0)))
        self.assertTrue(np.all((f3 >= 0.0) & (f3 <= 1.0)))
        self.assertGreater(float(np.std(f3)), 0.02)

        # 2. Primitives.textured_box with pivot_offset & live TextureAtlas.update_texture
        t_red = Texture2D(np.full((8, 8, 3), (200, 40, 40), dtype=np.uint8))
        t_blue = Texture2D(np.full((8, 8, 3), (40, 80, 220), dtype=np.uint8))
        box = Primitives.textured_box(0.5, 1.0, 0.5, front_texture=t_red, side_texture=t_blue, pivot_offset=(0.0, -0.5, 0.0))
        self.assertEqual(len(box.faces), 6)
        self.assertAlmostEqual(float(box.vertices[:, 1].max()), 0.0, places=4)
        self.assertAlmostEqual(float(box.vertices[:, 1].min()), -1.0, places=4)

        # 3. Dynamic multi-point light illuminates dark voxel floor in both C99 and NumPy backends
        floor_tex = Texture2D(np.full((8, 8, 3), (120, 120, 120), dtype=np.uint8))
        mat = VoxelMaterial(top_texture=floor_tex, side_texture=floor_tex, bottom_texture=floor_tex, name="CaveStone")
        world = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=True)
        for x in range(6):
            for z in range(6):
                world.set_block_raw(x, 0, z, mat)
        cam = Camera3D(position=(3.0, 4.5, -2.5), yaw=0.0, pitch=-0.65, fov=70.0)
        dark_light = DirectionalLight(direction=(0.0, -1.0, 0.0), ambient=0.18, diffuse=0.05)
        torch = PointLight(position=(3.0, 1.6, 3.0), intensity=1.25, attenuation=0.08, radius=10.0)

        for use_native in (True, False):
            s_dark = pygame.Surface((240, 160), depth=32)
            s_lit = pygame.Surface((240, 160), depth=32)
            r = Renderer3D(240, 160, light=dark_light, textured=True, render_scale=0.5, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(s_dark, cam, voxel_world=world)
            r.render_scene(s_lit, cam, voxel_world=world, dynamic_lights=[torch])
            dark_mean = float(pygame.surfarray.array3d(s_dark).mean())
            lit_mean = float(pygame.surfarray.array3d(s_lit).mean())
            self.assertGreater(lit_mean, dark_mean + 8.0)

        # 4. In-place TextureAtlas.update_texture changes rendered frame without chunk rebuild!
        world.atlas.ensure_packed()
        updated = world.atlas.update_texture(floor_tex, np.full((8, 8, 3), (240, 180, 60), dtype=np.uint8))
        self.assertTrue(updated)
        s_anim = pygame.Surface((240, 160), depth=32)
        r_anim = Renderer3D(240, 160, textured=True, render_scale=0.5, use_native=True)
        r_anim.fog.enabled = False
        r_anim.render_scene(s_anim, cam, voxel_world=world)
        arr_anim = pygame.surfarray.array3d(s_anim)
        self.assertGreater(float(arr_anim[:, :, 0].mean()), float(arr_anim[:, :, 2].mean()) + 15.0)

    def test_18_large_mesh_frustum_culling_and_pivot_bounds(self) -> None:
        plane = Primitives.plane(width=40.0, depth=40.0, color=(40, 200, 90), position=(0.0, 0.0, 0.0))
        self.assertGreater(plane.get_world_bounding_radius(), 25.0)

        box = Primitives.textured_box(1.0, 1.0, 1.0, pivot_offset=(0.0, -5.0, 0.0))
        self.assertGreater(box.get_world_bounding_radius(), 5.0)

        scene = Scene3D()
        scene.add_mesh(plane)
        cam = Camera3D(position=(0.0, 2.0, 10.0), yaw=0.0, pitch=-0.25, fov=75.0, far=80.0)

        for use_native in (True, False):
            surf = pygame.Surface((240, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(240, 160, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            faces = r.render_scene(surf, cam, scene=scene)
            self.assertGreater(faces, 0)
            arr = pygame.surfarray.array3d(surf)
            self.assertGreater(int(arr[:, :, 1].max()), 80)

    def test_19_cylinder_caps_and_high_vertex_ngons(self) -> None:
        cyl = Primitives.cylinder(radius=0.8, height=1.5, segments=12, color=(60, 190, 250), position=(0.0, 0.0, 0.0))
        vw = cyl.get_world_vertices()
        center = vw.mean(axis=0)
        for face in cyl.faces:
            fv = vw[list(face)]
            n = compute_face_normals(fv[0], fv[1], fv[2])
            self.assertGreater(float(np.dot(n, fv.mean(axis=0) - center)), 0.0)

        # Look almost straight down at the top cap (12-gon)
        scene_cyl = Scene3D()
        scene_cyl.add_mesh(cyl)
        cam_top = Camera3D(position=(0.0, 3.0, 0.01), fov=70.0)
        cam_top.look_at((0.0, 0.75, 0.0))
        for use_native in (True, False):
            surf = pygame.Surface((160, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(160, 160, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam_top, scene=scene_cyl)
            arr = pygame.surfarray.array3d(surf)
            self.assertGreater(int(arr[80, 80, 2]), 80)

        # 10-gon face from OBJ
        n_poly = 10
        obj_lines = [
            f"v {math.cos(math.tau * i / n_poly):.5f} {math.sin(math.tau * i / n_poly):.5f} 0.0"
            for i in range(n_poly)
        ]
        obj_lines.append("f " + " ".join(str(i + 1) for i in reversed(range(n_poly))))
        ngon_mesh = OBJLoader.parse_obj_text("\n".join(obj_lines), color=(250, 180, 40), position=(0.0, 0.0, 3.0))
        scene_ngon = Scene3D()
        scene_ngon.add_mesh(ngon_mesh)
        cam_front = Camera3D(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, fov=70.0)
        for use_native in (True, False):
            surf = pygame.Surface((160, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(160, 160, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam_front, scene=scene_ngon)
            arr = pygame.surfarray.array3d(surf)
            self.assertGreater(int(arr[80, 80, 0]), 80)

    def test_20_translucent_voxel_and_opaque_mesh_ordering(self) -> None:
        water = VoxelMaterial(
            top=(20, 100, 240),
            side=(20, 100, 240),
            bottom=(20, 100, 240),
            alpha=130,
            solid=False,
            name="Water",
        )
        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(-1, 2):
            for y in range(0, 3):
                world.set_block_raw(x, y, 3, water)

        # Opaque red cube BEHIND water wall at z=5
        red_behind = Primitives.cube(size=1.8, color=(240, 30, 30), position=(0.5, 1.5, 5.5))
        scene = Scene3D()
        scene.add_mesh(red_behind)
        cam = Camera3D(position=(0.5, 1.5, 0.0), yaw=0.0, pitch=0.0, fov=70.0)
        front_light = DirectionalLight(direction=(0.0, -0.2, 1.0), ambient=0.65, diffuse=0.45)

        for use_native in (True, False):
            surf = pygame.Surface((160, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(160, 160, light=front_light, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam, scene=scene, voxel_world=world)
            px = pygame.surfarray.array3d(surf)[80, 80]
            # Must be blended: both red and blue channels significant (not pure red overwriting water!)
            self.assertGreater(int(px[0]), 40)
            self.assertGreater(int(px[2]), 60)

        # Opaque green cube IN FRONT of water wall at z=1.8 must occlude water cleanly
        green_front = Primitives.cube(size=1.2, color=(30, 230, 0), position=(0.5, 1.5, 1.8))
        scene.add_mesh(green_front)
        for use_native in (True, False):
            surf = pygame.Surface((160, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(160, 160, light=front_light, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam, scene=scene, voxel_world=world)
            px = pygame.surfarray.array3d(surf)[80, 80]
            self.assertGreater(int(px[1]), 100)
            self.assertLess(int(px[2]), 10)

    def test_21_high_altitude_chunked_world_first_frame_visibility(self) -> None:
        mat = VoxelMaterial(top=(90, 180, 80), side=(120, 90, 60), bottom=(90, 65, 45), name="HighGrass")

        def high_gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
            x0, z0 = cx * cs, cz * cs
            for lx in range(cs):
                for lz in range(cs):
                    w.set_block_raw(x0 + lx, 64, z0 + lz, mat)

        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=high_gen)
        world.update_chunks_around(0.0, 0.0, load_radius=5, unload_radius=7, max_new_per_call=200)

        cam = Camera3D(position=(0.0, 66.0, 0.0), yaw=0.0, pitch=0.0, fov=75.0, far=80.0)
        view_mat = cam.get_view_matrix_3x3()
        vis_chunks, _ = world.get_visible_chunks(
            cam.position, view_mat, cam.near, cam.far, 200.0, 150.0, 200.0, rebuild_budget_ms=None
        )
        self.assertGreater(len(vis_chunks), 0)

        for use_native in (True, False):
            surf = pygame.Surface((240, 180), depth=32)
            r = Renderer3D(240, 180, textured=True, render_scale=1.0, use_native=use_native)
            faces = r.render_scene(surf, cam, voxel_world=world)
            self.assertGreater(faces, 0)

    def test_22_cross_chunk_spillover_and_override_persistence(self) -> None:
        wood = VoxelMaterial(top=(140, 95, 55), side=(140, 95, 55), bottom=(140, 95, 55), name="Wood")
        leaf = VoxelMaterial(top=(40, 160, 60), side=(40, 160, 60), bottom=(40, 160, 60), name="Leaf")

        def tree_gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
            x0, z0 = cx * cs, cz * cs
            for lx in range(cs):
                for lz in range(cs):
                    w.set_block_raw(x0 + lx, 0, z0 + lz, wood)
            if (cx, cz) == (0, 0):
                # Spill canopy into (1, 0)
                w.set_block_raw(cs, 3, 2, leaf)
                w.set_block_raw(cs + 1, 3, 2, leaf)

        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=tree_gen)
        # Pre-record a player removal at (9, 3, 2) before (0, 0) generates
        world.generate_chunk(1, 0)
        world.set_block(9, 3, 2, leaf)
        self.assertTrue(world.remove_block(9, 3, 2))

        world.generate_chunk(0, 0)
        self.assertEqual(world.get_block(8, 3, 2), leaf)
        self.assertFalse(world.has_block(9, 3, 2))

        # Case 1: Unload neighbor (1, 0) while source (0, 0) stays loaded, then reload (1, 0)
        world.update_chunks_around(-4.0, 0.0, load_radius=1, unload_radius=1, max_new_per_call=16)
        self.assertIn((0, 0), world.chunks)
        self.assertNotIn((1, 0), world.chunks)
        world.generate_chunk(1, 0)
        self.assertEqual(world.get_block(8, 3, 2), leaf)
        self.assertFalse(world.has_block(9, 3, 2))

        # Case 2: Player removes spillover block (8, 3, 2), then source (0, 0) unloads and reloads while (1, 0) stays loaded
        self.assertTrue(world.remove_block(8, 3, 2))
        world.update_chunks_around(18.0, 0.0, load_radius=1, unload_radius=1, max_new_per_call=16)
        self.assertIn((1, 0), world.chunks)
        self.assertNotIn((0, 0), world.chunks)
        world.generate_chunk(0, 0)
        self.assertFalse(world.has_block(8, 3, 2))

    def test_23_sphere_top_pole_normals_and_no_hole(self) -> None:
        sph = Primitives.sphere(radius=1.0, rings=8, sectors=12, color=(50, 210, 120), position=(0.0, 0.0, 0.0))
        vw = sph.get_world_vertices()
        center = vw.mean(axis=0)
        for face in sph.faces:
            fv = vw[list(face)]
            n = compute_face_normals(fv[0], fv[1], fv[2])
            self.assertGreater(float(np.dot(n, fv.mean(axis=0) - center)), 0.0)

        scene = Scene3D()
        scene.add_mesh(sph)
        cam_top = Camera3D(position=(0.0, 3.0, 0.01), fov=70.0)
        cam_top.look_at((0.0, 1.0, 0.0))

        for textured, use_native in ((True, True), (True, False), (False, False)):
            surf = pygame.Surface((160, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(160, 160, textured=textured, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam_top, scene=scene)
            px = pygame.surfarray.array3d(surf)[80, 80]
            self.assertGreater(int(px[1]), 60)

    def test_24_animated_texture_updates_in_numpy_same_renderer(self) -> None:
        tex = Texture2D(np.full((16, 16, 3), (30, 220, 40), dtype=np.uint8))
        mat = VoxelMaterial(top_texture=tex, side_texture=tex, bottom_texture=tex, name="AnimBlock")
        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(-1, 2):
            for z in range(2, 5):
                world.set_block_raw(x, 0, z, mat)
        world.atlas.register(tex)
        world.atlas.ensure_packed()

        cam = Camera3D(position=(0.5, 2.5, 0.0), fov=70.0)
        cam.look_at((0.5, 1.0, 3.5))
        r = Renderer3D(160, 160, textured=True, render_scale=1.0, use_native=False)
        r.fog.enabled = False

        s1 = pygame.Surface((160, 160), depth=32)
        r.render_scene(s1, cam, voxel_world=world)
        px1 = pygame.surfarray.array3d(s1)[80, 80]
        self.assertGreater(int(px1[1]), int(px1[0]) + 40)

        self.assertTrue(world.atlas.update_texture(tex, np.full((16, 16, 3), (235, 30, 30), dtype=np.uint8)))

        s2 = pygame.Surface((160, 160), depth=32)
        r.render_scene(s2, cam, voxel_world=world)
        px2 = pygame.surfarray.array3d(s2)[80, 80]
        self.assertGreater(int(px2[0]), int(px2[1]) + 40)

    def test_25_wireframe_outline_and_colored_point_lights(self) -> None:
        # 1. Wireframe + outline_color render visible lines in C99, NumPy, and Painter
        wire_cube = Primitives.cube(size=1.8, color=(40, 40, 220), position=(0.0, 0.0, 4.0), outline_color=(255, 240, 20))
        wire_cube.wireframe = True
        solid_cube = Primitives.cube(size=1.2, color=(30, 160, 40), position=(1.4, 0.0, 4.0), outline_color=(255, 40, 220))
        scene = Scene3D()
        scene.add_mesh(wire_cube, solid_cube)
        cam = Camera3D(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, fov=70.0)

        for textured, use_native in ((True, True), (True, False), (False, False)):
            surf = pygame.Surface((200, 160), depth=32)
            surf.fill((0, 0, 0))
            r = Renderer3D(200, 160, textured=textured, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            faces = r.render_scene(surf, cam, scene=scene)
            self.assertGreater(faces, 0)
            arr = pygame.surfarray.array3d(surf)
            # Yellow wireframe pixels (high R & G, low B) and magenta outline pixels (high R & B, low G)
            self.assertTrue(np.any((arr[:, :, 0] > 200) & (arr[:, :, 1] > 180) & (arr[:, :, 2] < 80)))
            self.assertTrue(np.any((arr[:, :, 0] > 200) & (arr[:, :, 1] < 80) & (arr[:, :, 2] > 180)))

        # 2. PointLight.color tints both primary light and dynamic_lights across backends
        white_tex = Texture2D(np.full((8, 8, 3), (180, 180, 180), dtype=np.uint8))
        mat = VoxelMaterial(top_texture=white_tex, side_texture=white_tex, bottom_texture=white_tex, name="White")
        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(-1, 2):
            for z in range(2, 5):
                world.set_block_raw(x, 0, z, mat)
        red_pt = PointLight(position=(0.5, 3.0, 3.0), ambient=0.1, intensity=1.5, attenuation=0.02, radius=12.0, color=(255, 20, 20))
        cam_p = Camera3D(position=(0.5, 2.5, 0.0), fov=70.0)
        cam_p.look_at((0.5, 1.0, 3.5))
        for textured, use_native in ((True, True), (True, False), (False, False)):
            surf = pygame.Surface((160, 160), depth=32)
            r = Renderer3D(160, 160, light=red_pt, textured=textured, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam_p, voxel_world=world)
            px = pygame.surfarray.array3d(surf)[80, 80]
            self.assertGreater(int(px[0]), int(px[2]) + 40)

        # Colored dynamic light over dark directional light
        dark_dir = DirectionalLight(direction=(0.0, -1.0, 0.0), ambient=0.15, diffuse=0.05)
        green_dyn = PointLight(position=(0.5, 2.2, 3.0), intensity=1.4, attenuation=0.05, radius=10.0, color=(20, 255, 20))
        for use_native in (True, False):
            surf = pygame.Surface((160, 160), depth=32)
            r = Renderer3D(160, 160, light=dark_dir, textured=True, render_scale=1.0, use_native=use_native)
            r.fog.enabled = False
            r.render_scene(surf, cam_p, voxel_world=world, dynamic_lights=[green_dyn])
            px = pygame.surfarray.array3d(surf)[80, 80]
            self.assertGreater(int(px[1]), int(px[0]) + 30)

    def test_26_physics_flush_landing_and_no_tunneling(self) -> None:
        world = VoxelWorld()
        world.generate_flat_terrain(width=6, depth=6, y_level=0)

        # Flush landing and persistent on_ground on consecutive frames
        body = VoxelPhysicsBody(position=(2.5, 2.2, 2.5), height=1.6)
        for _ in range(45):
            body.step(world, dt=1.0 / 60.0)
        self.assertTrue(body.on_ground)
        self.assertAlmostEqual(body.aabb.min_y, 1.0, delta=1e-4)
        body.step(world, dt=1.0 / 60.0)
        self.assertTrue(body.on_ground)
        self.assertAlmostEqual(body.aabb.min_y, 1.0, delta=1e-4)

        # Fast drop with large dt=0.1 must NOT tunnel through 1-block-thick floor at y=0
        fast_body = VoxelPhysicsBody(position=(2.5, 3.0, 2.5), height=1.6, max_fall_speed=50.0)
        fast_body.vy = -45.0
        fast_body.step(world, dt=0.1)
        self.assertTrue(fast_body.on_ground)
        self.assertAlmostEqual(fast_body.aabb.min_y, 1.0, delta=1e-4)

    def test_27_matrix4_identity_and_negative_float_coords(self) -> None:
        m3 = Matrix4.identity() @ Matrix4.rotation_y(0.5)
        self.assertEqual(m3.shape, (3, 3))
        self.assertEqual(Matrix4.identity_4x4().shape, (4, 4))

        vw = VoxelWorld()
        vw.set_block(-1, 0, -1, color=(200, 100, 50))
        self.assertIsNotNone(vw.get_block(-0.3, 0.2, -0.7))  # type: ignore[arg-type]
        self.assertTrue(vw.has_block(-0.3, 0.2, -0.7))  # type: ignore[arg-type]

        cw = ChunkedVoxelWorld(chunk_size=8)
        cw.set_block(-1, 0, -1, color=(200, 100, 50))
        self.assertIsNotNone(cw.get_block(-0.3, 0.2, -0.7))  # type: ignore[arg-type]
        self.assertTrue(cw.has_block(-0.3, 0.2, -0.7))  # type: ignore[arg-type]

    def test_28_default_textured_mode_renders_translucent_water(self) -> None:
        r_default = Renderer3D(160, 160, render_scale=1.0)
        self.assertTrue(r_default.textured)
        r_default.fog.enabled = False

        water = VoxelMaterial(top=(20, 100, 240), side=(20, 100, 240), bottom=(20, 100, 240), alpha=130, solid=False)
        world = ChunkedVoxelWorld(chunk_size=8)
        for x in range(-1, 2):
            for y in range(0, 3):
                world.set_block_raw(x, y, 3, water)
        scene = Scene3D()
        scene.add_mesh(Primitives.cube(size=1.8, color=(240, 30, 30), position=(0.5, 1.5, 5.5)))
        cam = Camera3D(position=(0.5, 1.5, 0.0), yaw=0.0, pitch=0.0, fov=70.0)
        r_default.light = DirectionalLight(direction=(0.0, -0.2, 1.0), ambient=0.65, diffuse=0.45)

        surf = pygame.Surface((160, 160), depth=32)
        r_default.render_scene(surf, cam, scene=scene, voxel_world=world)
        px = pygame.surfarray.array3d(surf)[80, 80]
        self.assertGreater(int(px[0]), 40)
        self.assertGreater(int(px[2]), 60)

    def test_29_native_bridge_abi_env_and_readonly_resilience(self) -> None:
        from pyforge3d.renderer import native_bridge

        if native_bridge.HAS_NATIVE_RASTERIZER and native_bridge.NATIVE_LIB is not None:
            self.assertEqual(
                int(native_bridge.NATIVE_LIB.pf3d_abi_version()),
                native_bridge.NATIVE_ABI_VERSION,
            )
            self.assertIn(f"abi{native_bridge.NATIVE_ABI_VERSION}", native_bridge._LIB_NAME)

        # PYFORGE3D_NATIVE=0 cleanly disables native engine and runs NumPy fallback
        env = os.environ.copy()
        env["PYFORGE3D_NATIVE"] = "0"
        env["SDL_VIDEODRIVER"] = "dummy"
        src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        code = (
            f"import sys; sys.path.insert(0, {src_dir!r}); "
            "import pygame, pyforge3d; "
            "assert not pyforge3d.HAS_NATIVE_RASTERIZER; "
            "pygame.init(); s = pygame.Surface((64, 64), depth=32); "
            "r = pyforge3d.Renderer3D(64, 64); "
            "w = pyforge3d.ChunkedVoxelWorld(); w.set_block(0, 0, 3); "
            "c = pyforge3d.Camera3D(position=(0.5, 0.5, 0.0)); "
            "assert r.render_scene(s, c, voxel_world=w) > 0; pygame.quit()"
        )
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        # Read-only filesystem fallback: never raises PermissionError/OSError
        with mock.patch.object(native_bridge, "_probe_writable_dir", return_value=False):
            ok = native_bridge.build_native_rasterizer(force=True)
            self.assertFalse(ok)
            self.assertIsNotNone(native_bridge.NATIVE_BUILD_ERROR)

        # ABI mismatch rejection
        fake_lib = mock.MagicMock()
        fake_lib.pf3d_abi_version = lambda: native_bridge.NATIVE_ABI_VERSION + 99
        with mock.patch.object(native_bridge.ctypes, "CDLL", return_value=fake_lib):
            self.assertIsNone(native_bridge._try_load("fake_path.so"))

    def test_30_fuzz_nan_inf_degenerate_and_offscreen_safety(self) -> None:
        from pyforge3d.renderer import native_bridge

        # 1. NaN / Inf camera coordinates never crash either backend
        world = ChunkedVoxelWorld(chunk_size=8)
        world.set_block(0, 0, 3)
        scene = Scene3D()
        scene.add_mesh(Primitives.cube(size=1.0, position=(0.0, 0.0, 3.0)))
        for use_native in (True, False):
            surf = pygame.Surface((120, 90), depth=32)
            r = Renderer3D(120, 90, textured=True, render_scale=1.0, use_native=use_native)
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad_cam = Camera3D(position=(bad_val, 1.0, 0.0))
                self.assertEqual(r.render_scene(surf, bad_cam, scene=scene, voxel_world=world), 0)
            r.close()

        # 2. Pure-NumPy SoftwareTexturedRasterizer fuzzing
        rast = SoftwareTexturedRasterizer(64, 64)
        rast.begin_frame(clear_color=(0, 0, 0))
        tex = Texture2D(np.full((8, 8, 3), (120, 180, 90), dtype=np.uint8))
        fuzz_polys = [
            [(float("nan"), 10.0, 0.5), (30.0, 10.0, 0.5), (20.0, 30.0, 0.5)],
            [(float("inf"), 10.0, 0.5), (30.0, 10.0, 0.5), (20.0, 30.0, 0.5)],
            [(10.0, 10.0, 0.0), (30.0, 10.0, 0.5), (20.0, 30.0, 0.5)],
            [(10.0, 10.0, 0.5), (10.0, 10.0, 0.5), (10.0, 10.0, 0.5)],
            [(1e9, 1e9, 0.5), (1e9 + 10.0, 1e9, 0.5), (1e9, 1e9 + 10.0, 0.5)],
            [(-1e9, -1e9, 0.5), (-1e9 + 10.0, -1e9, 0.5), (-1e9, -1e9 + 10.0, 0.5)],
        ]
        for pts in fuzz_polys:
            rast.draw_planar_polygon(pts, uvs=[(0.0, 0.0), (1.0, 0.0), (0.5, 1.0)], texture=tex)
        rast.draw_line_z((float("nan"), 0.0, 0.5), (10.0, 10.0, 0.5), (255, 255, 255))

        # 3. Direct C99 pf3d_rasterize_polygon / pf3d_draw_line_z fuzzing
        if native_bridge.HAS_NATIVE_RASTERIZER and native_bridge.NATIVE_LIB is not None:
            lib = native_bridge.NATIVE_LIB
            surf = pygame.Surface((64, 64), depth=32)
            shifts = surf.get_shifts()
            r_off, g_off, b_off = int(shifts[0]) >> 3, int(shifts[1]) >> 3, int(shifts[2]) >> 3
            pitch = int(surf.get_pitch())
            z_buf = np.zeros((64, 64), dtype=np.float32)
            dummy_rgb = np.zeros((1, 3), dtype=np.uint8)
            dummy_alp = np.full((1,), 255, dtype=np.uint8)
            dummy_i32 = np.zeros((1,), dtype=np.int32)
            dummy_u8 = np.zeros((1,), dtype=np.uint8)
            buf = surf.get_buffer()
            fb_arr = np.frombuffer(buf, dtype=np.uint8)
            try:
                for pts in fuzz_polys:
                    px = np.array([p[0] for p in pts], dtype=np.float32)
                    py = np.array([p[1] for p in pts], dtype=np.float32)
                    iz = np.array([p[2] for p in pts], dtype=np.float32)
                    lib.pf3d_rasterize_polygon(
                        fb_arr.ctypes.data, pitch, z_buf.ctypes.data, 64, 64, r_off, g_off, b_off,
                        px.ctypes.data, py.ctypes.data, iz.ctypes.data, 0, 0, len(pts), -1,
                        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 200, 100, 50, 255,
                        dummy_rgb.ctypes.data, dummy_alp.ctypes.data,
                        dummy_i32.ctypes.data, dummy_i32.ctypes.data, dummy_i32.ctypes.data, dummy_u8.ctypes.data,
                        1,
                    )
                lib.pf3d_draw_line_z(
                    fb_arr.ctypes.data, pitch, z_buf.ctypes.data, 64, 64, r_off, g_off, b_off,
                    float("nan"), 0.0, 0.5, 10.0, 10.0, 0.5, 255, 255, 255, 0.004, 1e-4,
                )
            finally:
                del fb_arr
                del buf

    def test_31_multithreaded_concurrent_render_and_world_mutation(self) -> None:
        world = ChunkedVoxelWorld(chunk_size=8)
        mat = VoxelMaterial(top=(80, 190, 90), side=(120, 90, 60), bottom=(90, 70, 50), name="Ground")
        for x in range(-4, 5):
            for z in range(1, 8):
                world.set_block_raw(x, 0, z, mat)
        water = VoxelMaterial(top=(30, 120, 230), side=(30, 120, 230), bottom=(30, 120, 230), alpha=140, solid=False)
        world.set_block_raw(0, 1, 4, water)

        errors: list[BaseException] = []
        lock = threading.Lock()
        stop_flag = threading.Event()

        def render_worker(seed_idx: int) -> None:
            try:
                surf = pygame.Surface((160, 120), depth=32)
                r = Renderer3D(160, 120, textured=True, render_scale=1.0)
                cam = Camera3D(position=(0.5 + seed_idx * 0.2, 2.5, -2.0), pitch=-0.3)
                for step in range(15):
                    cam.yaw = math.sin(step * 0.2 + seed_idx) * 0.25
                    r.render_scene(surf, cam, voxel_world=world)
                r.close()
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        def mutate_worker() -> None:
            try:
                i = 0
                while not stop_flag.is_set() and i < 40:
                    world.set_block(i % 4, 2, 3, mat)
                    world.remove_block(i % 4, 2, 3)
                    i += 1
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=render_worker, args=(k,)) for k in range(3)]
        mut_t = threading.Thread(target=mutate_worker)
        for t in threads:
            t.start()
        mut_t.start()
        for t in threads:
            t.join()
        stop_flag.set()
        mut_t.join()
        self.assertEqual(errors, [])

    def test_32_physics_unloaded_chunks_and_substep_on_ground(self) -> None:
        mat = VoxelMaterial(top=(60, 180, 60), side=(100, 80, 50), bottom=(80, 60, 40), solid=True)

        def gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
            x0, z0 = cx * cs, cz * cs
            for lx in range(cs):
                for lz in range(cs):
                    w.set_block_raw(x0 + lx, 0, z0 + lz, mat)

        world = ChunkedVoxelWorld(chunk_size=8, generator_fn=gen)
        self.assertFalse(world.is_loaded(2.5, 2.5))
        body = VoxelPhysicsBody(position=(2.5, 4.0, 2.5), height=1.6)
        start_pos = body.position
        body.step(world, dt=0.05)
        self.assertEqual(body.position, start_pos)
        self.assertEqual(body.vy, 0.0)

        # Load chunk (0, 0), leave (1, 0) unloaded; walking into (1, 0) stops cleanly at boundary
        world.generate_chunk(0, 0)
        self.assertTrue(world.is_loaded(2.5, 2.5))
        self.assertFalse(world.is_loaded(8.5, 2.5))
        edge_body = VoxelPhysicsBody(position=(7.6, 2.0, 2.5), width=0.6, depth=0.6, height=1.6)
        edge_body.step(world, dt=0.05, move_x=8.0)
        self.assertLess(edge_body.aabb.max_x, 8.05)

        # Multi-substep landing with gravity=0 preserves on_ground=True from earlier substep
        flat = VoxelWorld()
        flat.generate_flat_terrain(width=4, depth=4, y_level=0)
        fast = VoxelPhysicsBody(position=(2.0, 2.2, 2.0), height=1.6, gravity=0.0)
        fast.vy = -25.0
        fast.step(flat, dt=0.1)
        self.assertTrue(fast.on_ground)
        self.assertAlmostEqual(fast.aabb.min_y, 1.0, delta=1e-4)

    def test_33_texture_uid_cache_isolation_and_validation(self) -> None:
        from pyforge3d import TextureAtlas

        rast = SoftwareTexturedRasterizer(32, 32)
        uvs = [(0.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
        pts = [(2.0, 2.0, 0.5), (2.0, 30.0, 0.5), (30.0, 30.0, 0.5), (30.0, 2.0, 0.5)]

        t1 = Texture2D(np.full((8, 8, 3), (230, 20, 20), dtype=np.uint8))
        uid1 = t1._uid
        rast.begin_frame(clear_color=(0, 0, 0))
        rast.draw_planar_polygon(pts, uvs=uvs, texture=t1)
        self.assertGreater(int(rast.color_buf[16, 16, 0]), 180)
        del t1
        gc.collect()

        t2 = Texture2D(np.full((8, 8, 3), (20, 20, 230), dtype=np.uint8))
        self.assertNotEqual(uid1, t2._uid)
        rast.begin_frame(clear_color=(0, 0, 0))
        rast.draw_planar_polygon(pts, uvs=uvs, texture=t2)
        self.assertGreater(int(rast.color_buf[16, 16, 2]), 180)
        self.assertLess(int(rast.color_buf[16, 16, 0]), 50)

        # Atlas update_texture refreshes cutout flag when alpha arrives
        atlas = TextureAtlas()
        t_opaq = Texture2D(np.full((4, 4, 3), (100, 100, 100), dtype=np.uint8))
        tid = atlas.register(t_opaq)
        atlas.ensure_packed()
        self.assertEqual(int(atlas.has_cutout[tid]), 0)
        cut_rgba = np.full((4, 4, 4), (100, 100, 100, 10), dtype=np.uint8)
        atlas.update_texture(t_opaq, cut_rgba)
        self.assertTrue(t_opaq.has_cutout)
        self.assertEqual(int(atlas.has_cutout[tid]), 1)

        # Validation on invalid dimensions / alpha mismatch + Path support in from_file
        with self.assertRaises(ValueError):
            Texture2D(np.empty((0, 4, 3), dtype=np.uint8))
        with self.assertRaises(ValueError):
            Texture2D(np.zeros((8, 8, 3), dtype=np.uint8), alpha=np.zeros((4, 4), dtype=np.uint8))
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "tex.png"
            pygame.image.save(pygame.Surface((8, 8)), str(img_path))
            loaded = Texture2D.from_file(img_path)
            self.assertEqual((loaded.width, loaded.height), (8, 8))

    def test_34_camera_properties_and_controller_look_separation(self) -> None:
        cam = Camera3D(position=(0.0, 2.0, -4.0))
        cam.near = 0.0
        self.assertGreaterEqual(cam.near, 0.05)
        cam.fov = 0.0
        self.assertEqual(cam.fov, 20.0)
        cam.far = -10.0
        self.assertGreaterEqual(cam.far, cam.near + 1.0)

        # Pure get_desired_velocity does NOT rotate camera; look() rotates once
        ctrl = FirstPersonController(cam, move_speed=4.0, turn_speed=2.0, max_mouse_delta=20)
        fake_keys: dict[int, int] = defaultdict(int)
        fake_keys[pygame.K_RIGHT] = 1
        fake_keys[pygame.K_w] = 1
        yaw_before = cam.yaw
        v1 = ctrl.get_desired_velocity(0.1, keys=fake_keys)
        v2 = ctrl.get_desired_velocity(0.1, keys=fake_keys)
        self.assertEqual(v1, v2)
        self.assertEqual(cam.yaw, yaw_before)
        ctrl.look(0.1, keys=fake_keys)
        self.assertNotEqual(cam.yaw, yaw_before)

        # max_mouse_delta is configurable
        ctrl.set_mouse_capture(True)
        ev_spike = pygame.event.Event(pygame.MOUSEMOTION, {"rel": (30, 0), "pos": (0, 0), "buttons": (0, 0, 0)})
        self.assertFalse(ctrl.handle_event(ev_spike))
        ev_ok = pygame.event.Event(pygame.MOUSEMOTION, {"rel": (10, 0), "pos": (0, 0), "buttons": (0, 0, 0)})
        self.assertTrue(ctrl.handle_event(ev_ok))

    def test_35_chunked_material_dedup_and_c_bounds_guard(self) -> None:
        from pyforge3d.renderer import native_bridge

        world = ChunkedVoxelWorld(chunk_size=8)
        for i in range(200):
            m = VoxelMaterial(top=(10, 20, 30), side=(40, 50, 60), bottom=(70, 80, 90), name="Rock")
            world.set_block_raw(i % 8, i // 8, 0, m)
        world.get_culled_render_data()
        # Only [None, Rock] = 2 entries regardless of 200 distinct instances!
        self.assertEqual(len(world._mats_list), 2)

        if native_bridge.HAS_NATIVE_RASTERIZER and native_bridge.NATIVE_LIB is not None:
            grid = np.zeros((6, 3, 6), dtype=np.int16)
            grid[2, 1, 2] = -5
            grid[3, 1, 2] = 999  # out-of-range material ID
            n_mats = 2
            mat_trans = np.zeros(n_mats, dtype=np.uint8)
            mat_alpha = np.full(n_mats, 255, dtype=np.uint8)
            mat_em = np.zeros(n_mats, dtype=np.float32)
            mat_col = np.zeros((3, n_mats, 3), dtype=np.float32)
            mat_tid = np.full((3, n_mats), -1, dtype=np.int32)
            mat_ftr = np.zeros((3, n_mats), dtype=np.uint8)
            out_q = np.empty((64, 4, 3), dtype=np.float32)
            out_n = np.empty((64, 3), dtype=np.float32)
            out_c = np.empty((64, 3), dtype=np.float32)
            out_uv = np.empty((64, 2), dtype=np.float32)
            out_tid = np.empty((64,), dtype=np.int32)
            out_a = np.empty((64,), dtype=np.uint8)
            out_em = np.empty((64,), dtype=np.float32)
            out_ao = np.empty((64,), dtype=np.float32)
            out_tr = np.empty((64,), dtype=np.uint8)
            out_mids = np.empty((64,), dtype=np.int32)
            out_ft = np.empty((64,), dtype=np.uint8)
            n_out = native_bridge.NATIVE_LIB.pf3d_mesh_chunk_greedy(
                grid.ctypes.data, 4, 1, 0, 0, 0, 1, n_mats,
                mat_trans.ctypes.data, mat_alpha.ctypes.data, mat_em.ctypes.data,
                mat_col.ctypes.data, mat_tid.ctypes.data, mat_ftr.ctypes.data,
                out_q.ctypes.data, out_n.ctypes.data, out_c.ctypes.data, out_uv.ctypes.data,
                out_tid.ctypes.data, out_a.ctypes.data, out_em.ctypes.data, out_ao.ctypes.data,
                out_tr.ctypes.data, out_mids.ctypes.data, out_ft.ctypes.data, 64,
            )
            self.assertEqual(n_out, 0)

    def test_36_voxel_world_parity_border_dirty_and_heightmap(self) -> None:
        stone = VoxelMaterial(top=(120, 120, 120), side=(100, 100, 100), bottom=(80, 80, 80), solid=True)
        water = VoxelMaterial(top=(30, 100, 220), side=(30, 100, 220), bottom=(30, 100, 220), alpha=150, solid=False)

        vw = VoxelWorld()
        cw = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=False)
        for w in (vw, cw):
            w.set_block(2, 0, 2, stone)
            w.set_block(2, 1, 2, water)
            self.assertEqual(w.get_highest_solid_y(2, 2), 0)
            hit_solid = w.raycast((2.5, 4.0, 2.5), (0.0, -1.0, 0.0), max_distance=8.0, skip_non_solid=True)
            self.assertIsNotNone(hit_solid)
            assert hit_solid is not None
            self.assertEqual(hit_solid.block_pos, (2, 0, 2))
            hit_water = w.raycast((2.5, 4.0, 2.5), (0.0, -1.0, 0.0), max_distance=8.0, skip_non_solid=False)
            self.assertIsNotNone(hit_water)
            assert hit_water is not None
            self.assertEqual(hit_water.block_pos, (2, 1, 2))

        # set_block_raw outside generate_chunk marks border neighbor dirty and culls shared face
        w_border = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=False)
        w_border.set_block_raw(7, 0, 2, stone)
        self.assertEqual(len(w_border.get_culled_quads()[0]), 6)
        w_border.set_block_raw(8, 0, 2, stone)
        self.assertEqual(len(w_border.get_culled_quads()[0]), 10)

        # blocks view & heightmap updates
        self.assertEqual(len(w_border.blocks), 2)
        self.assertIn((7, 0, 2), w_border.blocks)
        self.assertEqual(w_border.get_highest_solid_y(7, 2), 0)
        w_border.set_block(7, 4, 2, stone)
        self.assertEqual(w_border.get_highest_solid_y(7, 2), 4)
        w_border.remove_block(7, 4, 2)
        self.assertEqual(w_border.get_highest_solid_y(7, 2), 0)

    def test_37_obj_loader_path_bom_validation_mtl_and_concave_ngon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tex_path = tmp_dir / "mat_tex.png"
            surf = pygame.Surface((8, 8))
            surf.fill((40, 200, 90))
            pygame.image.save(surf, str(tex_path))

            mtl_path = tmp_dir / "test.mtl"
            mtl_path.write_text("newmtl GreenMat\nKd 0.2 0.8 0.3\nmap_Kd mat_tex.png\n", encoding="utf-8")

            # UTF-8 BOM + concave 5-gon + vt + usemtl
            obj_path = tmp_dir / "concave.obj"
            obj_content = (
                "\ufeffmtllib test.mtl\n"
                "usemtl GreenMat\n"
                "v 0.0 0.0 0.0\n"
                "v 2.0 0.0 0.0\n"
                "v 2.0 2.0 0.0\n"
                "v 1.0 0.8 0.0\n"
                "v 0.0 2.0 0.0\n"
                "vt 0.0 0.0\n"
                "vt 1.0 0.0\n"
                "vt 1.0 1.0\n"
                "vt 0.5 0.4\n"
                "vt 0.0 1.0\n"
                "f 1/1 2/2 3/3 4/4 5/5\n"
            )
            obj_path.write_text(obj_content, encoding="utf-8")

            mesh = Mesh3D.from_obj(obj_path)
            self.assertEqual(len(mesh.vertices), 5)
            # 5-gon triangulates into 3 triangles
            self.assertEqual(len(mesh.faces), 3)
            self.assertIsNotNone(mesh.face_textures[0])
            self.assertIsNotNone(mesh.face_uvs[0])

        with self.assertRaises(ValueError):
            OBJLoader.parse_obj_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n")
        with self.assertRaises(ValueError):
            OBJLoader.parse_obj_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n")

    def test_38_parity_skydome_twilight_roll_and_close_highlight(self) -> None:
        # 1. Painter mode respects emissive & bottom bias parity
        world_em = ChunkedVoxelWorld(chunk_size=8)
        dark_mat = VoxelMaterial(top=(100, 100, 100), side=(100, 100, 100), bottom=(100, 100, 100), emissive=0.0)
        glow_mat = VoxelMaterial(top=(100, 100, 100), side=(100, 100, 100), bottom=(100, 100, 100), emissive=1.0)
        world_em.set_block_raw(-1, 0, 3, dark_mat)
        world_em.set_block_raw(1, 0, 3, glow_mat)

        cam = Camera3D(position=(0.5, 1.5, 0.0), pitch=-0.35, fov=70.0)
        dark_light = DirectionalLight(direction=(0.0, -1.0, 0.0), ambient=0.15, diffuse=0.05)
        r_paint = Renderer3D(200, 160, light=dark_light, textured=False, voxel_outline_color=None)
        r_paint.fog.enabled = False
        s_paint = pygame.Surface((200, 160), depth=32)
        s_paint.fill((0, 0, 0))
        r_paint.render_scene(s_paint, cam, voxel_world=world_em)
        arr_p = pygame.surfarray.array3d(s_paint)
        self.assertGreater(float(arr_p[120:180, :, :].mean()), float(arr_p[20:80, :, :].mean()) + 5.0)

        # 2. SkyDome3D twilight continuity, glow cache, roll & pitch support
        sky = SkyDome3D(time_of_day=0.45)
        l_twi = DirectionalLight()
        prev_dir = None
        for step in range(25):
            sky.time_of_day = 0.45 + step * 0.005  # sweeps across sunset sun_y = -0.05
            sky.sync_lighting(l_twi)
            cur_dir = l_twi.to_light_dir.copy()
            if prev_dir is not None:
                self.assertGreater(float(np.dot(prev_dir, cur_dir)), 0.85)
            prev_dir = cur_dir

        sky.time_of_day = 0.75
        cam_roll = Camera3D(position=(0.0, 5.0, 0.0), pitch=0.9, roll=0.4)
        s_sky = pygame.Surface((160, 120), depth=32)
        sky.draw(s_sky, cam_roll)
        sky.update(0.2)
        sky.draw(s_sky, cam_roll)
        self.assertLessEqual(len(sky._glow_cache), 2)

        # 3. Close-range voxel highlight still draws visible edges when corners cross near_z
        cam_close = Camera3D(position=(0.5, 0.5, -0.2), yaw=0.0, pitch=0.0, near=0.35, fov=75.0)
        s_hl = pygame.Surface((160, 120), depth=32)
        s_hl.fill((0, 0, 0))
        r_paint.draw_voxel_highlight(s_hl, cam_close, (0, 0, 0), color=(255, 255, 0), width=2)
        arr_hl = pygame.surfarray.array3d(s_hl)
        self.assertTrue(np.any(arr_hl[:, :, 0] > 200))

    def test_39_skydome_roll_geometry_and_highlight_clipping(self) -> None:
        # SkyDome3D roll direction must match Matrix4.view_rotation_3x3 projected horizon!
        sky = SkyDome3D(time_of_day=0.25)
        for roll_val in (0.45, -0.45):
            cam = Camera3D(position=(0.0, 2.0, 0.0), yaw=0.0, pitch=0.0, roll=roll_val, fov=70.0)
            surf = pygame.Surface((200, 160), depth=32)
            sky.draw(surf, cam)
            arr = pygame.surfarray.array3d(surf).astype(np.int32)
            # Project distant 3D horizon points left (-10, 2, 10) and right (+10, 2, 10)
            pts_c = cam.world_to_camera(np.array([[-10.0, 2.0, 10.0], [10.0, 2.0, 10.0]], dtype=np.float32))
            pts_2d = cam.project_camera_vertices(pts_c, 200, 160)
            ly = int(round(float(pts_2d[0, 1])))
            ry = int(round(float(pts_2d[1, 1])))
            # Left column should be tilted in the exact same direction as ly vs half_h (80)
            if roll_val > 0.0:
                self.assertLess(ly, 80)
                self.assertGreater(ry, 80)
            else:
                self.assertGreater(ly, 80)
                self.assertLess(ry, 80)
            # Above each side's projected horizon must be bluer sky than below it (ground)
            lx = max(5, min(194, int(round(float(pts_2d[0, 0])))))
            rx = max(5, min(194, int(round(float(pts_2d[1, 0])))))
            self.assertGreater(int(arr[lx, max(2, ly - 25), 2]), int(arr[lx, min(157, ly + 25), 2]))
            self.assertGreater(int(arr[rx, max(2, ry - 25), 2]), int(arr[rx, min(157, ry + 25), 2]))

        # Highlight clipping near eye plane with tiny near_z does not overflow or crash
        r = Renderer3D(160, 120)
        cam_extreme = Camera3D(position=(0.01, 0.5, -0.06), yaw=0.2, pitch=-0.1, near=0.05, fov=95.0)
        s_hl = pygame.Surface((160, 120), depth=32)
        s_hl.fill((0, 0, 0))
        r.draw_voxel_highlight(s_hl, cam_extreme, (0, 0, 0), color=(255, 255, 0), width=2)
        self.assertTrue(np.any(pygame.surfarray.array3d(s_hl)[:, :, 0] > 180))

    def test_40_c99_batch_meshes_lines_and_tex_bounds_guard(self) -> None:
        from pyforge3d.renderer import native_bridge

        t1 = Texture2D(np.full((16, 16, 3), (60, 190, 80), dtype=np.uint8))
        t2 = Texture2D(np.full((16, 16, 3), (190, 70, 60), dtype=np.uint8))
        scene = Scene3D()
        c1 = Primitives.textured_cube(size=1.0, top_texture=t1, side_texture=t1, position=(-1.0, 0.0, 4.0), rotation=(0.2, 0.4, 0.0))
        c2 = Primitives.textured_cube(size=1.0, top_texture=t2, side_texture=t2, position=(1.0, 0.0, 4.0), rotation=(0.1, -0.3, 0.0))
        wire = Primitives.cube(size=1.4, color=(255, 220, 40), position=(0.0, 0.8, 4.5), outline_color=(255, 220, 40))
        wire.wireframe = True
        sph = Primitives.sphere(radius=0.6, rings=6, sectors=10, color=(70, 150, 240), position=(0.0, -0.8, 4.2))
        scene.add_mesh(c1, c2, wire, sph)

        cam = Camera3D(position=(0.0, 0.4, 0.0), fov=70.0)
        s_np = pygame.Surface((240, 180), depth=32)
        r_np = Renderer3D(240, 180, textured=True, render_scale=1.0, use_native=False)
        r_np.fog.enabled = False
        f_np = r_np.render_scene(s_np, cam, scene=scene)
        self.assertGreater(f_np, 20)

        if native_bridge.HAS_NATIVE_RASTERIZER and native_bridge.NATIVE_LIB is not None:
            s_nat = pygame.Surface((240, 180), depth=32)
            r_nat = Renderer3D(240, 180, textured=True, render_scale=1.0, use_native=True)
            r_nat.fog.enabled = False
            f_nat = r_nat.render_scene(s_nat, cam, scene=scene)
            self.assertEqual(f_nat, f_np)
            arr_nat = pygame.surfarray.array3d(s_nat).astype(np.int16)
            arr_np = pygame.surfarray.array3d(s_np).astype(np.int16)
            self.assertLess(float(np.abs(arr_nat - arr_np).mean()), 4.0)
            r_nat.close()

            # Out-of-range tid & NaN/Inf UV fuzzing in C99 pf3d_rasterize_polygon
            lib = native_bridge.NATIVE_LIB
            surf = pygame.Surface((64, 64), depth=32)
            sh = surf.get_shifts()
            r_off, g_off, b_off = int(sh[0]) >> 3, int(sh[1]) >> 3, int(sh[2]) >> 3
            pitch = int(surf.get_pitch())
            z_buf = np.zeros((64, 64), dtype=np.float32)
            dummy_rgb = np.full((1, 3), 120, dtype=np.uint8)
            dummy_alp = np.full((1,), 255, dtype=np.uint8)
            dummy_i32 = np.array([0], dtype=np.int32)
            dummy_wh = np.array([1], dtype=np.int32)
            dummy_u8 = np.array([0], dtype=np.uint8)
            px = np.array([8.0, 50.0, 28.0], dtype=np.float32)
            py = np.array([8.0, 8.0, 50.0], dtype=np.float32)
            iz = np.array([0.5, 0.5, 0.5], dtype=np.float32)
            bad_u = np.array([float("nan"), 1e12, -1e9], dtype=np.float32)
            bad_v = np.array([0.0, float("inf"), 1.0], dtype=np.float32)
            buf = surf.get_buffer()
            fb = np.frombuffer(buf, dtype=np.uint8)
            try:
                # Out-of-bounds tid=9999 must be safely clamped to untextured solid fallback (no segfault)
                lib.pf3d_rasterize_polygon(
                    fb.ctypes.data, pitch, z_buf.ctypes.data, 64, 64, r_off, g_off, b_off,
                    px.ctypes.data, py.ctypes.data, iz.ctypes.data,
                    bad_u.ctypes.data, bad_v.ctypes.data, 3, 9999,
                    1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 200, 120, 40, 255,
                    dummy_rgb.ctypes.data, dummy_alp.ctypes.data,
                    dummy_i32.ctypes.data, dummy_wh.ctypes.data, dummy_wh.ctypes.data, dummy_u8.ctypes.data,
                    1,
                )
                # Valid tid=0 with NaN/Inf/huge UVs must safely fall back to solid color
                lib.pf3d_rasterize_polygon(
                    fb.ctypes.data, pitch, z_buf.ctypes.data, 64, 64, r_off, g_off, b_off,
                    px.ctypes.data, py.ctypes.data, iz.ctypes.data,
                    bad_u.ctypes.data, bad_v.ctypes.data, 3, 0,
                    1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 40, 200, 90, 255,
                    dummy_rgb.ctypes.data, dummy_alp.ctypes.data,
                    dummy_i32.ctypes.data, dummy_wh.ctypes.data, dummy_wh.ctypes.data, dummy_u8.ctypes.data,
                    1,
                )
            finally:
                del fb
                del buf

        # Pure-NumPy canonical_uv=True with degenerate first triangle + NaN UV fallback
        rast = SoftwareTexturedRasterizer(64, 64)
        rast.begin_frame(clear_color=(0, 0, 0))
        tex_chk = Texture2D(np.full((8, 8, 3), (40, 210, 90), dtype=np.uint8))
        degen_first_tri = [(10.0, 10.0, 0.5), (10.0, 10.0, 0.5), (50.0, 10.0, 0.5), (50.0, 50.0, 0.5)]
        rast.draw_planar_polygon(degen_first_tri, texture=tex_chk, canonical_uv=True, uv_scale=(3.0, 2.0))
        self.assertGreater(int(rast.color_buf[20, 40, 1]), 150)
        rast.draw_planar_polygon(
            [(10.0, 10.0, 0.5), (50.0, 10.0, 0.5), (30.0, 50.0, 0.5)],
            uvs=[(float("nan"), 0.0), (1.0, 0.0), (0.5, 1.0)],
            texture=tex_chk,
            solid_color=(210, 40, 40),
        )

    def test_41_bulk_heightmap_api_and_obj_comments_mtl_options(self) -> None:
        dirt = VoxelMaterial(top=(110, 80, 50), side=(110, 80, 50), bottom=(90, 60, 40), name="Dirt")
        grass = VoxelMaterial(top=(60, 185, 75), side=(110, 80, 50), bottom=(90, 60, 40), name="Grass")
        water = VoxelMaterial(top=(40, 110, 225), side=(40, 110, 225), bottom=(30, 90, 200), alpha=155, solid=False, name="Water")

        noise = FractalNoise2D(seed=17, octaves=3, scale=16.0)
        world = ChunkedVoxelWorld.from_heightmap(
            noise,
            chunk_size=8,
            max_height=6,
            material=dirt,
            surface_material=grass,
            water_level=2,
            water_material=water,
        )
        created = world.update_chunks_around(0.0, 0.0, load_radius=1, unload_radius=2, max_new_per_call=9)
        self.assertEqual(created, 9)
        self.assertGreater(world.total_blocks, 9 * 64)

        # Direct fill_heightmap with custom 2D height grid
        w2 = ChunkedVoxelWorld(chunk_size=8)
        heights = np.zeros((8, 8), dtype=np.int32)
        heights[3, 4] = 4
        written = w2.fill_heightmap(0, 0, heights, dirt, surface_material=grass, water_level=2, water_material=water)
        self.assertGreater(written, 64)
        self.assertEqual(w2.get_block(3, 4, 4), grass)
        self.assertEqual(w2.get_block(3, 2, 4), dirt)
        self.assertEqual(w2.get_block(0, 2, 0), water)
        self.assertEqual(w2.get_highest_solid_y(3, 4), 4)
        self.assertEqual(w2.get_highest_solid_y(0, 0), 0)

        # OBJLoader with inline # comments, negative indices, and MTL map_Kd options (-s 1 1 1 tex.png)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tex_path = tmp_dir / "crate.png"
            s_tex = pygame.Surface((8, 8))
            s_tex.fill((220, 140, 40))
            pygame.image.save(s_tex, str(tex_path))

            mtl_path = tmp_dir / "crate.mtl"
            mtl_path.write_text(
                "newmtl CrateMat # main material\nKd 0.9 0.6 0.2 # warm\nmap_Kd -s 1 1 1 crate.png # scaled\n",
                encoding="utf-8",
            )
            obj_path = tmp_dir / "crate.obj"
            obj_path.write_text(
                "mtllib crate.mtl # material lib\n"
                "usemtl CrateMat\n"
                "v 0 0 0 # origin\n"
                "v 1 0 0 # x\n"
                "v 1 1 0 # xy\n"
                "v 0 1 0 # y\n"
                "vt 0 0 # uv0\n"
                "vt 1 0\n"
                "vt 1 1\n"
                "vt 0 1\n"
                "f -4/-4 -3/-3 -2/-2 -1/-1 # quad via negative indices\n",
                encoding="utf-8",
            )
            mesh = Mesh3D.from_obj(str(obj_path))
            self.assertEqual(len(mesh.vertices), 4)
            self.assertEqual(len(mesh.faces), 2)
            self.assertIsNotNone(mesh.face_textures[0])

        with self.assertRaises(ValueError):
            OBJLoader.parse_obj_text("v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

        empty_mesh = Mesh3D(vertices=[[0.0, 0.0, 0.0]], faces=[])
        self.assertEqual(empty_mesh.face_colors.shape, (0, 3))

    def test_42_full_scene_parity_env_lib_and_physics_nan_safety(self) -> None:
        from pyforge3d.renderer import native_bridge

        # 1. Mixed scene parity: terrain + water + cutout glass + textured mesh + wireframe + dynamic PointLight + sky + fog
        grass_tex = Texture2D(np.full((16, 16, 3), (75, 175, 65), dtype=np.uint8))
        glass_rgba = np.full((16, 16, 4), (160, 215, 255, 110), dtype=np.uint8)
        glass_rgba[0, :, 3] = 255
        glass_tex = Texture2D(glass_rgba)
        grass_mat = VoxelMaterial(top_texture=grass_tex, side_texture=grass_tex, bottom_texture=grass_tex, name="G")
        water_mat = VoxelMaterial(top=(30, 100, 230), side=(30, 100, 230), bottom=(30, 100, 230), alpha=145, solid=False, name="W")
        glass_mat = VoxelMaterial(top_texture=glass_tex, side_texture=glass_tex, bottom_texture=glass_tex, alpha=190, name="Gl")

        world = ChunkedVoxelWorld(chunk_size=8, greedy_meshing=True)
        for x in range(-4, 5):
            for z in range(1, 9):
                world.set_block_raw(x, 0, z, grass_mat)
        world.set_block_raw(0, 1, 4, water_mat)
        world.set_block_raw(1, 1, 5, glass_mat)

        scene = Scene3D()
        box = Primitives.textured_cube(size=0.9, top_texture=grass_tex, side_texture=grass_tex, position=(-1.2, 1.6, 4.5))
        wire = Primitives.cube(size=0.8, color=(255, 200, 40), position=(1.4, 1.8, 4.0), outline_color=(255, 200, 40))
        wire.wireframe = True
        scene.add_mesh(box, wire)

        cam = Camera3D(position=(0.2, 3.0, -1.5), yaw=0.0, pitch=-0.35, fov=72.0, near=0.1, far=40.0)
        sky = SkyDome3D(time_of_day=0.25)
        torch = PointLight(position=(0.0, 2.5, 4.0), intensity=1.1, radius=10.0, color=(255, 190, 90))

        s_np = pygame.Surface((240, 160), depth=32)
        r_np = Renderer3D(240, 160, textured=True, render_scale=1.0, use_native=False)
        sky.sync_lighting(r_np.light, r_np.fog)
        r_np.render_scene(s_np, cam, scene=scene, voxel_world=world, sky_dome=sky, dynamic_lights=[torch])

        if native_bridge.HAS_NATIVE_RASTERIZER and native_bridge.NATIVE_LIB is not None:
            s_nat = pygame.Surface((240, 160), depth=32)
            r_nat = Renderer3D(240, 160, textured=True, render_scale=1.0, use_native=True)
            sky.sync_lighting(r_nat.light, r_nat.fog)
            r_nat.render_scene(s_nat, cam, scene=scene, voxel_world=world, sky_dome=sky, dynamic_lights=[torch])
            arr_nat = pygame.surfarray.array3d(s_nat).astype(np.int16)
            arr_np = pygame.surfarray.array3d(s_np).astype(np.int16)
            self.assertLess(float(np.abs(arr_nat - arr_np).mean()), 5.0)
            r_nat.close()

        # 2. PYFORGE3D_NATIVE_LIB nonexistent path gracefully falls back to NumPy with warning
        src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        env_bad = os.environ.copy()
        env_bad["PYFORGE3D_NATIVE_LIB"] = os.path.join(src_dir, "nonexistent_pf3d.so")
        env_bad["SDL_VIDEODRIVER"] = "dummy"
        proc_bad = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {src_dir!r}); import pyforge3d; assert not pyforge3d.HAS_NATIVE_RASTERIZER"],
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_bad.returncode, 0, msg=proc_bad.stderr or proc_bad.stdout)

        # 3. Physics body NaN/Inf dt and move inputs never mutate or raise
        body = VoxelPhysicsBody(position=(2.5, 4.0, 2.5))
        start_pos = body.position
        self.assertEqual(body.step(world, dt=float("nan")), start_pos)
        self.assertEqual(body.step(world, dt=0.016, move_x=float("inf")), start_pos)

        # 4. Concurrent world heightmap + blocks view + mutation across threads
        errors: list[BaseException] = []
        stop_flag = threading.Event()

        def reader() -> None:
            try:
                while not stop_flag.is_set():
                    _ = world.get_highest_solid_y(0, 4)
                    _ = len(world.blocks)
                    _ = list(world.blocks)
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=reader)
        t.start()
        try:
            for k in range(30):
                world.set_block(k % 4, 2, 4, grass_mat)
                world.remove_block(k % 4, 2, 4)
        finally:
            stop_flag.set()
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
