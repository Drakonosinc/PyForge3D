"""Reproducible headless performance benchmark for PyForge3D (C99 native vs pure-NumPy)."""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pygame
from pyforge3d import (
    Camera3D,
    ChunkedVoxelWorld,
    FractalNoise2D,
    HAS_NATIVE_RASTERIZER,
    Primitives,
    Renderer3D,
    Scene3D,
    SkyDome3D,
    Texture2D,
    VoxelMaterial,
)


def _build_world(load_radius: int) -> ChunkedVoxelWorld:
    rng = np.random.default_rng(7)
    top_tex = Texture2D(rng.integers(60, 175, (16, 16, 3), dtype=np.uint8))
    side_tex = Texture2D(rng.integers(85, 135, (16, 16, 3), dtype=np.uint8))
    water_tex = Texture2D(np.full((16, 16, 3), (35, 115, 220), dtype=np.uint8))

    terrain_mat = VoxelMaterial(top_texture=top_tex, side_texture=side_tex, bottom_texture=side_tex, name="Terrain")
    water_mat = VoxelMaterial(
        top_texture=water_tex,
        side_texture=water_tex,
        bottom_texture=water_tex,
        alpha=165,
        solid=False,
        name="Water",
    )
    noise = FractalNoise2D(seed=42, octaves=4, scale=24.0)

    def gen(cx: int, cz: int, cs: int, w: ChunkedVoxelWorld) -> None:
        xs = np.arange(cx * cs, (cx + 1) * cs, dtype=np.float32)
        zs = np.arange(cz * cs, (cz + 1) * cs, dtype=np.float32)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        heights = np.floor(noise.sample(gx, gz, normalized=True) * 8.0).astype(int)
        for ix in range(cs):
            wx = int(xs[ix])
            for iz in range(cs):
                wz = int(zs[iz])
                h = int(heights[ix, iz])
                for y in range(h + 1):
                    w.set_block_raw(wx, y, wz, terrain_mat)
                if h <= 2:
                    for y in range(h + 1, 3):
                        w.set_block_raw(wx, y, wz, water_mat)

    world = ChunkedVoxelWorld(chunk_size=8, generator_fn=gen, greedy_meshing=True)
    world.update_chunks_around(0.0, 0.0, load_radius=load_radius, unload_radius=load_radius + 2, max_new_per_call=2000)
    return world


def _bench_render(
    name: str,
    screen: pygame.Surface,
    renderer: Renderer3D,
    camera: Camera3D,
    world: ChunkedVoxelWorld,
    sky: SkyDome3D,
    scene: Scene3D | None,
    frames: int,
) -> float:
    # Warm up chunk meshing & atlas packing
    renderer.render_scene(screen, camera, scene=scene, voxel_world=world, sky_dome=sky)
    t0 = time.perf_counter()
    faces = 0
    for i in range(frames):
        camera.yaw = (i * 0.03) % 6.28318
        faces = renderer.render_scene(screen, camera, scene=scene, voxel_world=world, sky_dome=sky)
    elapsed = max(1e-6, time.perf_counter() - t0)
    fps = frames / elapsed
    print(f"{name:<42} | {fps:7.1f} FPS | {elapsed * 1000.0 / frames:6.2f} ms/frame | faces={faces}")
    return fps


def main() -> None:
    parser = argparse.ArgumentParser(description="PyForge3D headless benchmark")
    parser.add_argument("--quick", action="store_true", help="Run a shorter benchmark suitable for CI/smoke checks")
    args = parser.parse_args()

    pygame.init()
    try:
        w, h = 960, 540
        screen = pygame.Surface((w, h), depth=32)
        sky = SkyDome3D(time_of_day=0.25)

        r8 = 5 if args.quick else 8
        r12 = 8 if args.quick else 12
        frames_nat = 20 if args.quick else 120
        frames_np = 6 if args.quick else 25

        t_gen0 = time.perf_counter()
        w8 = _build_world(r8)
        t_gen8 = (time.perf_counter() - t_gen0) * 1000.0
        print(f"World radius={r8} ({len(w8.chunks)} chunks, {w8.total_blocks} blocks) generated in {t_gen8:.1f} ms")

        w12 = _build_world(r12)
        print(f"World radius={r12} ({len(w12.chunks)} chunks, {w12.total_blocks} blocks) ready")

        scene = Scene3D()
        scene.add_mesh(
            Primitives.sphere(radius=1.2, rings=8, sectors=12, position=(4.0, 12.0, 10.0)),
            Primitives.cylinder(radius=0.7, height=1.8, segments=12, position=(-2.0, 12.0, 10.0)),
        )

        cam = Camera3D(position=(4.0, 14.0, 4.0), pitch=-0.25, fov=75.0, near=0.06, far=96.0)
        print(f"Backend: C99 Native={'ACTIVE' if HAS_NATIVE_RASTERIZER else 'UNAVAILABLE'} | Resolution={w}x{h}")

        if HAS_NATIVE_RASTERIZER:
            r_nat = Renderer3D(w, h, textured=True, render_scale=0.72, use_native=True)
            sky.sync_lighting(r_nat.light, r_nat.fog)
            _bench_render(f"C99 Native (r={r8}, voxels only)", screen, r_nat, cam, w8, sky, None, frames_nat)
            _bench_render(f"C99 Native (r={r12}, voxels only)", screen, r_nat, cam, w12, sky, None, frames_nat)
            _bench_render(f"C99 Native (r={r8}, voxels + Scene3D)", screen, r_nat, cam, w8, sky, scene, frames_nat)

        r_np = Renderer3D(w, h, textured=True, render_scale=0.50, use_native=False)
        sky.sync_lighting(r_np.light, r_np.fog)
        _bench_render(f"NumPy Fallback (r={r8}, scale=0.50)", screen, r_np, cam, w8, sky, scene, frames_np)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
