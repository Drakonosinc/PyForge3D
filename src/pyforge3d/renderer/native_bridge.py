from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import warnings


_DIR = os.path.dirname(os.path.abspath(__file__))
_C_SOURCE = os.path.join(_DIR, "_native_rasterizer.c")
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_LIB_NAME = f"_pyforge3d_native{_LIB_EXT}"
_LIB_PATH = os.path.join(_DIR, _LIB_NAME)


def _get_cache_lib_path() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        cache_dir = os.path.join(base, "pyforge3d", "cache")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cache_dir = os.path.join(base, "pyforge3d")
    return os.path.join(cache_dir, _LIB_NAME)


_CACHE_LIB_PATH = _get_cache_lib_path()


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_u8_p = ctypes.c_void_p
    c_f32_p = ctypes.c_void_p
    c_i32_p = ctypes.c_void_p
    c_ptr_p = ctypes.c_void_p

    lib.pf3d_clear_zbuf.argtypes = [c_f32_p, ctypes.c_int]
    lib.pf3d_clear_zbuf.restype = None

    lib.pf3d_get_num_threads.argtypes = []
    lib.pf3d_get_num_threads.restype = ctypes.c_int

    lib.pf3d_set_num_threads.argtypes = [ctypes.c_int]
    lib.pf3d_set_num_threads.restype = ctypes.c_int

    lib.pf3d_greedy_mesh_2d.argtypes = [c_i32_p, ctypes.c_int, ctypes.c_int, c_i32_p, ctypes.c_int]
    lib.pf3d_greedy_mesh_2d.restype = ctypes.c_int

    lib.pf3d_mesh_chunk_greedy.argtypes = [
        c_ptr_p,                                    # grid (int16)
        ctypes.c_int, ctypes.c_int,                 # cs, h_span
        ctypes.c_int, ctypes.c_int, ctypes.c_int,   # x0, min_y, z0
        ctypes.c_int, ctypes.c_int,                 # greedy_enabled, n_mats
        c_u8_p, c_u8_p, c_f32_p,                    # mat_trans, mat_alpha, mat_emissive
        c_f32_p, c_i32_p, c_u8_p,                   # mat_colors, mat_tex_ids, mat_face_tr
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,         # out_quads, normals, colors, uv_scales
        c_i32_p, c_u8_p, c_f32_p, c_f32_p,          # out_tex_ids, alphas, emissive, ao
        c_u8_p, c_i32_p, c_u8_p,                    # out_is_tr, mids, ftypes
        ctypes.c_int,                               # max_faces
    ]
    lib.pf3d_mesh_chunk_greedy.restype = ctypes.c_int

    _render_chunk_args = [
        c_u8_p, ctypes.c_int,                       # fb_bgra, pitch_bytes
        c_f32_p,                                    # z_buf
        ctypes.c_int, ctypes.c_int,                 # width, height
        ctypes.c_int, ctypes.c_int, ctypes.c_int,   # r_off, g_off, b_off
        ctypes.c_int,                               # n_chunks
        c_ptr_p, c_ptr_p, c_ptr_p, c_ptr_p,         # c_quads, normals, colors, uv_scales
        c_ptr_p, c_ptr_p, c_ptr_p, c_ptr_p, c_ptr_p,# c_tex_ids, alphas, emissive, ao, is_tr
        c_i32_p,                                    # c_counts
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # cam_x, cam_y, cam_z
        c_f32_p,                                    # view_mat (9 floats)
        ctypes.c_float, ctypes.c_float,             # near_z, far_z
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # half_w, half_h, proj_scale
        ctypes.c_float,                             # lod_dist
        ctypes.c_int,                               # light_type
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # lx, ly, lz
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # l_ambient, l_diffuse, l_atten
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # l_cr, l_cg, l_cb
        ctypes.c_int, ctypes.c_float, ctypes.c_float,    # fog_enabled, fog_near, fog_inv_span
        ctypes.c_float, ctypes.c_float, ctypes.c_float,  # fog_r, fog_g, fog_b
        c_u8_p, c_u8_p,                             # atlas_rgb, atlas_alpha
        c_i32_p, c_i32_p, c_i32_p, c_u8_p,          # tex_offsets, widths, heights, cutout
        ctypes.c_int,                               # clear_z
        ctypes.c_int, c_f32_p,                      # n_dyn_lights, dyn_lights
    ]
    lib.pf3d_render_voxel_chunks.argtypes = _render_chunk_args
    lib.pf3d_render_voxel_chunks.restype = ctypes.c_int

    lib.pf3d_render_voxel_chunks_opaque.argtypes = _render_chunk_args
    lib.pf3d_render_voxel_chunks_opaque.restype = ctypes.c_int

    lib.pf3d_render_voxel_translucent_range.argtypes = [
        c_u8_p, ctypes.c_int,                       # fb_bgra, pitch_bytes
        c_f32_p,                                    # z_buf
        ctypes.c_int, ctypes.c_int,                 # width, height
        ctypes.c_int, ctypes.c_int, ctypes.c_int,   # r_off, g_off, b_off
        c_u8_p, c_u8_p,                             # atlas_rgb, atlas_alpha
        c_i32_p, c_i32_p, c_i32_p,                  # tex_offsets, widths, heights
        ctypes.c_int, ctypes.c_float,               # start_idx, min_depth
    ]
    lib.pf3d_render_voxel_translucent_range.restype = ctypes.c_int

    lib.pf3d_rasterize_polygon.argtypes = [
        c_u8_p, ctypes.c_int,
        c_f32_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        c_u8_p, c_u8_p,
        c_i32_p, c_i32_p, c_i32_p, c_u8_p,
    ]
    lib.pf3d_rasterize_polygon.restype = None

    lib.pf3d_draw_line_z.argtypes = [
        c_u8_p, ctypes.c_int,
        c_f32_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.pf3d_draw_line_z.restype = None
    return lib


NATIVE_BUILD_ERROR: str | None = None
_ACTIVE_LIB_PATH: str = _LIB_PATH


def _is_fresh(path: str) -> bool:
    return os.path.exists(path) and (
        not os.path.exists(_C_SOURCE) or os.path.getmtime(path) >= os.path.getmtime(_C_SOURCE)
    )


def _select_writable_output_path() -> str:
    if os.access(_DIR, os.W_OK):
        return _LIB_PATH
    cache_dir = os.path.dirname(_CACHE_LIB_PATH)
    os.makedirs(cache_dir, exist_ok=True)
    return _CACHE_LIB_PATH


def build_native_rasterizer(force: bool = False) -> bool:
    """
    Compile the self-contained C99 native rasterizer into a shared library next to this module
    (or in a writable user cache directory). Returns `True` on success, `False` if no C compiler
    is available (pure-NumPy fallback stays active).
    """
    global NATIVE_BUILD_ERROR, _ACTIVE_LIB_PATH
    if not force:
        for candidate in (_LIB_PATH, _CACHE_LIB_PATH):
            if _is_fresh(candidate):
                _ACTIVE_LIB_PATH = candidate
                NATIVE_BUILD_ERROR = None
                return True

    out_path = _select_writable_output_path()
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    is_msvc = False
    if compiler is None and sys.platform == "win32":
        compiler = shutil.which("cl")
        is_msvc = compiler is not None

    if compiler is None:
        NATIVE_BUILD_ERROR = "No C compiler (gcc, clang, cc, or cl) found in PATH."
        return False

    if is_msvc:
        cmd = [compiler, "/O2", "/LD", "/nologo", _C_SOURCE, f"/Fe:{out_path}"]
    else:
        cmd = [compiler, "-O3", "-ffast-math", "-shared"]
        if sys.platform == "win32":
            cmd.append("-static-libgcc")
        else:
            cmd.extend(["-fPIC", "-pthread"])
        cmd.extend([_C_SOURCE, "-o", out_path])
        if sys.platform != "win32":
            cmd.append("-lm")

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and os.path.exists(out_path):
            _ACTIVE_LIB_PATH = out_path
            NATIVE_BUILD_ERROR = None
            return True
        err_msg = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
        NATIVE_BUILD_ERROR = f"{os.path.basename(compiler)} failed: {err_msg[:300]}"
        return False
    except Exception as exc:
        NATIVE_BUILD_ERROR = f"Compiler invocation failed: {exc}"
        return False


def _try_load(path: str) -> ctypes.CDLL | None:
    global NATIVE_BUILD_ERROR
    try:
        lib = ctypes.CDLL(path)
        configured = _configure_signatures(lib)
        NATIVE_BUILD_ERROR = None
        return configured
    except Exception as exc:
        NATIVE_BUILD_ERROR = f"Failed to load/configure {path}: {exc}"
        return None


def _load_native_lib() -> ctypes.CDLL | None:
    global NATIVE_BUILD_ERROR
    candidate = _LIB_PATH if _is_fresh(_LIB_PATH) else (_CACHE_LIB_PATH if _is_fresh(_CACHE_LIB_PATH) else None)
    if candidate is None:
        if build_native_rasterizer(force=True):
            candidate = _ACTIVE_LIB_PATH

    if candidate is not None:
        loaded = _try_load(candidate)
        if loaded is not None:
            return loaded
        # Existing binary failed to load (e.g. incompatible ABI/arch); attempt clean recompile once
        if build_native_rasterizer(force=True):
            loaded = _try_load(_ACTIVE_LIB_PATH)
            if loaded is not None:
                return loaded

    reason = NATIVE_BUILD_ERROR or f"Shared library not found at {_LIB_PATH}"
    warnings.warn(
        f"PyForge3D native C99 rasterizer unavailable ({reason}); falling back to pure-NumPy backend.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


NATIVE_LIB: ctypes.CDLL | None = _load_native_lib()
HAS_NATIVE_RASTERIZER: bool = NATIVE_LIB is not None
