from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import logging
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from typing import Any, Iterator

_logger = logging.getLogger("pyforge3d.native")

NATIVE_ABI_VERSION: int = 3

_DIR = os.path.dirname(os.path.abspath(__file__))
_C_SOURCE = os.path.join(_DIR, "_native_rasterizer.c")
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")


def _compute_source_hash() -> str:
    if not os.path.isfile(_C_SOURCE):
        return "prebuilt"
    try:
        with open(_C_SOURCE, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except OSError:
        return "unknown"


def _compute_arch_tag() -> str:
    raw = f"{sys.platform}_{platform.machine().lower()}_{struct.calcsize('P') * 8}bit"
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)


_SOURCE_HASH: str = _compute_source_hash()
_ARCH_TAG: str = _compute_arch_tag()
_PREBUILT_LIB_NAME: str = f"_pyforge3d_native{_LIB_EXT}"
_LIB_NAME: str = f"_pyforge3d_native_abi{NATIVE_ABI_VERSION}_{_ARCH_TAG}_{_SOURCE_HASH}{_LIB_EXT}"
_LIB_PATH: str = os.path.join(_DIR, _LIB_NAME)
_PREBUILT_LIB_PATH: str = os.path.join(_DIR, _PREBUILT_LIB_NAME)


def _get_cache_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "pyforge3d", "cache")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "pyforge3d")


def _get_cache_lib_path() -> str:
    return os.path.join(_get_cache_dir(), _LIB_NAME)


def _get_temp_cache_lib_path() -> str | None:
    try:
        return os.path.join(tempfile.gettempdir(), "pyforge3d_cache", _LIB_NAME)
    except Exception:
        return None


_CACHE_LIB_PATH: str = _get_cache_lib_path()

NATIVE_BUILD_ERROR: str | None = None
_ACTIVE_LIB_PATH: str = _LIB_PATH


def _is_native_disabled_by_env() -> bool:
    val = os.environ.get("PYFORGE3D_NATIVE", "").strip().lower()
    return val in ("0", "false", "no", "off")


def _get_build_timeout() -> float:
    raw = os.environ.get("PYFORGE3D_BUILD_TIMEOUT", "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    return 60.0


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_u8_p = ctypes.c_void_p
    c_f32_p = ctypes.c_void_p
    c_i32_p = ctypes.c_void_p
    c_ptr_p = ctypes.c_void_p
    c_ctx_p = ctypes.c_void_p

    lib.pf3d_abi_version.argtypes = []
    lib.pf3d_abi_version.restype = ctypes.c_int

    lib.pf3d_context_create.argtypes = []
    lib.pf3d_context_create.restype = c_ctx_p

    lib.pf3d_context_destroy.argtypes = [c_ctx_p]
    lib.pf3d_context_destroy.restype = None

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

    _render_chunk_args: list[Any] = [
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
        ctypes.c_int,                               # n_textures
        ctypes.c_int,                               # clear_z
        ctypes.c_int, c_f32_p,                      # n_dyn_lights, dyn_lights
    ]
    lib.pf3d_render_voxel_chunks.argtypes = _render_chunk_args
    lib.pf3d_render_voxel_chunks.restype = ctypes.c_int

    lib.pf3d_render_voxel_chunks_opaque.argtypes = _render_chunk_args
    lib.pf3d_render_voxel_chunks_opaque.restype = ctypes.c_int

    lib.pf3d_render_voxel_chunks_ctx.argtypes = [c_ctx_p, *_render_chunk_args]
    lib.pf3d_render_voxel_chunks_ctx.restype = ctypes.c_int

    lib.pf3d_render_voxel_chunks_opaque_ctx.argtypes = [c_ctx_p, *_render_chunk_args]
    lib.pf3d_render_voxel_chunks_opaque_ctx.restype = ctypes.c_int

    _tr_range_args: list[Any] = [
        c_u8_p, ctypes.c_int,                       # fb_bgra, pitch_bytes
        c_f32_p,                                    # z_buf
        ctypes.c_int, ctypes.c_int,                 # width, height
        ctypes.c_int, ctypes.c_int, ctypes.c_int,   # r_off, g_off, b_off
        c_u8_p, c_u8_p,                             # atlas_rgb, atlas_alpha
        c_i32_p, c_i32_p, c_i32_p,                  # tex_offsets, widths, heights
        ctypes.c_int, ctypes.c_float,               # start_idx, min_depth
    ]
    lib.pf3d_render_voxel_translucent_range.argtypes = _tr_range_args
    lib.pf3d_render_voxel_translucent_range.restype = ctypes.c_int

    lib.pf3d_render_voxel_translucent_range_ctx.argtypes = [c_ctx_p, *_tr_range_args]
    lib.pf3d_render_voxel_translucent_range_ctx.restype = ctypes.c_int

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
        ctypes.c_int,
    ]
    lib.pf3d_rasterize_polygon.restype = None

    lib.pf3d_rasterize_polygons_batch.argtypes = [
        c_u8_p, ctypes.c_int,
        c_f32_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i32_p, c_i32_p, c_u8_p,
        c_f32_p, c_f32_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_u8_p, c_u8_p,
        c_u8_p, c_u8_p,
        c_i32_p, c_i32_p, c_i32_p, c_u8_p,
        ctypes.c_int,
    ]
    lib.pf3d_rasterize_polygons_batch.restype = None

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

    lib.pf3d_draw_lines_z_batch.argtypes = [
        c_u8_p, ctypes.c_int,
        c_f32_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int,
        c_f32_p, c_u8_p,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.pf3d_draw_lines_z_batch.restype = None
    return lib


def _is_fresh(path: str) -> bool:
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return False
        if os.path.basename(path) == _PREBUILT_LIB_NAME and os.path.exists(_C_SOURCE):
            return os.path.getmtime(path) + 2.0 >= os.path.getmtime(_C_SOURCE)
        return os.path.basename(path) == _LIB_NAME or not os.path.exists(_C_SOURCE)
    except OSError:
        return False


def _probe_writable_dir(directory: str) -> bool:
    try:
        os.makedirs(directory, exist_ok=True)
        probe = os.path.join(directory, f".pf3d_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        with open(probe, "wb") as f:
            f.write(b"1")
        os.remove(probe)
        return True
    except OSError:
        return False


def _select_writable_output_path() -> str | None:
    candidates: list[str] = [_DIR]
    try:
        candidates.append(_get_cache_dir())
    except Exception:
        pass
    try:
        candidates.append(os.path.join(tempfile.gettempdir(), "pyforge3d_cache"))
    except Exception:
        pass
    for directory in candidates:
        if _probe_writable_dir(directory):
            return os.path.join(directory, _LIB_NAME)
    return None


@contextmanager
def _build_file_lock(lock_path: str, timeout: float = 30.0) -> Iterator[bool]:
    acquired = False
    deadline = time.monotonic() + max(0.5, timeout)
    while time.monotonic() < deadline:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock_path) > 120.0:
                    os.unlink(lock_path)
                    continue
            except OSError:
                pass
            time.sleep(0.05)
        except OSError:
            break
    try:
        yield acquired
    finally:
        if acquired:
            try:
                os.unlink(lock_path)
            except OSError:
                pass


def build_native_rasterizer(force: bool = False) -> bool:
    """
    Compile the self-contained C99 native rasterizer into a version- and hash-tagged shared library
    next to this module (or in a writable user cache/temp directory). Returns `True` on success,
    `False` if no C compiler is available or no writable directory exists (pure-NumPy fallback stays active).
    """
    global NATIVE_BUILD_ERROR, _ACTIVE_LIB_PATH
    temp_cache_path = _get_temp_cache_lib_path()
    candidates = [c for c in (_LIB_PATH, _CACHE_LIB_PATH, temp_cache_path, _PREBUILT_LIB_PATH) if c]
    if not force:
        for candidate in candidates:
            if _is_fresh(candidate):
                _ACTIVE_LIB_PATH = candidate
                NATIVE_BUILD_ERROR = None
                return True

    if not os.path.isfile(_C_SOURCE):
        NATIVE_BUILD_ERROR = f"C99 source file missing at {_C_SOURCE}."
        return False

    out_path = _select_writable_output_path()
    if out_path is None:
        NATIVE_BUILD_ERROR = "No writable directory available for native rasterizer binary."
        return False

    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    is_msvc = False
    if compiler is None and sys.platform == "win32":
        compiler = shutil.which("cl")
        is_msvc = compiler is not None

    if compiler is None:
        NATIVE_BUILD_ERROR = "No C compiler (gcc, clang, cc, or cl) found in PATH."
        return False

    out_dir = os.path.dirname(out_path)
    lock_path = f"{out_path}.lock"
    timeout_s = _get_build_timeout()

    with _build_file_lock(lock_path, timeout=min(30.0, timeout_s)):
        if not force:
            lock_candidates = [c for c in (_LIB_PATH, _CACHE_LIB_PATH, temp_cache_path, out_path, _PREBUILT_LIB_PATH) if c]
            for candidate in lock_candidates:
                if _is_fresh(candidate):
                    _ACTIVE_LIB_PATH = candidate
                    NATIVE_BUILD_ERROR = None
                    return True

        unique_id = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_out = os.path.join(out_dir, f".tmp_pf3d_{unique_id}{_LIB_EXT}")
        msvc_tmp_dir: str | None = None

        if is_msvc:
            msvc_tmp_dir = tempfile.mkdtemp(prefix="pf3d_msvc_", dir=out_dir)
            cmd = [
                compiler,
                "/O2",
                "/LD",
                "/nologo",
                _C_SOURCE,
                f"/Fo:{msvc_tmp_dir}{os.sep}",
                f"/Fe:{tmp_out}",
            ]
        else:
            cmd = [compiler, "-O3", "-fno-math-errno", "-shared"]
            if sys.platform == "win32":
                cmd.append("-static-libgcc")
            else:
                cmd.extend(["-fPIC", "-pthread"])
            cmd.extend([_C_SOURCE, "-o", tmp_out])
            if sys.platform != "win32":
                cmd.append("-lm")

        _logger.info("Compiling PyForge3D C99 native rasterizer (%s)...", os.path.basename(compiler))
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
            if res.returncode == 0 and os.path.isfile(tmp_out) and os.path.getsize(tmp_out) > 0:
                try:
                    os.replace(tmp_out, out_path)
                    _ACTIVE_LIB_PATH = out_path
                except OSError:
                    # On Windows, an existing DLL may currently be mapped by another process or this process.
                    if not force and _is_fresh(out_path):
                        _ACTIVE_LIB_PATH = out_path
                        try:
                            os.remove(tmp_out)
                        except OSError:
                            pass
                    else:
                        alt_out = os.path.join(
                            out_dir,
                            f"_pyforge3d_native_abi{NATIVE_ABI_VERSION}_{_ARCH_TAG}_{_SOURCE_HASH}_{unique_id}{_LIB_EXT}",
                        )
                        try:
                            os.replace(tmp_out, alt_out)
                            _ACTIVE_LIB_PATH = alt_out
                        except OSError:
                            _ACTIVE_LIB_PATH = tmp_out
                NATIVE_BUILD_ERROR = None
                return True
            err_msg = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            NATIVE_BUILD_ERROR = f"{os.path.basename(compiler)} failed: {err_msg[:300]}"
            return False
        except subprocess.TimeoutExpired:
            NATIVE_BUILD_ERROR = f"{os.path.basename(compiler)} timed out after {timeout_s:.1f}s."
            return False
        except Exception as exc:
            NATIVE_BUILD_ERROR = f"Compiler invocation failed: {exc}"
            return False
        finally:
            if os.path.exists(tmp_out) and _ACTIVE_LIB_PATH != tmp_out:
                try:
                    os.remove(tmp_out)
                except OSError:
                    pass
            if msvc_tmp_dir is not None:
                shutil.rmtree(msvc_tmp_dir, ignore_errors=True)
            for ext in (".exp", ".lib", ".obj"):
                sidecar = os.path.splitext(tmp_out)[0] + ext
                if os.path.exists(sidecar):
                    try:
                        os.remove(sidecar)
                    except OSError:
                        pass


def _try_load(path: str) -> ctypes.CDLL | None:
    global NATIVE_BUILD_ERROR
    try:
        lib = ctypes.CDLL(path)
        if not hasattr(lib, "pf3d_abi_version"):
            NATIVE_BUILD_ERROR = f"ABI version symbol missing in {path}"
            return None
        abi_fn = lib.pf3d_abi_version
        abi_fn.argtypes = []
        abi_fn.restype = ctypes.c_int
        got_abi = int(abi_fn())
        if got_abi != NATIVE_ABI_VERSION:
            NATIVE_BUILD_ERROR = (
                f"ABI version mismatch in {path}: expected {NATIVE_ABI_VERSION}, got {got_abi}"
            )
            return None
        configured = _configure_signatures(lib)
        NATIVE_BUILD_ERROR = None
        return configured
    except Exception as exc:
        NATIVE_BUILD_ERROR = f"Failed to load/configure {path}: {exc}"
        return None


def _load_native_lib() -> ctypes.CDLL | None:
    global NATIVE_BUILD_ERROR, _ACTIVE_LIB_PATH
    if _is_native_disabled_by_env():
        NATIVE_BUILD_ERROR = "Disabled via PYFORGE3D_NATIVE environment variable."
        return None

    override_path = os.environ.get("PYFORGE3D_NATIVE_LIB", "").strip()
    if override_path:
        loaded = _try_load(override_path)
        if loaded is not None:
            _ACTIVE_LIB_PATH = override_path
            return loaded
        reason = NATIVE_BUILD_ERROR or f"Failed to load PYFORGE3D_NATIVE_LIB={override_path!r}"
        warnings.warn(
            f"PyForge3D native C99 rasterizer unavailable ({reason}); falling back to pure-NumPy backend.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    temp_cache_path = _get_temp_cache_lib_path()
    candidates = [c for c in (_LIB_PATH, _CACHE_LIB_PATH, temp_cache_path, _PREBUILT_LIB_PATH) if c]
    had_fresh_load_failure = False
    for candidate in candidates:
        if _is_fresh(candidate):
            loaded = _try_load(candidate)
            if loaded is not None:
                _ACTIVE_LIB_PATH = candidate
                return loaded
            had_fresh_load_failure = True

    if build_native_rasterizer(force=had_fresh_load_failure):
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
