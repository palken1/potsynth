"""
Low-level ctypes bindings to the potsynth C library.

The shared library is located, in order of preference, from
  1. the environment variable POTSYNTH_LIBRARY (full path; an error if it cannot be loaded),
  2. the package directory (a library installed alongside the package, as in the
     wheels),
  3. the system library search path (ctypes.util.find_library).

The x86-64 wheels contain two builds of the library: one for CPUs with AVX2 and
FMA (potsynth), and a portable one (potsynth_generic). The portable build is
loaded first and asked whether the CPU supports AVX2/FMA; if so, the AVX2/FMA
build is used. Setting POTSYNTH_GENERIC=1 forces the portable build.
"""
import ctypes
import ctypes.util
import os
import sys
import threading
import warnings

c_double_p = ctypes.POINTER(ctypes.c_double)

POTSYNTH_SUCCESS = 0
POTSYNTH_EINVAL = 1
POTSYNTH_ENOMEM = 2
POTSYNTH_EDOM = 3
POTSYNTH_EUNSUP = 4
POTSYNTH_ETOL = 5               # requested accuracy not reached: a warning, the set-up succeeds
POTSYNTH_EFILE = 6              # a file cannot be opened, read or written, or is not valid

# tolerances a set-up did not reach (info["tol_status"])
TOL_RADIAL = 1 << 0             # err_radial is above the tolerance of the radial step
TOL_CHECK = 1 << 1              # err_check is above eps

METHOD_AUTO, METHOD_FAST, METHOD_DIRECT = 0, 1, 2
THETA_P, THETA_DP, THETA_PSIN, THETA_S2A, THETA_S2B = 0, 1, 2, 3, 4

# quantity flags of the front-ends (potsynth_mag.h, potsynth_grav.h, potsynth_vsh.h): a
# vector is the union of its radial and its horizontal part
MAG_BR, MAG_BH, MAG_GRADB, MAG_GRADB_SHEAR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
MAG_B = MAG_BR | MAG_BH
GRAV_V, GRAV_GR, GRAV_GH, GRAV_T, GRAV_T_SHEAR = 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4
GRAV_G = GRAV_GR | GRAV_GH
VSH_VR, VSH_VH, VSH_DIV, VSH_CURL = 1 << 0, 1 << 1, 1 << 2, 1 << 3
VSH_V = VSH_VR | VSH_VH
VSH_NORM_FULL, VSH_NORM_SCHMIDT = 0, 1

LMAX = 2800


class Functional_t(ctypes.Structure):
    _fields_ = [("rpow", ctypes.c_int),
                ("rfac", c_double_p),
                ("theta", ctypes.c_int),
                ("dphi", ctypes.c_int)]


class Term_t(ctypes.Structure):
    _fields_ = [("set", ctypes.c_size_t),
                ("fac", ctypes.c_double),
                ("rfac", c_double_p),
                ("theta", ctypes.c_int),
                ("dphi", ctypes.c_int)]


class Output_t(ctypes.Structure):
    _fields_ = [("rpow", ctypes.c_int),
                ("nterm", ctypes.c_size_t),
                ("term", ctypes.POINTER(Term_t)),
                ("component", ctypes.c_int),
                ("weight", ctypes.c_double)]


# radial functions of the caller: int f(double r, size_t * first, size_t * n, double * f, double * df, void * params)
RADIAL_FN_T = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_size_t),
                               ctypes.POINTER(ctypes.c_size_t), c_double_p, c_double_p, ctypes.c_void_p)


class Radial_t(ctypes.Structure):
    _fields_ = [("n", ctypes.c_size_t),
                ("f", ctypes.c_void_p),        # potsynth_radial_fn *
                ("params", ctypes.c_void_p)]


class Params_t(ctypes.Structure):
    _fields_ = [("eps", ctypes.c_double),
                ("method", ctypes.c_int),
                ("sigma", ctypes.c_double),
                ("w", ctypes.c_int),
                ("rank_tol", ctypes.c_double),
                ("nthreads", ctypes.c_int),
                ("npts_hint", ctypes.c_size_t),
                ("theta_min", ctypes.c_double),
                ("theta_max", ctypes.c_double),
                ("reserved", ctypes.c_double * 8)]


class Shc_t(ctypes.Structure):
    _fields_ = [("lmin", ctypes.c_size_t),
                ("lmax", ctypes.c_size_t),
                ("mmax", ctypes.c_size_t),
                ("epoch", ctypes.c_double),
                ("gh", c_double_p)]


class Gfc_t(ctypes.Structure):
    _fields_ = [("lmin", ctypes.c_size_t),
                ("lmax", ctypes.c_size_t),
                ("mmax", ctypes.c_size_t),
                ("GM", ctypes.c_double),
                ("a", ctypes.c_double),
                ("modelname", ctypes.c_char * 128),
                ("tide_system", ctypes.c_char * 64),
                ("coef", c_double_p)]


class Ellipsoid_t(ctypes.Structure):
    _fields_ = [("a", ctypes.c_double),
                ("f", ctypes.c_double),
                ("GM", ctypes.c_double),
                ("omega", ctypes.c_double)]


class Info_t(ctypes.Structure):
    _fields_ = [("lmin", ctypes.c_size_t),
                ("lmax", ctypes.c_size_t),
                ("mmax", ctypes.c_size_t),
                ("nfunc", ctypes.c_size_t),
                ("nout", ctypes.c_size_t),
                ("method", ctypes.c_int),
                ("w", ctypes.c_int),
                ("sigma", ctypes.c_double),
                ("rho", ctypes.c_size_t),
                ("ncheb", ctypes.c_size_t),
                ("nf1", ctypes.c_size_t),
                ("nf2", ctypes.c_size_t),
                ("nrows", ctypes.c_size_t),
                ("grid_bytes", ctypes.c_size_t),
                ("ncomp", ctypes.c_size_t),
                ("err_radial", ctypes.c_double),
                ("err_check", ctypes.c_double),
                ("eps_claim", ctypes.c_double),
                ("tol_status", ctypes.c_int),
                ("reserved_i", ctypes.c_int),
                ("rmin", ctypes.c_double),
                ("rmax", ctypes.c_double),
                ("eps", ctypes.c_double),
                ("theta_min", ctypes.c_double),
                ("theta_max", ctypes.c_double),
                ("reserved", ctypes.c_double * 8)]


def _libname(base):
    return {"win32": f"{base}.dll", "darwin": f"lib{base}.dylib"}.get(sys.platform, f"lib{base}.so")


def _candidates():
    """Yield (path, generic) for each candidate library; generic marks a portable
    build that selects the AVX2/FMA build of the same directory if the CPU allows."""
    env = os.environ.get("POTSYNTH_LIBRARY")
    if env:
        yield env, False
    here = os.path.dirname(os.path.abspath(__file__))
    generic = os.path.join(here, _libname("potsynth_generic"))
    if os.path.exists(generic):
        yield generic, True
    yield os.path.join(here, _libname("potsynth")), False
    found = ctypes.util.find_library("potsynth")
    if found:
        yield found, False


def _load():
    here = os.path.dirname(os.path.abspath(__file__))
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(here)    # dependencies installed next to the library
    errors = []
    for path, generic in _candidates():
        try:
            handle = ctypes.CDLL(path)
        except OSError as exc:
            if path == os.environ.get("POTSYNTH_LIBRARY"):
                # a library named explicitly is not replaced silently by another one
                raise ImportError(f"POTSYNTH_LIBRARY={path} cannot be loaded: {exc}") from exc
            errors.append(f"{path}: {exc}")
            continue
        if generic and os.environ.get("POTSYNTH_GENERIC", "0") in ("", "0"):
            handle.potsynth_cpu_avx2_fma.restype = ctypes.c_int
            fast = os.path.join(os.path.dirname(path), _libname("potsynth"))
            if handle.potsynth_cpu_avx2_fma() and os.path.exists(fast):
                try:
                    return ctypes.CDLL(fast), fast
                except OSError as exc:
                    errors.append(f"{fast}: {exc}")
        return handle, path
    raise ImportError("cannot load the potsynth shared library; install the potsynth package, "
                      "or build the library with -DBUILD_SHARED_LIBS=ON and set POTSYNTH_LIBRARY "
                      "to its path" + ("\n  " + "\n  ".join(errors) if errors else ""))


lib, library_path = _load()

# the library must be the one these bindings describe: its version, and the layout of the
# structs copied below (POTSYNTH_ABI in potsynth.h), or memory would be misread
ABI = 1
VERSION = "0.1.0"
try:
    lib.potsynth_version.restype = ctypes.c_char_p
    lib.potsynth_version.argtypes = []
    lib.potsynth_abi.restype = ctypes.c_int
    lib.potsynth_abi.argtypes = []
    _lib_version, _lib_abi = lib.potsynth_version().decode(), lib.potsynth_abi()
except AttributeError:          # a library from before these functions
    _lib_version, _lib_abi = "unknown", 0
if _lib_abi != ABI or _lib_version != VERSION:
    raise ImportError(f"the potsynth library {library_path} is version {_lib_version} (struct layout "
                      f"{_lib_abi}), but this package needs {VERSION} (layout {ABI}); install or build "
                      "a matching library, or point POTSYNTH_LIBRARY at one")

lib.potsynth_strerror.restype = ctypes.c_char_p
lib.potsynth_strerror.argtypes = [ctypes.c_int]

lib.potsynth_default_parameters.restype = Params_t
lib.potsynth_default_parameters.argtypes = []

lib.potsynth_nlm.restype = ctypes.c_size_t
lib.potsynth_nlm.argtypes = [ctypes.c_size_t] * 3

lib.potsynth_alloc.restype = ctypes.c_void_p
lib.potsynth_alloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_double_p,
                               ctypes.c_double, ctypes.c_double, ctypes.c_double,
                               ctypes.c_size_t, ctypes.POINTER(Functional_t),
                               ctypes.POINTER(Params_t)]

lib.potsynth_mag_alloc.restype = ctypes.c_void_p
lib.potsynth_mag_alloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_double_p,
                                   ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                   ctypes.c_int, ctypes.POINTER(Params_t)]

lib.potsynth_shc_read.restype = ctypes.POINTER(Shc_t)
lib.potsynth_shc_read.argtypes = [ctypes.c_char_p, ctypes.c_size_t]

lib.potsynth_shc_free.restype = None
lib.potsynth_shc_free.argtypes = [ctypes.POINTER(Shc_t)]

lib.potsynth_grav_alloc.restype = ctypes.c_void_p
lib.potsynth_grav_alloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_double_p,
                                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_int, ctypes.POINTER(Params_t)]

lib.potsynth_gfc_read.restype = ctypes.POINTER(Gfc_t)
lib.potsynth_gfc_read.argtypes = [ctypes.c_char_p, ctypes.c_size_t]

lib.potsynth_gfc_free.restype = None
lib.potsynth_gfc_free.argtypes = [ctypes.POINTER(Gfc_t)]

lib.potsynth_geodetic2geocentric.restype = ctypes.c_int
lib.potsynth_geodetic2geocentric.argtypes = [ctypes.c_size_t, c_double_p, c_double_p,
                                             ctypes.POINTER(Ellipsoid_t), c_double_p, c_double_p]

lib.potsynth_normal_zonals.restype = ctypes.c_int
lib.potsynth_normal_zonals.argtypes = [ctypes.POINTER(Ellipsoid_t), ctypes.c_size_t, c_double_p]

lib.potsynth_subtract_normal_field.restype = ctypes.c_int
lib.potsynth_subtract_normal_field.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_double_p,
                                              ctypes.c_double, ctypes.c_double, ctypes.POINTER(Ellipsoid_t)]

lib.potsynth_normal_gravity.restype = ctypes.c_int
lib.potsynth_normal_gravity.argtypes = [ctypes.c_size_t, c_double_p, ctypes.POINTER(Ellipsoid_t), c_double_p]

lib.potsynth_free.restype = None
lib.potsynth_free.argtypes = [ctypes.c_void_p]

lib.potsynth_eval_alloc.restype = ctypes.c_void_p
lib.potsynth_eval_alloc.argtypes = [ctypes.c_size_t, ctypes.c_void_p]

lib.potsynth_eval_free.restype = None
lib.potsynth_eval_free.argtypes = [ctypes.c_void_p]

lib.potsynth_eval_set_threads.restype = ctypes.c_int
lib.potsynth_eval_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]

lib.potsynth_eval.restype = ctypes.c_int
lib.potsynth_eval.argtypes = [ctypes.c_size_t, c_double_p, c_double_p, c_double_p, c_double_p,
                              ctypes.c_void_p]

lib.potsynth_get_info.restype = ctypes.c_int
lib.potsynth_get_info.argtypes = [ctypes.POINTER(Info_t), ctypes.c_void_p]

lib.potsynth_alloc_sets.restype = ctypes.c_void_p
lib.potsynth_alloc_sets.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, c_double_p,
                                    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(Radial_t),
                                    ctypes.c_size_t, ctypes.POINTER(Output_t), ctypes.POINTER(Params_t)]

lib.potsynth_eval_rows.restype = ctypes.c_int
lib.potsynth_eval_rows.argtypes = [ctypes.c_size_t, c_double_p, c_double_p, c_double_p, c_double_p,
                                   ctypes.c_void_p]

lib.potsynth_vsh_nout.restype = ctypes.c_size_t
lib.potsynth_vsh_nout.argtypes = [ctypes.c_int]

lib.potsynth_vsh_alloc.restype = ctypes.c_void_p
lib.potsynth_vsh_alloc.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                                   c_double_p, c_double_p, c_double_p, ctypes.c_int,
                                   ctypes.c_double, ctypes.c_double, ctypes.POINTER(Radial_t), ctypes.c_int,
                                   ctypes.POINTER(Params_t)]

lib.potsynth_write.restype = ctypes.c_int
lib.potsynth_write.argtypes = [ctypes.c_char_p, ctypes.c_void_p]

lib.potsynth_read.restype = ctypes.c_void_p
lib.potsynth_read.argtypes = [ctypes.c_char_p, ctypes.POINTER(Radial_t), ctypes.c_int]


def strerror(status):
    return lib.potsynth_strerror(status).decode()


# error handler: the library reports errors through a handler (like GSL); record
# the first error of each call per thread, so it can be raised as an exception.
# Warnings (POTSYNTH_ETOL of a set-up that succeeded) come through the warning handler:
# the message is kept, and shown as a RuntimeWarning by warn_pending() once the library
# call has returned. A warning raised inside the C callback could not become an exception
# (python -W error) and would be attributed to a line of this package
_errors = threading.local()

ERROR_HANDLER_T = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)


def _handler(reason, file, line, errno):
    if getattr(_errors, "first", None) is None:
        _errors.first = (errno, reason.decode())


def _warning_handler(reason, file, line, errno):
    if getattr(_errors, "warnings", None) is None:
        _errors.warnings = []
    _errors.warnings.append(reason.decode())


_handler_c = ERROR_HANDLER_T(_handler)          # keep references for the lifetime of the module
_warning_handler_c = ERROR_HANDLER_T(_warning_handler)
lib.potsynth_set_error_handler.restype = ctypes.c_void_p
lib.potsynth_set_error_handler.argtypes = [ERROR_HANDLER_T]
lib.potsynth_set_error_handler(_handler_c)
lib.potsynth_set_warning_handler.restype = ctypes.c_void_p
lib.potsynth_set_warning_handler.argtypes = [ERROR_HANDLER_T]
lib.potsynth_set_warning_handler(_warning_handler_c)


def clear_error():
    """Forget any recorded error and warning (call before a library call)."""
    _errors.first = None
    _errors.warnings = []


_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def warn_pending():
    """Show the warnings of the library since clear_error() as RuntimeWarning, attributed
    to the first caller outside this package (the user's line)."""
    pending, _errors.warnings = getattr(_errors, "warnings", None) or [], []
    if not pending:
        return
    level, frame = 1, sys._getframe(0)
    while frame is not None and os.path.dirname(os.path.abspath(frame.f_code.co_filename)) == _PACKAGE_DIR:
        frame, level = frame.f_back, level + 1
    for message in pending:
        warnings.warn(f"potsynth: {message}", RuntimeWarning, stacklevel=level)


def last_error(default_status):
    """Return (status, reason) of the first error since clear_error()."""
    first = getattr(_errors, "first", None)
    return first if first is not None else (default_status, "")
