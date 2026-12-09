"""
Magnetic front-end: B = -grad V and its gradient tensor grad B for Schmidt
semi-normalized Gauss coefficients.
"""
import ctypes
import os
from dataclasses import dataclass

import numpy as np

from . import _lib
from ._lib import lib
from ._core import _coefficients, _FieldModel, nlm, _options, OPTIONS_DOC, _quantity_flags, _raise, _range

from ._lib import MAG_B, MAG_BH, MAG_BR, MAG_GRADB, MAG_GRADB_SHEAR

_TENSOR = ("dB_rr", "dB_rt", "dB_rp", "dB_tt", "dB_tp", "dB_pp")
_QUANTITIES = {"B": (MAG_B, ("B_r", "B_theta", "B_phi")), "B_r": (MAG_BR, ("B_r",)),
               "B_h": (MAG_BH, ("B_theta", "B_phi")), "gradB": (MAG_GRADB, _TENSOR),
               "gradB_shear": (MAG_GRADB_SHEAR, ("dB_tp", "dB_tt_minus_pp"))}
_ORDER = ("B_r", "B_theta", "B_phi") + _TENSOR + ("dB_tt_minus_pp",)


@dataclass
class ShcModel:
    """Static model read from a Swarm SHC file.

    gh holds the Schmidt semi-normalized Gauss coefficients in nT, indexed by
    idx(l, m, lmin, mmax) (g at m >= 0, h at m < 0)."""
    lmin: int
    lmax: int
    mmax: int
    epoch: float
    gh: np.ndarray


def read_shc(filename, lmax=0):
    """Read a static model (one epoch, e.g. a lithospheric model) from a Swarm SHC file.

    lmax truncates the model (0 = all degrees of the file).

    Time-dependent SHC files are not supported (core field models are of low degree
    and are best evaluated with a direct sum). Returns a ShcModel."""
    _lib.clear_error()
    ptr = lib.potsynth_shc_read(os.fsencode(filename), lmax)
    if not ptr:
        _raise(_lib.POTSYNTH_EINVAL, "potsynth_shc_read")
    try:
        s = ptr.contents
        n = nlm(s.lmin, s.lmax, s.mmax)
        gh = np.ctypeslib.as_array(s.gh, shape=(n,)).copy()
        return ShcModel(int(s.lmin), int(s.lmax), int(s.mmax), float(s.epoch), gh)
    finally:
        lib.potsynth_shc_free(ptr)


class MagModel(_FieldModel):
    """Internal magnetic field model (IGRF, CHAOS, lithospheric models...).

    Parameters
    ----------
    gh : Gauss coefficients in nT, either a 1-D vector in the layout of idx()
         (g at m >= 0, h at m < 0), or a tuple (g, h) of 2-D arrays g[l, m], h[l, m]

    The other arguments are given by name:

    lmax : maximum degree (default: from gh)
    lmin : minimum degree (default 1)
    mmax : maximum order (default lmax)
    a : reference radius in km (default 6371.2)
    quantities : any of "B" (field B_r, B_theta, B_phi, nT), "B_r" (radial component alone),
                 "B_h" (horizontal components B_theta, B_phi alone), "gradB" (gradient
                 tensor grad B = -grad grad V, nT/km) and "gradB_shear" (horizontal shear
                 of the tensor: dB_tp and dB_tt_minus_pp, the difference dB_tt - dB_pp
                 computed directly), as a list or a comma-separated string (default "B")
    rmin, rmax : radial range in km of the evaluation points (required by the fast
                 method; default: none, i.e. direct method only)
    """ + OPTIONS_DOC + """
    Calling the model with (r [km], theta [rad, colatitude], phi [rad]) returns a named
    tuple with the requested quantities, in the order B_r, B_theta, B_phi (nT), then
    dB_rr, dB_rt, dB_rp, dB_tt, dB_tp, dB_pp, dB_tt_minus_pp (nT/km), each once and with
    the broadcast shape of the inputs. model.outputs names them, and model.quantities
    holds the requested quantities.
    """

    def __init__(self, gh, *, lmax=None, lmin=1, mmax=None, a=6371.2, rmin=None, rmax=None, quantities="B",
                 **options):
        flags, names = _quantity_flags(quantities, _QUANTITIES, _ORDER)
        gh, lmax, mmax = _coefficients(gh, lmin, lmax, mmax, "gh", vector=True)
        rmin, rmax = _range(rmin, rmax)
        p, chunk = _options(options)

        _lib.clear_error()
        ptr = lib.potsynth_mag_alloc(lmin, lmax, mmax, gh.ctypes.data_as(_lib.c_double_p), a,
                                     rmin, rmax, flags, ctypes.byref(p))
        self._finish(ptr, "potsynth_mag_alloc", names, quantities, chunk, "MagField")

    @classmethod
    def from_shc(cls, filename, *, lmax=0, a=6371.2, rmin=None, rmax=None, **kwargs):
        """Build a model from a static Swarm SHC file (see read_shc()); lmax truncates
        the model (0 = all degrees). The other arguments are as for MagModel."""
        shc = read_shc(filename, lmax)
        return cls(shc.gh, lmax=shc.lmax, lmin=shc.lmin, mmax=shc.mmax, a=a, rmin=rmin, rmax=rmax,
                   **kwargs)

def rtp_to_nec(Br, Btheta, Bphi):
    """Convert (B_r, B_theta, B_phi) to (B_north, B_east, B_center)."""
    return -np.asarray(Btheta), np.asarray(Bphi), -np.asarray(Br)
