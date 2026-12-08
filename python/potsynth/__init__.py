"""
potsynth -- fast synthesis of internal potential-field models at scattered points.

    import potsynth
    model = potsynth.MagModel((g, h), rmin=6371.2 + 250, rmax=6371.2 + 800, eps=1e-10)
    Br, Btheta, Bphi = model(r, theta, phi)

    grav = potsynth.GravModel.from_gfc("EGM2008.gfc", lmax=720, quantities="g_r",
                                       rmin=6.55e6, rmax=6.9e6)
    g_r = grav(r, theta, phi).g_r

This module calls the C library through ctypes (no copies of the input or
output arrays; the GIL is released during evaluation).
"""
from ._core import (Functional, DomainError, FileError, LoadedModel, Model, Output, PotsynthError, Radial, SetsModel, Term,
                   coef_vector, idx, nlm, read)
from ._vsh import VshModel
from ._mag import MagModel, ShcModel, read_shc, rtp_to_nec
from ._grav import GfcModel, GravModel, read_gfc
from ._tensor import tensor_matrix, tensor_rtp_to_nec, tensor_rtp_to_xyz
from ._geodesy import (GRS80, WGS84, Ellipsoid, geodetic_to_geocentric, normal_gravity,
                      normal_zonals, subtract_normal_field)

from ._lib import library_path  # noqa: E402  (path of the loaded C library)
from ._lib import VERSION as __version__  # noqa: E402  (checked against the library at import)
from ._lib import TOL_RADIAL, TOL_CHECK  # noqa: E402  (bits of info["tol_status"])

__all__ = ["MagModel", "GravModel", "Model", "Functional", "ShcModel", "read_shc", "rtp_to_nec",
           "GfcModel", "read_gfc", "tensor_matrix", "tensor_rtp_to_nec", "tensor_rtp_to_xyz",
           "Ellipsoid", "WGS84", "GRS80", "geodetic_to_geocentric", "normal_zonals",
           "subtract_normal_field", "normal_gravity", "coef_vector",
           "idx", "nlm", "PotsynthError", "DomainError", "FileError", "VshModel", "Radial", "read",
           "LoadedModel", "SetsModel", "Output", "Term", "TOL_RADIAL", "TOL_CHECK"]
