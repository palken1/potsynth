/*
 * grav.c
 *
 * Gravity front-end: potential and gravitational acceleration g = grad V for
 * 4-pi fully normalized coefficients,
 *
 * V       =  GM/a \sum (a/r)^(l+1) [ C cos(m phi) + S sin(m phi) ] Pbar_l^m
 * g_r     = -GM/a^2 \sum (l+1) (a/r)^(l+2) [ C cos(m phi) + S sin(m phi) ] Pbar_l^m
 * g_theta =  GM/a^2 \sum (a/r)^(l+2) [ C cos(m phi) + S sin(m phi) ] dPbar_l^m/dtheta
 * g_phi   =  GM/a^2 \sum (a/r)^(l+2) d/dphi [ C cos(m phi) + S sin(m phi) ] Pbar_l^m / sin(theta)
 *
 * and the gravity gradient tensor T = grad grad V from the five tensor functionals
 * of potsynth_tensor_functionals() with scale GM/a^3, with an output map giving
 * its six components; its horizontal shear alone takes two of the five. The
 * coefficients are already in the core normalization.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <math.h>

#include "potsynth_internal.h"
#include "potsynth_grav.h"

/*
potsynth_grav_nout()
  Number of outputs per point for a set of quantities

Inputs: quantities - POTSYNTH_GRAV_xxx flags

Return: number of outputs (0 if quantities is invalid)
*/

size_t
potsynth_grav_nout(const int quantities)
{
  size_t n = 0;

  if (quantities <= 0 ||
      (quantities & ~(POTSYNTH_GRAV_V | POTSYNTH_GRAV_G | POTSYNTH_GRAV_T | POTSYNTH_GRAV_T_SHEAR)))
    return 0;

  if (quantities & POTSYNTH_GRAV_V)
    ++n;

  if (quantities & POTSYNTH_GRAV_GR)
    ++n;

  if (quantities & POTSYNTH_GRAV_GH)
    n += 2;

  if (quantities & POTSYNTH_GRAV_T)
    n += 6;

  if (quantities & POTSYNTH_GRAV_T_SHEAR)
    n += (quantities & POTSYNTH_GRAV_T) ? 1 : 2; /* T_tp is an output of the tensor */

  return n;
}

/*
potsynth_grav_alloc()
  Allocate a gravity field model

Inputs: lmin       - minimum SH degree (>= 0)
        lmax       - maximum SH degree (<= POTSYNTH_LMAX)
        mmax       - maximum SH order (<= lmax)
        coef       - 4-pi fully normalized coefficients, indexed by
                     potsynth_idx(l,m,lmin,mmax): C_lm at m >= 0, S_lm at -m;
                     length potsynth_nlm(lmin,lmax,mmax); copied
        GM         - gravitational constant times mass (m^3/s^2)
        a          - reference radius (m)
        rmin       - minimum radius of evaluation points (m), fast method
        rmax       - maximum radius of evaluation points (m), fast method
        quantities - POTSYNTH_GRAV_xxx flags (V, GR, GH, G = GR | GH, T, SHEAR)
        params     - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error

Notes:
1) Evaluate with potsynth_eval(), with r in m. The outputs are, in this
order and as selected by quantities: V (m^2/s^2), g_r (m/s^2, POTSYNTH_GRAV_GR),
g_theta, g_phi (m/s^2, POTSYNTH_GRAV_GH), then the gradient tensor T_rr, T_rt,
T_rp, T_tt, T_tp, T_pp (1/s^2, with POTSYNTH_GRAV_T), then T_tt - T_pp (with
POTSYNTH_GRAV_T_SHEAR, which gives T_tp as well; each output is given once). g_r is
negative (pointing toward the center), g_theta is positive southward

2) Each extra functional adds to the set-up time and grid memory of the fast
method; request only the quantities needed

3) The accuracy eps of the fast method is relative to the maximum of each
irreducible component, which for a full model is dominated by the central (l = 0) term

4) The horizontal shear (T_tt - T_pp, 2 T_tp) is an irreducible component without a
central term, about 300 times smaller than T_tt and T_pp at satellite altitude: the
difference of those two outputs carries their rounding, about 4e-14 of the largest
shear. POTSYNTH_GRAV_T_SHEAR gives the difference as it is computed, without this loss
*/

potsynth_workspace *
potsynth_grav_alloc(const size_t lmin, const size_t lmax, const size_t mmax, const double * coef,
                    const double GM, const double a, const double rmin, const double rmax,
                    const int quantities, const potsynth_parameters * params)
{
  const size_t L1 = lmax + 1;
  const int wantT = (quantities & POTSYNTH_GRAV_T) != 0;
  const int wantS = (quantities & POTSYNTH_GRAV_T_SHEAR) != 0;
  potsynth_functional func[4 + 5]; /* V, g_r, g_theta, g_phi and the tensor */
  potsynth_workspace * w;
  double * rfac, * rfac_v, * rfac_r, * rfac_g;
  size_t c = 0, l;

  if (potsynth_grav_nout(quantities) == 0)
    {
      POTSYNTH_ERROR_NULL ("invalid quantities", POTSYNTH_EINVAL);
    }
  else if (!(GM > 0.0) || !isfinite(GM))
    {
      POTSYNTH_ERROR_NULL ("GM must be positive", POTSYNTH_EINVAL);
    }
  else if (!(a > 0.0) || !isfinite(a))
    {
      POTSYNTH_ERROR_NULL ("reference radius must be positive", POTSYNTH_EINVAL);
    }
  else if (lmax > POTSYNTH_LMAX)
    {
      POTSYNTH_ERROR_NULL ("lmax exceeds POTSYNTH_LMAX", POTSYNTH_EUNSUP);
    }

  /* factors of the tensor, then of V, g_r and the horizontal components */
  rfac = malloc(8 * L1 * sizeof(double));
  if (rfac == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate radial factors", POTSYNTH_ENOMEM);
    }

  rfac_v = rfac + 5 * L1;
  rfac_r = rfac + 6 * L1;
  rfac_g = rfac + 7 * L1;

  for (l = 0; l <= lmax; ++l)
    {
      rfac_v[l] = GM / a;
      rfac_r[l] = -(GM / (a * a)) * (l + 1.0);
      rfac_g[l] = GM / (a * a);
    }

  if (quantities & POTSYNTH_GRAV_V)
    func[c++] = (potsynth_functional) { 1, rfac_v, POTSYNTH_THETA_P, 0 };      /* V */

  if (quantities & POTSYNTH_GRAV_GR)
    func[c++] = (potsynth_functional) { 2, rfac_r, POTSYNTH_THETA_P, 0 };      /* g_r */

  if (quantities & POTSYNTH_GRAV_GH)
    {
      func[c++] = (potsynth_functional) { 2, rfac_g, POTSYNTH_THETA_DP, 0 };   /* g_theta */
      func[c++] = (potsynth_functional) { 2, rfac_g, POTSYNTH_THETA_PSIN, 1 }; /* g_phi */
    }

  /* T = grad grad V, V = GM/a sum (a/r)^(l+1) ...: scale GM/a^3; the shear is part of
   * the tensor, and takes two functionals alone */
  if (wantT)
    {
      potsynth_tensor_functionals(lmax, GM / (a * a * a), func + c, rfac);
      c += 5;
    }
  else if (wantS)
    {
      potsynth_shear_functionals(lmax, GM / (a * a * a), func + c, rfac);
      c += 2;
    }

  w = potsynth_alloc(lmin, lmax, mmax, coef, a, rmin, rmax, c, func, params);

  free(rfac);

  if (w != NULL && wantT && potsynth_tensor_outputs(w, wantS) != POTSYNTH_SUCCESS)
    {
      potsynth_free(w);
      return NULL; /* reported by potsynth_tensor_outputs() */
    }

  return w;
}
