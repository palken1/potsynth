/*
 * mag.c
 *
 * Magnetic front-end: B = -grad V for Schmidt semi-normalized Gauss
 * coefficients,
 *
 * B_r     =  \sum (l+1) (a/r)^(l+2) [ g cos(m phi) + h sin(m phi) ] P_l^m
 * B_theta = -\sum (a/r)^(l+2) [ g cos(m phi) + h sin(m phi) ] dP_l^m/dtheta
 * B_phi   = -\sum (a/r)^(l+2) d/dphi [ g cos(m phi) + h sin(m phi) ] P_l^m / sin(theta)
 *
 * Schmidt P_l^m = Pbar_l^m / sqrt(2l+1) (4-pi normalized), so the core
 * coefficients are C_lm = g_l^m / sqrt(2l+1), S_lm = h_l^m / sqrt(2l+1).
 *
 * The gradient tensor grad B = -grad grad V uses the five tensor functionals of
 * potsynth_tensor_functionals() with scale -1/a (V = a sum (a/r)^(l+1) ...), and
 * the outputs of potsynth_tensor_outputs() give its six components.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <math.h>

#include "potsynth_internal.h"
#include "potsynth_mag.h"

/*
potsynth_mag_nout()
  Number of outputs per point for a set of quantities

Inputs: quantities - POTSYNTH_MAG_xxx flags

Return: number of outputs (0 if quantities is invalid)
*/

size_t
potsynth_mag_nout(const int quantities)
{
  size_t n = 0;

  if (quantities <= 0 || (quantities & ~(POTSYNTH_MAG_B | POTSYNTH_MAG_GRADB | POTSYNTH_MAG_GRADB_SHEAR)))
    return 0;

  if (quantities & POTSYNTH_MAG_BR)
    ++n;

  if (quantities & POTSYNTH_MAG_BH)
    n += 2;

  if (quantities & POTSYNTH_MAG_GRADB)
    n += 6;

  if (quantities & POTSYNTH_MAG_GRADB_SHEAR)
    n += (quantities & POTSYNTH_MAG_GRADB) ? 1 : 2; /* dB_tp is an output of the tensor */

  return n;
}

/*
potsynth_mag_alloc()
  Allocate a magnetic field model

Inputs: lmin       - minimum SH degree (>= 1)
        lmax       - maximum SH degree (<= POTSYNTH_LMAX)
        mmax       - maximum SH order (<= lmax)
        gh         - Schmidt semi-normalized Gauss coefficients (nT), indexed by
                     potsynth_idx(l,m,lmin,mmax): g_l^m at m >= 0, h_l^m at -m;
                     length potsynth_nlm(lmin,lmax,mmax); copied
        a          - reference radius (km)
        rmin       - minimum radius of evaluation points (km), fast method
        rmax       - maximum radius of evaluation points (km), fast method
        quantities - POTSYNTH_MAG_xxx flags (BR, BH, B = BR | BH, GRADB, SHEAR)
        params     - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error

Notes:
1) Evaluate with potsynth_eval(); the outputs are, in this order and as
selected by quantities: B_r (POTSYNTH_MAG_BR), B_theta, B_phi (POTSYNTH_MAG_BH)
(nT), then the gradient tensor
dB_rr, dB_rt, dB_rp, dB_tt, dB_tp, dB_pp (nT/km, POTSYNTH_MAG_GRADB), then
dB_tt - dB_pp (POTSYNTH_MAG_GRADB_SHEAR, which gives dB_tp as well; each output is given
once), out[k*n + i]. All are finite and correct at the poles (the theta and phi
components there refer to the local frame defined by phi)

2) The tensor is symmetric and traceless; it is computed from five functionals, and
its horizontal shear alone from two of them
*/

potsynth_workspace *
potsynth_mag_alloc(const size_t lmin, const size_t lmax, const size_t mmax, const double * gh,
                   const double a, const double rmin, const double rmax,
                   const int quantities, const potsynth_parameters * params)
{
  const size_t L1 = lmax + 1;
  const int wantT = (quantities & POTSYNTH_MAG_GRADB) != 0;
  const int wantS = (quantities & POTSYNTH_MAG_GRADB_SHEAR) != 0;
  potsynth_functional func[3 + 5]; /* B_r, B_theta, B_phi and the tensor */
  potsynth_workspace * w;
  double * coef, * rfac;
  size_t l, m, nfunc = 0;

  if (potsynth_mag_nout(quantities) == 0)
    {
      POTSYNTH_ERROR_NULL ("invalid quantities", POTSYNTH_EINVAL);
    }
  else if (lmin < 1)
    {
      POTSYNTH_ERROR_NULL ("lmin must be >= 1", POTSYNTH_EINVAL);
    }
  else if (lmin > lmax)
    {
      POTSYNTH_ERROR_NULL ("lmin must be <= lmax", POTSYNTH_EINVAL);
    }
  else if (mmax > lmax)
    {
      POTSYNTH_ERROR_NULL ("mmax must be <= lmax", POTSYNTH_EINVAL);
    }
  else if (lmax > POTSYNTH_LMAX)
    {
      POTSYNTH_ERROR_NULL ("lmax exceeds POTSYNTH_LMAX", POTSYNTH_EUNSUP);
    }
  else if (gh == NULL)
    {
      POTSYNTH_ERROR_NULL ("gh must be given", POTSYNTH_EINVAL);
    }
  else if (!(a > 0.0) || !isfinite(a))
    {
      POTSYNTH_ERROR_NULL ("reference radius must be positive", POTSYNTH_EINVAL);
    }

  coef = malloc(potsynth_nlm(lmin, lmax, mmax) * sizeof(double));
  rfac = malloc(7 * L1 * sizeof(double));
  if (!coef || !rfac)
    {
      free(coef);
      free(rfac);
      POTSYNTH_ERROR_NULL ("unable to allocate coefficients", POTSYNTH_ENOMEM);
    }

  /* Schmidt -> 4-pi normalization */
  for (l = lmin; l <= lmax; ++l)
    {
      const size_t M = (l < mmax) ? l : mmax;
      const double f = 1.0 / sqrt(2.0 * l + 1.0);

      for (m = 0; m <= M; ++m)
        {
          const size_t ip = potsynth_idx((long) l, (long) m, (long) lmin, (long) mmax);
          const size_t im = potsynth_idx((long) l, -(long) m, (long) lmin, (long) mmax);

          coef[ip] = f * gh[ip];
          if (m > 0)
            coef[im] = f * gh[im];
        }
    }

  /* factors of B_r and of the horizontal components (after those of the tensor) */
  {
    double * rfac_r = rfac + 5 * L1;
    double * rfac_m = rfac + 6 * L1;

    for (l = 0; l <= lmax; ++l)
      {
        rfac_r[l] = l + 1.0;
        rfac_m[l] = -1.0;
      }

    if (quantities & POTSYNTH_MAG_BR)
      func[nfunc++] = (potsynth_functional) { 2, rfac_r, POTSYNTH_THETA_P, 0 };    /* B_r */

    if (quantities & POTSYNTH_MAG_BH)
      {
        func[nfunc++] = (potsynth_functional) { 2, rfac_m, POTSYNTH_THETA_DP, 0 };   /* B_theta */
        func[nfunc++] = (potsynth_functional) { 2, rfac_m, POTSYNTH_THETA_PSIN, 1 }; /* B_phi */
      }
  }

  /* grad B = -grad grad V, V = a sum (a/r)^(l+1) ...: scale -a/a^2; the shear is part
   * of the tensor, and takes two functionals alone */
  if (wantT)
    {
      potsynth_tensor_functionals(lmax, -1.0 / a, func + nfunc, rfac);
      nfunc += 5;
    }
  else if (wantS)
    {
      potsynth_shear_functionals(lmax, -1.0 / a, func + nfunc, rfac);
      nfunc += 2;
    }

  w = potsynth_alloc(lmin, lmax, mmax, coef, a, rmin, rmax, nfunc, func, params);

  free(coef);
  free(rfac);

  if (w != NULL && wantT && potsynth_tensor_outputs(w, wantS) != POTSYNTH_SUCCESS)
    {
      potsynth_free(w);
      return NULL; /* reported by potsynth_tensor_outputs() */
    }

  return w;
}
