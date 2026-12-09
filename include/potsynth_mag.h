/*
 * potsynth_mag.h
 *
 * Magnetic front-end (IGRF / CHAOS / lithospheric models):
 *
 * V(r,theta,phi) = a \sum_{l=lmin}^{lmax} \sum_{m=0}^{min(l,mmax)} (a/r)^(l+1)
 *                    [ g_l^m cos(m phi) + h_l^m sin(m phi) ] P_l^m(cos theta)
 *
 * with Schmidt semi-normalized P_l^m, and B = -grad V. The front-end converts
 * the Gauss coefficients to the core normalization and defines the functionals
 * of the requested quantities: the field (B_r, B_theta, B_phi) and/or its
 * gradient tensor grad B = -grad grad V.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#ifndef INCLUDED_potsynth_mag_h
#define INCLUDED_potsynth_mag_h

#include "potsynth.h"

#ifdef __cplusplus
extern "C" {
#endif

/* quantities computed (bit flags); outputs are ordered B_r, B_theta, B_phi, then
 * the gradient tensor (rr, rt, rp, tt, tp, pp), then the difference tt - pp; each output
 * is given once */
#define POTSYNTH_MAG_BR              (1 << 0) /* radial component B_r, nT */
#define POTSYNTH_MAG_BH              (1 << 1) /* horizontal components (B_theta, B_phi), nT */
#define POTSYNTH_MAG_B               (POTSYNTH_MAG_BR | POTSYNTH_MAG_BH) /* field (B_r, B_theta, B_phi) */
#define POTSYNTH_MAG_GRADB           (1 << 2) /* gradient tensor grad B = -grad grad V, nT/km:
                                                 dB_rr, dB_rt, dB_rp, dB_tt, dB_tp, dB_pp */
#define POTSYNTH_MAG_GRADB_SHEAR     (1 << 3) /* horizontal shear of grad B (nT/km): dB_tp and the
                                                 difference dB_tt - dB_pp, computed directly. Alone: 2
                                                 outputs, dB_tp then dB_tt - dB_pp. With
                                                 POTSYNTH_MAG_GRADB: the difference is a seventh output
                                                 after the six components */

/* static model read from a Swarm SHC file */
typedef struct
{
  size_t lmin;          /* minimum SH degree */
  size_t lmax;          /* maximum SH degree */
  size_t mmax;          /* maximum SH order (= lmax) */
  double epoch;         /* model epoch (decimal year) */
  double * gh;          /* Schmidt Gauss coefficients (nT), indexed by potsynth_idx(l,m,lmin,mmax) */
} potsynth_shc;

/*
 * Prototypes
 */

/* mag.c */

/* Set up a model of the magnetic field B = -grad V from Schmidt semi-normalized Gauss
 * coefficients gh (nT), indexed by potsynth_idx(l,m,lmin,mmax): g_l^m at m >= 0, h_l^m
 * at -m; copied. a, rmin, rmax and the radii of the points in km (a is usually
 * 6371.2); rmin, rmax as for potsynth_alloc(). quantities: POTSYNTH_MAG_xxx. The outputs
 * of potsynth_eval() are, in this order, those requested of B_r, B_theta, B_phi (nT) and
 * dB_rr, dB_rt, dB_rp, dB_tt, dB_tp, dB_pp, dB_tt - dB_pp (nT/km); potsynth_mag_nout()
 * counts them (0: invalid quantities). Free with potsynth_free() */
POTSYNTH_API potsynth_workspace * potsynth_mag_alloc(const size_t lmin, const size_t lmax, const size_t mmax,
                                                     const double * gh, const double a,
                                                     const double rmin, const double rmax,
                                                     const int quantities, const potsynth_parameters * params);
POTSYNTH_API size_t potsynth_mag_nout(const int quantities);

/* shc.c */

/* Read a static model from a Swarm SHC file; lmax truncates it, 0 = all degrees of the
 * file, and an lmax above those is an error. Free with potsynth_shc_free() (NULL is
 * ignored) */
POTSYNTH_API potsynth_shc * potsynth_shc_read(const char * filename, const size_t lmax);
POTSYNTH_API void potsynth_shc_free(potsynth_shc * shc);

/* potsynth_shc_read() and potsynth_mag_alloc() in one call */
POTSYNTH_API potsynth_workspace * potsynth_mag_alloc_shc(const char * filename, const size_t lmax, const double a,
                                                         const double rmin, const double rmax,
                                                         const int quantities,
                                                         const potsynth_parameters * params);

#ifdef __cplusplus
}
#endif

#endif /* INCLUDED_potsynth_mag_h */
