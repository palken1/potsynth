/*
 * potsynth_grav.h
 *
 * Gravity front-end (EGM2008, EIGEN, XGM, GOCO, ... models in ICGEM format):
 *
 * V(r,theta,phi) = GM/r \sum_{l=lmin}^{lmax} \sum_{m=0}^{min(l,mmax)} (a/r)^l
 *                    [ C_lm cos(m phi) + S_lm sin(m phi) ] Pbar_l^m(cos theta)
 *
 * with 4-pi fully normalized Pbar_l^m, gravitational acceleration g = grad V
 * and gravity gradient tensor T = grad grad V. This is the gravitational field
 * of the model coefficients only: no centrifugal term and no normal field are
 * included (subtract the normal field zonals from the coefficients for
 * disturbing quantities).
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#ifndef INCLUDED_potsynth_grav_h
#define INCLUDED_potsynth_grav_h

#include "potsynth.h"

#ifdef __cplusplus
extern "C" {
#endif

/* quantities computed (bit flags); outputs are ordered V, g_r, g_theta, g_phi, then the
 * gradient tensor (rr, rt, rp, tt, tp, pp), then the difference tt - pp; each output is
 * given once */
#define POTSYNTH_GRAV_V              (1 << 0) /* potential V (m^2/s^2) */
#define POTSYNTH_GRAV_GR             (1 << 1) /* radial acceleration g_r = dV/dr (m/s^2) */
#define POTSYNTH_GRAV_GH             (1 << 2) /* horizontal acceleration (g_theta, g_phi) (m/s^2) */
#define POTSYNTH_GRAV_G              (POTSYNTH_GRAV_GR | POTSYNTH_GRAV_GH) /* acceleration (g_r, g_theta,
                                                 g_phi) = grad V */
#define POTSYNTH_GRAV_T              (1 << 3) /* gravity gradient tensor T = grad grad V (1/s^2;
                                                 1 E = 1e-9/s^2): T_rr, T_rt, T_rp, T_tt, T_tp, T_pp */
#define POTSYNTH_GRAV_T_SHEAR        (1 << 4) /* horizontal shear of T (1/s^2): T_tp and the difference
                                                 T_tt - T_pp, computed directly (the difference of the
                                                 outputs T_tt and T_pp is limited by their rounding).
                                                 Alone: 2 outputs, T_tp then T_tt - T_pp. With
                                                 POTSYNTH_GRAV_T: the difference is a seventh output
                                                 after the six components. The two are not scaled
                                                 alike: the irreducible component is (T_tt - T_pp,
                                                 2 T_tp) */

/* static model read from an ICGEM .gfc file */
typedef struct
{
  size_t lmin;          /* minimum SH degree (0) */
  size_t lmax;          /* maximum SH degree */
  size_t mmax;          /* maximum SH order (= lmax) */
  double GM;            /* earth_gravity_constant (m^3/s^2) */
  double a;             /* reference radius (m) */
  char modelname[128];  /* model name from the header */
  char tide_system[64]; /* tide system from the header, or "unknown" */
  double * coef;        /* 4-pi fully normalized C_lm (m >= 0), S_lm (-m), indexed by
                           potsynth_idx(l,m,lmin,mmax); absent coefficients are 0 */
} potsynth_gfc;

/* reference ellipsoid, by its four defining parameters */
typedef struct
{
  double a;             /* semi-major axis (m) */
  double f;             /* flattening */
  double GM;            /* geocentric gravitational constant (m^3/s^2) */
  double omega;         /* angular velocity (rad/s) */
} potsynth_ellipsoid;

POTSYNTH_API extern const potsynth_ellipsoid potsynth_wgs84; /* WGS84: a = 6378137, 1/f = 298.257223563 */
POTSYNTH_API extern const potsynth_ellipsoid potsynth_grs80; /* GRS80: a = 6378137, 1/f = 298.257222101 */

/*
 * Prototypes
 */

/* grav.c */

/* Set up a model of the gravitational potential V = GM/r sum (a/r)^l ... from 4-pi fully
 * normalized coefficients coef, indexed by potsynth_idx(l,m,lmin,mmax): C_lm at m >= 0,
 * S_lm at -m; copied. SI units: GM in m^3/s^2; a, rmin, rmax and the radii of the points
 * in m; rmin, rmax as for potsynth_alloc(). quantities: POTSYNTH_GRAV_xxx. The outputs of
 * potsynth_eval() are, in this order, those requested of V (m^2/s^2), g_r, g_theta, g_phi
 * (m/s^2) and T_rr, T_rt, T_rp, T_tt, T_tp, T_pp, T_tt - T_pp (1/s^2);
 * potsynth_grav_nout() counts them (0: invalid quantities). No centrifugal term. Free
 * with potsynth_free() */
POTSYNTH_API potsynth_workspace * potsynth_grav_alloc(const size_t lmin, const size_t lmax, const size_t mmax,
                                                      const double * coef, const double GM, const double a,
                                                      const double rmin, const double rmax,
                                                      const int quantities, const potsynth_parameters * params);
POTSYNTH_API size_t potsynth_grav_nout(const int quantities);

/* geodesy.c */

/* Geodetic latitude (radians) and ellipsoidal height (m) of n points to geocentric
 * radius (m) and colatitude (radians); r and theta may be the arrays lat and h */
POTSYNTH_API int potsynth_geodetic2geocentric(const size_t n, const double * lat, const double * h,
                                              const potsynth_ellipsoid * ell, double * r, double * theta);

/* Zonal coefficients C[0..lmax] of the normal gravitational potential of an ellipsoid,
 * 4-pi normalized, in the scaling of its own GM and a (odd degrees and degrees above 20
 * are zero) */
POTSYNTH_API int potsynth_normal_zonals(const potsynth_ellipsoid * ell, const size_t lmax, double * C);

/* Subtract the normal field from the coefficients of a model with GM and a, in place:
 * they are then those of the disturbing potential T = V - U */
POTSYNTH_API int potsynth_subtract_normal_field(const size_t lmin, const size_t lmax, const size_t mmax,
                                               double * coef, const double GM, const double a,
                                               const potsynth_ellipsoid * ell);

/* Normal gravity (m/s^2) on the ellipsoid at n geodetic latitudes (radians) */
POTSYNTH_API int potsynth_normal_gravity(const size_t n, const double * lat, const potsynth_ellipsoid * ell,
                                         double * gamma);

/* gfc.c */

/* Read a static model from an ICGEM .gfc file; lmax truncates it, 0 = max_degree of the
 * file, and an lmax above that is an error. The tide system is reported, not converted.
 * Free with potsynth_gfc_free() (NULL is ignored) */
POTSYNTH_API potsynth_gfc * potsynth_gfc_read(const char * filename, const size_t lmax);
POTSYNTH_API void potsynth_gfc_free(potsynth_gfc * gfc);

/* potsynth_gfc_read() and potsynth_grav_alloc() in one call, with GM and a of the file */
POTSYNTH_API potsynth_workspace * potsynth_grav_alloc_gfc(const char * filename, const size_t lmax,
                                                          const double rmin, const double rmax,
                                                          const int quantities,
                                                          const potsynth_parameters * params);

#ifdef __cplusplus
}
#endif

#endif /* INCLUDED_potsynth_grav_h */
