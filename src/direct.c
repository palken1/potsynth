/*
 * direct.c
 *
 * Point-by-point synthesis (reference method; fastest at low degree)
 *
 * For a block of POTSYNTH_NB points and each order m, a single pass over l runs
 * the column recursion (vectorized across points), applies the running radial
 * factor u^l, and accumulates every functional; no Legendre values are stored.
 * P/sin(theta) and dP/dtheta come from the scaled columns and are finite at the
 * poles.
 *
 * Each functional is a sum of terms. A term is the sum over l of one scaled column
 * (Q, E or G = -dQ/dx) with a weight row, multiplied after the sum by a power
 * of sin(theta) (and possibly x = cos(theta)). P, P/sin and dP/dtheta are one
 * term each; the second-derivative operators (see the documentation, "The
 * gradient tensor") are
 *
 * S2A = 2m(m-1) s^(m-2) Q + s^m [ (2m - l(l+1)) Q - 2 x G ]   (3 terms)
 * S2B = (m-1) x s^(m-2) Q + s^m G                           (2 terms, m >= 1)
 *
 * where the s^(m-2) terms vanish for m < 2, so no division by sin(theta)
 * occurs at any order.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"

#ifndef POTSYNTH_HAVE_VECEXT
static void direct_order_generic(const size_t nterm, const double * Wm, const size_t nn,
                                 const double * ab, const double cl, const int * col,
                                 const double * x, const double * t, const double * u,
                                 const double * um, const double q0, const double * e0,
                                 double * acc);
#endif

/*
potsynth_direct_init()
  Expand the functionals into terms and precompute the weight rows of the direct
method for each order

Inputs: w - workspace

Return: success or error

Notes:
1) For order m and term k, rows A (cos m phi) and B (sin m phi) of length
lmax-m+1 are stored at dW + doff[m] + 2k*(lmax-m+1); entries below the first
contributing degree are 0
*/

int
potsynth_direct_init(potsynth_workspace * w)
{
  const size_t L = w->lmax;
  const size_t L1 = L + 1;
  /* radial functions of the caller: each (functional, radial function) is summed on
     its own, with the coefficient sets of the function, and the functions are
     applied at the points; otherwise one sum per functional */
  const size_t nsetr = potsynth_nsetr(w);
  size_t m, k, q, i, total = 0;

  /* terms: each operator term of the workspace (functional-major, then part, then term
     of the operator) for each radial function of the caller */
  w->dnterm = w->nop * nsetr;

  w->doff = malloc(L1 * sizeof(size_t));
  w->tcol = malloc(w->dnterm * sizeof(int));
  w->tterm = malloc(w->dnterm * sizeof(const potsynth_opterm *));
  w->tfunc = malloc(w->dnterm * sizeof(size_t));
  if (w->doff == NULL || w->tcol == NULL || w->tterm == NULL || w->tfunc == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate direct method arrays", POTSYNTH_ENOMEM);
    }

  for (q = 0, k = 0; q < w->nop; ++q)
    {
      for (i = 0; i < nsetr; ++i, ++k)
        {
          w->tcol[k] = w->oterm[q]->col;
          w->tterm[k] = w->oterm[q];
          w->tfunc[k] = w->ofunc[q] * nsetr + i;
        }
    }

  for (m = 0; m <= L; ++m)
    {
      w->doff[m] = total;
      if (m <= w->mmax)
        total += 2 * w->dnterm * (L - m + 1);
    }

  w->dW = potsynth_aligned_calloc((total > 0 ? total : 1) * sizeof(double));
  if (w->dW == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate direct weights", POTSYNTH_ENOMEM);
    }

  for (m = 0; m <= w->mmax; ++m)
    {
      const size_t nn = L - m + 1;

      for (q = 0, k = 0; q < w->nop; ++q)
        {
          const size_t p = w->opart[q];

          for (i = 0; i < nsetr; ++i, ++k)
            {
              double * wa = w->dW + w->doff[m] + 2 * k * nn;

              potsynth_term_weights(w, p, w->osub[q], potsynth_part_set(w, p, i), m, NULL, wa, wa + nn);
            }
        }
    }

  return POTSYNTH_SUCCESS;
}

void
potsynth_direct_free(potsynth_workspace * w)
{
  if (w == NULL)
    return; /* as free(NULL) */

  free(w->doff);
  free(w->tcol);
  free(w->tterm);
  free(w->tfunc);
  potsynth_aligned_free(w->dW);
}

/* scratch space (doubles) per thread for potsynth_direct_block() */
size_t
potsynth_direct_scratch_size(const potsynth_workspace * w)
{
  return (2 * w->dnterm + w->nfunc * potsynth_nsetr(w)) * POTSYNTH_NB + w->nrad;
}

#ifdef POTSYNTH_HAVE_VECEXT

/* 4 doubles; aligned(8) permits unaligned access */
typedef double potsynth_d4 __attribute__((vector_size(32), aligned(8)));

/*
 * direct_order_NT(), direct_order_gNT()
 *   Sums over l for one order m, 4 points and NT terms, with all
 * accumulators in vector registers (about 3x faster than the generic version):
 *
 * acc[(2k)*NB + j]   = sum_l WA_k[l-m] u_j^l T_k(l,m)(x_j)
 * acc[(2k+1)*NB + j] = sum_l WB_k[l-m] u_j^l T_k(l,m)(x_j)
 *
 * where T_k is the scaled column Q, E or G selected by col[k]. The g variants
 * also run the recursion for G = -dQ/dx; the others never touch it.
 */
#define POTSYNTH_DIRECT_ORDER(NT, WITHG, NAME)                                      \
static void                                                                          \
NAME(const double * Wm, const size_t nn, const double * ab, const double cl,         \
     const int * col, potsynth_d4 x, potsynth_d4 t, potsynth_d4 u, potsynth_d4 un,   \
     potsynth_d4 q1, potsynth_d4 e1, double * acc)                                   \
{                                                                                    \
  const potsynth_d4 zero = { 0.0, 0.0, 0.0, 0.0 };                                   \
  potsynth_d4 A[NT], B[NT], q2 = zero, e2 = zero, g1 = zero, g2 = zero;            \
  potsynth_d4 qv, ev, gv = zero, rq, re, rg = zero;                                  \
  size_t k, c;                                                                       \
                                                                                     \
  for (c = 0; c < NT; ++c)                                                          \
    A[c] = B[c] = zero;                                                              \
                                                                                     \
  for (k = 0; k < nn; ++k)                                                           \
    {                                                                                \
      if (k == 0)                                                                    \
        {                                                                            \
          qv = q1;                                                                   \
          ev = e1;                                                                   \
          gv = g1;                                                                   \
        }                                                                            \
      else                                                                           \
        {                                                                            \
          const double a = (k == 1) ? cl : ab[2 * k];                                \
          const double b = (k == 1) ? 0.0 : ab[2 * k + 1];                           \
                                                                                     \
          qv = POTSYNTH_ALF_Q(a, b, x, q1, q2);                                      \
          ev = POTSYNTH_ALF_E(a, b, x, t, e1, q1, e2);                               \
          if (WITHG)                                                                 \
            {                                                                        \
              gv = POTSYNTH_ALF_G(a, b, x, g1, q1, g2);                              \
              g2 = g1;                                                               \
              g1 = gv;                                                               \
            }                                                                        \
          q2 = q1;                                                                   \
          e2 = e1;                                                                   \
          q1 = qv;                                                                   \
          e1 = ev;                                                                   \
        }                                                                            \
                                                                                     \
      rq = un * qv;                                                                  \
      re = un * ev;                                                                  \
      if (WITHG)                                                                     \
        rg = un * gv;                                                                \
      un *= u;                                                                       \
                                                                                     \
      for (c = 0; c < NT; ++c)                                                      \
        {                                                                            \
          const potsynth_d4 v = (col[c] == POTSYNTH_COL_Q) ? rq :                    \
                                (col[c] == POTSYNTH_COL_E) ? re : rg;                \
                                                                                     \
          A[c] += Wm[2 * c * nn + k] * v;                                            \
          B[c] += Wm[(2 * c + 1) * nn + k] * v;                                      \
        }                                                                            \
    }                                                                                \
                                                                                     \
  for (c = 0; c < NT; ++c)                                                          \
    {                                                                                \
      *(potsynth_d4 *) (acc + 2 * c * POTSYNTH_NB) = A[c];                           \
      *(potsynth_d4 *) (acc + (2 * c + 1) * POTSYNTH_NB) = B[c];                     \
    }                                                                                \
}

POTSYNTH_DIRECT_ORDER(1, 0, direct_order_1)
POTSYNTH_DIRECT_ORDER(2, 0, direct_order_2)
POTSYNTH_DIRECT_ORDER(3, 0, direct_order_3)
POTSYNTH_DIRECT_ORDER(4, 0, direct_order_4)
POTSYNTH_DIRECT_ORDER(5, 0, direct_order_5)
POTSYNTH_DIRECT_ORDER(6, 0, direct_order_6)
POTSYNTH_DIRECT_ORDER(1, 1, direct_order_g1)
POTSYNTH_DIRECT_ORDER(2, 1, direct_order_g2)
POTSYNTH_DIRECT_ORDER(3, 1, direct_order_g3)
POTSYNTH_DIRECT_ORDER(4, 1, direct_order_g4)
POTSYNTH_DIRECT_ORDER(5, 1, direct_order_g5)
POTSYNTH_DIRECT_ORDER(6, 1, direct_order_g6)

typedef void (*direct_order_fn)(const double *, const size_t, const double *, const double,
                                const int *, potsynth_d4, potsynth_d4, potsynth_d4, potsynth_d4,
                                potsynth_d4, potsynth_d4, double *);

#define POTSYNTH_DIRECT_NVEC         6 /* terms per kernel call; more terms are done in groups */

static const direct_order_fn direct_order_vec[2][POTSYNTH_DIRECT_NVEC + 1] =
{
  { NULL, direct_order_1, direct_order_2, direct_order_3, direct_order_4, direct_order_5,
    direct_order_6 },
  { NULL, direct_order_g1, direct_order_g2, direct_order_g3, direct_order_g4, direct_order_g5,
    direct_order_g6 }
};

#endif /* POTSYNTH_HAVE_VECEXT */

/* the points of a block, and what is carried from one order to the next */
typedef struct
{
  double x[POTSYNTH_NB];    /* cos(theta) */
  double s[POTSYNTH_NB];    /* sin(theta) */
  double s2[POTSYNTH_NB];   /* sin^2(theta) */
  double u[POTSYNTH_NB];    /* a/r; 1 with radial functions of the caller (no powers of a/r) */
  double ph[POTSYNTH_NB];   /* phi in [0, 2 pi) */
  double c1[POTSYNTH_NB];   /* cos(phi) */
  double s1[POTSYNTH_NB];   /* sin(phi) */
  /* of the current order m */
  double um[POTSYNTH_NB];   /* u^m */
  double cm[POTSYNTH_NB];   /* cos(m phi) */
  double sm[POTSYNTH_NB];   /* sin(m phi) */
  double pm[POTSYNTH_NB];   /* s^(m-1): mantissa */
  double pmp[POTSYNTH_NB];  /* s^(m-2): mantissa */
  int pe[POTSYNTH_NB];      /* exponent of s^(m-1) */
  int pep[POTSYNTH_NB];     /* exponent of s^(m-2) */
} direct_points;

/* the points of a block for order 0; a block of fewer than POTSYNTH_NB points is filled
 * with copies of its first point */
static void
direct_points_init(direct_points * P, const size_t nb, const double * r, const double * theta,
                   const double * phi, const potsynth_workspace * w)
{
  double * x = P->x, * s = P->s, * s2 = P->s2, * u = P->u, * um = P->um, * ph = P->ph;
  double * c1 = P->c1, * s1 = P->s1, * cm = P->cm, * sm = P->sm, * pm = P->pm, * pmp = P->pmp;
  int * pe = P->pe, * pep = P->pep;
  size_t j;

  for (j = 0; j < POTSYNTH_NB; ++j)
    {
      const size_t jj = (j < nb) ? j : 0;
      double p = fmod(phi[jj], 2.0 * M_PI);

      if (p < 0.0)
        p += 2.0 * M_PI;

      x[j] = cos(theta[jj]);
      s[j] = sin(theta[jj]);
      s2[j] = s[j] * s[j];
      u[j] = (w->nrad > 0) ? 1.0 : w->a / r[jj]; /* radial functions of the caller: no powers of a/r */
      um[j] = 1.0;
      ph[j] = p;
      c1[j] = cos(p);
      s1[j] = sin(p);
      cm[j] = 1.0;
      sm[j] = 0.0;
      pm[j] = 1.0;
      pe[j] = 0;
      pmp[j] = 1.0;
      pep[j] = 0;
    }
}

/*
direct_points_next()
  Carry cos/sin(m phi), s^(m-1) and u^m from order m - 1 to order m >= 1

Notes:
1) cos/sin(m phi) by rotation, recomputed exactly every 16 orders so that
rounding errors cannot accumulate

2) s^(m-1) is kept as mantissa and exponent, renormalized only near underflow
*/

static void
direct_points_next(direct_points * P, const size_t m)
{
  const double * s = P->s, * u = P->u, * ph = P->ph, * c1 = P->c1, * s1 = P->s1;
  double * um = P->um, * cm = P->cm, * sm = P->sm, * pm = P->pm, * pmp = P->pmp;
  int * pe = P->pe, * pep = P->pep;
  size_t j;

  for (j = 0; j < POTSYNTH_NB; ++j)
    {
      /* cos/sin(m phi) */
      if ((m & 15) == 0)
        {
          potsynth_sincos_m(m, ph[j], &cm[j], &sm[j]);
        }
      else
        {
          const double ct = cm[j] * c1[j] - sm[j] * s1[j];

          sm[j] = sm[j] * c1[j] + cm[j] * s1[j];
          cm[j] = ct;
        }

      /* s^(m-1), keeping s^(m-2) */
      if (m > 1)
        {
          pmp[j] = pm[j];
          pep[j] = pe[j];

          pm[j] *= s[j];
          if (fabs(pm[j]) < 0x1p-500 && pm[j] != 0.0)
            {
              int e;

              pm[j] = frexp(pm[j], &e);
              pe[j] += e;
            }
        }

      um[j] *= u[j];
    }
}

/*
direct_sums()
  Sums over l of all terms for one order at the points of a block:
acc[(2k)*NB + j] and acc[(2k+1)*NB + j], the parts of term k that multiply
cos(m phi) and sin(m phi) (kernels direct_order_xxx())
*/

static void
direct_sums(const size_t m, const direct_points * P, double * restrict acc, const potsynth_workspace * w)
{
  const size_t nterm = w->dnterm;
  const size_t nn = w->lmax - m + 1;
  const potsynth_alf_workspace * alf = w->alf_workspace_p;
  const double * Wm = w->dW + w->doff[m];
  const double * ab = alf->ab + 2 * potsynth_alf_idx(m, m, w->lmax);
  const double * x = P->x, * u = P->u, * um = P->um;
  const double * t = (m == 0) ? P->s : P->s2; /* derivative recursion factor */
  const double q0 = alf->qmm[m];
  double e0[POTSYNTH_NB];
  size_t j;

  /* E(m,m) = m x Q(m,m) */
  for (j = 0; j < POTSYNTH_NB; ++j)
    e0[j] = (double) m * x[j] * q0;

#ifdef POTSYNTH_HAVE_VECEXT
  {
    size_t h, q, k0;

    for (h = 0; h < POTSYNTH_NB; h += 4)
      {
        potsynth_d4 xv, tv, uv, unv, qv, ev;

        for (q = 0; q < 4; ++q)
          {
            xv[q] = x[h + q];
            tv[q] = t[h + q];
            uv[q] = u[h + q];
            unv[q] = um[h + q];
            qv[q] = q0;
            ev[q] = e0[h + q];
          }

        /* groups of up to NVEC terms, each with its own pass of the recursion */
        for (k0 = 0; k0 < nterm; k0 += POTSYNTH_DIRECT_NVEC)
          {
            const size_t nk = (nterm - k0 < POTSYNTH_DIRECT_NVEC) ? nterm - k0 : POTSYNTH_DIRECT_NVEC;
            int needG = 0;

            for (q = 0; q < nk; ++q)
              needG |= (w->tcol[k0 + q] == POTSYNTH_COL_G);

            (direct_order_vec[needG][nk])(Wm + 2 * k0 * nn, nn, ab, alf->cl[m], w->tcol + k0,
                                          xv, tv, uv, unv, qv, ev,
                                          acc + 2 * k0 * POTSYNTH_NB + h);
          }
      }
  }
#else
  direct_order_generic(nterm, Wm, nn, ab, alf->cl[m], w->tcol, x, t, u, um, q0, e0, acc);
#endif
}

/*
direct_apply()
  Add the terms of one order to the functionals: each sum times cos/sin(m phi)
and its powers x^xpow s^(m - sdef)

Inputs: acc - sums of direct_sums()
        res - (input/output) functionals, res[(c*nsetr + i)*NB + j]
*/

/* a*b + c with one rounding where the hardware has fused multiply-add, as ALF_FMA in
 * alf.c; without it (and with MSVC) a*b + c, which no compiler then fuses */
#if defined(POTSYNTH_HAVE_FMA) && !defined(_MSC_VER)
#define DIRECT_FMA(a, b, c) fma((a), (b), (c))
#else
#define DIRECT_FMA(a, b, c) ((a) * (b) + (c))
#endif

static void
direct_apply(const size_t m, const direct_points * P, const double * acc, double * restrict res,
             const potsynth_workspace * w)
{
  const size_t nterm = w->dnterm;
  const int scale = w->alf_workspace_p->scale[m];
  const double * x = P->x, * s = P->s, * cm = P->cm, * sm = P->sm, * pm = P->pm, * pmp = P->pmp;
  const int * pe = P->pe, * pep = P->pep;
  size_t j, k;

  for (k = 0; k < nterm; ++k)
    {
      const potsynth_opterm * ot = w->tterm[k]; /* the sum times x^xpow s^(m - sdef) */
      const double * aa = acc + 2 * k * POTSYNTH_NB;
      const double * bb = aa + POTSYNTH_NB;
      double * rr = res + w->tfunc[k] * POTSYNTH_NB;

      /* s^(m-2) terms have zero weights for m < 2 */
      if (m < 2 && ot->sdef == 2)
        continue;

      /* The multiply-adds are written as DIRECT_FMA(). A compiler may vectorize this loop for
       * some terms and not for others (with AVX-512, by the run-time check that rr does
       * not overlap aa and bb), and it would otherwise fuse them differently in the two
       * versions: a functional's value would then depend on the other functionals of the
       * model */
      for (j = 0; j < POTSYNTH_NB; ++j)
        {
          const double v = DIRECT_FMA(aa[j], cm[j], bb[j] * sm[j]);

          if (m == 0)
            {
              rr[j] = ot->xpow ? DIRECT_FMA(v, x[j], rr[j]) : rr[j] + v;
            }
          else
            {
              /* s^(m-1) and s^(m-2) are carried as mantissa and exponent (pm, pmp) */
              double mant = (ot->sdef == 2) ? pmp[j] : (ot->sdef == 1) ? pm[j] : pm[j] * s[j];
              const int expo = ((ot->sdef == 2) ? pep[j] : pe[j]) + scale;

              if (ot->xpow)
                mant *= x[j];

              rr[j] = (expo == 0) ? DIRECT_FMA(v, mant, rr[j]) : rr[j] + ldexp(v * mant, expo);
            }
        }
    }
}

/*
direct_values()
  The values at the points from the sums of all orders: times the radial
functions of the caller, or the power of a/r of each functional

Return: success, or POTSYNTH_EDOM if the radial functions of the caller failed
        at a point (its outputs are then NaN)
*/

static int
direct_values(const size_t nb, const double * r, const direct_points * P, double * res,
              const size_t ldo, double * out, const potsynth_workspace * w)
{
  const size_t nfunc = w->nfunc;
  const size_t nsetr = potsynth_nsetr(w);
  const double * u = P->u;
  size_t j, c;

  if (w->nrad > 0)
    {
      /* radial functions of the caller at each point (validated before; a later
       * failure of the caller's function gives NaN and an error) */
      double * f = res + nfunc * nsetr * POTSYNTH_NB;
      int status = POTSYNTH_SUCCESS;

      for (j = 0; j < nb; ++j)
        {
          size_t first, cnt, i;

          if (potsynth_radial_eval(w, r[j], &first, &cnt, f) != POTSYNTH_SUCCESS)
            {
              for (c = 0; c < nfunc; ++c)
                out[c * ldo + j] = NAN;
              status = POTSYNTH_EDOM;
              continue;
            }

          for (c = 0; c < nfunc; ++c)
            {
              double sum = 0.0;

              for (i = 0; i < cnt; ++i)
                sum += f[i] * res[(c * nsetr + first + i) * POTSYNTH_NB + j];

              out[c * ldo + j] = sum;
            }
        }

      return status;
    }

  for (c = 0; c < nfunc; ++c)
    {
      const int rp = w->rpow[c];

      for (j = 0; j < nb; ++j)
        {
          double f = 1.0;
          int i;

          for (i = 0; i < rp; ++i)
            f *= u[j];
          for (i = 0; i > rp; --i)
            f /= u[j];

          out[c * ldo + j] = res[c * POTSYNTH_NB + j] * f;
        }
    }

  return POTSYNTH_SUCCESS;
}

/*
potsynth_direct_block()
  Evaluate all functionals at a block of up to POTSYNTH_NB points

Inputs: nb      - number of points (<= POTSYNTH_NB)
        r       - radius, length nb
        theta   - colatitude (radians), length nb
        phi     - longitude (radians), length nb
        ldo     - leading dimension of out
        out     - (output) out[c*ldo + j]
        scratch - scratch space, length potsynth_direct_scratch_size()
        w       - workspace

Return: success, or POTSYNTH_EDOM if the radial functions of the caller failed
        at a point (its outputs are then NaN)

Notes:
1) The diagonal scaling, s^(m-1), u^m and cos/sin(m phi) are carried across
orders (direct_points_next())
*/

int
potsynth_direct_block(const size_t nb, const double * r, const double * theta, const double * phi,
                      const size_t ldo, double * out, double * scratch, const potsynth_workspace * w)
{
  double * restrict acc = scratch;                              /* 2*nterm*NB */
  double * restrict res = acc + 2 * w->dnterm * POTSYNTH_NB;    /* nfunc*nsetr*NB */
  direct_points P;
  size_t m;

  direct_points_init(&P, nb, r, theta, phi, w);
  memset(res, 0, w->nfunc * potsynth_nsetr(w) * POTSYNTH_NB * sizeof(double));

  for (m = 0; m <= w->mmax; ++m)
    {
      if (m > 0)
        direct_points_next(&P, m);

      direct_sums(m, &P, acc, w);
      direct_apply(m, &P, acc, res, w);
    }

  return direct_values(nb, r, &P, res, ldo, out, w);
}

#ifndef POTSYNTH_HAVE_VECEXT

/*
direct_order_generic()
  Sums over l for one order m (as direct_order_NT()), any number of
terms, accumulators in memory

Inputs: nterm - number of terms
        Wm    - weight rows of order m
        nn    - lmax - m + 1
        ab    - recurrence factors of column m
        cl    - c_m
        col   - column of each term (POTSYNTH_COL_xxx)
        x     - cos(theta), length POTSYNTH_NB
        t     - s (m = 0) or s^2, length POTSYNTH_NB
        u     - a/r, length POTSYNTH_NB
        um    - u^m, length POTSYNTH_NB
        q0    - Q(m,m)
        e0    - E(m,m), length POTSYNTH_NB
        acc   - (output) sums, length 2*nterm*POTSYNTH_NB
*/

static void
direct_order_generic(const size_t nterm, const double * Wm, const size_t nn,
                     const double * ab, const double cl, const int * col,
                     const double * x, const double * t, const double * u,
                     const double * um, const double q0, const double * e0,
                     double * restrict acc)
{
  double q1[POTSYNTH_NB], q2[POTSYNTH_NB], e1[POTSYNTH_NB], e2[POTSYNTH_NB];
  double g1[POTSYNTH_NB], g2[POTSYNTH_NB], un[POTSYNTH_NB];
  size_t j, k, c;

  memset(acc, 0, 2 * nterm * POTSYNTH_NB * sizeof(double));

  for (j = 0; j < POTSYNTH_NB; ++j)
    {
      q1[j] = q0;
      e1[j] = e0[j];
      g1[j] = 0.0;
      q2[j] = 0.0;
      e2[j] = 0.0;
      g2[j] = 0.0;
      un[j] = um[j];
    }

  for (k = 0; k < nn; ++k)
    {
      double qv[POTSYNTH_NB], ev[POTSYNTH_NB], gv[POTSYNTH_NB];
      double rq[POTSYNTH_NB], re[POTSYNTH_NB], rg[POTSYNTH_NB];

      if (k == 0)
        {
          for (j = 0; j < POTSYNTH_NB; ++j)
            {
              qv[j] = q1[j];
              ev[j] = e1[j];
              gv[j] = g1[j];
            }
        }
      else
        {
          const double a = (k == 1) ? cl : ab[2 * k];
          const double b = (k == 1) ? 0.0 : ab[2 * k + 1];

          for (j = 0; j < POTSYNTH_NB; ++j)
            {
              qv[j] = POTSYNTH_ALF_Q(a, b, x[j], q1[j], q2[j]);
              ev[j] = POTSYNTH_ALF_E(a, b, x[j], t[j], e1[j], q1[j], e2[j]);
              gv[j] = POTSYNTH_ALF_G(a, b, x[j], g1[j], q1[j], g2[j]);
              q2[j] = q1[j];
              e2[j] = e1[j];
              g2[j] = g1[j];
              q1[j] = qv[j];
              e1[j] = ev[j];
              g1[j] = gv[j];
            }
        }

      for (j = 0; j < POTSYNTH_NB; ++j)
        {
          rq[j] = un[j] * qv[j];
          re[j] = un[j] * ev[j];
          rg[j] = un[j] * gv[j];
          un[j] *= u[j];
        }

      for (c = 0; c < nterm; ++c)
        {
          const double wa = Wm[2 * c * nn + k];
          const double wb = Wm[(2 * c + 1) * nn + k];
          const double * restrict v = (col[c] == POTSYNTH_COL_Q) ? rq :
                                      (col[c] == POTSYNTH_COL_E) ? re : rg;
          double * restrict aa = acc + 2 * c * POTSYNTH_NB;
          double * restrict bb = aa + POTSYNTH_NB;

          for (j = 0; j < POTSYNTH_NB; ++j)
            {
              aa[j] += wa * v[j];
              bb[j] += wb * v[j];
            }
        }
    }
}

#endif /* !POTSYNTH_HAVE_VECEXT */
