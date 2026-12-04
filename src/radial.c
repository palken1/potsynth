/*
 * radial.c
 *
 * Optimal radial basis (step 1 of the fast method)
 *
 * The radial factors u^(l+rpow), u = a/r, l = lmin..lmax, are sampled at K+1
 * Chebyshev-Lobatto points of [u0, u1], weighted by the size of their
 * contribution to the field, and compressed with an SVD into rho functions
 * b_i(u), stored as Chebyshev series:
 *
 * u^(l+rpow_c) ~ \sum_{i=0}^{rho-1} beta_{c,i,l} b_i(u)
 *
 * The set-up is done in double-double arithmetic (potsynth_dd.h) and its results
 * are rounded to double once. The truncation error of every rank is then known
 * far below the rounding of a double, and the rounding of the stored numbers is
 * bounded apart from it:
 *
 * 1. The degree K depends on the functions and the shell, not on the tolerance.
 *    The Chebyshev coefficients of (u/u1)^n follow from a three-term recurrence
 *    with positive terms, and K is the smallest degree at which the bound of the
 *    interpolation error of every functional is below half a unit in the last
 *    place of the bound of its samples (radial_degree()).
 * 2. Functions with the same exponent n = l + rpow are multiples of one function
 *    and are merged into one row (weight: root sum of squares), which leaves the
 *    singular vectors as they are.
 * 3. Householder QR of the N x (K+1) matrix of weighted samples and one-sided
 *    Jacobi on its triangular factor, in double-double (radial_basis()).
 * 4. For every rank r the bound of the paper, largest over the shell and relative
 *    to the size of each functional, is a_r = T_r + I + R_r: truncation (summed
 *    from the omitted terms, so without cancellation), interpolation, and the
 *    rounding of the stored numbers (radial_bounds()). rho is the smallest r with
 *    a_r <= tol; where no rank reaches tol the rule stops at the floor of a_r and
 *    the bound stays above tol (radial_select()).
 *
 * Since a_r does not depend on the tolerance, rho cannot decrease when the
 * tolerance does. No step compares a rounding residue with a threshold.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#include "potsynth_internal.h"
#include "potsynth_dd.h"

/* a rank is added only while the truncation part of its bound is above this fraction of
 * the part that does not fall with the rank (interpolation and rounding): the bound at the
 * floor is then within 10% of that part (radial_select()) */
#define RADIAL_FLOOR_MARGIN 0.1

/* temporary arrays of the radial set-up */
typedef struct
{
  size_t nmin, nmax;    /* smallest and largest exponent n = l + rpow */
  size_t N;             /* number of exponents */
  size_t K;             /* Chebyshev degree */
  size_t P;             /* K + 1: number of nodes, and of functions of the full basis */
  double * ik;          /* interpolation bound of each functional (not yet relative), length nfunc */
  double * cheb;        /* Chebyshev coefficients cheb[i*P + k] of function i */
  double * beta;        /* beta[i*N + n - nmin]: coefficient of u^n on function i */
  double * tb;          /* truncation bound T_r, r = 0..P functions kept */
  double * rb;          /* rounding bound R_r, r = 0..P */
  double ikmax;         /* interpolation bound I */
} radial_state_t;

static void radial_state_free(radial_state_t * state);
static int radial_repeat(const size_t c, const size_t L1, const int * rpow, const double * wn);
static int radial_degree(const double uc, const double ud, const double u1, const size_t lmin,
                         const size_t lmax, const size_t nfunc, const int * rpow, const double * wn,
                         radial_state_t * state);
static int radial_basis(const double uc, const double ud, const double u1, const size_t lmin,
                        const size_t lmax, const size_t nfunc, const int * rpow, const double * wn,
                        radial_state_t * state);
static int radial_bounds(const double uc, const double ud, const size_t lmin, const size_t lmax,
                         const size_t nfunc, const int * rpow, const double * wn, radial_state_t * state);
static int radial_select(const double tol, const radial_state_t * state, size_t * rho, size_t * ncheb,
                         double * err);

/*
potsynth_radial_alloc()
  Compute the optimal radial basis for a set of functionals: the smallest
number of functions whose bound of the radial error (radial_bounds()) is within
tol, and the number of Chebyshev terms that keeps it there (radial_select())

Inputs: u0    - a / rmax
        u1    - a / rmin
        lmin  - minimum SH degree
        lmax  - maximum SH degree
        nfunc - number of functionals
        rpow  - radial power offset of each functional, length nfunc
        wn    - weights wn[c*(lmax+1) + l]: size of the contribution of degree l
                to functional c (0 = absent)
        tol   - tolerance of the bound of the radial error, relative to the
                largest rms over a sphere of the shell of each functional

Return: pointer to workspace; its err is the bound of the basis returned

Notes:
1) If rmin = rmax (to rounding), or all functions are constant, a single
constant basis function b_0 = 1 is used

2) If no rank reaches tol the basis is returned at the floor of the bound, with
err above tol: not an error here (potsynth_alloc() reports it, setup.c)

3) rho does not decrease as tol does. tests/test_rule.c checks that, and that
rho and ncheb are the same for inputs that differ in the last place
*/

potsynth_radial_workspace *
potsynth_radial_alloc(const double u0, const double u1, const size_t lmin, const size_t lmax,
                      const size_t nfunc, const int * rpow, const double * wn, const double tol)
{
  const size_t L1 = lmax + 1;
  int maxpow = rpow[0], minpow = rpow[0];
  potsynth_radial_workspace * w;
  radial_state_t state;
  size_t c, l;
  int status;

  for (c = 1; c < nfunc; ++c)
    {
      maxpow = (rpow[c] > maxpow) ? rpow[c] : maxpow;
      minpow = (rpow[c] < minpow) ? rpow[c] : minpow;
    }

  if ((long) lmin + minpow < 0)
    {
      POTSYNTH_ERROR_NULL ("negative powers of a/r are not supported", POTSYNTH_EINVAL);
    }
  else if (!isfinite(pow(u1, (double) lmax + maxpow)))
    {
      POTSYNTH_ERROR_NULL ("(a/r)^lmax overflows: rmin is too small", POTSYNTH_EINVAL);
    }

  w = calloc(1, sizeof(potsynth_radial_workspace));
  if (w == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate radial workspace", POTSYNTH_ENOMEM);
    }

  w->uc = 0.5 * (u0 + u1);
  w->ud = 0.5 * (u1 - u0);

  /* thin shell, or constant functions: a single radial function b_0 = 1 */
  if (!(w->ud > 1.0e-15 * w->uc) || (long) lmax + maxpow == 0)
    {
      w->rho = 1;
      w->ncheb = 1;
      w->ud = 0.0;
      w->err = 0.0;
      w->basis = potsynth_aligned_alloc(sizeof(double));
      w->beta = potsynth_aligned_calloc(nfunc * L1 * sizeof(double));
      if (!w->basis || !w->beta)
        {
          potsynth_radial_free(w);
          POTSYNTH_ERROR_NULL ("unable to allocate radial basis", POTSYNTH_ENOMEM);
        }

      w->basis[0] = 1.0;
      for (c = 0; c < nfunc; ++c)
        {
          for (l = lmin; l <= lmax; ++l)
            w->beta[c * L1 + l] = pow(w->uc, (double) l + rpow[c]);
        }


      return w;
    }

  memset(&state, 0, sizeof(state));
  state.nmin = (size_t) ((long) lmin + minpow);
  state.nmax = (size_t) ((long) lmax + maxpow);
  state.N = state.nmax - state.nmin + 1;

  status = radial_degree(w->uc, w->ud, u1, lmin, lmax, nfunc, rpow, wn, &state);
  if (status == POTSYNTH_SUCCESS)
    status = radial_basis(w->uc, w->ud, u1, lmin, lmax, nfunc, rpow, wn, &state);
  if (status == POTSYNTH_SUCCESS)
    status = radial_bounds(w->uc, w->ud, lmin, lmax, nfunc, rpow, wn, &state);
  if (status == POTSYNTH_SUCCESS)
    status = radial_select(tol, &state, &(w->rho), &(w->ncheb), &(w->err));
  if (status == POTSYNTH_SUCCESS)
    {
      w->basis = potsynth_aligned_alloc(w->rho * w->ncheb * sizeof(double));
      w->beta = potsynth_aligned_calloc(nfunc * w->rho * L1 * sizeof(double));
      if (!w->basis || !w->beta)
        status = POTSYNTH_ENOMEM;
    }
  if (status == POTSYNTH_SUCCESS)
    {
      size_t i;

      for (i = 0; i < w->rho; ++i)
        {
          memcpy(w->basis + i * w->ncheb, state.cheb + i * state.P, w->ncheb * sizeof(double));
          for (c = 0; c < nfunc; ++c)
            {
              for (l = lmin; l <= lmax; ++l)
                w->beta[(c * w->rho + i) * L1 + l] =
                  state.beta[i * state.N + (size_t) ((long) l + rpow[c]) - state.nmin];
            }
        }
    }
  radial_state_free(&state);

  if (status)
    {
      potsynth_radial_free(w);
      POTSYNTH_ERROR_NULL ("unable to allocate the radial basis", POTSYNTH_ENOMEM);
    }

  return w;
}

/*
potsynth_radial_alloc_caller()
  Radial workspace of a model with radial functions of the caller: nrad
functions that are evaluated by the caller's function at each point, so that
there is nothing to expand: all coefficients beta are 1

Inputs: nrad  - number of radial functions
        lmax  - maximum degree
        nfunc - number of functionals

Return: pointer to workspace, or NULL on error

Notes:
1) basis is 1 for each function (one Chebyshev term), which is only used to
rank the nodes of the window check
*/

potsynth_radial_workspace *
potsynth_radial_alloc_caller(const size_t nrad, const size_t lmax, const size_t nfunc)
{
  const size_t nbeta = nfunc * nrad * (lmax + 1);
  potsynth_radial_workspace * w;
  size_t i;

  w = calloc(1, sizeof(potsynth_radial_workspace));
  if (w == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate radial workspace", POTSYNTH_ENOMEM);
    }

  w->err = -1.0; /* the caller's functions are used as given */
  w->uc = 1.0;
  w->ud = 0.0;
  w->rho = nrad;
  w->ncheb = 1;
  w->basis = potsynth_aligned_calloc(nrad * sizeof(double));
  w->beta = potsynth_aligned_calloc(nbeta * sizeof(double));
  if (w->basis == NULL || w->beta == NULL)
    {
      potsynth_radial_free(w);
      POTSYNTH_ERROR_NULL ("unable to allocate radial workspace", POTSYNTH_ENOMEM);
    }

  for (i = 0; i < nrad; ++i)
    w->basis[i] = 1.0;

  for (i = 0; i < nbeta; ++i)
    w->beta[i] = 1.0;

  return w;
}

void
potsynth_radial_free(potsynth_radial_workspace * w)
{
  if (w == NULL)
    return; /* as free(NULL) */

  if (w->basis)
    potsynth_aligned_free(w->basis);

  if (w->beta)
    potsynth_aligned_free(w->beta);

  free(w);
}

/*
potsynth_svd_jacobi()
  One-sided Jacobi SVD of an n-by-p matrix

Inputs: n  - number of rows
        p  - number of columns
        X  - on input, matrix (column-major); on output, U*S (orthogonal columns)
        V  - (output) right singular vectors, p-by-p column-major
        sv - (output) singular values, length p, in decreasing order

Return: success or error

Notes:
1) Columns below (eps ||X||_F)^2 are rounding noise and are not rotated
against each other (they would never satisfy the relative convergence test)
*/

int
potsynth_svd_jacobi(const size_t n, const size_t p, double * X, double * V, double * sv)
{
  const double tol = DBL_EPSILON * sqrt((double) n);
  double fro2 = 0.0, tiny;
  size_t i, j, k, sweep;

  for (i = 0; i < n * p; ++i)
    fro2 += X[i] * X[i];
  tiny = fro2 * DBL_EPSILON * DBL_EPSILON;

  for (i = 0; i < p * p; ++i)
    V[i] = 0.0;
  for (i = 0; i < p; ++i)
    V[i * p + i] = 1.0;

  for (sweep = 0; sweep < 100; ++sweep)
    {
      int rotated = 0;

      for (i = 0; i + 1 < p; ++i)
        {
          for (j = i + 1; j < p; ++j)
            {
              double * xi = X + i * n;
              double * xj = X + j * n;
              double * vi = V + i * p;
              double * vj = V + j * p;
              double alpha = 0.0, beta = 0.0, gamma = 0.0;
              double zeta, t, c, s;

              for (k = 0; k < n; ++k)
                {
                  alpha += xi[k] * xi[k];
                  beta += xj[k] * xj[k];
                  gamma += xi[k] * xj[k];
                }

              if (alpha <= tiny || beta <= tiny || fabs(gamma) <= tol * sqrt(alpha * beta))
                continue;

              rotated = 1;
              zeta = (beta - alpha) / (2.0 * gamma);
              t = ((zeta >= 0.0) ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1.0 + zeta * zeta));
              c = 1.0 / sqrt(1.0 + t * t);
              s = c * t;

              for (k = 0; k < n; ++k)
                {
                  const double xik = xi[k], xjk = xj[k];

                  xi[k] = c * xik - s * xjk;
                  xj[k] = s * xik + c * xjk;
                }

              for (k = 0; k < p; ++k)
                {
                  const double vik = vi[k], vjk = vj[k];

                  vi[k] = c * vik - s * vjk;
                  vj[k] = s * vik + c * vjk;
                }
            }
        }

      if (!rotated)
        break;
    }

  for (i = 0; i < p; ++i)
    {
      double sum = 0.0;

      for (k = 0; k < n; ++k)
        sum += X[i * n + k] * X[i * n + k];

      sv[i] = sqrt(sum);
    }

  /* selection sort into decreasing order (p is small) */
  for (i = 0; i < p; ++i)
    {
      size_t imax = i;

      for (j = i + 1; j < p; ++j)
        {
          if (sv[j] > sv[imax])
            imax = j;
        }

      if (imax != i)
        {
          double tmp = sv[i];

          sv[i] = sv[imax];
          sv[imax] = tmp;

          for (k = 0; k < n; ++k)
            {
              tmp = X[i * n + k];
              X[i * n + k] = X[imax * n + k];
              X[imax * n + k] = tmp;
            }

          for (k = 0; k < p; ++k)
            {
              tmp = V[i * p + k];
              V[i * p + k] = V[imax * p + k];
              V[imax * p + k] = tmp;
            }
        }
    }

  if (sweep == 100)
    {
      POTSYNTH_ERROR ("Jacobi SVD did not converge", POTSYNTH_EINVAL);
    }

  return POTSYNTH_SUCCESS;
}


static void
radial_state_free(radial_state_t * state)
{
  free(state->ik);
  free(state->cheb);
  free(state->beta);
  free(state->tb);
  free(state->rb);
}

/* 1 if functional c has the radial power and the weights of an earlier functional */
static int
radial_repeat(const size_t c, const size_t L1, const int * rpow, const double * wn)
{
  size_t c2;

  for (c2 = 0; c2 < c; ++c2)
    {
      if (rpow[c2] == rpow[c] && memcmp(wn + c2 * L1, wn + c * L1, L1 * sizeof(double)) == 0)
        return 1;
    }

  return 0;
}

/*
radial_degree()
  Chebyshev degree K of the set-up, from the functions and the shell

  (u/u1)^n = sum_k a_k^(n) T_k(t), u = uc + ud t, has coefficients a_k^(n) >= 0
that follow from those of n - 1 by multiplication with (uc + ud t) / u1. The
interpolant of degree K at the Chebyshev-Lobatto points is then in error by at
most twice the tail sum_{k>K} a_k^(n), and the interpolation error of
functional c, summed over the degrees as the bound of the rank is, by

  I_c(K) = 2 sum_l sqrt(2l+1) wn_{c,l} u1^(l+rpow_c) sum_{k>K} a_k^(l+rpow_c)

K is the smallest degree at which I_c(K) / 2 is below half a unit in the last
place of sum_l sqrt(2l+1) wn_{c,l} u1^(l+rpow_c) for every c: finer sampling
cannot be told from the rounding of the samples

Inputs: uc, ud - centre and half width of [u0, u1]
        u1     - a / rmin
        lmin   - minimum SH degree
        lmax   - maximum SH degree
        nfunc  - number of functionals
        rpow   - radial power offset of each functional
        wn     - weights wn[c*(lmax+1) + l]
        state  - (input) nmin, nmax
                 (output) K, P, ik
*/

static int
radial_degree(const double uc, const double ud, const double u1, const size_t lmin,
              const size_t lmax, const size_t nfunc, const int * rpow, const double * wn,
              radial_state_t * state)
{
  const size_t L1 = lmax + 1, nmax = state->nmax, ld = nmax + 2;
  const double A = uc / u1, D = ud / u1;
  /* the sums are scaled by u1^(-nmax) if u1 > 1, so that no term is above 1 */
  const double scale = (u1 > 1.0) ? pow(u1, (double) nmax) : 1.0;
  double * S = calloc(nfunc * ld, sizeof(double));     /* S[c*ld + k] = I_c(k) / 2, scaled */
  double * tot = calloc(nfunc, sizeof(double));
  double * a = calloc(nmax + 3, sizeof(double));
  double * b = calloc(nmax + 3, sizeof(double));
  double * tail = calloc(nmax + 3, sizeof(double));
  double u1n = 1.0 / scale;
  size_t kmax = 0, c, k, n, K;

  state->ik = calloc(nfunc, sizeof(double));
  if (!S || !tot || !a || !b || !tail || !state->ik)
    {
      free(S);
      free(tot);
      free(a);
      free(b);
      free(tail);
      return POTSYNTH_ENOMEM;
    }

  a[0] = 1.0;
  for (n = 0; n <= nmax; ++n)
    {
      /* tail[k] = sum of the coefficients of (u/u1)^n beyond k */
      tail[kmax] = 0.0;
      for (k = kmax; k > 0; --k)
        tail[k - 1] = tail[k] + a[k];

      for (c = 0; c < nfunc; ++c)
        {
          const long l = (long) n - rpow[c];
          double om;

          if (l < (long) lmin || l > (long) lmax || radial_repeat(c, L1, rpow, wn))
            continue;

          om = sqrt(2.0 * (double) l + 1.0) * wn[c * L1 + (size_t) l] * u1n;
          tot[c] += om;
          for (k = 0; k < kmax; ++k)
            S[c * ld + k] += om * tail[k];
        }

      /* coefficients of (u/u1)^(n+1): multiply by A + D t */
      b[0] = A * a[0] + 0.5 * D * a[1];
      b[1] = A * a[1] + D * (a[0] + 0.5 * a[2]);
      for (k = 2; k <= kmax + 1; ++k)
        b[k] = A * a[k] + 0.5 * D * (a[k - 1] + a[k + 1]);
      ++kmax;
      while (kmax > 0 && b[kmax] < 1.0e-290)
        b[kmax--] = 0.0;
      memcpy(a, b, (nmax + 3) * sizeof(double));
      u1n *= u1;
    }

  /* a polynomial of degree nmax is interpolated exactly */
  K = nmax;
  for (k = nmax; k-- > 1; )
    {
      int ok = 1;

      for (c = 0; c < nfunc; ++c)
        {
          if (S[c * ld + k] > 0.5 * DBL_EPSILON * tot[c])
            ok = 0;
        }

      if (!ok)
        break;
      K = k;
    }

  for (c = 0; c < nfunc; ++c)
    state->ik[c] = 2.0 * scale * S[c * ld + K];
  state->K = K;
  state->P = K + 1;

  free(S);
  free(tot);
  free(a);
  free(b);
  free(tail);

  return POTSYNTH_SUCCESS;
}

/*
radial_basis()
  The full basis of K + 1 functions and its coefficients, computed in
double-double arithmetic and rounded to double

  X_{n,j} = g_n s_j u_j^n at the nodes u_j = uc + ud cos(pi j / K), with the
Lobatto weights s_j^2 (1/2 at the two ends) and g_n the root sum of squares over
the radial powers p of the largest weight of u^n among the functionals of power
p. With X = U S V^T, b_i(u_j) = V_{ji} / s_j and beta_{i,n} = sum_j s_j V_{ji} u_j^n,
which interpolate u^n exactly at the nodes when all K + 1 functions are kept.
The functions are in order of decreasing singular value, with b_i(u1) >= 0.

Inputs: uc, ud - centre and half width of [u0, u1]
        u1     - a / rmin
        lmin   - minimum SH degree
        lmax   - maximum SH degree
        nfunc  - number of functionals
        rpow   - radial power offset of each functional
        wn     - weights wn[c*(lmax+1) + l]
        state  - (input) nmin, nmax, N, K, P
                 (output) cheb, beta
*/

static int
radial_basis(const double uc, const double ud, const double u1, const size_t lmin,
             const size_t lmax, const size_t nfunc, const int * rpow, const double * wn,
             radial_state_t * state)
{
  const size_t L1 = lmax + 1, N = state->N, K = state->K, P = state->P, nmin = state->nmin;
  double * g = calloc(N, sizeof(double));
  double * sv = malloc(P * sizeof(double));
  dd * tj = malloc(P * sizeof(dd)), * uj = malloc(P * sizeof(dd)), * sq = malloc(P * sizeof(dd));
  dd * X = malloc(N * P * sizeof(dd)), * R = calloc(P * P, sizeof(dd)), * V = calloc(P * P, sizeof(dd));
  dd * Vs = malloc(P * P * sizeof(dd)), * pw = malloc(P * sizeof(dd)), * f = malloc(P * sizeof(dd));
  int status = POTSYNTH_SUCCESS;
  size_t c, c2, i, j, k, l, n;

  state->cheb = malloc(P * P * sizeof(double));
  state->beta = malloc(P * N * sizeof(double));
  if (!g || !sv || !tj || !uj || !sq || !X || !R || !V || !Vs || !pw || !f || !state->cheb || !state->beta)
    {
      status = POTSYNTH_ENOMEM;
      goto done;
    }

  /* row weights g_n */
  for (c = 0; c < nfunc; ++c)
    {
      int first = 1;

      for (c2 = 0; c2 < c; ++c2)
        {
          if (rpow[c2] == rpow[c])
            first = 0;
        }
      if (!first)
        continue;

      for (l = lmin; l <= lmax; ++l)
        {
          double wmax = 0.0;

          for (c2 = c; c2 < nfunc; ++c2)
            {
              if (rpow[c2] == rpow[c])
                wmax = fmax(wmax, wn[c2 * L1 + l]);
            }
          g[(size_t) ((long) l + rpow[c]) - nmin] += wmax * wmax;
        }
    }

  /* g_n u1^n over its largest value: with u_j / u1 in place of u_j no sample is above 1 */
  {
    double lgmax = -HUGE_VAL;

    for (i = 0; i < N; ++i)
      {
        g[i] = sqrt(g[i]);
        if (g[i] > 0.0)
          lgmax = fmax(lgmax, log(g[i]) + (double) (nmin + i) * log(u1));
      }
    for (i = 0; i < N; ++i)
      g[i] = (g[i] > 0.0) ? exp(log(g[i]) + (double) (nmin + i) * log(u1) - lgmax) : 0.0;
  }

  /* nodes and weighted samples X[j*N + i] */
  for (j = 0; j < P; ++j)
    {
      dd vj, p;

      tj[j] = dd_cospi(j, K);
      uj[j] = dd_add(dd_set(uc), dd_mul_d(tj[j], ud));
      sq[j] = (j == 0 || j == K) ? dd_sqrt(dd_set(0.5)) : dd_set(1.0);
      vj = dd_div(uj[j], dd_set(u1));
      p = dd_mul(dd_powi(vj, nmin), sq[j]);
      for (i = 0; i < N; ++i)
        {
          X[j * N + i] = dd_mul_d(p, g[i]);
          p = dd_mul(p, vj);
        }
    }

  /* Householder QR: R[j*P + k], k <= j (fewer rows than columns: the rows themselves) */
  if (N < P)
    {
      for (j = 0; j < P; ++j)
        for (i = 0; i < N; ++i)
          R[j * P + i] = X[j * N + i];
    }
  for (k = 0; k < P && N >= P; ++k)
    {
      dd * xk = X + k * N, nrm2 = dd_set(0.0), alpha, vtv;

      for (i = k; i < N; ++i)
        nrm2 = dd_add(nrm2, dd_mul(xk[i], xk[i]));
      if (!(nrm2.h > 0.0))
        {
          /* nothing to reflect: row k of R is row k of X as it is */
          for (j = k + 1; j < P; ++j)
            R[j * P + k] = X[j * N + k];
          continue;
        }

      alpha = dd_sqrt(nrm2);
      if (xk[k].h > 0.0)
        alpha = dd_neg(alpha);
      vtv = dd_mul_d(dd_sub(nrm2, dd_mul(alpha, xk[k])), 2.0);
      xk[k] = dd_sub(xk[k], alpha);
      R[k * P + k] = alpha;

      for (j = k + 1; j < P; ++j)
        {
          dd * xj = X + j * N, s = dd_set(0.0), fac;

          for (i = k; i < N; ++i)
            s = dd_add(s, dd_mul(xk[i], xj[i]));
          fac = dd_neg(dd_div(dd_mul_d(s, 2.0), vtv));
          for (i = k; i < N; ++i)
            xj[i] = dd_add(xj[i], dd_mul(fac, xk[i]));
          R[j * P + k] = xj[k];
        }
    }

  /* one-sided Jacobi on R: R V = U diag(sv) */
  {
    double scale2 = 0.0;
    size_t sweep, p, q;

    for (j = 0; j < P; ++j)
      {
        double s2 = 0.0;

        V[j * P + j] = dd_set(1.0);
        for (i = 0; i < P; ++i)
          s2 += R[j * P + i].h * R[j * P + i].h;
        scale2 = fmax(scale2, s2);
      }

    for (sweep = 0; sweep < 100; ++sweep)
      {
        int rotated = 0;

        for (p = 0; p + 1 < P; ++p)
          {
            for (q = p + 1; q < P; ++q)
              {
                dd * rp = R + p * P, * rq = R + q * P, * vp = V + p * P, * vq = V + q * P;
                dd al = dd_set(0.0), be = dd_set(0.0), ga = dd_set(0.0), zeta, t, cs, sn;

                for (i = 0; i < P; ++i)
                  {
                    al = dd_add(al, dd_mul(rp[i], rp[i]));
                    be = dd_add(be, dd_mul(rq[i], rq[i]));
                    ga = dd_add(ga, dd_mul(rp[i], rq[i]));
                  }

                /* two columns at the rounding level of the largest one are not rotated
                 * against each other, and nor are two columns that are orthogonal to the
                 * rounding of double-double */
                if ((al.h < 1.0e-60 * scale2 && be.h < 1.0e-60 * scale2) || ga.h == 0.0 ||
                    fabs(ga.h) <= 1.0e-30 * sqrt(al.h) * sqrt(be.h))
                  continue;

                rotated = 1;
                zeta = dd_div(dd_sub(be, al), dd_mul_d(ga, 2.0));
                t = dd_add((zeta.h < 0.0) ? dd_neg(zeta) : zeta, dd_sqrt(dd_add(dd_set(1.0), dd_mul(zeta, zeta))));
                t = dd_div(dd_set((zeta.h < 0.0) ? -1.0 : 1.0), t);
                cs = dd_div(dd_set(1.0), dd_sqrt(dd_add(dd_set(1.0), dd_mul(t, t))));
                sn = dd_mul(cs, t);

                for (i = 0; i < P; ++i)
                  {
                    const dd ra = rp[i], rb = rq[i], va = vp[i], vb = vq[i];

                    rp[i] = dd_sub(dd_mul(cs, ra), dd_mul(sn, rb));
                    rq[i] = dd_add(dd_mul(sn, ra), dd_mul(cs, rb));
                    vp[i] = dd_sub(dd_mul(cs, va), dd_mul(sn, vb));
                    vq[i] = dd_add(dd_mul(sn, va), dd_mul(cs, vb));
                  }
              }
          }

        if (!rotated)
          break;
      }
  }

  /* decreasing singular values, b_i(u1) >= 0 (node 0 is u1) */
  for (j = 0; j < P; ++j)
    {
      dd s2 = dd_set(0.0);

      for (i = 0; i < P; ++i)
        s2 = dd_add(s2, dd_mul(R[j * P + i], R[j * P + i]));
      sv[j] = dd_dbl(dd_sqrt(s2));
    }
  for (j = 0; j < P; ++j)
    {
      size_t jm = j;

      for (i = j + 1; i < P; ++i)
        {
          if (sv[i] > sv[jm])
            jm = i;
        }
      if (jm != j)
        {
          const double s = sv[j];

          sv[j] = sv[jm];
          sv[jm] = s;
          for (i = 0; i < P; ++i)
            {
              const dd v = V[j * P + i];

              V[j * P + i] = V[jm * P + i];
              V[jm * P + i] = v;
            }
        }
      if (V[j * P].h < 0.0)
        {
          for (i = 0; i < P; ++i)
            V[j * P + i] = dd_neg(V[j * P + i]);
        }
    }

  /* Chebyshev coefficients of b_i from its values V_ji / s_j at the nodes */
  for (i = 0; i < P; ++i)
    {
      for (j = 0; j < P; ++j)
        {
          f[j] = dd_div(V[i * P + j], sq[j]);
          Vs[j * P + i] = dd_mul(V[i * P + j], sq[j]);
        }
      for (k = 0; k < P; ++k)
        {
          dd sum = dd_mul_d(dd_add(f[0], (k & 1) ? dd_neg(f[K]) : f[K]), 0.5);

          for (j = 1; j < K; ++j)
            {
              const size_t mm = (j * k) % (2 * K);

              sum = dd_add(sum, dd_mul(f[j], (mm <= K) ? tj[mm] : tj[2 * K - mm]));
            }
          sum = dd_div(dd_mul_d(sum, (k == 0 || k == K) ? 1.0 : 2.0), dd_set((double) K));
          state->cheb[i * P + k] = dd_dbl(sum);
        }
    }

  /* beta_{i,n} = sum_j s_j V_ji u_j^n */
  for (j = 0; j < P; ++j)
    pw[j] = dd_powi(uj[j], nmin);
  for (n = 0; n < N; ++n)
    {
      for (i = 0; i < P; ++i)
        {
          dd sum = dd_set(0.0);

          for (j = 0; j < P; ++j)
            sum = dd_add(sum, dd_mul(Vs[j * P + i], pw[j]));
          state->beta[i * N + n] = dd_dbl(sum);
        }
      for (j = 0; j < P; ++j)
        pw[j] = dd_mul(pw[j], uj[j]);
    }

done:
  free(g);
  free(sv);
  free(tj);
  free(uj);
  free(sq);
  free(X);
  free(R);
  free(V);
  free(Vs);
  free(pw);
  free(f);

  return status;
}

/*
radial_bounds()
  Bound of the radial error of every rank, as the largest over the functionals
of the bound relative to F_c, the largest rms of functional c over a sphere of
the shell

  T_r = max_u sum_l sqrt(2l+1) wn_{c,l} | sum_{i>=r} beta_{i,l+p} b_i(u) | / F_c

is the truncation with r functions kept (the bound of the paper, with the error
of degree l written as the sum of the omitted terms: the full basis reproduces
u^(l+p) up to the interpolation error, so no difference of nearly equal numbers
is formed and T_r has no rounding floor). The largest is taken over 8 (K+1) + 1
Chebyshev points of the shell.

  R_r = 2^-52 sum_l sqrt(2l+1) wn_{c,l} sum_{i<r} |beta_{i,l+p}| A_i / F_c

with A_i the sum of the absolute Chebyshev coefficients of b_i bounds what the
rounding of the stored beta and Chebyshev coefficients to double, and of their
sums at evaluation, changes; I = max_c I_c(K) / F_c is the interpolation bound
of radial_degree().

Inputs: uc, ud - centre and half width of [u0, u1]
        lmin   - minimum SH degree
        lmax   - maximum SH degree
        nfunc  - number of functionals
        rpow   - radial power offset of each functional
        wn     - weights wn[c*(lmax+1) + l]
        state  - (input) the basis and ik
                 (output) tb, rb (length P + 1), ikmax
*/

static int
radial_bounds(const double uc, const double ud, const size_t lmin, const size_t lmax,
              const size_t nfunc, const int * rpow, const double * wn, radial_state_t * state)
{
  const size_t L1 = lmax + 1, N = state->N, P = state->P, nmin = state->nmin;
  const size_t M = 8 * P + 1;
  double * um = malloc(M * sizeof(double));            /* radii */
  double * bu = malloc(P * M * sizeof(double));        /* b_i at the radii */
  double * tb = malloc(P * M * sizeof(double));        /* truncation sums of one functional */
  double * s = malloc(M * sizeof(double));
  double * f2 = malloc(M * sizeof(double));
  double * A1 = calloc(P, sizeof(double));
  double * rb = malloc((P + 1) * sizeof(double));
  size_t c, i, k, l, m, r;

  state->tb = calloc(P + 1, sizeof(double));
  state->rb = calloc(P + 1, sizeof(double));
  state->ikmax = 0.0;
  if (!um || !bu || !tb || !s || !f2 || !A1 || !rb || !state->tb || !state->rb)
    {
      free(um);
      free(bu);
      free(tb);
      free(s);
      free(f2);
      free(A1);
      free(rb);
      return POTSYNTH_ENOMEM;
    }

  for (m = 0; m < M; ++m)
    {
      const double t = cos(M_PI * (double) m / (double) (M - 1));

      um[m] = uc + ud * t;
      for (i = 0; i < P; ++i)
        {
          const double * cf = state->cheb + i * P;
          double b1 = 0.0, b2 = 0.0;

          for (k = P; k-- > 1; )
            {
              const double b0 = cf[k] + 2.0 * t * b1 - b2;

              b2 = b1;
              b1 = b0;
            }
          bu[i * M + m] = cf[0] + t * b1 - b2;
        }
    }

  for (i = 0; i < P; ++i)
    {
      for (k = 0; k < P; ++k)
        A1[i] += fabs(state->cheb[i * P + k]);
    }

  for (c = 0; c < nfunc; ++c)
    {
      const double * wc = wn + c * L1;
      double fmax2 = 0.0, F;

      if (radial_repeat(c, L1, rpow, wn))
        continue;

      memset(tb, 0, P * M * sizeof(double));
      memset(f2, 0, M * sizeof(double));
      memset(rb, 0, (P + 1) * sizeof(double));

      for (l = lmin; l <= lmax; ++l)
        {
          const double w = wc[l], sw = sqrt(2.0 * (double) l + 1.0) * w;
          const size_t n = (size_t) ((long) l + rpow[c]);
          const double * be = state->beta + (n - nmin);    /* be[i*N]: function i */
          double run = 0.0;

          if (w == 0.0)
            continue;

          for (m = 0; m < M; ++m)
            {
              const double fm = pow(um[m], (double) n);

              f2[m] += w * w * fm * fm;
              s[m] = 0.0;
            }

          /* the omitted terms, from the last function down */
          for (i = P; i-- > 0; )
            {
              const double bi = be[i * N];
              const double * b = bu + i * M;
              double * tbi = tb + i * M;

              for (m = 0; m < M; ++m)
                {
                  s[m] += bi * b[m];
                  tbi[m] += sw * fabs(s[m]);
                }
            }

          for (i = 0; i < P; ++i)
            {
              run += fabs(be[i * N]) * A1[i];
              rb[i + 1] += sw * run;
            }
        }

      for (m = 0; m < M; ++m)
        fmax2 = fmax(fmax2, f2[m]);
      if (!(fmax2 > 0.0))
        continue;
      F = sqrt(fmax2);

      state->ikmax = fmax(state->ikmax, state->ik[c] / F);
      for (r = 0; r < P; ++r)
        {
          double bm = 0.0;

          for (m = 0; m < M; ++m)
            bm = fmax(bm, tb[r * M + m]);
          state->tb[r] = fmax(state->tb[r], bm / F);
        }
      for (r = 0; r <= P; ++r)
        state->rb[r] = fmax(state->rb[r], DBL_EPSILON * rb[r] / F);
    }

  free(um);
  free(bu);
  free(tb);
  free(s);
  free(f2);
  free(A1);
  free(rb);

  return POTSYNTH_SUCCESS;
}

/*
radial_select()
  The rank and the number of Chebyshev terms for a tolerance

  a_r = T_r + I + R_r. rho is the smallest r with a_r <= tol. a_r cannot fall
below I + R_r, which does not fall with the rank, so a rank is added only while
T_r is above RADIAL_FLOOR_MARGIN (I + R_r). If the first rank at which it is not
does not meet tol, that rank is taken: its bound is within the margin of the
smallest the basis can reach, and it is returned in err, above tol. a_r does
not depend on tol, so rho cannot decrease as tol decreases.

  Dropping the Chebyshev terms k >= n of the functions changes u^(l+p) by at
most sum_{i<rho} |beta_{i,l+p}| A_i q(n), with q(n) the largest relative tail
sum_{k>=n} |c_ik| / A_i of the first rho series, so the bound grows by at most
G q(n), G = R_rho / 2^-52. Terms are dropped while that fits in what a_rho
leaves of tol (at the floor: while it is within the same margin).

Inputs: tol   - tolerance of the radial error
        state - the basis and its bounds
        rho   - (output) number of radial functions
        ncheb - (output) Chebyshev terms per function
        err   - (output) bound of the radial error with rho functions of ncheb
                terms; above tol if the tolerance is not reached
*/

static int
radial_select(const double tol, const radial_state_t * state, size_t * rho, size_t * ncheb, double * err)
{
  const size_t P = state->P;
  const double * tb = state->tb, * rb = state->rb, ik = state->ikmax;
  double * tl = calloc(P, sizeof(double)), * A1 = calloc(P, sizeof(double));
  double a, slack, G, q = 0.0;
  size_t r, i, k, n;

  if (!tl || !A1)
    {
      free(tl);
      free(A1);
      return POTSYNTH_ENOMEM;
    }

  for (r = 1; r < P; ++r)
    {
      if (tb[r] + ik + rb[r] <= tol || tb[r] <= RADIAL_FLOOR_MARGIN * (ik + rb[r]))
        break;
    }
  a = tb[r] + ik + rb[r];

  slack = (a > tol) ? RADIAL_FLOOR_MARGIN * (ik + rb[r]) : tol - a;
  G = rb[r] / DBL_EPSILON;
  for (i = 0; i < r; ++i)
    {
      for (k = 0; k < P; ++k)
        A1[i] += fabs(state->cheb[i * P + k]);
    }
  for (n = P; n > 1; --n)
    {
      double qn = 0.0;

      for (i = 0; i < r; ++i)
        qn = fmax(qn, (tl[i] + fabs(state->cheb[i * P + n - 1])) / A1[i]);
      if (G * qn > slack)
        break;
      for (i = 0; i < r; ++i)
        tl[i] += fabs(state->cheb[i * P + n - 1]);
      q = qn;
    }

  *rho = r;
  *ncheb = n;
  *err = a + G * q;

  free(tl);
  free(A1);

  return POTSYNTH_SUCCESS;
}
