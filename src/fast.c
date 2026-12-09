/*
 * fast.c
 *
 * Construction of the fast-transform grid (steps 1-4 of the fast method)
 *
 * For each order m (in parallel):
 *
 * 1) Column recursion in l at the coarse colatitude nodes of one quadrant,
 *    theta_j in (0, pi/2), fused with the sums over l of every functional, split by
 *    the parity of l - m (potsynth_alf_accum). The other three quadrants of the
 *    doubled sphere follow from parity and sign rules, so the recursion runs on a
 *    quarter of the nodes.
 *
 * 2) Exact Fourier coefficients in theta by one FFT of length Nt per functional.
 *
 * 3) Pre-sharpening (division by the window transform), zero padding, and an
 *    inverse FFT to the fine theta grid.
 *
 * 4) The values of the stored rows are written into the grid in half-complex
 *    order along phi.
 *
 * Functionals are expanded into terms as in the direct method (column Q, E or
 * G with a weight row and a power of sin(theta)); the sums of the terms of a
 * functional are combined at each node before step 2. The second-derivative
 * operators S2A (like P) and S2B (like dP/dtheta) keep the parity and sign
 * rules of a single operator, so the quadrant symmetries apply unchanged.
 *
 * Then, for each stored row (in parallel), an inverse real FFT along phi turns
 * the half-complex spectra into grid values, and the periodic padding columns
 * are filled. Peak memory is the grid itself plus small per-thread buffers.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#include "potsynth_internal.h"
#include "potsynth_fft.h"

#define FAST_TBLK 8 /* layers transformed together in the theta pass (fast_order()) */

/* per-thread buffers */
typedef struct
{
  double * W;           /* weights, 2*nterm rows of length lmax+1 */
  size_t * n0;          /* first index (l - m) of each term, length nterm */
  int * src;            /* column of each term (POTSYNTH_COL_xxx), length nterm */
  double * Q;           /* column values, (lmax+1)*POTSYNTH_NB */
  double * E;           /* column values, (lmax+1)*POTSYNTH_NB */
  double * G;           /* column values, (lmax+1)*POTSYNTH_NB, or NULL */
  double * acc;         /* sums of one node block, 4*nterm*POTSYNTH_NB */
  double * S;           /* quadrant sums, 4*nterm*nqp */
  double * H;           /* doubled-sphere functions of a group of layers, FAST_TBLK*Nt complex */
  double * Z;           /* fine theta grid of each layer, nlay*nf1 complex */
  double * pm;          /* s_j^(m-d) of the order being computed, d = 0, 1, 2: mantissa, 3*nqp */
  double * p2;          /* and its power of two (with the column scaling), or 0 if not a double */
  int * pe;             /* and its exponent (with the column scaling), 3*nqp */
} fast_thread;

/* data shared by all threads during set-up */
typedef struct
{
  size_t Nt;            /* coarse theta nodes on the doubled sphere */
  size_t nq;            /* nodes per quadrant, Nt/4 */
  size_t nqp;           /* nq padded to a multiple of POTSYNTH_NB */
  double * xq;          /* cos(theta_j) of quadrant nodes, length nqp */
  double * sq;          /* sin(theta_j) of quadrant nodes, length nqp */
  double * c1;          /* pre-sharpening factors in theta, length lmax+1 */
  double * c2;          /* pre-sharpening factors in phi, length lmax+1 */
  double * shift;       /* e^{-i p pi/Nt}/Nt, p = -lmax..lmax (complex) */
  size_t nterm;         /* terms: (functional c, term t, radial function i) */
  /* term k = q*rho + i: operator term q of the workspace (w->oterm, ...), radial
     function i */
  int needG;            /* 1 if any term uses column G */
  int needE;            /* 1 if any term uses column E (none for potentials and radial derivatives) */
  int nthreads;         /* number of threads */
  size_t vl;            /* layers the FFT transforms as one (a divisor of FAST_TBLK) */
  fast_thread * threads;
} fast_state_t;

static int fast_state_alloc(potsynth_workspace * w, fast_state_t * state);
static void fast_state_free(fast_state_t * state);
static int fast_order(const size_t m, const fast_state_t * state, fast_thread * thread,
                      potsynth_workspace * w);
static int fast_row(const size_t row, potsynth_workspace * w);
static long floor_mod(const long a, const long n);

/* fine grid size: >= sigma (2 lmax + 1) and >= 2 w, even and 2,3,5-smooth */
static size_t
fast_nf(const size_t lmax, const double sigma, const int w)
{
  const size_t nmin = (size_t) ceil(sigma * (2 * lmax + 1));

  return potsynth_next_smooth((nmin > 2 * (size_t) w) ? nmin : 2 * (size_t) w, 2);
}

/*
potsynth_fast_init()
  Construct the radial basis and the grid of the fast method

Inputs: w - workspace, with coefficients and functionals set

Return: success or error
*/

int
potsynth_fast_init(potsynth_workspace * w)
{
  const size_t L = w->lmax;
  const size_t L1 = L + 1;
  fast_state_t state;
  double * wn;
  double tol;
  long mm, rr;
  int status = POTSYNTH_SUCCESS;

  /* window */
  w->sigma = (w->params.sigma > 0.0) ? w->params.sigma : 2.0;
  w->w = (w->params.w > 0) ? w->params.w : potsynth_window_choose(w->params.eps, w->sigma);
  if (w->w < 2 || w->w > POTSYNTH_WMAX_GIVEN)
    {
      POTSYNTH_ERROR ("window width given must be between 2 and 32", POTSYNTH_EINVAL);
    }

  w->beta = potsynth_window_beta(w->w, w->sigma);
  w->half = 0.5 * w->w;

  /* step 1: radial basis */
  wn = malloc(w->nfunc * L1 * sizeof(double));
  if (wn == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate radial weights", POTSYNTH_ENOMEM);
    }

  status = potsynth_radial_weights(w, 1, wn);
  if (status)
    {
      free(wn);
      return status; /* reported by potsynth_radial_weights() */
    }

  tol = potsynth_radial_tol(&(w->params));

  /* window width: widen it where a component has more of its power near the band
     edge than the table assumes, or the shell reaches inside r = a
     (potsynth_window_choose_shell) */
  if (w->params.w <= 0)
    {
      const size_t nf = fast_nf(L, w->sigma, w->w);

      /* radial functions of the caller: no powers of a/r (u = 1) */
      w->w = potsynth_window_choose_shell(w->params.eps, w->sigma, L, nf, w->lmin, w->nfunc, w->rpow,
                                          wn, (w->nrad > 0) ? 1.0 : w->a / w->rmax,
                                          (w->nrad > 0) ? 1.0 : w->a / w->rmin);
      w->beta = potsynth_window_beta(w->w, w->sigma);
      w->half = 0.5 * w->w;
    }

  if (w->nrad > 0)
    w->radial_workspace_p = potsynth_radial_alloc_caller(w->nrad, L, w->nfunc);
  else
    w->radial_workspace_p = potsynth_radial_alloc(w->a / w->rmax, w->a / w->rmin, w->lmin, L,
                                                  w->nfunc, w->rpow, wn, tol);
  free(wn);
  if (w->radial_workspace_p == NULL)
    return POTSYNTH_EINVAL; /* reported by potsynth_radial_alloc() */

  /* grid geometry: nf >= sigma (2 lmax + 1) and >= 2 w, even and 2,3,5-smooth */
  w->nf1 = fast_nf(L, w->sigma, w->w);
  w->nf2 = w->nf1;
  w->h1 = 2.0 * M_PI / w->nf1;
  w->h2 = 2.0 * M_PI / w->nf2;
  w->inv_h1 = w->nf1 / (2.0 * M_PI);
  w->inv_h2 = w->nf2 / (2.0 * M_PI);

  /* rows that windows of points with theta in [th_lo,th_hi] can touch, plus one
     ([0,pi] unless a colatitude range is given) */
  w->row_lo = (long) ceil(w->th_lo * w->inv_h1 - w->half) - 1;
  w->row_hi = (long) ceil(w->th_hi * w->inv_h1 - w->half) + w->w;

  /* columns for phi in [0,2pi), with periodic padding so windows never wrap */
  w->col_lo = (long) ceil(-w->half) - 1;
  w->col_hi = (long) w->nf2 + w->w;

  w->nrows = (size_t) (w->row_hi - w->row_lo + 1);
  w->ncols = (size_t) (w->col_hi - w->col_lo + 1);
  w->nlay = w->nfunc * w->radial_workspace_p->rho;
  w->nlayp = (w->nlay + POTSYNTH_LAYER_ALIGN - 1) / POTSYNTH_LAYER_ALIGN * POTSYNTH_LAYER_ALIGN;

  if ((double) w->nrows * w->ncols * w->nlayp * sizeof(double) > (double) SIZE_MAX / 2)
    {
      POTSYNTH_ERROR ("grid too large", POTSYNTH_ENOMEM);
    }

  /* not zeroed here (a serial pass over the whole grid): the orders write the Fourier
   * slots 0..2 mmax of every row and functional, and fast_row() supplies the zeros of the
   * slots above them and of the padding functionals */
  w->grid = potsynth_aligned_alloc(w->nrows * w->ncols * w->nlayp * sizeof(double));
  if (w->grid == NULL)
    {
      POTSYNTH_ERROR ("unable to allocate grid", POTSYNTH_ENOMEM);
    }

  status = fast_state_alloc(w, &state);
  if (status)
    {
      fast_state_free(&state);
      return status;
    }

  /* first write to each page of the grid, in parallel and by the rows as fast_row()
   * divides them among the threads: the system clears a page when it is first
   * written, which the thread that computes order 0 (it writes every row first, and
   * with huge pages all of the grid) would otherwise do alone. The values are written
   * again below */
#pragma omp parallel for private(rr) schedule(static) num_threads(state.nthreads)
  for (rr = 0; rr < (long) w->nrows; ++rr)
    {
      double * g = w->grid + (size_t) rr * w->ncols * w->nlayp;
      size_t k;

      for (k = 0; k < w->ncols * w->nlayp; k += 512) /* a page has 512 doubles or more */
        g[k] = 0.0;
    }

  /* steps 1-4 for each order m (work decreases with m: dynamic schedule) */
#pragma omp parallel for private(mm) schedule(dynamic, 1) num_threads(state.nthreads)
  for (mm = 0; mm <= (long) w->mmax; ++mm)
    {
#ifdef _OPENMP
      fast_thread * thread = &(state.threads[omp_get_thread_num()]);
#else
      fast_thread * thread = &(state.threads[0]);
#endif
      int s = fast_order((size_t) mm, &state, thread, w);

      if (s)
        {
#pragma omp critical (potsynth_fast_status)
          status = s;
        }
    }

  /* inverse real FFT along phi of each stored row, and periodic padding */
  if (status == POTSYNTH_SUCCESS)
    {
#pragma omp parallel for private(rr) schedule(static) num_threads(state.nthreads)
      for (rr = 0; rr < (long) w->nrows; ++rr)
        {
          int s = fast_row((size_t) rr, w);

          if (s)
            {
#pragma omp critical (potsynth_fast_status)
              status = s;
            }
        }
    }

  fast_state_free(&state);

  if (status)
    {
      POTSYNTH_ERROR ("FFT failed (out of memory)", status);
    }

  return POTSYNTH_SUCCESS;
}

/*
fast_state_alloc()
  Allocate and initialize the shared set-up data and per-thread buffers

Inputs: w     - workspace
        state - (output) state

Notes:
1) The coarse theta nodes on the doubled sphere are theta_j = (j + 1/2) 2 pi / Nt,
with Nt a multiple of 4 and >= 2 lmax + 2 (exact for degree lmax); the quadrant
nodes are j < Nt/4
*/

static int
fast_state_alloc(potsynth_workspace * w, fast_state_t * state)
{
  const size_t L = w->lmax;
  const size_t L1 = L + 1;
  const size_t nband = 2 * L + 1;
  size_t j;
  int i, status;

  memset(state, 0, sizeof(fast_state_t));

  /* terms: each operator term of the workspace for each radial function */
  state->nterm = w->nop * w->radial_workspace_p->rho;
  state->needG = 0;
  state->needE = 0;
  for (j = 0; j < w->nop; ++j)
    {
      if (w->oterm[j]->col == POTSYNTH_COL_G)
        state->needG = 1;
      if (w->oterm[j]->col == POTSYNTH_COL_E)
        state->needE = 1;
    }

  state->Nt = potsynth_next_smooth(2 * L + 2, 4);
  state->nq = state->Nt / 4;
  state->nqp = (state->nq + POTSYNTH_NB - 1) / POTSYNTH_NB * POTSYNTH_NB;
  state->nthreads = w->nthreads;
  state->vl = potsynth_fft_vlen();
  if (state->vl == 0 || FAST_TBLK % state->vl != 0)
    state->vl = 1;

  state->xq = malloc(state->nqp * sizeof(double));
  state->sq = malloc(state->nqp * sizeof(double));
  state->c1 = malloc(L1 * sizeof(double));
  state->c2 = malloc(L1 * sizeof(double));
  state->shift = malloc(2 * nband * sizeof(double));
  state->threads = calloc((size_t) state->nthreads, sizeof(fast_thread));
  if (!state->xq || !state->sq || !state->c1 || !state->c2 || !state->shift ||
      !state->threads)
    {
      POTSYNTH_ERROR ("unable to allocate set-up data", POTSYNTH_ENOMEM);
    }

  for (j = 0; j < state->nqp; ++j)
    {
      const size_t jj = (j < state->nq) ? j : state->nq - 1; /* padding repeats the last node */
      const double theta = (jj + 0.5) * 2.0 * M_PI / state->Nt;

      state->xq[j] = cos(theta);
      state->sq[j] = sin(theta);
    }

  for (j = 0; j < nband; ++j)
    {
      const double p = (double) j - (double) L;

      state->shift[2 * j] = cos(p * M_PI / state->Nt) / state->Nt;
      state->shift[2 * j + 1] = -sin(p * M_PI / state->Nt) / state->Nt;
    }

  /* pre-sharpening factors h / phi_hat(k) */
  status = potsynth_window_ft(L1, w->w, w->beta, w->h1, state->c1);
  if (status)
    return status;

  /* the grid has the same step in theta and phi: one transform serves both */
  if (w->h2 == w->h1)
    {
      memcpy(state->c2, state->c1, L1 * sizeof(double));
    }
  else
    {
      status = potsynth_window_ft(L1, w->w, w->beta, w->h2, state->c2);
      if (status)
        return status;
    }

  for (j = 0; j < L1; ++j)
    {
      state->c1[j] = w->h1 / state->c1[j];
      state->c2[j] = w->h2 / state->c2[j];
    }

  for (i = 0; i < state->nthreads; ++i)
    {
      fast_thread * thread = &(state->threads[i]);

      thread->W = potsynth_aligned_alloc(2 * state->nterm * L1 * sizeof(double));
      thread->n0 = malloc(state->nterm * sizeof(size_t));
      thread->src = malloc(state->nterm * sizeof(int));
      /* two node blocks per pass of potsynth_alf_accum() */
      thread->Q = potsynth_aligned_alloc(2 * L1 * POTSYNTH_NB * sizeof(double));
      thread->E = state->needE ? potsynth_aligned_alloc(2 * L1 * POTSYNTH_NB * sizeof(double)) : NULL;
      thread->G = state->needG ? potsynth_aligned_alloc(2 * L1 * POTSYNTH_NB * sizeof(double)) : NULL;
      thread->acc = potsynth_aligned_alloc(8 * state->nterm * POTSYNTH_NB * sizeof(double));
      thread->S = potsynth_aligned_alloc(4 * state->nterm * state->nqp * sizeof(double));
      thread->H = potsynth_aligned_alloc(2 * FAST_TBLK * state->Nt * sizeof(double));
      /* and the layers that fill the last group to whole vectors of the FFT */
      thread->Z = potsynth_aligned_alloc(2 * (w->nlay + FAST_TBLK) * w->nf1 * sizeof(double));
      thread->pm = malloc(3 * state->nqp * sizeof(double));
      thread->p2 = malloc(3 * state->nqp * sizeof(double));
      thread->pe = malloc(3 * state->nqp * sizeof(int));
      if (!thread->W || !thread->n0 || !thread->src || !thread->Q || (state->needE && !thread->E) ||
          (state->needG && !thread->G) || !thread->acc || !thread->S || !thread->H ||
          !thread->Z || !thread->pm || !thread->p2 || !thread->pe)
        {
          POTSYNTH_ERROR ("unable to allocate thread buffers", POTSYNTH_ENOMEM);
        }
    }

  return POTSYNTH_SUCCESS;
}

static void
fast_state_free(fast_state_t * state)
{
  free(state->xq);
  free(state->sq);
  free(state->c1);
  free(state->c2);
  free(state->shift);

  if (state->threads)
    {
      int i;

      for (i = 0; i < state->nthreads; ++i)
        {
          fast_thread * thread = &(state->threads[i]);

          potsynth_aligned_free(thread->W);
          free(thread->pm);
          free(thread->p2);
          free(thread->pe);
          free(thread->n0);
          free(thread->src);
          potsynth_aligned_free(thread->Q);
          potsynth_aligned_free(thread->E);
          potsynth_aligned_free(thread->G);
          potsynth_aligned_free(thread->acc);
          potsynth_aligned_free(thread->S);
          potsynth_aligned_free(thread->H);
          potsynth_aligned_free(thread->Z);

        }

      free(state->threads);
    }
}

/*
fast_order()
  Steps 1-4 for one order m: fill the half-complex slots of all stored rows

Inputs: m      - SH order
        state  - shared set-up data
        thread - per-thread buffers
        w      - workspace

Notes:
1) Pair k = (c, i) of functional c and radial function i has weight rows
A (cos m phi) and B (sin m phi); the angular function is
G = Re[ (S_A - i S_B) e^{i m phi} ]. Each layer is the sum of its terms (one
for P, P/sin, dP/dtheta; three for S2A, two for S2B), each accumulated
separately and multiplied by its power of sin(theta) (and x) at the node

2) Values on the doubled sphere from the quadrant sums E (l-m even) and
O (l-m odd) of the combined terms, with sigma = (-1)^m for P, S2A, S2B and
(-1)^(m-1) for P/sin, dP/dtheta:

theta_j       : E + O
pi - theta_j  : E - O  (P, P/sin, S2A),  O - E  (dP/dtheta, S2B)
2pi - theta_j : sigma * value at theta_j
pi + theta_j  : sigma * value at pi - theta_j

Under theta -> pi - theta, Q has the parity (-1)^(l-m) in x, E and G the
opposite parity, and a factor x changes sign; every term of S2A then
follows E - O and every term of S2B O - E. Under theta -> 2pi - theta only
the power of sin(theta) changes sign, and the powers of all terms of a
functional have the parity of m (S2A, S2B).
*/

/*
order_sums()
  Step 1 for one order: the weight rows of the terms, the column recursion at the
nodes of the first quadrant and the sums over l of every term, split by the
parity of l - m (thread->S)
*/

static void
order_sums(const size_t m, const fast_state_t * state, fast_thread * thread, const potsynth_workspace * w)
{
  const size_t L1 = w->lmax + 1;
  const size_t nn = w->lmax - m + 1;
  const size_t rho = w->radial_workspace_p->rho;
  const size_t nqp = state->nqp;
  size_t k, b, j;

  /* weight rows of each term */
  for (k = 0; k < state->nterm; ++k)
    {
      const size_t q = k / rho, i = k % rho; /* operator term, radial function */
      const size_t c = w->ofunc[q];
      const size_t p = w->opart[q];
      const double * beta = w->radial_workspace_p->beta + (c * rho + i) * L1;
      double * wa = thread->W + 2 * k * L1;
      const size_t lstart = potsynth_term_weights(w, p, w->osub[q], potsynth_part_set(w, p, i), m, beta,
                                                  wa, wa + L1);

      thread->src[k] = w->oterm[q]->col;
      thread->n0[k] = lstart - m;
    }


  /* recursion + accumulation over node blocks of the first quadrant, two blocks
   * per pass so that the weight rows are read once per 2*POTSYNTH_NB nodes */
  for (b = 0; b < nqp; b += 2 * POTSYNTH_NB)
    {
      const size_t bs = L1 * POTSYNTH_NB;
      const size_t nblk = (b + POTSYNTH_NB < nqp) ? 2 : 1;
      const size_t nj = nblk * POTSYNTH_NB;
      size_t h;

      for (h = 0; h < nblk; ++h)
        {
          const size_t bh = b + h * POTSYNTH_NB;

          potsynth_alf_column(m, state->xq + bh, state->sq + bh, thread->Q + h * bs,
                              thread->E ? thread->E + h * bs : NULL,
                              thread->G ? thread->G + h * bs : NULL, w->alf_workspace_p);
        }

      potsynth_alf_accum(nblk, nn, state->nterm, thread->W, L1, thread->src, thread->n0, thread->Q,
                         thread->E, thread->G, bs, thread->acc);

      for (k = 0; k < 4 * state->nterm; ++k)
        {
          for (j = 0; j < nj; ++j)
            thread->S[k * nqp + b + j] = thread->acc[k * nj + j];
        }
    }
}

/*
order_powers()
  s_j^(m-d), d = 0, 1, 2, at each node, as mantissa and exponent (with the column
scaling of order m); they depend only on the node and the order, not on the term

Notes:
1) The power of two is applied by multiplying with 2^e, which gives the value of
ldexp() bit for bit (one rounding of the exact product) when 2^e is a double;
otherwise ldexp() is used
*/

static void
order_powers(const size_t m, const fast_state_t * state, fast_thread * thread, const potsynth_workspace * w)
{
  const int scale = w->alf_workspace_p->scale[m];
  size_t j;

  for (j = 0; j < state->nq; ++j)
    {
      size_t d;

      for (d = 0; d <= 2 && d <= m; ++d)
        {
          int expo;

          potsynth_pow_scaled(state->sq[j], m - d, &thread->pm[3 * j + d], &expo);
          expo += scale;
          thread->pe[3 * j + d] = expo;
          thread->p2[3 * j + d] = (expo >= -1074 && expo <= 1023) ? ldexp(1.0, expo) : 0.0;
        }
    }
}

/*
order_layer()
  The function of one layer on the doubled sphere, from the quadrant sums of its
terms (notes 1 and 2 of fast_order())

Inputs: m - order
        k - layer: functional k / rho, radial function k % rho
        H - (output) values at the Nt coarse nodes, complex
*/

static void
order_layer(const size_t m, const size_t k, const fast_state_t * state, const fast_thread * thread,
            const potsynth_workspace * w, double * H)
{
  const size_t rho = w->radial_workspace_p->rho;
  const size_t Nt = state->Nt;
  const size_t nqp = state->nqp;
  size_t j;

  const size_t c = k / rho;
  const size_t i = k % rho;
  /* the parts of a functional have the same sign rule under theta -> 2pi - theta
     (potsynth_alloc_sets()); the rule under theta -> pi - theta is that of each part */
  const int even = potsynth_op_info(w->ptheta[w->pbase[c]])->even;
  const double sgn = even ? ((m & 1) ? -1.0 : 1.0) : ((m & 1) ? 1.0 : -1.0);

  for (j = 0; j < state->nq; ++j)
    {
      double vA = 0.0, vB = 0.0, uA = 0.0, uB = 0.0;
      size_t part, t0 = 0;

      for (part = w->pbase[c]; part < w->pbase[c + 1]; ++part)
        {
          const potsynth_op * op = potsynth_op_info(w->ptheta[part]);
          const size_t nt = op->nterm;
          double ae = 0.0, ao = 0.0, be = 0.0, bo = 0.0;
          size_t t;

          for (t = 0; t < nt; ++t)
            {
              const size_t qt = w->obase[c] + t0 + t; /* operator term */
              const size_t kt = qt * rho + i;
              const potsynth_opterm * ot = w->oterm[qt]; /* the sum times x^xpow s^(m - sdef) */
              const double * S = thread->S + 4 * kt * nqp;
              double f = ot->xpow ? state->xq[j] : 1.0;

              /* s^(m-2) terms have zero weights for m < 2 */
              if (m < 2 && ot->sdef == 2)
                continue;

              if (m > 0)
                {
                  const size_t d = (size_t) ot->sdef;
                  const double p2 = thread->p2[3 * j + d];

                  f *= thread->pm[3 * j + d];
                  if (p2 != 0.0)
                    {
                      ae += (f * S[j]) * p2;
                      ao += (f * S[nqp + j]) * p2;
                      be += (f * S[2 * nqp + j]) * p2;
                      bo += (f * S[3 * nqp + j]) * p2;
                    }
                  else
                    {
                      const int expo = thread->pe[3 * j + d];

                      ae += ldexp(f * S[j], expo);
                      ao += ldexp(f * S[nqp + j], expo);
                      be += ldexp(f * S[2 * nqp + j], expo);
                      bo += ldexp(f * S[3 * nqp + j], expo);
                    }
                }
              else
                {
                  ae += f * S[j];
                  ao += f * S[nqp + j];
                  be += f * S[2 * nqp + j];
                  bo += f * S[3 * nqp + j];
                }
            }

          /* theta_j and pi - theta_j */
          if (part == w->pbase[c])
            {
              vA = ae + ao;
              vB = be + bo;
              uA = op->swap ? (ao - ae) : (ae - ao);
              uB = op->swap ? (bo - be) : (be - bo);
            }
          else
            {
              vA += ae + ao;
              vB += be + bo;
              uA += op->swap ? (ao - ae) : (ae - ao);
              uB += op->swap ? (bo - be) : (be - bo);
            }

          t0 += nt;
        }

      /* H = vA - i vB */
      H[2 * j] = vA;
      H[2 * j + 1] = -vB;
      H[2 * (Nt / 2 - 1 - j)] = uA;
      H[2 * (Nt / 2 - 1 - j) + 1] = -uB;

      /* 2pi - theta_j and pi + theta_j: sin(theta) changes sign */
      H[2 * (Nt - 1 - j)] = sgn * vA;
      H[2 * (Nt - 1 - j) + 1] = -sgn * vB;
      H[2 * (Nt / 2 + j)] = sgn * uA;
      H[2 * (Nt / 2 + j) + 1] = -sgn * uB;
    }
}

/*
order_sharpen()
  Step 3 for one layer: its Fourier coefficients on the coarse grid, divided by the
window transform, as those of the fine grid (zero beyond degree lmax)

Inputs: m - order
        H - Fourier coefficients on the coarse grid (Nt complex)
        Z - (output) Fourier coefficients on the fine grid (nf1 complex)
*/

static void
order_sharpen(const size_t m, const fast_state_t * state, const potsynth_workspace * w,
              const double * H, double * Z)
{
  const size_t L = w->lmax;
  const size_t Nt = state->Nt;
  const size_t nf1 = w->nf1;
  const double pfac = (m == 0) ? 1.0 : 0.5;
  long p;

  memset(Z, 0, 2 * nf1 * sizeof(double));
  for (p = -(long) L; p <= (long) L; ++p)
    {
      /* frequency p of the coarse and of the fine grid (Nt, nf1 > 2 L) */
      const size_t ip = (size_t) ((p < 0) ? p + (long) Nt : p);
      const size_t iz = (size_t) ((p < 0) ? p + (long) nf1 : p);
      const double * sh = state->shift + 2 * (size_t) (p + (long) L);
      const double f = state->c1[labs(p)] * state->c2[m] * pfac;
      const double hr = H[2 * ip], hi = H[2 * ip + 1];

      Z[2 * iz] = f * (sh[0] * hr - sh[1] * hi);
      Z[2 * iz + 1] = f * (sh[0] * hi + sh[1] * hr);
    }
}

/*
order_store()
  Step 4 for one order: the values of the stored rows into the half-complex slots of
the grid, m = 0 -> column 0 (real part), m >= 1 -> columns 2m-1 (real), 2m (imag)
*/

static void
order_store(const size_t m, const fast_thread * thread, potsynth_workspace * w)
{
  const size_t rho = w->radial_workspace_p->rho;
  const size_t nlay = w->nlay;
  const size_t nf1 = w->nf1;
  size_t k;
  long r;

  for (r = w->row_lo; r <= w->row_hi; ++r)
    {
      const size_t lrow = (size_t) floor_mod(r, (long) nf1);
      double * row = w->grid + (size_t) (r - w->row_lo) * w->ncols * w->nlayp;

      if (m == 0)
        {
          double * g = row + (size_t) (0 - w->col_lo) * w->nlayp;

          for (k = 0; k < nlay; ++k)
            g[potsynth_layer(w, k / rho, k % rho, rho)] = thread->Z[2 * k * nf1 + 2 * lrow];
        }
      else
        {
          double * gr = row + (size_t) ((long) (2 * m - 1) - w->col_lo) * w->nlayp;
          double * gi = gr + w->nlayp;

          for (k = 0; k < nlay; ++k)
            {
              const size_t q = potsynth_layer(w, k / rho, k % rho, rho);

              gr[q] = thread->Z[2 * k * nf1 + 2 * lrow];
              gi[q] = thread->Z[2 * k * nf1 + 2 * lrow + 1];
            }
        }
    }
}

static int
fast_order(const size_t m, const fast_state_t * state, fast_thread * thread, potsynth_workspace * w)
{
  const size_t nlay = w->nlay;
  const size_t Nt = state->Nt;
  const size_t nf1 = w->nf1;
  size_t k, k0;

  order_sums(m, state, thread, w);

  if (m > 0)
    order_powers(m, state, thread, w);

  /* the layers in groups of FAST_TBLK: the doubled-sphere functions, forward FFTs of the
   * group in one call (vectorized across its layers), pre-sharpening, backward FFTs; a
   * group's functions stay in cache */
  for (k0 = 0; k0 < nlay; k0 += FAST_TBLK)
    {
      const size_t k1 = (k0 + FAST_TBLK < nlay) ? k0 + FAST_TBLK : nlay;
      /* layers transformed: whole vectors of the FFT, which does the layers beyond them
         one by one, each at the cost of a vector; the layers added are zero */
      const size_t ng = (k1 - k0 + state->vl - 1) / state->vl * state->vl;

      for (k = k0; k < k1; ++k)
        order_layer(m, k, state, thread, w, thread->H + 2 * (k - k0) * Nt);

      for (k = k1; k < k0 + ng; ++k)
        {
          memset(thread->H + 2 * (k - k0) * Nt, 0, 2 * Nt * sizeof(double));
          memset(thread->Z + 2 * k * nf1, 0, 2 * nf1 * sizeof(double));
        }

      if (potsynth_fft_c2c(Nt, ng, Nt, 1, thread->H, 1.0) != 0)
        return POTSYNTH_ENOMEM;

      for (k = k0; k < k1; ++k)
        order_sharpen(m, state, w, thread->H + 2 * (k - k0) * Nt, thread->Z + 2 * k * nf1);

      if (potsynth_fft_c2c(nf1, ng, nf1, 0, thread->Z + 2 * k0 * nf1, 1.0) != 0)
        return POTSYNTH_ENOMEM;
    }

  order_store(m, thread, w);

  return POTSYNTH_SUCCESS;
}

/*
fast_row()
  Inverse real FFT along phi of each functional of one stored row, and
periodic padding columns

Notes:
1) The grid is not zeroed at allocation: the Fourier slots above 2 mmax, which no
order writes, are set to zero here, and so are the padding functionals nlay..nlayp-1
2) The row is transformed in place, all its functionals in one call: element k of
functional q is at column k, q (stride nlayp between columns), and the transforms
are vectorized across the functionals, which are next to each other

Inputs: row   - stored row index
        w     - workspace
*/

static int
fast_row(const size_t row, potsynth_workspace * w)
{
  const size_t nf2 = w->nf2;
  const size_t nlayp = w->nlayp;
  const size_t nlay = w->nlay;
  const size_t kmax = 2 * w->mmax; /* last Fourier slot written by the orders */
  /* layers transformed: with padding functionals (zeros) up to whole vectors of the FFT,
     which does the layers beyond a whole vector one by one, where the padding allows */
  const size_t vl = potsynth_fft_vlen();
  const size_t nv = (nlay + vl - 1) / vl * vl;
  const size_t nt = (nv <= nlayp) ? nv : nlay;
  double * g = w->grid + row * w->ncols * nlayp;
  double * g0 = g + (size_t) (0 - w->col_lo) * nlayp; /* column 0 */
  size_t k;
  long col;

  for (k = kmax + 1; k < nf2; ++k)
    memset(g0 + k * nlayp, 0, nt * sizeof(double));

  for (k = 0; k <= kmax && k < nf2; ++k)
    memset(g0 + k * nlayp + nlay, 0, (nt - nlay) * sizeof(double));

  if (potsynth_fft_r_backward(nf2, nt, (ptrdiff_t) nlayp, 1, g0, 1.0) != 0)
    return POTSYNTH_ENOMEM;

  /* periodic padding columns */
  for (col = w->col_lo; col <= w->col_hi; ++col)
    {
      if (col < 0 || col >= (long) nf2)
        memcpy(g + (size_t) (col - w->col_lo) * nlayp, g0 + (size_t) floor_mod(col, (long) nf2) * nlayp,
               nlay * sizeof(double));
    }

  /* padding functionals */
  if (nlayp > nlay)
    {
      for (k = 0; k < w->ncols; ++k)
        memset(g + k * nlayp + nlay, 0, (nlayp - nlay) * sizeof(double));
    }

  return POTSYNTH_SUCCESS;
}

/* a mod n in [0, n) */
static long
floor_mod(const long a, const long n)
{
  const long r = a % n;
  return (r < 0) ? r + n : r;
}
