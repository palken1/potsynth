/*
 * eval.c
 *
 * Evaluation at scattered points (step 5 of the fast method, and the direct
 * method)
 *
 * Fast method, for each point:
 *
 * 1) window weights in theta and phi (2w evaluations)
 *
 * 2) w-by-w weighted sum over the grid of all functionals at once; thanks to the
 *    periodic padding columns each window row is one contiguous block of
 *    w*nlayp values
 *
 * 3) radial values b_i(a/r) from their Chebyshev series, and the radial sum
 *
 * Points are processed in chunks, counting-sorted by grid block so that
 * consecutive points read neighboring memory, and distributed over threads.
 *
 * All inputs are validated before anything is written to the output;
 * non-finite inputs (NaN/Inf) give NaN outputs; grid indices are clamped, so no
 * input can read out of bounds. The poles need no special treatment: the grid
 * is a smooth periodic function on the doubled sphere, and windows straddling a
 * pole read the stored margin rows. Evaluation performs no memory allocation.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"

#define POTSYNTH_SORT_BLOCK          16          /* grid cells per sort bin, each direction */
#define POTSYNTH_PAR_BLOCK           256         /* points per parallel work unit */
#define POTSYNTH_CHUNK_DEFAULT       (1u << 18)  /* default points per chunk */

static size_t round8(const size_t n);
static size_t fast_scratch_size(const potsynth_workspace * w);
static int point_finite(const double r, const double theta, const double phi);
static double reduce_phi(const double phi);
static void window_origin(const double theta, const double phi, long * l1, long * l2,
                          const potsynth_workspace * w);
static int validate(const size_t n, const double * r, const double * theta, const double * phi,
                    potsynth_eval_workspace * ew);
static void window_sum(const double * g0, const size_t rstride, const size_t nlayp, const size_t nq,
                       const size_t ww,
                       const double * k1, const double * k2, double * acc);
static int fast_point(const double r, const double theta, const double phi, const size_t ldo,
                      double * out, double * scratch, const potsynth_workspace * w);
static int eval_fast(const size_t n, const double * r, const double * theta, const double * phi,
                     const int rows, double * out, potsynth_eval_workspace * ew);
static void eval_outputs(const size_t n, const int rows, double * out, potsynth_eval_workspace * ew);
static int eval_points(const size_t n, const double * r, const double * theta, const double * phi,
                       const int rows, double * out, potsynth_eval_workspace * ew);
static int eval_direct(const size_t n, const double * r, const double * theta, const double * phi,
                       const int rows, double * out, potsynth_eval_workspace * ew);

/*
potsynth_eval_set_threads()
  Set the number of OpenMP threads of the evaluations with this workspace

Inputs: ew       - evaluation workspace
        nthreads - threads, or 0 for those of the model (its parameters)

Return: success or error

Notes:
1) A program that evaluates one model from several threads of its own, each with
its own evaluation workspace, can set 1 here so that the threads are not
multiplied; the results do not depend on the number of threads
*/

int
potsynth_eval_set_threads(potsynth_eval_workspace * ew, const int nthreads)
{
  int n;

  if (ew == NULL || nthreads < 0)
    {
      POTSYNTH_ERROR ("evaluation workspace must be given and nthreads >= 0", POTSYNTH_EINVAL);
    }

  n = (nthreads > 0) ? potsynth_max_threads(nthreads) : ew->w->nthreads;

  if (n > ew->nalloc)
    {
      double * t = potsynth_aligned_alloc((size_t) n * ew->tstride * sizeof(double));
      double * o = (ew->oscratch != NULL) ? potsynth_aligned_alloc((size_t) n * round8(ew->w->nfunc) * sizeof(double)) : NULL;

      if (t == NULL || (ew->oscratch != NULL && o == NULL))
        {
          potsynth_aligned_free(t);
          potsynth_aligned_free(o);
          POTSYNTH_ERROR ("unable to allocate thread scratch", POTSYNTH_ENOMEM);
        }

      potsynth_aligned_free(ew->tscratch);
      ew->tscratch = t;
      if (ew->oscratch != NULL)
        {
          potsynth_aligned_free(ew->oscratch);
          ew->oscratch = o;
        }
      ew->nalloc = n;
    }

  ew->nthreads = n;
  return POTSYNTH_SUCCESS;
}

/*
potsynth_eval_alloc()
  Allocate an evaluation workspace

Inputs: chunk - points per chunk (0 = default); any number of points may be
                passed to potsynth_eval()
        w     - model workspace

Return: pointer to workspace

Notes:
1) Each thread calling potsynth_eval() concurrently needs its own evaluation
workspace; the model workspace w may be shared
*/

potsynth_eval_workspace *
potsynth_eval_alloc(const size_t chunk, const potsynth_workspace * w)
{
  potsynth_eval_workspace * ew;
  size_t tsize;

  ew = calloc(1, sizeof(potsynth_eval_workspace));
  if (ew == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate evaluation workspace", POTSYNTH_ENOMEM);
    }

  ew->w = w;
  ew->nthreads = w->nthreads;
  ew->chunk = (chunk > 0) ? chunk : POTSYNTH_CHUNK_DEFAULT;
  if (ew->chunk > UINT32_MAX)
    ew->chunk = UINT32_MAX;

  if (w->method == POTSYNTH_METHOD_FAST)
    {
      const size_t nbr = w->nrows / POTSYNTH_SORT_BLOCK + 1;
      const size_t nbc = w->ncols / POTSYNTH_SORT_BLOCK + 1;

      tsize = fast_scratch_size(w);
      ew->nbins = nbr * nbc + 1; /* last bin: non-finite points */
      ew->key = malloc(ew->chunk * sizeof(uint32_t));
      ew->order = malloc(ew->chunk * sizeof(uint32_t));
      ew->count = malloc((ew->nbins + 1) * sizeof(size_t));
      if (!ew->key || !ew->order || !ew->count)
        {
          potsynth_eval_free(ew);
          POTSYNTH_ERROR_NULL ("unable to allocate sort arrays", POTSYNTH_ENOMEM);
        }
    }
  else
    {
      /* and the values of a block for the point-major layout */
      tsize = potsynth_direct_scratch_size(w) + w->nfunc * POTSYNTH_NB;
    }

  ew->tstride = round8(tsize);
  ew->nalloc = ew->nthreads;
  ew->tscratch = potsynth_aligned_alloc((size_t) ew->nthreads * ew->tstride * sizeof(double));
  if (w->nrad > 0)
    ew->rscratch = malloc(w->nrad * sizeof(double));

  /* functional values of a point for the output map, one row per thread; rows of whole
   * cache lines, so that the threads' rows share no line with each other or other data */
  if (w->omap != NULL)
    ew->oscratch = potsynth_aligned_alloc((size_t) ew->nthreads * round8(w->nfunc) * sizeof(double));

  if (ew->tscratch == NULL || (w->nrad > 0 && ew->rscratch == NULL) || (w->omap != NULL && ew->oscratch == NULL))
    {
      potsynth_eval_free(ew);
      POTSYNTH_ERROR_NULL ("unable to allocate thread scratch", POTSYNTH_ENOMEM);
    }

  return ew;
}

void
potsynth_eval_free(potsynth_eval_workspace * ew)
{
  if (ew == NULL)
    return; /* as free(NULL) */

  if (ew->key)
    free(ew->key);

  if (ew->order)
    free(ew->order);

  if (ew->count)
    free(ew->count);

  if (ew->tscratch)
    potsynth_aligned_free(ew->tscratch);

  if (ew->rscratch)
    free(ew->rscratch);

  if (ew->oscratch)
    potsynth_aligned_free(ew->oscratch);

  free(ew);
}

/*
potsynth_eval()
  Evaluate all functionals of the model at n points

Inputs: n     - number of points
        r     - radius, length n
        theta - colatitude in [0,pi] (radians), length n
        phi   - longitude (radians), any finite value, length n
        out   - (output) output-major, out[k*n + i], length nout*n (nout = number
                of functionals, or the outputs defined by a front-end)
        ew    - evaluation workspace

Return: success or error

Notes:
1) All points are validated before anything is written. POTSYNTH_EDOM is
returned if any point has theta outside [0,pi], r <= 0, (fast method) r outside
[rmin,rmax] or theta outside the colatitude range of the model, or (radial
functions of the caller) r outside the range of the functions

2) r may be NULL for a model without radial dependence

3) Points with a NaN or infinite coordinate are not an error: their outputs
are set to NaN

4) The results are bitwise identical for any number of threads and chunk size
*/

int
potsynth_eval(const size_t n, const double * r, const double * theta, const double * phi,
              double * out, potsynth_eval_workspace * ew)
{
  return eval_points(n, r, theta, phi, 0, out, ew);
}

/*
potsynth_eval_rows()
  As potsynth_eval(), with the outputs of a point next to each other: the rows
of a design matrix whose columns are the outputs. For models with many outputs
this is also the faster layout to write

Inputs: n     - number of points
        r     - radius, length n
        theta - colatitude (radians), length n
        phi   - longitude (radians), length n
        out   - (output) point-major, out[i*nout + k], length n*nout
        ew    - evaluation workspace

Return: success or error

Notes:
1) Validation and non-finite points as potsynth_eval(); the values are those
of potsynth_eval() bit for bit
*/

int
potsynth_eval_rows(const size_t n, const double * r, const double * theta, const double * phi,
                   double * out, potsynth_eval_workspace * ew)
{
  return eval_points(n, r, theta, phi, 1, out, ew);
}

/* potsynth_eval() (rows = 0) and potsynth_eval_rows() (rows = 1) */
static int
eval_points(const size_t n, const double * r, const double * theta, const double * phi,
            const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;

  if (n == 0)
    {
      return POTSYNTH_SUCCESS;
    }
  else if (theta == NULL || phi == NULL || out == NULL ||
           (r == NULL && !(w->nrad > 0 && w->rfn == NULL)))
    {
      /* the radii may be omitted only for a model without radial dependence */
      POTSYNTH_ERROR ("NULL input or output array", POTSYNTH_EINVAL);
    }
  else
    {
      int status = validate(n, r, theta, phi, ew);

      if (status)
        {
          POTSYNTH_ERROR ("theta outside [0,pi] or of the colatitude range, r <= 0, r outside [rmin,rmax] "
                          "or of the range of the radial functions, or (direct method) r so far inside a "
                          "that (a/r)^lmax overflows", status);
        }

      if (w->method == POTSYNTH_METHOD_FAST)
        status = eval_fast(n, r, theta, phi, rows, out, ew);
      else
        status = eval_direct(n, r, theta, phi, rows, out, ew);

      if (w->omap != NULL)
        eval_outputs(n, rows, out, ew);

      if (status)
        {
          /* the points passed validation, so the caller's radial functions failed on a
           * second call; their outputs are NaN, the others are valid */
          POTSYNTH_ERROR ("the radial functions of the caller failed at a point that passed validation; "
                          "its outputs are NaN", status);
        }

      return POTSYNTH_SUCCESS;
    }
}

/*
eval_outputs()
  Replace the functional values by the outputs of the front-end map, in place

Inputs: n    - number of points
        rows - 0: functional values out[c*n + i] on input, outputs out[k*n + i] on output;
               1: functional values out[i*nout + c] on input, outputs out[i*nout + k] on output
        out  - values
        ew   - evaluation workspace

Notes:
1) Each point is independent: its functional values are read before any of its
outputs are written
*/

static void
eval_outputs(const size_t n, const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  const size_t nfunc = w->nfunc;
  const size_t nout = w->nout;
  ptrdiff_t ii; /* signed, for OpenMP; long has 32 bits on Windows */

#pragma omp parallel for private(ii) schedule(static) num_threads(ew->nthreads) if (n > 100000)
  for (ii = 0; ii < (ptrdiff_t) n; ++ii)
    {
      const size_t i = (size_t) ii;
#ifdef _OPENMP
      double * v = ew->oscratch + (size_t) omp_get_thread_num() * round8(nfunc);
#else
      double * v = ew->oscratch;
#endif
      size_t c, k;

      for (c = 0; c < nfunc; ++c)
        v[c] = rows ? out[i * nout + c] : out[c * n + i];

      for (k = 0; k < nout; ++k)
        {
          const double * mk = w->omap + k * nfunc;
          double sum = 0.0;

          for (c = 0; c < nfunc; ++c)
            {
              if (mk[c] != 0.0)
                sum += mk[c] * v[c];
            }

          if (rows)
            out[i * nout + k] = sum;
          else
            out[k * n + i] = sum;
        }
    }
}

static size_t
round8(const size_t n)
{
  return (n + 7) / 8 * 8;
}

/* fast method per-thread scratch: k1[w], k2[w], acc[nlayp], (spare)[nlayp], T[ncheb], b[rho] */
static size_t
fast_scratch_size(const potsynth_workspace * w)
{
  return 2 * round8((size_t) w->w) + 2 * round8(w->nlayp) +
         round8(w->radial_workspace_p->ncheb) + round8(w->radial_workspace_p->rho);
}

static int
point_finite(const double r, const double theta, const double phi)
{
  return isfinite(r) && isfinite(theta) && isfinite(phi);
}

/* phi reduced to [0, 2 pi) */
static double
reduce_phi(const double phi)
{
  double p = fmod(phi, 2.0 * M_PI);

  if (p < 0.0)
    p += 2.0 * M_PI;

  if (p >= 2.0 * M_PI)
    p = 0.0;

  return p;
}

/*
window_origin()
  First window row and column of a point, clamped to the stored grid

Inputs: theta - colatitude (radians)
        phi   - longitude in [0,2pi) (radians)
        l1    - (output) first row
        l2    - (output) first column
        w     - workspace
*/

static void
window_origin(const double theta, const double phi, long * l1, long * l2, const potsynth_workspace * w)
{
  const long r1 = (long) ceil(theta * w->inv_h1 - w->half);
  const long c1 = (long) ceil(phi * w->inv_h2 - w->half);
  const long rmax = w->row_hi - w->w + 1;
  const long cmax = w->col_hi - w->w + 1;

  *l1 = (r1 < w->row_lo) ? w->row_lo : ((r1 > rmax) ? rmax : r1);
  *l2 = (c1 < w->col_lo) ? w->col_lo : ((c1 > cmax) ? cmax : c1);
}

/* radius of point i; 1 for a model without radial dependence evaluated without radii */
#define EVAL_R(r, i)                 (((r) != NULL) ? (r)[i] : 1.0)

/* validate all points before any output is written */
/* 1 if the points of a model with radial functions of the caller are checked against
 * [rmin, rmax] (given), 0 if against the functions themselves; a model with no radial
 * dependence (rfn NULL) needs neither */
static int
radial_range(const potsynth_workspace * w)
{
  return w->rfn == NULL || (w->rmin > 0.0 && w->rmin <= w->rmax && isfinite(w->rmax));
}

/* check one point; scratch: nrad doubles for the radial functions of the caller;
 * lnmax: largest log((a/r)^(lmax+p)) the direct sum can form without overflow */
static int
validate_point(const double ri, const double ti, const double pf, double * scratch,
               const double lnmax, const potsynth_workspace * w)
{
  const double tmax = 1.0 + 1.0e-10;
  if (!point_finite(ri, ti, pf))
    return POTSYNTH_SUCCESS; /* NaN output, not an error */

  if (ti < -POTSYNTH_THETA_TOL || ti > M_PI + POTSYNTH_THETA_TOL || !(ri > 0.0))
    return POTSYNTH_EDOM;

  /* direct method: (a/r)^l is a running product, which must not overflow for r < a */
  if (w->method != POTSYNTH_METHOD_FAST && w->nrad == 0 && ri < w->a && log(w->a / ri) > lnmax)
    return POTSYNTH_EDOM;

  /* colatitude range of the stored grid rows: strict, except at an end that is a pole */
  if (w->method == POTSYNTH_METHOD_FAST &&
      (ti < w->th_lo - ((w->th_lo == 0.0) ? POTSYNTH_THETA_TOL : 0.0) ||
       ti > w->th_hi + ((w->th_hi == M_PI) ? POTSYNTH_THETA_TOL : 0.0)))
    return POTSYNTH_EDOM;

  if (w->nrad > 0)
    {
      /* range of the radial functions of the caller: [rmin, rmax] of the model, which
       * must lie in their range (so they are called once per point, in the evaluation);
       * without a range (direct method), the functions themselves. No radial dependence
       * (rfn NULL): nothing to check, r may be absent */
      if (w->rfn == NULL)
        return POTSYNTH_SUCCESS;

      if (radial_range(w))
        {
          if (!(ri >= w->rmin * (1.0 - 1.0e-10) && ri <= w->rmax * (1.0 + 1.0e-10)))
            return POTSYNTH_EDOM;
        }
      else
        {
          size_t first, cnt;

          if (potsynth_radial_eval(w, ri, &first, &cnt, scratch) != POTSYNTH_SUCCESS)
            return POTSYNTH_EDOM;
        }
    }
  else if (w->method == POTSYNTH_METHOD_FAST)
    {
      const potsynth_radial_workspace * rad = w->radial_workspace_p;
      const double u = w->a / ri;

      if (rad->ud > 0.0)
        {
          if (fabs((u - rad->uc) / rad->ud) > tmax)
            return POTSYNTH_EDOM;
        }
      else if (fabs(u - rad->uc) > 1.0e-12 * rad->uc)
        {
          return POTSYNTH_EDOM;
        }
    }

  return POTSYNTH_SUCCESS;
}

/* validate all points before any output is written; in parallel unless the model has
 * radial functions of the caller (one scratch buffer; a Python function runs serially
 * anyway) */
static int
validate(const size_t n, const double * r, const double * theta, const double * phi,
         potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  double lnmax = HUGE_VAL;
  ptrdiff_t i;

  if (w->method != POTSYNTH_METHOD_FAST && w->nrad == 0)
    {
      /* (a/r)^(lmax + p) up to about 1e304, below DBL_MAX by a margin for the Legendre
       * values it multiplies */
      int maxpow = 0;
      size_t c;

      for (c = 0; c < w->nfunc; ++c)
        maxpow = (w->rpow[c] > maxpow) ? w->rpow[c] : maxpow;
      if (w->lmax + (size_t) maxpow > 0)
        lnmax = 700.0 / (double) (w->lmax + (size_t) maxpow);
    }

  if ((w->nrad > 0 && !radial_range(w)) || n < POTSYNTH_PAR_MIN || ew->nthreads <= 1)
    {
      for (i = 0; i < (ptrdiff_t) n; ++i)
        {
          if (validate_point(EVAL_R(r, i), theta[i], phi[i], ew->rscratch, lnmax, w) != POTSYNTH_SUCCESS)
            return POTSYNTH_EDOM;
        }

      return POTSYNTH_SUCCESS;
    }
  else
    {
      int bad = 0;

#pragma omp parallel for private(i) schedule(static) num_threads(ew->nthreads) reduction(|:bad)
      for (i = 0; i < (ptrdiff_t) n; ++i)
        bad |= (validate_point(EVAL_R(r, i), theta[i], phi[i], NULL, lnmax, w) != POTSYNTH_SUCCESS);

      return bad ? POTSYNTH_EDOM : POTSYNTH_SUCCESS;
    }
}

#ifdef POTSYNTH_HAVE_VECEXT

/* 4 doubles; aligned(8) permits unaligned access */
typedef double potsynth_v4 __attribute__((vector_size(32), aligned(8)));

/* number of functionals from which window_sum() adds node after node */
#define WINDOW_NODE_MAJOR            1024

/*
window_sum()
  acc[q] = sum_{a,b < w} k1[a] k2[b] g[a*rstride + b*nlayp + q], q < nq

Inputs: g0      - first grid value of the window (of the first functional summed)
        rstride - grid row stride
        nlayp    - padded number of functionals of a grid node (multiple of 4)
        nq      - number of functionals summed (multiple of 4)
        ww      - window width
        k1      - window weights in theta, length ww
        k2      - window weights in phi, length ww
        acc     - (output) sums, length nq

Notes:
1) Functionals are processed in blocks of 8 with 4 independent partial sums each
(over b mod 4), so that 8 multiply-add chains hide the FMA latency; all
accumulators are in vector registers
*/

static void
window_sum(const double * restrict g0, const size_t rstride, const size_t nlayp, const size_t nq,
           const size_t ww, const double * restrict k1, const double * restrict k2, double * restrict acc)
{
  const potsynth_v4 zero = { 0.0, 0.0, 0.0, 0.0 };
  size_t q = 0, a, b;

  /* many functionals (many fields on one grid): the functionals of a node are too long to
     be read in blocks of 8 from all nodes at once, so node after node is added to
     the sums, each read from start to end */
  if (nq >= WINDOW_NODE_MAJOR)
    {
      for (q = 0; q < nq; q += 4)
        *(potsynth_v4 *) (acc + q) = zero;

      for (a = 0; a < ww; ++a)
        {
          for (b = 0; b < ww; ++b)
            {
              const double wab = k1[a] * k2[b];
              const double * g = g0 + a * rstride + b * nlayp;

              for (q = 0; q < nq; q += 4)
                *(potsynth_v4 *) (acc + q) += wab * *(const potsynth_v4 *) (g + q);
            }
        }

      return;
    }

  /* blocks of 8 functionals */
  for (; q + 8 <= nq; q += 8)
    {
      potsynth_v4 s0a = zero, s0b = zero, s1a = zero, s1b = zero;
      potsynth_v4 s2a = zero, s2b = zero, s3a = zero, s3b = zero;

      for (a = 0; a < ww; ++a)
        {
          const double wa = k1[a];
          const double * g = g0 + a * rstride + q;

          for (b = 0; b + 4 <= ww; b += 4)
            {
              const potsynth_v4 * p0 = (const potsynth_v4 *) (g + b * nlayp);
              const potsynth_v4 * p1 = (const potsynth_v4 *) (g + (b + 1) * nlayp);
              const potsynth_v4 * p2 = (const potsynth_v4 *) (g + (b + 2) * nlayp);
              const potsynth_v4 * p3 = (const potsynth_v4 *) (g + (b + 3) * nlayp);
              const double w0 = wa * k2[b], w1 = wa * k2[b + 1];
              const double w2 = wa * k2[b + 2], w3 = wa * k2[b + 3];

              s0a += w0 * p0[0];
              s0b += w0 * p0[1];
              s1a += w1 * p1[0];
              s1b += w1 * p1[1];
              s2a += w2 * p2[0];
              s2b += w2 * p2[1];
              s3a += w3 * p3[0];
              s3b += w3 * p3[1];
            }

          for (; b < ww; ++b)
            {
              const potsynth_v4 * p0 = (const potsynth_v4 *) (g + b * nlayp);
              const double w0 = wa * k2[b];

              s0a += w0 * p0[0];
              s0b += w0 * p0[1];
            }
        }

      *(potsynth_v4 *) (acc + q) = (s0a + s1a) + (s2a + s3a);
      *(potsynth_v4 *) (acc + q + 4) = (s0b + s1b) + (s2b + s3b);
    }

  /* remaining block of 4 functionals */
  for (; q + 4 <= nq; q += 4)
    {
      potsynth_v4 s0 = zero, s1 = zero, s2 = zero, s3 = zero;

      for (a = 0; a < ww; ++a)
        {
          const double wa = k1[a];
          const double * g = g0 + a * rstride + q;

          for (b = 0; b + 4 <= ww; b += 4)
            {
              s0 += (wa * k2[b]) * *(const potsynth_v4 *) (g + b * nlayp);
              s1 += (wa * k2[b + 1]) * *(const potsynth_v4 *) (g + (b + 1) * nlayp);
              s2 += (wa * k2[b + 2]) * *(const potsynth_v4 *) (g + (b + 2) * nlayp);
              s3 += (wa * k2[b + 3]) * *(const potsynth_v4 *) (g + (b + 3) * nlayp);
            }

          for (; b < ww; ++b)
            s0 += (wa * k2[b]) * *(const potsynth_v4 *) (g + b * nlayp);
        }

      *(potsynth_v4 *) (acc + q) = (s0 + s1) + (s2 + s3);
    }
}

#else

/* portable version of window_sum() */
static void
window_sum(const double * restrict g0, const size_t rstride, const size_t nlayp, const size_t nq,
           const size_t ww, const double * restrict k1, const double * restrict k2, double * restrict acc)
{
  size_t q, a, b;

  for (q = 0; q < nq; ++q)
    acc[q] = 0.0;

  for (a = 0; a < ww; ++a)
    {
      for (b = 0; b < ww; ++b)
        {
          const double wab = k1[a] * k2[b];
          const double * g = g0 + a * rstride + b * nlayp;

          for (q = 0; q < nq; ++q)
            acc[q] += wab * g[q];
        }
    }
}

#endif /* POTSYNTH_HAVE_VECEXT */

/*
fast_point()
  Evaluate all functionals at one point with the fast method

Inputs: r       - radius
        theta   - colatitude (radians)
        phi     - longitude (radians)
        ldo     - output stride between functionals
        out     - (output) out[c*ldo]
        scratch - per-thread scratch space
        w       - workspace

Return: success, or POTSYNTH_EDOM if the radial functions of the caller failed
        at the point (its outputs are then NaN)
*/

static int
fast_point(const double r, const double theta, const double phi, const size_t ldo,
           double * out, double * scratch, const potsynth_workspace * w)
{
  const potsynth_radial_workspace * rad = w->radial_workspace_p;
  const size_t ww = (size_t) w->w;
  const size_t nlayp = w->nlayp;
  const size_t rho = rad->rho;
  const size_t ncheb = rad->ncheb;
  const double ihalf = 1.0 / w->half;
  double * k1 = scratch;
  double * k2 = k1 + round8(ww);
  double * acc = k2 + round8(ww);
  double * T = acc + 2 * round8(nlayp);
  double * b = T + round8(ncheb);
  double ph, d1, d2, t;
  long l1, l2;
  size_t a, i, k, c;

  if (!point_finite(r, theta, phi))
    {
      for (c = 0; c < w->nfunc; ++c)
        out[c * ldo] = NAN;

      return POTSYNTH_SUCCESS; /* NaN output, not an error */
    }

  ph = reduce_phi(phi);

  window_origin(theta, ph, &l1, &l2, w);

  /* position relative to the first node of the window, theta nf / (2 pi) - l1. Rounding the
     product before the subtraction would lose the last digits of the angle, which a field
     with a steep gradient shows at the tightest tolerances (the radial bound assumes the
     point is where the caller put it). nf / (2 pi) is the sum of two doubles and the
     subtraction is inside a fused multiply-add */
  {
    static const double i2pi_h = 0x1.45f306dc9c883p-3, i2pi_l = -0x1.6b01ec5417056p-57;
    const double n1 = (double) w->nf1, n2 = (double) w->nf2;
    const double p1 = n1 * i2pi_h, q1 = fma(n1, i2pi_h, -p1) + n1 * i2pi_l;
    const double p2 = n2 * i2pi_h, q2 = fma(n2, i2pi_h, -p2) + n2 * i2pi_l;

    d1 = fma(theta, p1, -(double) l1) + theta * q1;
    d2 = fma(ph, p2, -(double) l2) + ph * q2;
  }

  /* window weights */
  for (a = 0; a < ww; ++a)
    {
      k1[a] = potsynth_window((d1 - (double) a) * ihalf, w->beta);
      k2[a] = potsynth_window((d2 - (double) a) * ihalf, w->beta);
    }

  /* radial functions of the caller: the window sum covers the layers of the
     functions that are nonzero at r (the functionals of a function are next to each
     other), from a multiple of 4 to a multiple of 4 */
  if (w->nrad > 0)
    {
      const size_t nfunc = w->nfunc;
      size_t first, cnt, start, end, j;

      if (potsynth_radial_eval(w, r, &first, &cnt, b) != POTSYNTH_SUCCESS)
        {
          for (c = 0; c < nfunc; ++c)
            out[c * ldo] = NAN;
          return POTSYNTH_EDOM;
        }

      start = (first * nfunc) & ~((size_t) 3);
      end = ((first + cnt) * nfunc + 3) & ~((size_t) 3);

      window_sum(w->grid + ((size_t) (l1 - w->row_lo) * w->ncols + (size_t) (l2 - w->col_lo)) * nlayp + start,
                 w->ncols * nlayp, nlayp, end - start, ww, k1, k2, acc);

      for (c = 0; c < nfunc; ++c)
        {
          double sum = 0.0;

          for (j = 0; j < cnt; ++j)
            sum += b[j] * acc[(first + j) * nfunc + c - start];

          out[c * ldo] = sum;
        }

      return POTSYNTH_SUCCESS;
    }

  /* w-by-w window sum, all functionals */
  window_sum(w->grid + ((size_t) (l1 - w->row_lo) * w->ncols + (size_t) (l2 - w->col_lo)) * nlayp,
             w->ncols * nlayp, nlayp, nlayp, ww, k1, k2, acc);

  /* radial values b_i(t) */
  if (rad->ud > 0.0)
    {
      /* (a/r - uc) / ud without the rounding of a/r, which a function of high degree
         multiplies by its degree */
      t = fma(-rad->uc, r, w->a) / (rad->ud * r);
      t = (t > 1.0) ? 1.0 : ((t < -1.0) ? -1.0 : t);
    }
  else
    {
      t = 0.0;
    }

  T[0] = 1.0;
  if (ncheb > 1)
    T[1] = t;
  for (k = 2; k < ncheb; ++k)
    T[k] = 2.0 * t * T[k - 1] - T[k - 2];

  for (i = 0; i < rho; ++i)
    {
      const double * basis = rad->basis + i * ncheb;
      double sum = 0.0;

      for (k = 0; k < ncheb; ++k)
        sum += basis[k] * T[k];

      b[i] = sum;
    }

  /* radial sum */
  for (c = 0; c < w->nfunc; ++c)
    {
      double sum = 0.0;

      for (i = 0; i < rho; ++i)
        sum += b[i] * acc[c * rho + i];

      out[c * ldo] = sum;
    }

  return POTSYNTH_SUCCESS;
}

/*
eval_fast()
  Fast method evaluation: chunks of points, counting sort by grid block,
parallel over blocks of sorted points. rows = 0: output-major, out[c*n + i];
rows = 1: point-major, out[i*nfunc + c]
*/

static int
eval_fast(const size_t n, const double * r, const double * theta, const double * phi,
          const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  const size_t nbc = w->ncols / POTSYNTH_SORT_BLOCK + 1;
  int fail = 0;
  size_t s0;

  for (s0 = 0; s0 < n; s0 += ew->chunk)
    {
      const size_t nc = (n - s0 < ew->chunk) ? n - s0 : ew->chunk;
      const double * rc = (r != NULL) ? r + s0 : NULL;
      const double * tc = theta + s0;
      const double * pc = phi + s0;
      const long nblk = (long) ((nc + POTSYNTH_PAR_BLOCK - 1) / POTSYNTH_PAR_BLOCK);
      size_t i, k;
      long blk;
      ptrdiff_t ip; /* a chunk holds up to UINT32_MAX points: more than a long on Windows */

      /* counting sort by grid block: the keys in parallel (each needs the window origin),
       * the counts and the order serially, so the order does not depend on the threads */
#pragma omp parallel for private(ip) schedule(static) num_threads(ew->nthreads) if (nc >= POTSYNTH_PAR_MIN)
      for (ip = 0; ip < (ptrdiff_t) nc; ++ip)
        {
          const size_t ii = (size_t) ip;
          size_t key;

          if (point_finite(EVAL_R(rc, ii), tc[ii], pc[ii]))
            {
              long l1, l2;

              window_origin(tc[ii], reduce_phi(pc[ii]), &l1, &l2, w);
              key = (size_t) (l1 - w->row_lo) / POTSYNTH_SORT_BLOCK * nbc +
                    (size_t) (l2 - w->col_lo) / POTSYNTH_SORT_BLOCK;
            }
          else
            {
              key = ew->nbins - 1;
            }

          ew->key[ii] = (uint32_t) key;
        }

      memset(ew->count, 0, (ew->nbins + 1) * sizeof(size_t));
      for (i = 0; i < nc; ++i)
        ++(ew->count[ew->key[i] + 1]);

      for (k = 0; k < ew->nbins; ++k)
        ew->count[k + 1] += ew->count[k];

      for (i = 0; i < nc; ++i)
        ew->order[ew->count[ew->key[i]]++] = (uint32_t) i;

#pragma omp parallel for private(blk) schedule(dynamic, 4) num_threads(ew->nthreads) reduction(|:fail)
      for (blk = 0; blk < nblk; ++blk)
        {
#ifdef _OPENMP
          double * scratch = ew->tscratch + (size_t) omp_get_thread_num() * ew->tstride;
#else
          double * scratch = ew->tscratch;
#endif
          const size_t j0 = (size_t) blk * POTSYNTH_PAR_BLOCK;
          const size_t j1 = (j0 + POTSYNTH_PAR_BLOCK < nc) ? j0 + POTSYNTH_PAR_BLOCK : nc;
          size_t jj;

          for (jj = j0; jj < j1; ++jj)
            {
              const size_t idx = ew->order[jj];
              if (rows)
                fail |= fast_point(EVAL_R(rc, idx), tc[idx], pc[idx], 1, out + (s0 + idx) * w->nout, scratch, w);
              else
                fail |= fast_point(EVAL_R(rc, idx), tc[idx], pc[idx], n, out + s0 + idx, scratch, w);
            }
        }
    }

  return fail ? POTSYNTH_EDOM : POTSYNTH_SUCCESS;
}

/*
eval_direct()
  Direct method evaluation: blocks of POTSYNTH_NB points in parallel. rows = 0:
output-major, out[c*n + i]; rows = 1: point-major, out[i*nout + c]
*/

static int
eval_direct(const size_t n, const double * r, const double * theta, const double * phi,
            const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  const size_t nfunc = w->nfunc;
  const long nblk = (long) ((n + POTSYNTH_NB - 1) / POTSYNTH_NB);
  /* units of 16 blocks keep the scheduling cost low for many points; a few thousand
   * points (e.g. the window check after set-up) are shared out block by block */
  const int unit = (nblk >= 64L * ew->nthreads) ? 16 : 1;
  int fail = 0;
  long blk;

#pragma omp parallel for private(blk) schedule(dynamic, unit) num_threads(ew->nthreads) reduction(|:fail)
  for (blk = 0; blk < nblk; ++blk)
    {
#ifdef _OPENMP
      double * scratch = ew->tscratch + (size_t) omp_get_thread_num() * ew->tstride;
#else
      double * scratch = ew->tscratch;
#endif
      /* values of a block for the point-major layout, after the scratch space of the block */
      double * buf = scratch + potsynth_direct_scratch_size(w);
      const size_t j0 = (size_t) blk * POTSYNTH_NB;
      const size_t nb = (j0 + POTSYNTH_NB < n) ? POTSYNTH_NB : n - j0;
      double rb[POTSYNTH_NB], tb[POTSYNTH_NB], pb[POTSYNTH_NB];
      int bad[POTSYNTH_NB];
      size_t j, c;

      double rgood = w->a;
      size_t ngood = 0;

      /* non-finite points are replaced by a harmless one and flagged; its radius is that
       * of a valid point of the block, which is inside the range of radial functions of
       * the caller */
      for (j = 0; j < nb; ++j)
        {
          const double rj = EVAL_R(r, j0 + j);

          bad[j] = !point_finite(rj, theta[j0 + j], phi[j0 + j]);
          if (!bad[j] && ngood++ == 0)
            rgood = rj;
        }

      for (j = 0; j < nb; ++j)
        {
          rb[j] = bad[j] ? rgood : EVAL_R(r, j0 + j);
          tb[j] = bad[j] ? 0.5 * M_PI : theta[j0 + j];
          pb[j] = bad[j] ? 0.0 : phi[j0 + j];
        }

      if (ngood == 0)
        {
          /* no valid point: all outputs NaN */
          for (j = 0; j < nb; ++j)
            {
              for (c = 0; c < nfunc; ++c)
                {
                  if (rows)
                    out[(j0 + j) * w->nout + c] = NAN;
                  else
                    out[c * n + j0 + j] = NAN;
                }
            }

          continue;
        }

      if (rows)
        {
          fail |= potsynth_direct_block(nb, rb, tb, pb, POTSYNTH_NB, buf, scratch, w);

          for (j = 0; j < nb; ++j)
            {
              double * row = out + (j0 + j) * w->nout;

              for (c = 0; c < nfunc; ++c)
                row[c] = bad[j] ? NAN : buf[c * POTSYNTH_NB + j];
            }
        }
      else
        {
          fail |= potsynth_direct_block(nb, rb, tb, pb, n, out + j0, scratch, w);

          for (j = 0; j < nb; ++j)
            {
              if (bad[j])
                {
                  for (c = 0; c < nfunc; ++c)
                    out[c * n + j0 + j] = NAN;
                }
            }
        }
    }

  return fail ? POTSYNTH_EDOM : POTSYNTH_SUCCESS;
}
