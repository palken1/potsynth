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
 * A chunk is large enough that the grid passes through the cache once for many
 * points, and its blocks are as small as the number of points allows.
 *
 * All inputs are validated before anything is written to the output;
 * non-finite inputs (NaN/Inf) give NaN outputs; grid indices are clamped, so no
 * input can read out of bounds. The poles need no special treatment: the grid
 * is a smooth periodic function on the doubled sphere, and windows straddling a
 * pole read the stored margin rows. Evaluation allocates only the sort arrays
 * of the fast method, when a call has more points than the calls before it.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"

#define POTSYNTH_PAR_BLOCK           256         /* points per parallel work unit */
#define POTSYNTH_CHUNK_MIN           (1u << 18)  /* smallest default number of points per chunk */
#define POTSYNTH_CHUNK_GRID          256         /* default chunk: one point per this many bytes of grid */
#define POTSYNTH_SPARSE              8           /* points per window area below which the next window is requested */
#define POTSYNTH_AHEAD               4           /* points ahead whose memory is requested */
#define POTSYNTH_SORT_THREADS        8           /* threads that sort a chunk, at most (sort_threads()) */

/* a point may lie this far outside the radial range of the model, relative to the range
 * (in a/r, half its width) or, with radial functions of the caller, to r: the rounding of a
 * radius computed by the caller. It is evaluated at the end of the range */
#define EVAL_RANGE_TOL               1.0e-10
/* a model of one radius (rmin = rmax): relative distance of a/r from it. Smaller, because
 * such a model has no radial dependence to follow the point */
#define EVAL_RADIUS_TOL              1.0e-12

/* radius of point i; 1 for a model without radial dependence evaluated without radii */
#define EVAL_R(r, i)                 (((r) != NULL) ? (r)[i] : 1.0)

/* why a point is outside the domain of a model (validate_point()) */
enum { POINT_OK = 0, POINT_THETA, POINT_R_SIGN, POINT_R_OVERFLOW, POINT_THETA_RANGE, POINT_R_RANGE,
       POINT_R_FUNCTIONS };

static size_t round8(const size_t n);
static size_t fast_scratch_size(const potsynth_workspace * w);
static int point_finite(const double r, const double theta, const double phi);
static double reduce_phi(const double phi);
static void window_origin(const double theta, const double phi, long * l1, long * l2,
                          const potsynth_workspace * w);
static int validate(const size_t n, const double * r, const double * theta, const double * phi,
                    potsynth_eval_workspace * ew, size_t * ibad);
static void window_sum(const double * g0, const size_t rstride, const size_t nlayp, const size_t nq,
                       const size_t ww, const double * wab, double * acc);
static int fast_point(const double r, const double theta, const double phi, const size_t ldo,
                      double * out, double * scratch, const potsynth_workspace * w);
static size_t sort_bins(const potsynth_workspace * w, const size_t nc, const int nts, int * shift);
static int sort_reserve(const size_t n, potsynth_eval_workspace * ew);
static void sort_chunk(const size_t nc, const double * rc, const double * tc, const double * pc,
                       potsynth_eval_workspace * ew);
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

2) The default chunk of the fast method is one point per POTSYNTH_CHUNK_GRID
bytes of grid, and at least POTSYNTH_CHUNK_MIN. The sort arrays (about 10 bytes
per point of a chunk) are allocated by the first call with that many points
*/

potsynth_eval_workspace *
potsynth_eval_alloc(const size_t chunk, const potsynth_workspace * w)
{
  potsynth_eval_workspace * ew;
  size_t tsize;

  if (w == NULL)
    {
      /* e.g. the result of a set-up that failed */
      POTSYNTH_ERROR_NULL ("model must be given", POTSYNTH_EINVAL);
    }

  ew = calloc(1, sizeof(potsynth_eval_workspace));
  if (ew == NULL)
    {
      POTSYNTH_ERROR_NULL ("unable to allocate evaluation workspace", POTSYNTH_ENOMEM);
    }

  ew->w = w;
  ew->nthreads = w->nthreads;
  ew->chunk = chunk;

  if (w->method == POTSYNTH_METHOD_FAST)
    {
      tsize = fast_scratch_size(w);

      /* default chunk: the sorted points of a chunk pass over the whole grid, which
       * for a large grid is read from memory each time; with one point per
       * POTSYNTH_CHUNK_GRID bytes of grid that costs little per point. The sort arrays
       * are allocated when a call has that many points */
      if (chunk == 0)
        {
          const size_t g = w->nrows * w->ncols * w->nlayp * sizeof(double) / POTSYNTH_CHUNK_GRID;

          ew->chunk = (g > POTSYNTH_CHUNK_MIN) ? g : POTSYNTH_CHUNK_MIN;
        }
    }
  else
    {
      /* and the values of a block for the point-major layout */
      tsize = potsynth_direct_scratch_size(w) + w->nfunc * POTSYNTH_NB;
    }

  if (ew->chunk == 0)
    ew->chunk = POTSYNTH_CHUNK_MIN; /* direct method: not used */
  if (ew->chunk > UINT32_MAX)
    ew->chunk = UINT32_MAX;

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

  free(ew->key);
  free(ew->order);
  free(ew->hist);
  potsynth_aligned_free(ew->tscratch);
  free(ew->rscratch);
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

5) POTSYNTH_ENOMEM is returned, before anything is written, if the sort arrays
of the fast method cannot be allocated (sort_reserve())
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

/* message of a point outside the domain of a model: which point, and why */
static void
point_message(const int cause, const size_t i, const double r, const double theta, const double phi,
              const potsynth_workspace * w, char * msg, const size_t size)
{
  const int n = snprintf(msg, size, "point %zu (r = %.12g, theta = %.12g, phi = %.12g): ", i, r, theta, phi);
  char * p = msg + ((n > 0 && (size_t) n < size) ? (size_t) n : 0);
  const size_t left = size - (size_t) (p - msg);

  switch (cause)
    {
      case POINT_THETA:
        snprintf(p, left, "theta outside [0, pi]");
        break;

      case POINT_R_SIGN:
        snprintf(p, left, "r <= 0");
        break;

      case POINT_R_OVERFLOW:
        snprintf(p, left, "(direct method) r so far inside a = %.12g that (a/r)^lmax overflows", w->a);
        break;

      case POINT_THETA_RANGE:
        snprintf(p, left, "theta outside the colatitude range [%.12g, %.12g] of the model", w->th_lo, w->th_hi);
        break;

      case POINT_R_RANGE:
        snprintf(p, left, "r outside [rmin, rmax] = [%.12g, %.12g] of the model", w->rmin, w->rmax);
        break;

      default: /* POINT_R_FUNCTIONS */
        snprintf(p, left, "r outside the range of the radial functions");
        break;
    }
}

/* potsynth_eval() (rows = 0) and potsynth_eval_rows() (rows = 1) */
static int
eval_points(const size_t n, const double * r, const double * theta, const double * phi,
            const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = (ew != NULL) ? ew->w : NULL;

  if (ew == NULL)
    {
      POTSYNTH_ERROR ("evaluation workspace must be given", POTSYNTH_EINVAL);
    }
  else if (n == 0)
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
      size_t ibad = 0;
      const int cause = validate(n, r, theta, phi, ew, &ibad);
      int status;

      if (cause != POINT_OK)
        {
          char msg[320];

          point_message(cause, ibad, EVAL_R(r, ibad), theta[ibad], phi[ibad], w, msg, sizeof(msg));
          POTSYNTH_ERROR (msg, POTSYNTH_EDOM);
        }

      if (w->method == POTSYNTH_METHOD_FAST && sort_reserve(n, ew) != POTSYNTH_SUCCESS)
        {
          POTSYNTH_ERROR ("unable to allocate the sort arrays", POTSYNTH_ENOMEM);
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

/* fast method per-thread scratch: k1[w], k2[w], acc[nlayp], (spare)[nlayp], T[ncheb], b[rho],
 * wab[w*w] */
static size_t
fast_scratch_size(const potsynth_workspace * w)
{
  return 2 * round8((size_t) w->w) + 2 * round8(w->nlayp) +
         round8(w->radial_workspace_p->ncheb) + round8(w->radial_workspace_p->rho) +
         round8((size_t) w->w * (size_t) w->w);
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
  double p;

  if (phi >= 0.0 && phi < 2.0 * M_PI)
    return phi; /* the usual case, without the division of fmod() */

  p = fmod(phi, 2.0 * M_PI);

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

/* 1 if the points of a model with radial functions of the caller are checked against
 * [rmin, rmax] (given), 0 if against the functions themselves; a model with no radial
 * dependence (rfn NULL) needs neither */
static int
radial_range(const potsynth_workspace * w)
{
  return w->rfn == NULL || (w->rmin > 0.0 && w->rmin <= w->rmax && isfinite(w->rmax));
}

/* check one point: POINT_OK, or why it is outside the domain of the model. scratch: nrad
 * doubles for the radial functions of the caller; lnmax: largest log((a/r)^(lmax+p)) the
 * direct sum can form without overflow */
static int
validate_point(const double ri, const double ti, const double pf, double * scratch,
               const double lnmax, const potsynth_workspace * w)
{
  const double tmax = 1.0 + EVAL_RANGE_TOL;
  if (!point_finite(ri, ti, pf))
    return POINT_OK; /* NaN output, not an error */

  if (ti < -POTSYNTH_THETA_TOL || ti > M_PI + POTSYNTH_THETA_TOL)
    return POINT_THETA;
  else if (!(ri > 0.0))
    return POINT_R_SIGN;

  /* direct method: (a/r)^l is a running product, which must not overflow for r < a */
  if (w->method != POTSYNTH_METHOD_FAST && w->nrad == 0 && ri < w->a && log(w->a / ri) > lnmax)
    return POINT_R_OVERFLOW;

  /* colatitude range of the stored grid rows: strict, except at an end that is a pole */
  if (w->method == POTSYNTH_METHOD_FAST &&
      (ti < w->th_lo - ((w->th_lo == 0.0) ? POTSYNTH_THETA_TOL : 0.0) ||
       ti > w->th_hi + ((w->th_hi == M_PI) ? POTSYNTH_THETA_TOL : 0.0)))
    return POINT_THETA_RANGE;

  if (w->nrad > 0)
    {
      /* range of the radial functions of the caller: [rmin, rmax] of the model, which
       * must lie in their range (so they are called once per point, in the evaluation);
       * without a range (direct method), the functions themselves. No radial dependence
       * (rfn NULL): nothing to check, r may be absent */
      if (w->rfn == NULL)
        return POINT_OK;

      if (radial_range(w))
        {
          if (!(ri >= w->rmin * (1.0 - EVAL_RANGE_TOL) && ri <= w->rmax * (1.0 + EVAL_RANGE_TOL)))
            return POINT_R_RANGE;
        }
      else
        {
          size_t first, cnt;

          if (potsynth_radial_eval(w, ri, &first, &cnt, scratch) != POTSYNTH_SUCCESS)
            return POINT_R_FUNCTIONS;
        }
    }
  else if (w->method == POTSYNTH_METHOD_FAST)
    {
      const potsynth_radial_workspace * rad = w->radial_workspace_p;
      const double u = w->a / ri;

      /* inside the range given at set-up. The tests in a/r below allow for the rounding
       * of a radius at an end of the shell, relative to its width; in a shell a few units
       * in the last place thick the rounding of its center is a fraction of the width,
       * and they would refuse its ends */
      if (ri >= w->rmin && ri <= w->rmax)
        return POINT_OK;

      if (rad->ud > 0.0)
        {
          if (fabs((u - rad->uc) / rad->ud) > tmax)
            return POINT_R_RANGE;
        }
      else if (fabs(u - rad->uc) > EVAL_RADIUS_TOL * rad->uc)
        {
          return POINT_R_RANGE;
        }
    }

  return POINT_OK;
}

/* validate all points before any output is written; in parallel unless the model has
 * radial functions of the caller (one scratch buffer; a Python function runs serially
 * anyway) */
static int
validate(const size_t n, const double * r, const double * theta, const double * phi,
         potsynth_eval_workspace * ew, size_t * ibad)
{
  const potsynth_workspace * w = ew->w;
  double lnmax = HUGE_VAL;
  double * scratch = NULL;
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
      scratch = ew->rscratch;
    }
  else
    {
      int bad = 0;

#pragma omp parallel for private(i) schedule(static) num_threads(ew->nthreads) reduction(|:bad)
      for (i = 0; i < (ptrdiff_t) n; ++i)
        bad |= (validate_point(EVAL_R(r, i), theta[i], phi[i], NULL, lnmax, w) != POINT_OK);

      if (!bad)
        return POINT_OK;
    }

  /* one after the other: all points of a short call, or to the first point that fails */
  for (i = 0; i < (ptrdiff_t) n; ++i)
    {
      const int cause = validate_point(EVAL_R(r, i), theta[i], phi[i], scratch, lnmax, w);

      if (cause != POINT_OK)
        {
          *ibad = (size_t) i;
          return cause;
        }
    }

  return POINT_OK;
}

#ifdef POTSYNTH_HAVE_VECEXT

/* the window sum reads the layers of a node 4 at a time */
_Static_assert(POTSYNTH_LAYER_ALIGN % 4 == 0, "window_sum() assumes layers padded to a multiple of 4");

/* number of functionals from which window_sum() adds to sums in memory */
#define WINDOW_NODE_MAJOR            1024

/* largest number of vectors (of 4 functionals) of a block of window_block() */
#define WINDOW_VMAX                  12

/*
window_block()
  Window sum of a block of 4 V functionals, node after node: each node is read
once from start to end, and the V vectors of sums stay in registers

Inputs: g0      - first grid value of the window (of the first functional of the block)
        rstride - grid row stride
        nlayp   - padded number of functionals of a grid node
        ww      - window width
        wab     - window weights of the nodes
        acc     - (output) sums, length 4 V
        V       - number of vectors of 4 functionals, 1 to WINDOW_VMAX (constant)
        P       - number of partial sums, over the node index mod P (constant)

Notes:
1) A sum is a chain of multiply-adds, each waiting for the one before (4 cycles
on current processors, which start 2 per cycle): V P of 8 or more chains keep
the multiply-add units busy. Few functionals are therefore summed in several
partial sums

2) V and P are constants at each call and the function is inlined, so that the
loops over v and p are unrolled and s[][] is held in registers
*/

static inline __attribute__((always_inline)) void
window_block(const double * restrict g0, const size_t rstride, const size_t nlayp, const size_t ww,
             const double * restrict wab, double * restrict acc, const int V, const int P)
{
  const potsynth_v4 zero = { 0.0, 0.0, 0.0, 0.0 };
  potsynth_v4 s[8][WINDOW_VMAX];
  size_t a, b;
  int v, p;

  for (p = 0; p < P; ++p)
    for (v = 0; v < V; ++v)
      s[p][v] = zero;

  for (a = 0; a < ww; ++a)
    {
      const double * wr = wab + a * ww;
      const double * g = g0 + a * rstride;

      for (b = 0; b + (size_t) P <= ww; b += (size_t) P)
        {
          for (p = 0; p < P; ++p)
            {
              const potsynth_v4 * gp = (const potsynth_v4 *) (g + (b + (size_t) p) * nlayp);
              const double wn = wr[b + (size_t) p];

              for (v = 0; v < V; ++v)
                s[p][v] += wn * gp[v];
            }
        }

      /* the last nodes of the row (fewer than P) */
      for (p = 0; p < P - 1; ++p)
        {
          if (b + (size_t) p < ww)
            {
              const potsynth_v4 * gp = (const potsynth_v4 *) (g + (b + (size_t) p) * nlayp);
              const double wn = wr[b + (size_t) p];

              for (v = 0; v < V; ++v)
                s[p][v] += wn * gp[v];
            }
        }
    }

  for (p = 1; p < P; ++p)
    for (v = 0; v < V; ++v)
      s[0][v] += s[p][v];

  for (v = 0; v < V; ++v)
    *(potsynth_v4 *) (acc + 4 * v) = s[0][v];
}

/*
window_sum()
  acc[q] = sum_{a,b < w} wab[a*w + b] g[a*rstride + b*nlayp + q], q < nq

Inputs: g0      - first grid value of the window (of the first functional summed)
        rstride - grid row stride
        nlayp   - padded number of functionals of a grid node (multiple of 4)
        nq      - number of functionals summed (multiple of 4)
        ww      - window width
        wab     - window weights of the nodes, wab[a*ww + b] = k1[a] k2[b] (theta, phi)
        acc     - (output) sums, length nq

Notes:
1) Up to 4 WINDOW_VMAX functionals are summed in one pass over the window, in
which the grid is read in the order it is stored (see window_block()); more
functionals take several passes of 32

2) The weights of the nodes are formed once per point by the caller and not in
each block of functionals: the products would compete with the multiply-adds
for the same execution ports
*/

static void
window_sum(const double * restrict g0, const size_t rstride, const size_t nlayp, const size_t nq,
           const size_t ww, const double * restrict wab, double * restrict acc)
{
  size_t nv = nq / 4; /* vectors still to sum */
  size_t q = 0, a, b;

  /* many functionals (many fields on one grid): node after node is added to sums in
     memory, each node read from start to end */
  if (nq >= WINDOW_NODE_MAJOR)
    {
      const potsynth_v4 zero = { 0.0, 0.0, 0.0, 0.0 };

      for (q = 0; q < nq; q += 4)
        *(potsynth_v4 *) (acc + q) = zero;

      for (a = 0; a < ww; ++a)
        {
          for (b = 0; b < ww; ++b)
            {
              const double wn = wab[a * ww + b];
              const double * g = g0 + a * rstride + b * nlayp;

              for (q = 0; q < nq; q += 4)
                *(potsynth_v4 *) (acc + q) += wn * *(const potsynth_v4 *) (g + q);
            }
        }

      return;
    }

  /* passes of 8 vectors while more than one block is left */
  for (; nv > WINDOW_VMAX; nv -= 8, q += 32)
    window_block(g0 + q, rstride, nlayp, ww, wab, acc + q, 8, 1);

#define WINDOW_CASE(V, P)                                                              \
  case V:                                                                              \
    window_block(g0 + q, rstride, nlayp, ww, wab, acc + q, V, P);                      \
    break

  switch (nv)
    {
      WINDOW_CASE (1, 8);
      WINDOW_CASE (2, 4);
      WINDOW_CASE (3, 3);
      WINDOW_CASE (4, 2);
      WINDOW_CASE (5, 2);
      WINDOW_CASE (6, 2);
      WINDOW_CASE (7, 1);
      WINDOW_CASE (8, 1);
      WINDOW_CASE (9, 1);
      WINDOW_CASE (10, 1);
      WINDOW_CASE (11, 1);
      WINDOW_CASE (12, 1);
      default:
        break; /* nq = 0 */
    }

#undef WINDOW_CASE
}

#else

/* portable version of window_sum() */
static void
window_sum(const double * restrict g0, const size_t rstride, const size_t nlayp, const size_t nq,
           const size_t ww, const double * restrict wab, double * restrict acc)
{
  size_t q, a, b;

  for (q = 0; q < nq; ++q)
    acc[q] = 0.0;

  for (a = 0; a < ww; ++a)
    {
      for (b = 0; b < ww; ++b)
        {
          const double wn = wab[a * ww + b];
          const double * g = g0 + a * rstride + b * nlayp;

          for (q = 0; q < nq; ++q)
            acc[q] += wn * g[q];
        }
    }
}

#endif /* POTSYNTH_HAVE_VECEXT */

#ifdef POTSYNTH_HAVE_VECEXT

/* the bits of 4 doubles */
typedef unsigned long long potsynth_u4 __attribute__((vector_size(32), aligned(8)));

/*
exp_v4()
  exp(x) of 4 values, -700 <= x <= 0, to about one unit in the last place

Notes:
1) x = k log(2) + r with |r| <= log(2)/2: exp(r) is its Taylor series of degree
13 (the next term is below 5e-18) and 2^k is written into the exponent bits

2) k is rounded by adding 1.5 2^52, after which the low bits of the sum hold k.
log(2) is the sum of two doubles, the first with enough zero bits at its end
that its product with k is exact (as in fdlibm)
*/

static inline potsynth_v4
exp_v4(const potsynth_v4 x)
{
  static const double log2_hi = 0x1.62e42feep-1, log2_lo = 0x1.a39ef35793c76p-33;
  static const double ilog2 = 0x1.71547652b82fep+0, shift = 0x1.8p+52;
  static const double c[14] = { 1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0,
                                1.0 / 5040.0, 1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0,
                                1.0 / 39916800.0, 1.0 / 479001600.0, 1.0 / 6227020800.0 };
  const potsynth_v4 ks = x * ilog2 + shift;
  const potsynth_v4 k = ks - shift;
  const potsynth_v4 r = (x - k * log2_hi) - k * log2_lo;
  const potsynth_v4 r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
  /* the series in pairs, fours and eights of terms, which do not wait for each other */
  const potsynth_v4 p0 = (c[0] + c[1] * r) + (c[2] + c[3] * r) * r2;
  const potsynth_v4 p1 = (c[4] + c[5] * r) + (c[6] + c[7] * r) * r2;
  const potsynth_v4 p2 = (c[8] + c[9] * r) + (c[10] + c[11] * r) * r2;
  const potsynth_v4 p3 = c[12] + c[13] * r;
  const potsynth_v4 p = (p0 + p1 * r4) + (p2 + p3 * r4) * r8;

  return p * (potsynth_v4) (((potsynth_u4) ks + 1023) << 52);
}

/*
window_weights()
  Window weights of a point in one direction, k[a] = phi((d - a) / (w/2)), with
phi of potsynth_window()

Inputs: d     - position of the point from the first node of its window (grid steps)
        ihalf - 2 / w
        beta  - window shape parameter
        ww    - window width
        k     - (output) weights, length ww rounded up to a multiple of 4
*/

static inline void
window_weights(const double d, const double ihalf, const double beta, const size_t ww,
               double * restrict k)
{
  const potsynth_v4 step = { 0.0, 1.0, 2.0, 3.0 };
  const potsynth_v4 zero = { 0.0, 0.0, 0.0, 0.0 };
  size_t a;

  for (a = 0; a < ww; a += 4)
    {
      const potsynth_v4 z = ((d - (double) a) - step) * ihalf;
      const potsynth_v4 t1 = 1.0 - z * z;
      const potsynth_u4 in = (potsynth_u4) (t1 > zero); /* inside the window */
      const potsynth_v4 t = (potsynth_v4) ((potsynth_u4) t1 & in);
      potsynth_v4 s;
      int j;

      for (j = 0; j < 4; ++j)
        s[j] = sqrt(t[j]);

      *(potsynth_v4 *) (k + a) = (potsynth_v4) ((potsynth_u4) exp_v4(beta * (s - 1.0)) & in);
    }
}

/*
cheb_values()
  Chebyshev polynomials T_0(t), ..., T_(n-1)(t), |t| <= 1

Inputs: t - argument
        n - number of polynomials
        T - (output) values, length n rounded up to a multiple of 4

Notes:
1) Four at a time, by T_(k+4) = 2 T_4 T_k - T_(k-4) with T_(-k) = T_k: a step of
the three-term recurrence waits for the step before, and here four values wait
for one step
*/

static inline void
cheb_values(const double t, const size_t n, double * restrict T)
{
  const double T2 = 2.0 * t * t - 1.0;
  const double T3 = 2.0 * t * T2 - t;
  const double T4 = 2.0 * t * T3 - T2;
  const double m = 2.0 * T4;
  potsynth_v4 prev = { T4, T3, T2, t };
  potsynth_v4 cur = { 1.0, t, T2, T3 };
  size_t k;

  *(potsynth_v4 *) T = cur;

  for (k = 4; k < n; k += 4)
    {
      const potsynth_v4 next = m * cur - prev;

      *(potsynth_v4 *) (T + k) = next;
      prev = cur;
      cur = next;
    }
}

/* sum of x[k] y[k], k < n */
static inline double
eval_dot(const double * restrict x, const double * restrict y, const size_t n)
{
  const potsynth_v4 zero = { 0.0, 0.0, 0.0, 0.0 };
  potsynth_v4 s0 = zero, s1 = zero;
  double sum;
  size_t k = 0;

  for (; k + 8 <= n; k += 8)
    {
      s0 += *(const potsynth_v4 *) (x + k) * *(const potsynth_v4 *) (y + k);
      s1 += *(const potsynth_v4 *) (x + k + 4) * *(const potsynth_v4 *) (y + k + 4);
    }

  if (k + 4 <= n)
    {
      s0 += *(const potsynth_v4 *) (x + k) * *(const potsynth_v4 *) (y + k);
      k += 4;
    }

  s0 += s1;
  sum = (s0[0] + s0[1]) + (s0[2] + s0[3]);

  for (; k < n; ++k)
    sum += x[k] * y[k];

  return sum;
}

#else

/* portable versions of window_weights(), cheb_values() and eval_dot() */
static inline void
window_weights(const double d, const double ihalf, const double beta, const size_t ww,
               double * restrict k)
{
  size_t a;

  for (a = 0; a < ww; ++a)
    k[a] = potsynth_window((d - (double) a) * ihalf, beta);
}

static inline void
cheb_values(const double t, const size_t n, double * restrict T)
{
  size_t k;

  T[0] = 1.0;
  if (n > 1)
    T[1] = t;
  for (k = 2; k < n; ++k)
    T[k] = 2.0 * t * T[k - 1] - T[k - 2];
}

static inline double
eval_dot(const double * restrict x, const double * restrict y, const size_t n)
{
  double sum = 0.0;
  size_t k;

  for (k = 0; k < n; ++k)
    sum += x[k] * y[k];

  return sum;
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
  double * wab = b + round8(rho);
  double ph, d1, d2, t;
  long l1, l2;
  size_t a, i, c;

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
  window_weights(d1, ihalf, w->beta, ww, k1);
  window_weights(d2, ihalf, w->beta, ww, k2);

  /* weights of the w*w nodes, once for all layers */
  for (a = 0; a < ww; ++a)
    {
      const double wa = k1[a];

      for (i = 0; i < ww; ++i)
        wab[a * ww + i] = wa * k2[i];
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

      window_sum(potsynth_grid_node(w, l1, l2) + start,
                 w->ncols * nlayp, nlayp, end - start, ww, wab, acc);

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
  window_sum(potsynth_grid_node(w, l1, l2),
             w->ncols * nlayp, nlayp, nlayp, ww, wab, acc);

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

  cheb_values(t, ncheb, T);

  for (i = 0; i < rho; ++i)
    b[i] = eval_dot(rad->basis + i * ncheb, T, ncheb);

  /* radial sum */
  for (c = 0; c < w->nfunc; ++c)
    out[c * ldo] = eval_dot(b, acc + c * rho, rho);

  return POTSYNTH_SUCCESS;
}

/*
sort_bins()
  Sort bins of a chunk: blocks of 2^shift grid cells in each direction, and one
bin for the points that are not finite

Inputs: w     - workspace
        nc    - points of the chunk
        nts   - threads that sort
        shift - (output) log2 of the block size

Return: number of bins

Notes:
1) The blocks are the smallest for which the counters of all threads (one per bin
each) number no more than half the points: with fewer points per bin a finer
order no longer brings consecutive points closer, and the sort stays a small
part of the work for any number of points, also a few
*/

static size_t
sort_bins(const potsynth_workspace * w, const size_t nc, const int nts, int * shift)
{
  size_t nbins;
  int s;

  for (s = 0; ; ++s)
    {
      const size_t nbr = (w->nrows >> s) + 1, nbc = (w->ncols >> s) + 1;

      nbins = nbr * nbc + 1;
      if (2 * nbins * (size_t) nts <= nc || (nbr == 1 && nbc == 1))
        break;
    }

  *shift = s;
  return nbins;
}

/* threads that sort a chunk of nc points: at most POTSYNTH_SORT_THREADS. The block of the
 * sort grows with the threads that sort (sort_bins()), and with many threads the points
 * of a block would lie too far apart in the grid (calls of 1e6 points on 96 threads were
 * slower than with a fixed block of 16 cells); the sort itself is a small part of the work */
static int
sort_threads(const size_t nc, const potsynth_eval_workspace * ew)
{
  const int nts = (ew->nthreads < POTSYNTH_SORT_THREADS) ? ew->nthreads : POTSYNTH_SORT_THREADS;

  return (nc >= POTSYNTH_PAR_MIN) ? nts : 1;
}

/* counters of the sort of a chunk of nc points: one row of bins for each thread */
static size_t
sort_counters(const size_t nc, const potsynth_eval_workspace * ew)
{
  const int nts = sort_threads(nc, ew);
  int shift;

  return sort_bins(ew->w, nc, nts, &shift) * ((size_t) nts + 1); /* and one total per bin */
}

/*
sort_reserve()
  Allocate the sort arrays for a call with n points, unless they are large
enough: the keys and the order for its largest chunk (the first), and the
counters for the first and the last chunk

Inputs: n  - number of points of the call
        ew - evaluation workspace

Return: success or POTSYNTH_ENOMEM

Notes:
1) The last chunk of a call can be shorter than the others. It has fewer bins
for the same number of threads, but below POTSYNTH_PAR_MIN points it is sorted
by one thread, which then has more bins than each of the threads before it, and
can need more counters in all
*/

static int
sort_reserve(const size_t n, potsynth_eval_workspace * ew)
{
  const size_t nc = (n < ew->chunk) ? n : ew->chunk;
  const size_t nlast = n % ew->chunk;
  size_t nhist = sort_counters(nc, ew);

  if (n > ew->chunk && nlast > 0)
    {
      const size_t h = sort_counters(nlast, ew);

      nhist = (h > nhist) ? h : nhist;
    }

  if (nc > ew->ncap)
    {
      /* at least half as large again, so that calls of growing size allocate rarely */
      size_t cap = ew->ncap + ew->ncap / 2;

      cap = (cap > ew->chunk) ? ew->chunk : cap;
      cap = (cap > nc) ? cap : nc;

      free(ew->key);
      free(ew->order);
      ew->ncap = 0;
      ew->key = malloc(cap * sizeof(uint32_t));
      ew->order = malloc(cap * sizeof(uint32_t));
      if (ew->key == NULL || ew->order == NULL)
        {
          free(ew->key);
          free(ew->order);
          ew->key = ew->order = NULL;
          return POTSYNTH_ENOMEM;
        }

      ew->ncap = cap;
    }

  if (nhist > ew->hcap)
    {
      free(ew->hist);
      ew->hcap = 0;
      ew->hist = malloc(nhist * sizeof(uint32_t));
      if (ew->hist == NULL)
        return POTSYNTH_ENOMEM;

      ew->hcap = nhist;
    }

  return POTSYNTH_SUCCESS;
}

/*
sort_chunk()
  Order of the points of a chunk by sort bin (sort_bins()): ew->order[j] is the
j-th point

Inputs: nc         - points of the chunk
        rc, tc, pc - their coordinates (rc may be NULL)
        ew         - evaluation workspace, with the sort arrays of sort_reserve()

Notes:
1) A counting sort in parallel: each thread counts the points of its part of the
chunk in its own row of counters; the first position of each thread's points of
each bin follows (bins in order, and within a bin the threads in order, which is
the order of the points), and each thread places its points. The order is that
of the serial sort for any number of threads

2) The positions are formed in three steps: the total of each bin over the
threads, and the first position of each thread's points in each bin, both shared
among the threads by bin, and between them the running sum of the totals, by one
thread over the bins only
*/

static void
sort_chunk(const size_t nc, const double * rc, const double * tc, const double * pc,
           potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  const int nts = sort_threads(nc, ew);
  int shift;
  const size_t nbins = sort_bins(w, nc, nts, &shift);
  const size_t nbc = (w->ncols >> shift) + 1;

#pragma omp parallel num_threads(nts) if (nts > 1)
  {
#ifdef _OPENMP
    const size_t t = (size_t) omp_get_thread_num(), nt = (size_t) omp_get_num_threads();
#else
    const size_t t = 0, nt = 1;
#endif
    /* this thread's part of the chunk (a chunk has fewer than 2^32 points) */
    const size_t i0 = (size_t) ((uint64_t) nc * t / nt);
    const size_t i1 = (size_t) ((uint64_t) nc * (t + 1) / nt);
    uint32_t * h = ew->hist + t * nbins;
    uint32_t * tot = ew->hist + (size_t) nts * nbins; /* total of each bin */
    ptrdiff_t b;
    size_t i;

    memset(h, 0, nbins * sizeof(uint32_t));

    for (i = i0; i < i1; ++i)
      {
        size_t key = nbins - 1; /* not finite */

        if (point_finite(EVAL_R(rc, i), tc[i], pc[i]))
          {
            long l1, l2;

            window_origin(tc[i], reduce_phi(pc[i]), &l1, &l2, w);
            key = ((size_t) (l1 - w->row_lo) >> shift) * nbc + ((size_t) (l2 - w->col_lo) >> shift);
          }

        ew->key[i] = (uint32_t) key;
        ++h[key];
      }

#pragma omp barrier
#pragma omp for schedule(static)
    for (b = 0; b < (ptrdiff_t) nbins; ++b)
      {
        uint32_t sum = 0;
        size_t tt;

        for (tt = 0; tt < nt; ++tt)
          sum += ew->hist[tt * nbins + (size_t) b];

        tot[b] = sum;
      }

#pragma omp single
    {
      uint32_t pos = 0;
      size_t bb;

      for (bb = 0; bb < nbins; ++bb)
        {
          const uint32_t cnt = tot[bb];

          tot[bb] = pos;
          pos += cnt;
        }
    }

#pragma omp for schedule(static)
    for (b = 0; b < (ptrdiff_t) nbins; ++b)
      {
        uint32_t pos = tot[b];
        size_t tt;

        for (tt = 0; tt < nt; ++tt)
          {
            const uint32_t cnt = ew->hist[tt * nbins + (size_t) b];

            ew->hist[tt * nbins + (size_t) b] = pos;
            pos += cnt;
          }
      }

    for (i = i0; i < i1; ++i)
      ew->order[h[ew->key[i]]++] = (uint32_t) i;
  }
}

/*
eval_fast()
  Fast method evaluation: chunks of points, each sorted by grid block
(sort_chunk()), and blocks of sorted points in parallel. rows = 0: output-major,
out[c*n + i]; rows = 1: point-major, out[i*nfunc + c]

Notes:
1) The sorted points are read, and their outputs written, in an order the
processor cannot foresee: the memory of a point POTSYNTH_AHEAD later is asked for
while the current one is computed

2) Few points on a large grid (fewer than POTSYNTH_SPARSE in the area of a
window): the windows of consecutive points share little, and nearly all of a
window comes from memory outside the cache. The processor recognizes the rows
as they are read, but only after the first misses of each, one after the other;
asked for together, for the next point, the rows arrive together

3) The requests of notes 1 and 2 are written in the loop and not as functions:
a call that only requests memory has no effect a compiler must keep
*/

static int
eval_fast(const size_t n, const double * r, const double * theta, const double * phi,
          const int rows, double * out, potsynth_eval_workspace * ew)
{
  const potsynth_workspace * w = ew->w;
  const size_t rstride = w->ncols * w->nlayp;  /* grid row */
  const size_t wlen = (size_t) w->w * w->nlayp; /* window row */
  int fail = 0;
  size_t s0;

  for (s0 = 0; s0 < n; s0 += ew->chunk)
    {
      const size_t nc = (n - s0 < ew->chunk) ? n - s0 : ew->chunk;
      const double * rc = (r != NULL) ? r + s0 : NULL;
      const double * tc = theta + s0;
      const double * pc = phi + s0;
      const long nblk = (long) ((nc + POTSYNTH_PAR_BLOCK - 1) / POTSYNTH_PAR_BLOCK);
      const int sparse = (nc * (size_t) w->w * (size_t) w->w < POTSYNTH_SPARSE * w->nrows * w->ncols);
      long blk;

      sort_chunk(nc, rc, tc, pc, ew);

#pragma omp parallel for private(blk) schedule(dynamic, 4) num_threads(ew->nthreads) reduction(|:fail) if (nblk > 1)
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

              /* coordinates and outputs of a later point (note 1) */
              if (jj + POTSYNTH_AHEAD < nc)
                {
                  const size_t ia = ew->order[jj + POTSYNTH_AHEAD];
                  size_t c;

                  POTSYNTH_PREFETCH (tc + ia, 0);
                  POTSYNTH_PREFETCH (pc + ia, 0);
                  if (rc != NULL)
                    POTSYNTH_PREFETCH (rc + ia, 0);

                  if (rows)
                    {
                      for (c = 0; c < w->nfunc; c += 8)
                        POTSYNTH_PREFETCH (out + (s0 + ia) * w->nout + c, 1);
                    }
                  else
                    {
                      for (c = 0; c < w->nfunc; ++c)
                        POTSYNTH_PREFETCH (out + c * n + s0 + ia, 1);
                    }
                }

              /* window of the next point (note 2) */
              if (sparse && jj + 1 < nc)
                {
                  const size_t in = ew->order[jj + 1];

                  if (point_finite(EVAL_R(rc, in), tc[in], pc[in]))
                    {
                      const double * g;
                      size_t a, q;
                      long l1, l2;

                      window_origin(tc[in], reduce_phi(pc[in]), &l1, &l2, w);
                      g = potsynth_grid_node(w, l1, l2);

                      for (a = 0; a < (size_t) w->w; ++a)
                        {
                          for (q = 0; q < wlen; q += 8)
                            POTSYNTH_PREFETCH (g + a * rstride + q, 0);
                        }
                    }
                }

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
  const ptrdiff_t nblk = (ptrdiff_t) ((n + POTSYNTH_NB - 1) / POTSYNTH_NB); /* long has 32 bits on Windows */
  /* units of 16 blocks keep the scheduling cost low for many points; a few thousand
   * points (e.g. the window check after set-up) are shared out block by block */
  const int unit = (nblk >= (ptrdiff_t) 64 * ew->nthreads) ? 16 : 1;
  int fail = 0;
  ptrdiff_t blk;

  (void) unit; /* used only by the OpenMP schedule */

#pragma omp parallel for private(blk) schedule(dynamic, unit) num_threads(ew->nthreads) reduction(|:fail) if (nblk > 1)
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
