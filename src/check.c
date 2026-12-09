/*
 * check.c
 *
 * Check after the set-up of the fast method: its values against the direct sum at
 * the points where the error of the window is likely to be largest
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#include "potsynth_internal.h"

static size_t check_select(const potsynth_workspace * w, const size_t * grp, const size_t ngrp, size_t * sel);
static int check_direct(const potsynth_workspace * w, const size_t nsel, const size_t * sel, const size_t n,
                        const double * r, const double * th, const double * ph, double * out);
static void check_row_sums(const potsynth_workspace * w, const long row, const size_t nsel, const size_t * sel,
                           const double * b1, double * s);

/*
potsynth_fast_check()
  Largest error of any irreducible component of the fast method, against the
direct sum, at points chosen where the window error is likely to be largest,
relative to the component's largest magnitude at the points

Inputs: w - workspace after potsynth_fast_init()

Return: worst error ratio; 0 if there is nothing to check; minus the error
        code if the check failed (out of memory, or the radial functions of the
        caller failed at a check point)

Notes:
1) The window error is largest where the field has most of its power near the
band edge, which for a real model is local (mountains, a buried mass). For each
functional, the CHECK_TOP grid nodes with the largest five-point Laplacian of the
functional at the bottom of the shell (where the highest degrees are largest) are
taken, and around each the four cell midpoints (half a grid step from the nodes
in both angles, where the window error of a band-edge mode peaks), at the bottom,
middle and top of the shell. CHECK_NRAND points uniform in the shell are added
for the sizes of the components.

2) The candidate scan is split over the threads, each keeping its own
CHECK_TOP list per functional; the lists are merged afterwards, so the result does
not depend on the number of threads (ties apart).

3) An irreducible component is a set of functionals (potsynth_components(); eq. 10 of the
paper): its error and size at a point are the lengths of the vectors its
functionals form, with the weights of the functionals (potsynth_func_weight()).

4) A model with more than CHECK_MAXCOMP components (many fields on one grid) is
checked for the CHECK_MAXCOMP components with the largest share of their power
in the highest eighth of the degrees, where the window error is largest. A model
with more than CHECK_BUDGET / CHECK_TOP functionals to check takes CHECK_TOP candidate
nodes per irreducible component instead of per functional, ranked by the weighted
root sum of squares of the Laplacians of its functionals; the direct sum of a
component is computed at its own candidate points and the random points only. The direct sum is computed for the functionals of
the checked components only, so that the cost of the check does not grow with
the number of fields.
*/

#define CHECK_TOP      16   /* candidate nodes per functional */
#define CHECK_NRAND    256  /* random points */
#define CHECK_MAXCOMP  64   /* components checked of a model with more components */
#define CHECK_BUDGET   256  /* candidate nodes of all functionals; with more functionals the
                               candidates are taken per component (CHECK_TOP each) */
#define CHECK_CHUNK    256  /* points per evaluation of the fast method */

/* offer a candidate node to a list of ctop entries whose smallest entry is at *jmin;
 * the list is searched only when it changes (the first smallest, as a search before
 * each candidate would find) */
static void
check_offer(const double lap, const long row, const long col, const size_t ctop, double * tops,
            long * topr, long * topc, size_t * jmin)
{
  size_t q;

  if (!(lap > tops[*jmin]))
    return;

  tops[*jmin] = lap;
  topr[*jmin] = row;
  topc[*jmin] = col;

  *jmin = 0;
  for (q = 1; q < ctop; ++q)
    if (tops[q] < tops[*jmin])
      *jmin = q;
}

/*
check_row_sums()
  Radial sums at the bottom of the shell of the checked functionals along one grid
row, columns -1 to nf2

Inputs: w    - workspace
        row  - grid row
        nsel - number of checked functionals
        sel  - checked functionals
        b1   - radial functions at the bottom of the shell, length rho
        s    - (output) s[ck*(nf2+2) + col + 1] = sum_i b1[i] g(row, col, functional sel[ck], i)

Notes:
1) Four partial sums, which do not wait for each other
*/

static void
check_row_sums(const potsynth_workspace * w, const long row, const size_t nsel, const size_t * sel,
               const double * b1, double * s)
{
  const size_t rho = w->radial_workspace_p->rho, nlayp = w->nlayp, nrc = w->nf2 + 2;
  const double * g0 = w->grid + ((size_t) (row - w->row_lo) * w->ncols + (size_t) (-1 - w->col_lo)) * nlayp;
  size_t ck, col, i;

  for (col = 0; col < nrc; ++col)
    {
      const double * g = g0 + col * nlayp;

      for (ck = 0; ck < nsel; ++ck)
        {
          /* the layers of the functional: first, and step */
          const size_t q0 = potsynth_layer(w, sel[ck], 0, rho);
          const size_t dq = (rho > 1) ? potsynth_layer(w, sel[ck], 1, rho) - q0 : 1;
          const double * gc = g + q0;
          double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;

          for (i = 0; i + 4 <= rho; i += 4)
            {
              s0 += b1[i] * gc[i * dq];
              s1 += b1[i + 1] * gc[(i + 1) * dq];
              s2 += b1[i + 2] * gc[(i + 2) * dq];
              s3 += b1[i + 3] * gc[(i + 3) * dq];
            }

          for (; i < rho; ++i)
            s0 += b1[i] * gc[i * dq];

          s[ck * nrc + col] = (s0 + s1) + (s2 + s3);
        }
    }
}

/*
check_many()
  Errors of the components of a model with many checked functionals: each component
against the direct sum of its own functionals at its own candidate points and the
random points (pown = -1)

Inputs: of - fast values of the checked functionals, of[ck*npt + i]
        worst  - (input/output) largest relative error
        failed - (output) error code if a direct sum failed

Return: 1 on success, 0 on failure
*/

static int
check_many(potsynth_workspace * w, const size_t nsel, const size_t * sel,
           const size_t * cg, const size_t ncg, const size_t npt, const double * r, const double * th,
           const double * ph, const long * pown, const double * of, double * worst, int * failed)
{
  size_t * idx = malloc(npt * sizeof(size_t));
  size_t * fs = malloc(nsel * sizeof(size_t));   /* functionals of the component */
  size_t * fk = malloc(nsel * sizeof(size_t));   /* their positions in sel */
  double * rr = malloc(npt * sizeof(double));
  double * tt = malloc(npt * sizeof(double));
  double * pp = malloc(npt * sizeof(double));
  double * od = malloc(nsel * npt * sizeof(double));
  int ok = (idx && fs && fk && rr && tt && pp && od);
  size_t kg;

  if (!ok)
    *failed = POTSYNTH_ENOMEM;

  for (kg = 0; ok && kg < ncg; ++kg)
    {
      size_t n = 0, nf = 0, i, j;
      double emax = 0.0, vmax = 0.0;
      int st;

      for (j = 0; j < nsel; ++j)
        {
          if (cg[j] == kg)
            {
              fk[nf] = j;
              fs[nf++] = sel[j];
            }
        }

      for (i = 0; i < npt; ++i)
        {
          if (pown[i] < 0 || (size_t) pown[i] == kg)
            {
              idx[n] = i;
              rr[n] = r[i];
              tt[n] = th[i];
              pp[n] = ph[i];
              ++n;
            }
        }

      st = check_direct(w, nf, fs, n, rr, tt, pp, od);
      if (st != POTSYNTH_SUCCESS)
        {
          *failed = st;
          ok = 0;
          break;
        }

      for (i = 0; i < n; ++i)
        {
          double e2 = 0.0, v2 = 0.0;

          for (j = 0; j < nf; ++j)
            {
              const double wt = potsynth_func_weight(w, fs[j]);
              const double dv = od[j * n + i];
              const double d = of[fk[j] * npt + idx[i]] - dv;

              e2 += wt * wt * d * d;
              v2 += wt * wt * dv * dv;
            }

          emax = fmax(emax, sqrt(e2));
          vmax = fmax(vmax, sqrt(v2));
        }

      if (vmax > 0.0)
        *worst = fmax(*worst, emax / vmax);
    }

  free(idx); free(fs); free(fk); free(rr); free(tt); free(pp); free(od);

  return ok;
}

/* what is checked, and the lists of candidate nodes */
typedef struct
{
  size_t * grp;         /* component of each functional, length nfunc */
  size_t * sel;         /* checked functionals, length nsel */
  size_t * cg;          /* many: number of the component of each checked functional, 0..ncg-1 */
  double * tops;        /* lists of candidates, one set per thread: values, nth*ntop */
  long * topr;          /* their rows */
  long * topc;          /* their columns */
  size_t * tmin;        /* position of the smallest entry of each list, nth*nlist */
  size_t ngrp;          /* components */
  size_t nsel;          /* checked functionals */
  size_t ncg;           /* many: checked components */
  size_t nlist;         /* lists: nsel, or ncg (many) */
  size_t ctop;          /* candidates per list */
  size_t ntop;          /* nlist*ctop */
  int many;             /* 1 if the candidates are taken per component */
  int nth;              /* threads */
} check_lists;

static void
check_free(check_lists * chk)
{
  if (chk == NULL)
    return;

  free(chk->grp);
  free(chk->sel);
  free(chk->cg);
  free(chk->tops);
  free(chk->topr);
  free(chk->topc);
  free(chk->tmin);
  free(chk);
}

/*
check_alloc()
  The functionals that are checked and their (empty) lists of candidates

Return: pointer to the lists, or NULL if memory could not be allocated
*/

static check_lists *
check_alloc(const potsynth_workspace * w)
{
  check_lists * chk = calloc(1, sizeof(check_lists));
  size_t c;
  int ok;

  if (chk == NULL)
    return NULL;

  chk->nth = (w->nthreads > 0) ? w->nthreads : 1;
  chk->ctop = CHECK_TOP;
  chk->grp = malloc(w->nfunc * sizeof(size_t));
  chk->sel = malloc(w->nfunc * sizeof(size_t));
  ok = (chk->grp != NULL && chk->sel != NULL);

  /* components, and the functionals that are checked */
  if (ok)
    {
      chk->ngrp = potsynth_components(w, chk->grp);
      chk->nsel = check_select(w, chk->grp, chk->ngrp, chk->sel);
      ok = (chk->nsel > 0); /* check_select() returns 0 only when out of memory */
      /* candidates: CHECK_TOP per functional; with many functionals CHECK_TOP per
         component, so that the number of check points stays bounded without fewer
         candidates for each component */
      chk->many = (chk->nsel > CHECK_BUDGET / CHECK_TOP);
      chk->nlist = chk->nsel;
      if (ok && chk->many)
        {
          /* the checked components numbered 0..ncg-1 in the order they first appear */
          size_t * gnum = malloc(chk->ngrp * sizeof(size_t));

          chk->cg = malloc(chk->nsel * sizeof(size_t));
          ok = (chk->cg != NULL && gnum != NULL);
          for (c = 0; ok && c < chk->ngrp; ++c)
            gnum[c] = chk->ngrp; /* not seen */
          for (c = 0; ok && c < chk->nsel; ++c)
            {
              if (gnum[chk->grp[chk->sel[c]]] == chk->ngrp)
                gnum[chk->grp[chk->sel[c]]] = chk->ncg++;
              chk->cg[c] = gnum[chk->grp[chk->sel[c]]];
            }
          free(gnum);
          chk->nlist = chk->ncg;
        }
      chk->ntop = chk->nlist * chk->ctop;
    }

  if (ok)
    {
      chk->tops = calloc(chk->ntop * (size_t) chk->nth, sizeof(double));
      chk->tmin = calloc(chk->nlist * (size_t) chk->nth, sizeof(size_t));
      chk->topr = calloc(chk->ntop * (size_t) chk->nth, sizeof(long));
      chk->topc = calloc(chk->ntop * (size_t) chk->nth, sizeof(long));
      ok = (chk->tops && chk->tmin && chk->topr && chk->topc);
    }

  if (!ok)
    {
      check_free(chk);
      return NULL;
    }

  return chk;
}

/*
check_candidates()
  Fill the lists of candidates: the nodes with the largest Laplacians at the
bottom of the shell (notes 1 and 2 of potsynth_fast_check()), merged into the
lists of the first thread

Return: success or POTSYNTH_ENOMEM
*/

static int
check_candidates(const potsynth_workspace * w, check_lists * chk)
{
  const size_t rho = w->radial_workspace_p->rho, nc = w->radial_workspace_p->ncheb;
  /* grid rows inside the colatitude range of the points, without the poles */
  const long rpole = (long) floor(M_PI * w->inv_h1);
  const long rlo = (long) ceil(w->th_lo * w->inv_h1), rhi = (long) floor(w->th_hi * w->inv_h1) + 1;
  const long rfirst = (rlo > 1) ? rlo : 1;
  const long rlast = (rhi < rpole) ? rhi : rpole;
  const int nth = chk->nth, many = chk->many;
  const size_t nsel = chk->nsel, ncg = chk->ncg, nlist = chk->nlist, ctop = chk->ctop, ntop = chk->ntop;
  const size_t * sel = chk->sel, * cg = chk->cg;
  double * tops = chk->tops;
  long * topr = chk->topr, * topc = chk->topc;
  size_t * tmin = chk->tmin;
  double * b1 = malloc(rho * sizeof(double));
  int failed = POTSYNTH_SUCCESS;
  size_t i, c, k;
  long row;
  int th0;

  if (b1 == NULL)
    return POTSYNTH_ENOMEM;

  /* b_i at the bottom of the shell (t = +1: all T_k = 1) */
  for (i = 0; i < rho; ++i)
    {
      double s = 0.0;
      for (k = 0; k < nc; ++k)
        s += w->radial_workspace_p->basis[i * nc + k];
      b1[i] = (w->radial_workspace_p->ud > 0.0) ? s : w->radial_workspace_p->basis[i * nc];
    }

  /* candidates: largest |Laplacian| of each checked functional at r = rmin, one list per thread.
   * Each node's radial sum is computed once: a thread keeps the sums of three
   * consecutive rows (columns -1..nf2) and adds one row per step; its rows are
   * consecutive under the static schedule (otherwise the three rows are recomputed) */
#pragma omp parallel num_threads(nth)
  {
#ifdef _OPENMP
    const size_t base = (size_t) omp_get_thread_num() * ntop;
#else
    const size_t base = 0;
#endif
    const size_t nrc = w->nf2 + 2;              /* columns -1 .. nf2 */
    const size_t nf2 = w->nf2;
    double * ring = malloc(3 * nrc * nsel * sizeof(double));
    double * lrow = many ? malloc(ncg * nf2 * sizeof(double)) : NULL; /* per component, many */
    long have = LONG_MIN;                       /* center row of the sums in the ring */

    if (ring == NULL || (many && lrow == NULL))
      {
#pragma omp critical (potsynth_fast_status)
        failed = POTSYNTH_ENOMEM;
      }

#pragma omp for private(row) schedule(static)
    for (row = rfirst; row < rlast; ++row)
      {
        /* the sums of rows row-1, row, row+1 are in the slots r mod 3 */
        const double * up, * mid, * down;
        size_t ck, col;
        long rr;

        if (ring == NULL || (many && lrow == NULL))
          continue;

        for (rr = (have == row - 1) ? row + 1 : row - 1; rr <= row + 1; ++rr)
          check_row_sums(w, rr, nsel, sel, b1, ring + (size_t) (((rr % 3) + 3) % 3) * nrc * nsel);
        have = row;

        up = ring + (size_t) ((((row - 1) % 3) + 3) % 3) * nrc * nsel;
        mid = ring + (size_t) (((row % 3) + 3) % 3) * nrc * nsel;
        down = ring + (size_t) ((((row + 1) % 3) + 3) % 3) * nrc * nsel;

        if (many)
          memset(lrow, 0, ncg * nf2 * sizeof(double));

        for (ck = 0; ck < nsel; ++ck)
          {
            /* column col of the row is element col + 1 */
            const double * u = up + ck * nrc + 1, * c0 = mid + ck * nrc + 1, * d = down + ck * nrc + 1;

            if (many)
              {
                /* weighted sum of squares over the functionals of the component */
                const double wt = potsynth_func_weight(w, sel[ck]);
                double * l2 = lrow + cg[ck] * nf2;

                for (col = 0; col < nf2; ++col)
                  {
                    const double lap = (u[col] + d[col]) + (c0[col - 1] + c0[col + 1]) - 4.0 * c0[col];

                    l2[col] += (wt * lap) * (wt * lap);
                  }
              }
            else
              {
                const size_t slot = base + ck * ctop;
                size_t * jmin = tmin + base / ctop + ck; /* position of the list's smallest entry */

                for (col = 0; col < nf2; ++col)
                  {
                    const double lap = fabs((u[col] + d[col]) + (c0[col - 1] + c0[col + 1]) - 4.0 * c0[col]);

                    if (lap > tops[slot + *jmin])
                      check_offer(lap, row, (long) col, ctop, tops + slot, topr + slot, topc + slot, jmin);
                  }
              }
          }

        if (many)
          {
            size_t kg;

            for (kg = 0; kg < ncg; ++kg)
              {
                const size_t slot = base + kg * ctop;
                const double * l2 = lrow + kg * nf2;
                size_t * jmin = tmin + base / ctop + kg;

                for (col = 0; col < nf2; ++col)
                  {
                    if (l2[col] > tops[slot + *jmin] * tops[slot + *jmin])
                      check_offer(sqrt(l2[col]), row, (long) col, ctop, tops + slot, topr + slot, topc + slot, jmin);
                  }
              }
          }
      }

    free(ring);
    free(lrow);
  }

  /* merge the threads' lists into the first */
  for (th0 = 1; th0 < nth; ++th0)
    {
      const size_t base = (size_t) th0 * ntop;
      for (c = 0; c < nlist; ++c)
        {
          size_t q, q2;
          for (q = 0; q < ctop; ++q)
            {
              const size_t src = base + c * ctop + q;
              size_t jmin = c * ctop;
              for (q2 = 1; q2 < ctop; ++q2)
                if (tops[c * ctop + q2] < tops[jmin])
                  jmin = c * ctop + q2;
              if (tops[src] > tops[jmin])
                {
                  tops[jmin] = tops[src];
                  topr[jmin] = topr[src];
                  topc[jmin] = topc[src];
                }
            }
        }
    }

  free(b1);

  return failed;
}

/*
check_points()
  The check points: around each candidate node the four cell midpoints at the
bottom, middle and top of the shell, and CHECK_NRAND points uniform in the shell

Inputs: w    - workspace
        chk  - lists of candidates (those of the first thread)
        r    - (output) radii, length ntop*12 + CHECK_NRAND
        th   - (output) colatitudes
        ph   - (output) longitudes
        pown - (output) many: list (component) whose candidate a point is, -1: random

Return: number of points
*/

static size_t
check_points(const potsynth_workspace * w, const check_lists * chk, double * r, double * th, double * ph,
             long * pown)
{
  const size_t ctop = chk->ctop, ntop = chk->ntop;
  const double * tops = chk->tops;
  const long * topr = chk->topr, * topc = chk->topc;
  const int many = chk->many;
  size_t npt;

{
  const double rad[3] = { w->rmin, 0.5 * (w->rmin + w->rmax), w->rmax };
  unsigned long long s = 88172645463325252ULL;
  size_t n = 0, t, d, q;

  for (t = 0; t < ntop; ++t)
    {
      if (tops[t] <= 0.0)
        continue;
      for (d = 0; d < 4; ++d)
        {
          const double tt = (topr[t] + ((d & 1) ? 0.5 : -0.5)) * w->h1;
          const double pp = (topc[t] + ((d & 2) ? 0.5 : -0.5)) * w->h2;
          if (tt < w->th_lo || tt > w->th_hi)
            continue;
          for (q = 0; q < 3; ++q)
            {
              r[n] = rad[q];
              th[n] = tt;
              ph[n] = pp;
              pown[n] = many ? (long) (t / ctop) : -1;
              ++n;
            }
        }
    }

  for (t = 0; t < CHECK_NRAND; ++t)
    {
      double x[3];
      for (q = 0; q < 3; ++q)
        {
          s ^= s << 13; s ^= s >> 7; s ^= s << 17;
          x[q] = (double) (s >> 11) / 9007199254740992.0;
        }
      r[n] = fmin(fmax(cbrt(pow(w->rmin, 3) + x[0] * (pow(w->rmax, 3) - pow(w->rmin, 3))), w->rmin), w->rmax);
      th[n] = (w->th_lo > 0.0 || w->th_hi < M_PI) ?
              fmin(fmax(acos(cos(w->th_lo) - x[1] * (cos(w->th_lo) - cos(w->th_hi))), w->th_lo), w->th_hi) :
              acos(1.0 - 2.0 * x[1]);
      ph[n] = 2.0 * M_PI * x[2];
      pown[n] = -1;
      ++n;
    }
  npt = n;
}

  return npt;
}

/*
check_fast()
  Values of the fast method of the checked functionals at the check points

Inputs: w   - workspace
        chk - what is checked
        npt - number of points
        r, th, ph - points
        of  - (output) values, of[c*npt + i] for checked functional c

Return: success or error
*/

static int
check_fast(const potsynth_workspace * w, const check_lists * chk, const size_t npt, const double * r,
           const double * th, const double * ph, double * of)
{
  const size_t nsel = chk->nsel;
  const size_t * sel = chk->sel;
  double * buf = malloc(w->nfunc * CHECK_CHUNK * sizeof(double));
  int ok = (buf != NULL);
  int failed = ok ? POTSYNTH_SUCCESS : POTSYNTH_ENOMEM;
  size_t c;

  if (ok)
    {
      /* an output map is set by the front-end after the set-up: none here */
      potsynth_eval_workspace * ew = potsynth_eval_alloc(0, w);
      size_t i0;

      ok = (ew != NULL);
      if (!ok)
        failed = POTSYNTH_ENOMEM;

      for (i0 = 0; i0 < npt && ok; i0 += CHECK_CHUNK)
        {
          const size_t m = (npt - i0 < CHECK_CHUNK) ? npt - i0 : CHECK_CHUNK;
          const int st = potsynth_eval(m, r + i0, th + i0, ph + i0, buf, ew);

          ok = (st == POTSYNTH_SUCCESS);
          if (!ok)
            failed = st;

          for (c = 0; c < nsel && ok; ++c)
            memcpy(of + c * npt + i0, buf + sel[c] * m, m * sizeof(double));
        }

      potsynth_eval_free(ew);
    }

  free(buf);

  return failed;
}

/*
check_errors()
  Largest error of any component, relative to its largest value over the points

Inputs: w   - workspace
        chk - what is checked
        npt - number of points
        of  - values of the fast method, of[c*npt + i]
        od  - values of the direct sum
        acc - work space, 4*ngrp, zero on input

Return: largest ratio
*/

static double
check_errors(const potsynth_workspace * w, const check_lists * chk, const size_t npt, const double * of,
             const double * od, double * acc)
{
  const size_t ngrp = chk->ngrp, nsel = chk->nsel;
  const size_t * grp = chk->grp, * sel = chk->sel;
  double worst = 0.0;
  size_t i, c;

  {
    /* largest error and largest value of each component over the points */
    double * e2 = acc, * v2 = acc + ngrp, * emax = acc + 2 * ngrp, * vmax = acc + 3 * ngrp;
    size_t g;

    for (i = 0; i < npt; ++i)
      {
        for (c = 0; c < nsel; ++c)
          e2[grp[sel[c]]] = v2[grp[sel[c]]] = 0.0;

        for (c = 0; c < nsel; ++c)
          {
            const double wt = potsynth_func_weight(w, sel[c]);
            const double d = of[c * npt + i] - od[c * npt + i];

            e2[grp[sel[c]]] += wt * wt * d * d;
            v2[grp[sel[c]]] += wt * wt * od[c * npt + i] * od[c * npt + i];
          }

        for (c = 0; c < nsel; ++c)
          {
            g = grp[sel[c]];
            emax[g] = fmax(emax[g], sqrt(e2[g]));
            vmax[g] = fmax(vmax[g], sqrt(v2[g]));
          }
      }

    for (g = 0; g < ngrp; ++g)
      {
        if (vmax[g] > 0.0)
          worst = fmax(worst, emax[g] / vmax[g]);
      }
  }
  return worst;
}

double
potsynth_fast_check(potsynth_workspace * w)
{
  check_lists * chk = check_alloc(w);
  double * r = NULL, * th = NULL, * ph = NULL, * of = NULL, * od = NULL, * acc = NULL;
  long * pown = NULL;   /* many: list (component) whose candidate a point is, -1: random */
  double worst = 0.0;
  int failed = (chk != NULL) ? POTSYNTH_SUCCESS : POTSYNTH_ENOMEM;
  size_t npt = 0;

  if (!failed)
    {
      const size_t nmax = chk->ntop * 12 + CHECK_NRAND; /* points */

      pown = malloc(nmax * sizeof(long));
      r = malloc(nmax * sizeof(double));
      th = malloc(nmax * sizeof(double));
      ph = malloc(nmax * sizeof(double));
      of = malloc(chk->nsel * nmax * sizeof(double));
      od = chk->many ? NULL : malloc(chk->nsel * nmax * sizeof(double)); /* many: per component (check_many()) */
      acc = calloc(4 * chk->ngrp, sizeof(double));
      if (!(pown && r && th && ph && of && (chk->many || od) && acc))
        failed = POTSYNTH_ENOMEM;
    }

  if (!failed)
    failed = check_candidates(w, chk);

  if (!failed)
    {
      npt = check_points(w, chk, r, th, ph, pown);
      failed = check_fast(w, chk, npt, r, th, ph, of);
    }

  if (!failed && chk->many)
    {
      /* many functionals: each component against the direct sum of its own functionals at
       * its own candidate points and the random points */
      check_many(w, chk->nsel, chk->sel, chk->cg, chk->ncg, npt, r, th, ph, pown, of, &worst, &failed);
    }
  else if (!failed)
    {
      /* direct sum of the checked functionals */
      failed = check_direct(w, chk->nsel, chk->sel, npt, r, th, ph, od);
      if (!failed)
        worst = check_errors(w, chk, npt, of, od, acc);
    }

  check_free(chk);
  free(pown); free(r); free(th); free(ph); free(of); free(od); free(acc);

  return failed ? -(double) failed : worst;
}


/*
check_select()
  Functionals checked by potsynth_fast_check(): all functionals, or for a model with
more than CHECK_MAXCOMP components the functionals of the CHECK_MAXCOMP components
with the largest share of their power in the highest eighth of the degrees

Inputs: w    - workspace
        grp  - component of each functional (potsynth_components())
        ngrp - number of components
        sel  - (output) checked functionals, ascending; length nfunc

Return: number of checked functionals (0 if memory could not be allocated)
*/

static size_t
check_select(const potsynth_workspace * w, const size_t * grp, const size_t ngrp, size_t * sel)
{
  const size_t nfunc = w->nfunc, L1 = w->lmax + 1;
  const size_t ltail = w->lmax - w->lmax / 8;
  size_t nsel = 0, c;

  if (ngrp <= CHECK_MAXCOMP)
    {
      for (c = 0; c < nfunc; ++c)
        sel[c] = c;

      return nfunc;
    }
  else
    {
      double * wn = malloc(nfunc * L1 * sizeof(double));
      double * tail = calloc(ngrp, sizeof(double));
      unsigned char * pick = calloc(ngrp, 1);
      size_t g, k, l;

      if (wn != NULL && tail != NULL && pick != NULL && potsynth_radial_weights(w, 1, wn) == POTSYNTH_SUCCESS)
        {
          /* the weights of a component (the same for its functionals) have unit sum of squares */
          for (c = 0; c < nfunc; ++c)
            {
              double s = 0.0;

              for (l = ltail; l < L1; ++l)
                s += wn[c * L1 + l] * wn[c * L1 + l];

              tail[grp[c]] = s;
            }

          for (k = 0; k < CHECK_MAXCOMP; ++k)
            {
              size_t gmax = ngrp;

              for (g = 0; g < ngrp; ++g)
                {
                  if (!pick[g] && (gmax == ngrp || tail[g] > tail[gmax]))
                    gmax = g;
                }

              pick[gmax] = 1;
            }

          for (c = 0; c < nfunc; ++c)
            {
              if (pick[grp[c]])
                sel[nsel++] = c;
            }
        }

      free(wn);
      free(tail);
      free(pick);

      return nsel;
    }
}

/*
check_direct()
  Direct sum of some functionals of a model at points, for potsynth_fast_check():
a model of the direct method with these functionals only, which shares the
coefficients of w

Inputs: w    - workspace
        nsel - number of functionals
        sel  - functionals, length nsel
        n    - number of points
        r    - radii, length n
        th   - colatitudes, length n
        ph   - longitudes, length n
        out  - (output) functional values out[c*n + i], length nsel*n

Return: success or error
*/

static int
check_direct(const potsynth_workspace * w, const size_t nsel, const size_t * sel, const size_t n,
             const double * r, const double * th, const double * ph, double * out)
{
  const size_t L1 = w->lmax + 1;
  potsynth_workspace ws;
  potsynth_eval_workspace * ew = NULL;
  size_t np = 0, c, p, k;
  int status = POTSYNTH_ENOMEM;

  for (c = 0; c < nsel; ++c)
    np += w->pbase[sel[c] + 1] - w->pbase[sel[c]];

  /* a model of the direct method with the checked functionals. It starts empty and takes
   * from w what the direct method reads: the degrees, the coefficients and the Legendre
   * workspace (shared, not owned), and the radial functions of the caller. Its own
   * arrays are those of the functionals, below */
  memset(&ws, 0, sizeof(ws));
  ws.lmin = w->lmin;
  ws.lmax = w->lmax;
  ws.mmax = w->mmax;
  ws.a = w->a;
  ws.rmin = w->rmin;
  ws.rmax = w->rmax;
  ws.th_lo = w->th_lo;
  ws.th_hi = w->th_hi;
  ws.params = w->params;
  ws.nthreads = w->nthreads;
  ws.nset = w->nset;
  ws.nalf = w->nalf;
  ws.C = w->C;
  ws.S = w->S;
  ws.alf_workspace_p = w->alf_workspace_p;
  ws.nrad = w->nrad;
  ws.rfn = w->rfn;
  ws.rfn_params = w->rfn_params;
  ws.method = POTSYNTH_METHOD_DIRECT;
  ws.nfunc = nsel;
  ws.nout = nsel;
  ws.npart = np;
  ws.rpow = malloc(nsel * sizeof(int));
  ws.ccomp = malloc(nsel * sizeof(int));
  ws.cwt = malloc(nsel * sizeof(double));
  ws.pbase = malloc((nsel + 1) * sizeof(size_t));
  ws.pset = malloc(np * sizeof(size_t));
  ws.ptheta = malloc(np * sizeof(int));
  ws.pdphi = malloc(np * sizeof(int));
  ws.prfac = potsynth_aligned_calloc(np * L1 * sizeof(double));

  if (ws.rpow && ws.ccomp && ws.cwt && ws.pbase && ws.pset && ws.ptheta && ws.pdphi && ws.prfac)
    {
      for (c = 0, k = 0; c < nsel; ++c)
        {
          ws.rpow[c] = w->rpow[sel[c]];
          ws.ccomp[c] = w->ccomp[sel[c]];
          ws.cwt[c] = w->cwt[sel[c]];
          ws.pbase[c] = k;

          for (p = w->pbase[sel[c]]; p < w->pbase[sel[c] + 1]; ++p, ++k)
            {
              ws.pset[k] = w->pset[p];
              ws.ptheta[k] = w->ptheta[p];
              ws.pdphi[k] = w->pdphi[p];
              memcpy(ws.prfac + k * L1, w->prfac + p * L1, L1 * sizeof(double));
            }
        }
      ws.pbase[nsel] = k;

      status = potsynth_op_table(&ws);
      if (status == POTSYNTH_SUCCESS)
        status = potsynth_direct_init(&ws);
      if (status == POTSYNTH_SUCCESS)
        {
          ew = potsynth_eval_alloc(0, &ws);
          status = (ew != NULL) ? potsynth_eval(n, r, th, ph, out, ew) : POTSYNTH_ENOMEM;
        }
    }

  potsynth_eval_free(ew);
  potsynth_direct_free(&ws);
  free(ws.rpow);
  free(ws.ccomp);
  free(ws.cwt);
  free(ws.pbase);
  free(ws.pset);
  free(ws.ptheta);
  free(ws.pdphi);
  free(ws.obase);
  free(ws.ofunc);
  free(ws.opart);
  free(ws.osub);
  free(ws.oterm);
  potsynth_aligned_free(ws.prfac);

  return status;
}
