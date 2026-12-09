/*
 * io.c
 *
 * Files of models of the fast method: the set-up of a large model (a high
 * degree, or many fields on one grid) takes seconds to minutes and is the
 * same on every run, so a model can be written to a file after its set-up and
 * read instead of being set up again.
 *
 * The file holds what the evaluation needs: the grid, the radial basis, the
 * window and the output map. It does not hold the coefficients, and a model
 * that was read cannot be changed. The file is in the binary format of the
 * machine (not portable between byte orders).
 *
 * Layout: 8 bytes "PSYNTHW1"; a 64-bit byte order mark; NHEAD_U unsigned and
 * NHEAD_I signed 64-bit integers; NHEAD_D doubles; the Chebyshev coefficients
 * of the radial basis; the output map (if any); the grid.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>
#include <math.h>

#include "potsynth_internal.h"

#define IO_MAGIC                     "PSYNTHW1"
#define IO_BOM                       UINT64_C(0x0102030405060708)
/* bound on grid row and column indices, so that row_hi - row_lo + 1 fits in a long
 * (32 bits with MSVC, where 1L << 40 is undefined) */
#if LONG_MAX > 0x7fffffffL
#define IO_MAXIDX                    (1L << 40)
#else
#define IO_MAXIDX                    (1L << 29)
#endif
#define IO_FLAG_MAP                  (1 << 0) /* flags (header value HU_FLAGS): output map stored */
#define IO_FLAG_NORADIAL             (1 << 1) /* one radial function and no function of the caller */
#define IO_FLAG_STATUS               (1 << 2) /* the errors of the set-up are stored (HD_ERR_RADIAL, ...) */
#define IO_FLAGS                     (IO_FLAG_MAP | IO_FLAG_NORADIAL | IO_FLAG_STATUS) /* flags this version knows */
#define IO_MSG                       1024 /* length of an error message with a file name */
/* header values; those after the ones in use are reserved: written as zero and not
 * read, so that a value can be added without a new file format */
#define NHEAD_U                      24
#define NHEAD_I                      4
#define NHEAD_D                      24

/* positions of the header values, in the order of the file */
enum { HU_LMIN, HU_LMAX, HU_MMAX, HU_NFUNC, HU_NOUT, HU_NRAD, HU_NCOMP, HU_W, HU_NF1, HU_NF2, HU_NROWS,
       HU_NCOLS, HU_NLAY, HU_NLAYP, HU_RHO, HU_NCHEB, HU_FLAGS, HU_VMAJOR, HU_VMINOR, HU_VPATCH };
enum { HI_ROW_LO, HI_ROW_HI, HI_COL_LO, HI_COL_HI };
enum { HD_A, HD_RMIN, HD_RMAX, HD_TH_LO, HD_TH_HI, HD_SIGMA, HD_BETA, HD_HALF, HD_H1, HD_H2, HD_INV_H1,
       HD_INV_H2, HD_UC, HD_UD, HD_EPS, HD_ERR_RADIAL, HD_ERR_CHECK, HD_RANK_TOL };

/*
potsynth_write()
  Write a model of the fast method to a file

Inputs: filename - file name
        w        - model (fast method)

Return: success or error

Notes:
1) Radial functions of the caller are not stored: give them again to
potsynth_read()
*/

int
potsynth_write(const char * filename, const potsynth_workspace * w)
{
  if (filename == NULL || w == NULL)
    {
      POTSYNTH_ERROR ("file name and model must be given", POTSYNTH_EINVAL);
    }
  else if (w->method != POTSYNTH_METHOD_FAST)
    {
      POTSYNTH_ERROR ("only models of the fast method can be written", POTSYNTH_EUNSUP);
    }
  else
    {
      const potsynth_radial_workspace * rad = w->radial_workspace_p;
      const uint64_t bom = IO_BOM;
      uint64_t hu[NHEAD_U] = { 0 };
      int64_t hi[NHEAD_I] = { 0 };
      double hd[NHEAD_D] = { 0.0 };
      const size_t ngrid = w->nrows * w->ncols * w->nlayp;
      FILE * fp = fopen(filename, "wb");
      char msg[IO_MSG];
      size_t ok;

      if (fp == NULL)
        {
          snprintf(msg, sizeof(msg), "unable to open the model file %.900s for writing", filename);
          POTSYNTH_ERROR (msg, POTSYNTH_EFILE);
        }

      hu[HU_LMIN] = w->lmin;
      hu[HU_LMAX] = w->lmax;
      hu[HU_MMAX] = w->mmax;
      hu[HU_NFUNC] = w->nfunc;
      hu[HU_NOUT] = w->nout;
      hu[HU_NRAD] = w->nrad;
      hu[HU_NCOMP] = w->ncomp;
      hu[HU_W] = (uint64_t) w->w;
      hu[HU_NF1] = w->nf1;
      hu[HU_NF2] = w->nf2;
      hu[HU_NROWS] = w->nrows;
      hu[HU_NCOLS] = w->ncols;
      hu[HU_NLAY] = w->nlay;
      hu[HU_NLAYP] = w->nlayp;
      hu[HU_RHO] = rad->rho;
      hu[HU_NCHEB] = rad->ncheb;
      hu[HU_FLAGS] = (uint64_t) ((w->omap != NULL) ? IO_FLAG_MAP : 0) |
                     ((w->nrad > 0 && w->rfn == NULL) ? IO_FLAG_NORADIAL : 0) | IO_FLAG_STATUS;
      hu[HU_VMAJOR] = POTSYNTH_VERSION_MAJOR; /* of the library that wrote the file */
      hu[HU_VMINOR] = POTSYNTH_VERSION_MINOR;
      hu[HU_VPATCH] = POTSYNTH_VERSION_PATCH;

      hi[HI_ROW_LO] = w->row_lo;
      hi[HI_ROW_HI] = w->row_hi;
      hi[HI_COL_LO] = w->col_lo;
      hi[HI_COL_HI] = w->col_hi;

      hd[HD_A] = w->a;
      hd[HD_RMIN] = w->rmin;
      hd[HD_RMAX] = w->rmax;
      hd[HD_TH_LO] = w->th_lo;
      hd[HD_TH_HI] = w->th_hi;
      hd[HD_SIGMA] = w->sigma;
      hd[HD_BETA] = w->beta;
      hd[HD_HALF] = w->half;
      hd[HD_H1] = w->h1;
      hd[HD_H2] = w->h2;
      hd[HD_INV_H1] = w->inv_h1;
      hd[HD_INV_H2] = w->inv_h2;
      hd[HD_UC] = rad->uc;
      hd[HD_UD] = rad->ud;
      hd[HD_EPS] = w->params.eps;
      hd[HD_ERR_RADIAL] = rad->err; /* with rank_tol: what tol_status and eps_claim are made from */
      hd[HD_ERR_CHECK] = w->check_err;
      hd[HD_RANK_TOL] = w->params.rank_tol;

      ok = (fwrite(IO_MAGIC, 1, 8, fp) == 8);
      ok = ok && (fwrite(&bom, sizeof(bom), 1, fp) == 1);
      ok = ok && (fwrite(hu, sizeof(uint64_t), NHEAD_U, fp) == NHEAD_U);
      ok = ok && (fwrite(hi, sizeof(int64_t), NHEAD_I, fp) == NHEAD_I);
      ok = ok && (fwrite(hd, sizeof(double), NHEAD_D, fp) == NHEAD_D);
      ok = ok && (fwrite(rad->basis, sizeof(double), rad->rho * rad->ncheb, fp) == rad->rho * rad->ncheb);

      if (w->omap != NULL)
        ok = ok && (fwrite(w->omap, sizeof(double), w->nout * w->nfunc, fp) == w->nout * w->nfunc);

      ok = ok && (fwrite(w->grid, sizeof(double), ngrid, fp) == ngrid);
      ok = (fclose(fp) == 0) && ok;

      if (!ok)
        {
          remove(filename); /* not a partial file that looks like a model */
          snprintf(msg, sizeof(msg), "error writing the model file %.900s", filename);
          POTSYNTH_ERROR (msg, POTSYNTH_EFILE);
        }

      return POTSYNTH_SUCCESS;
    }
}

/* *p = a * b; 0 if the product overflows */
static int
io_mul(const size_t a, const size_t b, size_t * p)
{
  if (b != 0 && a > SIZE_MAX / b)
    return 0;

  *p = a * b;
  return 1;
}

/*
potsynth_read()
  Read a model written by potsynth_write()

Inputs: filename - file name
        radial   - radial functions of the caller, for a model that was set up
                   with them (the same number of functions); NULL otherwise
        nthreads - OpenMP threads of the evaluation; 0 = all available

Return: pointer to workspace, or NULL on error; evaluate it with potsynth_eval()
or potsynth_eval_rows() and free it with potsynth_free()
*/

potsynth_workspace *
potsynth_read(const char * filename, const potsynth_radial * radial, const int nthreads)
{
  FILE * fp;
  potsynth_workspace * w;
  potsynth_radial_workspace * rad;
  char magic[8];
  uint64_t bom = 0, hu[NHEAD_U];
  int64_t hi[NHEAD_I];
  double hd[NHEAD_D];
  size_t ngrid = 0, nbasis = 0, nbytes = 0;
  char msg[IO_MSG];
  int ok, nomem = 0;

  if (filename == NULL || nthreads < 0)
    {
      POTSYNTH_ERROR_NULL ("file name must be given and nthreads >= 0", POTSYNTH_EINVAL);
    }

  fp = fopen(filename, "rb");
  if (fp == NULL)
    {
      snprintf(msg, sizeof(msg), "unable to open the model file %.900s", filename);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }

  ok = (fread(magic, 1, 8, fp) == 8) && (memcmp(magic, IO_MAGIC, 8) == 0);
  ok = ok && (fread(&bom, sizeof(bom), 1, fp) == 1) && (bom == IO_BOM);
  ok = ok && (fread(hu, sizeof(uint64_t), NHEAD_U, fp) == NHEAD_U);
  ok = ok && (fread(hi, sizeof(int64_t), NHEAD_I, fp) == NHEAD_I);
  ok = ok && (fread(hd, sizeof(double), NHEAD_D, fp) == NHEAD_D);

  if (!ok)
    {
      fclose(fp);
      snprintf(msg, sizeof(msg), "%.900s: not a model file of this version and byte order", filename);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }
  else if ((hu[HU_FLAGS] & ~(uint64_t) IO_FLAGS) != 0)
    {
      fclose(fp);
      snprintf(msg, sizeof(msg), "%.900s: the model file has contents that this version does not read "
               "(written by potsynth %u.%u.%u)", filename, (unsigned) hu[HU_VMAJOR], (unsigned) hu[HU_VMINOR],
               (unsigned) hu[HU_VPATCH]);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }
  else if ((hu[HU_NRAD] == 0 && radial != NULL) ||
           (hu[HU_NRAD] > 0 && radial == NULL && !(hu[HU_FLAGS] & IO_FLAG_NORADIAL)) ||
           (radial != NULL && radial->n != hu[HU_NRAD]) ||
           (radial != NULL && radial->f == NULL && radial->n != 1))
    {
      fclose(fp);
      POTSYNTH_ERROR_NULL ("the radial functions do not match those of the model file", POTSYNTH_EINVAL);
    }

  w = calloc(1, sizeof(potsynth_workspace));
  rad = calloc(1, sizeof(potsynth_radial_workspace));
  if (w == NULL || rad == NULL)
    {
      fclose(fp);
      free(w);
      free(rad);
      POTSYNTH_ERROR_NULL ("unable to allocate workspace", POTSYNTH_ENOMEM);
    }

  w->radial_workspace_p = rad;
  w->check_err = -1.0; /* not known, unless the file has them (below) */
  rad->err = -1.0;
  w->params = potsynth_default_parameters();
  w->method = POTSYNTH_METHOD_FAST;
  w->nthreads = potsynth_max_threads(nthreads);

  w->lmin = (size_t) hu[HU_LMIN];
  w->lmax = (size_t) hu[HU_LMAX];
  w->mmax = (size_t) hu[HU_MMAX];
  w->nfunc = (size_t) hu[HU_NFUNC];
  w->nout = (size_t) hu[HU_NOUT];
  w->nrad = (size_t) hu[HU_NRAD];
  w->ncomp = (size_t) hu[HU_NCOMP];
  w->w = (int) hu[HU_W];
  w->nf1 = (size_t) hu[HU_NF1];
  w->nf2 = (size_t) hu[HU_NF2];
  w->nrows = (size_t) hu[HU_NROWS];
  w->ncols = (size_t) hu[HU_NCOLS];
  w->nlay = (size_t) hu[HU_NLAY];
  w->nlayp = (size_t) hu[HU_NLAYP];
  rad->rho = (size_t) hu[HU_RHO];
  rad->ncheb = (size_t) hu[HU_NCHEB];

  w->row_lo = (long) hi[HI_ROW_LO];
  w->row_hi = (long) hi[HI_ROW_HI];
  w->col_lo = (long) hi[HI_COL_LO];
  w->col_hi = (long) hi[HI_COL_HI];

  w->a = hd[HD_A];
  w->rmin = hd[HD_RMIN];
  w->rmax = hd[HD_RMAX];
  w->th_lo = hd[HD_TH_LO];
  w->th_hi = hd[HD_TH_HI];
  w->sigma = hd[HD_SIGMA];
  w->beta = hd[HD_BETA];
  w->half = hd[HD_HALF];
  w->h1 = hd[HD_H1];
  w->h2 = hd[HD_H2];
  w->inv_h1 = hd[HD_INV_H1];
  w->inv_h2 = hd[HD_INV_H2];
  rad->uc = hd[HD_UC];
  rad->ud = hd[HD_UD];
  w->params.eps = hd[HD_EPS];

  if (hu[HU_FLAGS] & IO_FLAG_STATUS)
    {
      /* the errors of the set-up, so that potsynth_get_info() gives its status */
      rad->err = hd[HD_ERR_RADIAL];
      w->check_err = hd[HD_ERR_CHECK];
      w->params.rank_tol = (hd[HD_RANK_TOL] >= 0.0 && isfinite(hd[HD_RANK_TOL])) ? hd[HD_RANK_TOL] : 0.0;
    }

  w->params.nthreads = nthreads;
  w->params.method = POTSYNTH_METHOD_FAST;
  w->params.theta_min = w->th_lo;
  w->params.theta_max = w->th_hi;

  if (radial != NULL)
    {
      w->rfn = radial->f;
      w->rfn_params = radial->params;
    }

  /* sizes that the header must satisfy before anything is allocated from it: the
   * products must not overflow, the window must fit in the stored rows and columns
   * (window_origin() clamps to them), and a model with radial functions of the caller
   * has one layer per function */
  ok = (w->nfunc > 0 && rad->rho > 0 && rad->ncheb > 0 && w->lmin <= w->lmax && w->mmax <= w->lmax &&
        io_mul(rad->rho, rad->ncheb, &nbasis) && io_mul(nbasis, sizeof(double), &nbytes) &&
        io_mul(w->nrows, w->ncols, &ngrid) && io_mul(ngrid, w->nlayp, &ngrid) &&
        io_mul(ngrid, sizeof(double), &nbytes) &&
        io_mul(w->nfunc, rad->rho, &nbytes) && w->nlay == nbytes &&
        io_mul(w->nout, w->nfunc, &nbytes) && io_mul(nbytes, sizeof(double), &nbytes) &&
        w->nlayp >= w->nlay && w->nlayp % POTSYNTH_LAYER_ALIGN == 0 && w->w >= 2 && w->w <= POTSYNTH_WMAX_GIVEN &&
        labs(w->row_lo) < IO_MAXIDX && labs(w->row_hi) < IO_MAXIDX &&
        labs(w->col_lo) < IO_MAXIDX && labs(w->col_hi) < IO_MAXIDX &&
        w->row_lo <= w->row_hi && w->col_lo <= w->col_hi &&
        w->nrows == (size_t) (w->row_hi - w->row_lo + 1) && w->ncols == (size_t) (w->col_hi - w->col_lo + 1) &&
        w->nrows >= (size_t) w->w && w->ncols >= (size_t) w->w &&
        isfinite(w->inv_h1) && isfinite(w->inv_h2) && isfinite(w->half) &&
        (w->nrad == 0 || (rad->rho == w->nrad && rad->ncheb == 1)) &&
        w->nout >= w->nfunc && w->nout <= 2 * w->nfunc &&
        ((hu[HU_FLAGS] & IO_FLAG_MAP) || w->nout == w->nfunc));

  if (ok)
    {
      /* not zeroed: both are read whole, and a damaged file must not make the process
       * write to all the memory its header claims */
      rad->basis = potsynth_aligned_alloc(nbasis * sizeof(double));
      w->grid = potsynth_aligned_alloc(ngrid * sizeof(double));
      if (hu[HU_FLAGS] & IO_FLAG_MAP)
        w->omap = malloc(w->nout * w->nfunc * sizeof(double));

      ok = (rad->basis != NULL && w->grid != NULL && (!(hu[HU_FLAGS] & IO_FLAG_MAP) || w->omap != NULL));
      nomem = !ok;
      ok = ok && (fread(rad->basis, sizeof(double), nbasis, fp) == nbasis);
      if (ok && (hu[HU_FLAGS] & IO_FLAG_MAP))
        ok = (fread(w->omap, sizeof(double), w->nout * w->nfunc, fp) == w->nout * w->nfunc);
      ok = ok && (fread(w->grid, sizeof(double), ngrid, fp) == ngrid);
    }

  fclose(fp);

  if (nomem)
    {
      potsynth_free(w);
      POTSYNTH_ERROR_NULL ("unable to allocate the grid of the model file", POTSYNTH_ENOMEM);
    }
  else if (!ok)
    {
      potsynth_free(w);
      snprintf(msg, sizeof(msg), "%.900s: the model file is damaged (sizes that do not fit, or cut short)",
               filename);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }

  return w;
}
