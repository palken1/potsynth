/*
 * shc.c
 *
 * Reader for the Swarm SHC coefficient file format (static models)
 *
 * The file consists of:
 *
 * 1) comment lines starting with '#' (anywhere in the file)
 *
 * 2) a header line: lmin lmax ntimes [spline_order nstep]
 *
 * 3) a line with the ntimes epochs (decimal years)
 *
 * 4) one line per coefficient: l m value(s), with m >= 0 for g_l^m and
 *    m < 0 for h_l^|m| (Schmidt semi-normalized, nT)
 *
 * Only static models (ntimes = 1, e.g. lithospheric models such as LCS-1)
 * are supported: time-dependent (core field) models are of low degree and are
 * best evaluated with a direct sum.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "potsynth_internal.h"
#include "potsynth_mag.h"

#define POTSYNTH_SHC_LINE            4096 /* maximum line length */
#define POTSYNTH_SHC_TOKEN           64   /* maximum length of a number */

static int shc_read(FILE * fp, const char * filename, const size_t lmax, potsynth_shc ** shc_p,
                    char * msg, const size_t nmsg);
static int shc_read_coef(FILE * fp, const char * filename, const long lmax_file, potsynth_shc * shc,
                         unsigned char * seen, size_t * lineno, size_t * nread, char * msg,
                         const size_t nmsg);

/*
potsynth_shc_read()
  Read a static model from a Swarm SHC coefficient file

Inputs: filename - SHC file
        lmax     - maximum degree to read (truncation), or 0 for the lmax of the file

Return: pointer to model, or NULL on error

Notes:
1) All coefficients for lmin <= l <= lmax (of the file), |m| <= l must be present
exactly once

2) The coefficients are stored in shc->gh, indexed by
potsynth_idx(l,m,lmin,lmax), ready for potsynth_mag_alloc()
*/

potsynth_shc *
potsynth_shc_read(const char * filename, const size_t lmax)
{
  char msg[POTSYNTH_SHC_LINE + 128];
  potsynth_shc * shc = NULL;
  FILE * fp;
  int status;

  if (filename == NULL)
    {
      POTSYNTH_ERROR_NULL ("file name must be given", POTSYNTH_EINVAL);
    }

  fp = fopen(filename, "r");
  if (fp == NULL)
    {
      snprintf(msg, sizeof(msg), "unable to open SHC file %s", filename);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }

  /* an error of the reader leaves its message in msg */
  status = shc_read(fp, filename, lmax, &shc, msg, sizeof(msg));
  fclose(fp);

  if (status)
    {
      potsynth_shc_free(shc);
      POTSYNTH_ERROR_NULL (msg, status);
    }

  return shc;
}

/*
shc_read()
  Read the header, the epoch and the coefficients of an SHC file

Inputs: fp       - file
        filename - its name, for the messages
        lmax     - maximum degree to read, or 0 for the lmax of the file
        shc_p    - (output) model; the caller frees it, also after an error
        msg      - (output) message of an error, length nmsg

Return: success or error
*/

static int
shc_read(FILE * fp, const char * filename, const size_t lmax, potsynth_shc ** shc_p,
         char * msg, const size_t nmsg)
{
  char line[POTSYNTH_SHC_LINE], tok[POTSYNTH_SHC_TOKEN];
  potsynth_shc * shc;
  unsigned char * seen;
  size_t lineno = 0, nread = 0, nlm;
  long hdr[3]; /* lmin, lmax, ntimes; the spline order and step after them are not used */
  const char * p = line;
  int status, k;

  /* header line */
  if (potsynth_read_line(fp, line, sizeof(line), '#', &lineno))
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s: header line not found", filename);

  for (k = 0; k < 3; ++k)
    {
      p = potsynth_token(p, tok, sizeof(tok));
      if (potsynth_parse_long(tok, &hdr[k]))
        break;
    }

  if (k < 3 || hdr[0] < 1 || hdr[1] < hdr[0] || hdr[2] < 1)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE,
                            "%s:%zu: invalid header line (expected lmin lmax ntimes ...)", filename, lineno);
  else if (lmax > (size_t) hdr[1] || (lmax > 0 && lmax < (size_t) hdr[0]))
    /* compared as size_t: long is 32 bits on Windows */
    return potsynth_message(msg, nmsg, POTSYNTH_EINVAL,
                            "%s: requested lmax = %zu outside the degrees %ld..%ld of the file",
                            filename, lmax, hdr[0], hdr[1]);
  else if ((lmax > 0 ? (long) lmax : hdr[1]) > POTSYNTH_LMAX)
    return potsynth_message(msg, nmsg, POTSYNTH_EUNSUP, "%s: lmax = %ld exceeds POTSYNTH_LMAX; give a smaller lmax",
                            filename, (lmax > 0 ? (long) lmax : hdr[1]));
  else if (hdr[2] != 1)
    return potsynth_message(msg, nmsg, POTSYNTH_EUNSUP,
                            "%s: time-dependent SHC files (%ld epochs) are not supported; only static models",
                            filename, hdr[2]);

  *shc_p = shc = calloc(1, sizeof(potsynth_shc));
  if (shc == NULL)
    return potsynth_message(msg, nmsg, POTSYNTH_ENOMEM, "unable to allocate SHC model");

  shc->lmin = (size_t) hdr[0];
  shc->lmax = (lmax > 0) ? lmax : (size_t) hdr[1];
  shc->mmax = shc->lmax;
  nlm = potsynth_nlm(shc->lmin, shc->lmax, shc->mmax);
  shc->gh = malloc(nlm * sizeof(double));
  if (shc->gh == NULL)
    return potsynth_message(msg, nmsg, POTSYNTH_ENOMEM, "unable to allocate SHC coefficients");

  /* epoch line; numbers are read as tokens by potsynth_parse_double(), which does not
   * depend on the locale as "%lf" does */
  status = potsynth_read_line(fp, line, sizeof(line), '#', &lineno);
  potsynth_token(line, tok, sizeof(tok));
  if (status || potsynth_parse_double(tok, &(shc->epoch)) || !isfinite(shc->epoch))
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s:%zu: invalid or missing epoch line", filename, lineno);

  /* coefficient lines */
  seen = calloc(nlm, 1);
  if (seen == NULL)
    return potsynth_message(msg, nmsg, POTSYNTH_ENOMEM, "unable to allocate SHC coefficients");

  status = shc_read_coef(fp, filename, hdr[1], shc, seen, &lineno, &nread, msg, nmsg);
  free(seen);

  if (status)
    return status;
  else if (nread != nlm)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s: %zu of %zu coefficients present", filename, nread, nlm);

  return POTSYNTH_SUCCESS;
}

/*
shc_read_coef()
  Read the coefficient lines of an SHC file, "l m value", to the end of the file

Inputs: lmax_file - maximum degree of the file
        shc       - model; coefficients above shc->lmax are skipped
        seen      - 1 for the coefficients read, length nlm, zero on input
        lineno    - (input/output) line number
        nread     - (output) number of coefficients read
        (the other arguments as shc_read())

Return: success or error
*/

static int
shc_read_coef(FILE * fp, const char * filename, const long lmax_file, potsynth_shc * shc,
              unsigned char * seen, size_t * lineno, size_t * nread, char * msg, const size_t nmsg)
{
  char line[POTSYNTH_SHC_LINE];
  char tl[POTSYNTH_SHC_TOKEN], tm[POTSYNTH_SHC_TOKEN], tv[POTSYNTH_SHC_TOKEN], extra[POTSYNTH_SHC_TOKEN];
  int status;

  while ((status = potsynth_read_line(fp, line, sizeof(line), '#', lineno)) == 0)
    {
      const char * p = potsynth_token(line, tl, sizeof(tl));
      const char * err = NULL;
      double value = 0.0;
      long l = 0, m = 0;

      p = potsynth_token(p, tm, sizeof(tm));
      p = potsynth_token(p, tv, sizeof(tv));
      potsynth_token(p, extra, sizeof(extra));

      if (extra[0] != '\0')
        err = "unexpected extra column";
      else if (potsynth_parse_long(tl, &l) || potsynth_parse_long(tm, &m) || potsynth_parse_double(tv, &value))
        err = "expected 'l m value'";
      else if (l < (long) shc->lmin || l > lmax_file || m > l || m < -l)
        err = "degree/order outside the range of the header";
      else if (!isfinite(value))
        err = "non-finite coefficient";
      else if (l > (long) shc->lmax)
        continue; /* above the requested lmax */

      if (err == NULL)
        {
          const size_t idx = potsynth_idx(l, m, (long) shc->lmin, (long) shc->mmax);

          if (seen[idx])
            {
              err = "duplicate coefficient";
            }
          else
            {
              seen[idx] = 1;
              shc->gh[idx] = value;
              ++(*nread);
            }
        }

      if (err != NULL)
        return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s:%zu: %s", filename, *lineno, err);
    }

  /* the loop ends at the end of the file, at a line that is too long or at a read error */
  if (status > 0)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s:%zu: line too long", filename, *lineno);
  else if (ferror(fp))
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s: read error after line %zu", filename, *lineno);

  return POTSYNTH_SUCCESS;
}

void
potsynth_shc_free(potsynth_shc * shc)
{
  if (shc == NULL)
    return; /* as free(NULL) */

  free(shc->gh);
  free(shc);
}

/*
potsynth_mag_alloc_shc()
  Read a static model from a Swarm SHC file and allocate the magnetic field
model (quantities as for potsynth_mag_alloc())

Inputs: filename   - SHC file
        lmax       - maximum degree (truncation), or 0 for all degrees of the file
        a          - reference radius (km), usually 6371.2
        rmin       - minimum radius of evaluation points (km), fast method
        rmax       - maximum radius of evaluation points (km), fast method
        quantities - POTSYNTH_MAG_xxx flags
        params     - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error
*/

potsynth_workspace *
potsynth_mag_alloc_shc(const char * filename, const size_t lmax, const double a, const double rmin, const double rmax,
                       const int quantities, const potsynth_parameters * params)
{
  potsynth_shc * shc = potsynth_shc_read(filename, lmax);
  potsynth_workspace * w;

  if (shc == NULL)
    return NULL; /* reported by potsynth_shc_read() */

  w = potsynth_mag_alloc(shc->lmin, shc->lmax, shc->mmax, shc->gh, a, rmin, rmax, quantities, params);

  potsynth_shc_free(shc);

  return w;
}
