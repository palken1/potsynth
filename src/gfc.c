/*
 * gfc.c
 *
 * Reader for the ICGEM gravity field coefficient format (.gfc, static models)
 *
 * The file consists of:
 *
 * 1) a header, ending with a line "end_of_head". Lines starting with a
 *    keyword define the model; other lines are free text:
 *
 *    product_type            gravity_field
 *    modelname               EGM2008
 *    earth_gravity_constant  0.3986004415E+15   (m^3/s^2)
 *    radius                  0.63781363E+07     (m)
 *    max_degree              2190
 *    norm                    fully_normalized   (default; or unnormalized)
 *    tide_system             tide_free
 *    errors                  calibrated         (ignored)
 *
 * 2) one line per coefficient: gfc l m C S [sigma_C sigma_S]. Numbers may use
 *    Fortran exponents (1.0D-09)
 *
 * Only static models are supported: files with time-variable terms (gfct,
 * trnd, dot, acos, asin) are rejected. Coefficients absent from the file are
 * zero (models often omit degrees 0 and 1).
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#include "potsynth_internal.h"
#include "potsynth_grav.h"

#define POTSYNTH_GFC_LINE            4096 /* maximum line length */
#define POTSYNTH_GFC_TOKEN           128  /* maximum token length */

/* values of the header of a gfc file */
typedef struct
{
  double GM;            /* earth_gravity_constant, or -1: not given */
  double a;             /* radius, or -1 */
  long max_degree;      /* max_degree, or -1 */
  int unnormalized;     /* 1 if norm is unnormalized */
  char modelname[128];
  char tide_system[64];
} gfc_header;

static int gfc_read(FILE * fp, const char * filename, const size_t lmax, potsynth_gfc ** gfc_p,
                    char * msg, const size_t nmsg);
static int gfc_read_header(FILE * fp, const char * filename, gfc_header * hdr, size_t * lineno,
                           char * msg, const size_t nmsg);
static int gfc_read_coef(FILE * fp, const char * filename, const gfc_header * hdr, potsynth_gfc * gfc,
                         unsigned char * seen, size_t * lineno, long * lseen, char * msg,
                         const size_t nmsg);
static int gfc_strieq(const char * a, const char * b);
static double gfc_unnorm_factor(const size_t l, const size_t m);

/*
potsynth_gfc_read()
  Read a static gravity field model from an ICGEM .gfc file

Inputs: filename - .gfc file
        lmax     - maximum degree to read (truncation), or 0 for max_degree of
                   the file

Return: pointer to model, or NULL on error

Notes:
1) The coefficients are stored in gfc->coef, 4-pi fully normalized (unnormalized
files are converted), indexed by potsynth_idx(l,m,0,lmax), ready for
potsynth_grav_alloc()

2) The coefficients are used as given: the tide system is reported in
gfc->tide_system but not converted

3) Coefficients absent from the file are zero (many models omit degrees 0 and
1), so a file cut short cannot be told from a complete one in general. At
least one coefficient of degree lmax or above must be present: this catches a
degree-ordered file that was cut short
*/

potsynth_gfc *
potsynth_gfc_read(const char * filename, const size_t lmax)
{
  char msg[POTSYNTH_GFC_LINE + 256];
  potsynth_gfc * gfc = NULL;
  FILE * fp;
  int status;

  if (filename == NULL)
    {
      POTSYNTH_ERROR_NULL ("file name must be given", POTSYNTH_EINVAL);
    }

  fp = fopen(filename, "r");
  if (fp == NULL)
    {
      snprintf(msg, sizeof(msg), "unable to open gfc file %s", filename);
      POTSYNTH_ERROR_NULL (msg, POTSYNTH_EFILE);
    }

  /* an error of the reader leaves its message in msg */
  status = gfc_read(fp, filename, lmax, &gfc, msg, sizeof(msg));
  fclose(fp);

  if (status)
    {
      potsynth_gfc_free(gfc);
      POTSYNTH_ERROR_NULL (msg, status);
    }

  return gfc;
}

/*
gfc_read()
  Read the header and the coefficients of a gfc file

Inputs: fp       - file
        filename - its name, for the messages
        lmax     - maximum degree to read, or 0 for max_degree of the file
        gfc_p    - (output) model; the caller frees it, also after an error
        msg      - (output) message of an error, length nmsg

Return: success or error
*/

static int
gfc_read(FILE * fp, const char * filename, const size_t lmax, potsynth_gfc ** gfc_p,
         char * msg, const size_t nmsg)
{
  gfc_header hdr;
  potsynth_gfc * gfc;
  unsigned char * seen;
  size_t lineno = 0, nlm;
  long lseen = -1; /* largest degree of a coefficient line */
  int status;

  status = gfc_read_header(fp, filename, &hdr, &lineno, msg, nmsg);
  if (status)
    return status;

  if (lmax > (size_t) hdr.max_degree)
    /* compared as size_t: long is 32 bits on Windows */
    return potsynth_message(msg, nmsg, POTSYNTH_EINVAL, "%s: requested lmax = %zu exceeds max_degree = %ld",
                            filename, lmax, hdr.max_degree);
  else if (lmax == 0 && hdr.max_degree > POTSYNTH_LMAX)
    return potsynth_message(msg, nmsg, POTSYNTH_EUNSUP,
                            "%s: max_degree = %ld exceeds POTSYNTH_LMAX; give a smaller lmax",
                            filename, hdr.max_degree);
  else if (lmax > POTSYNTH_LMAX)
    return potsynth_message(msg, nmsg, POTSYNTH_EUNSUP, "lmax exceeds POTSYNTH_LMAX");

  *gfc_p = gfc = calloc(1, sizeof(potsynth_gfc));
  if (gfc == NULL)
    return potsynth_message(msg, nmsg, POTSYNTH_ENOMEM, "unable to allocate gfc model");

  gfc->lmin = 0;
  gfc->lmax = (lmax > 0) ? lmax : (size_t) hdr.max_degree;
  gfc->mmax = gfc->lmax;
  gfc->GM = hdr.GM;
  gfc->a = hdr.a;
  snprintf(gfc->modelname, sizeof(gfc->modelname), "%s", hdr.modelname);
  snprintf(gfc->tide_system, sizeof(gfc->tide_system), "%s", hdr.tide_system);

  nlm = potsynth_nlm(gfc->lmin, gfc->lmax, gfc->mmax);
  gfc->coef = calloc(nlm, sizeof(double));
  seen = calloc(nlm, 1);
  if (gfc->coef == NULL || seen == NULL)
    {
      free(seen);
      return potsynth_message(msg, nmsg, POTSYNTH_ENOMEM, "unable to allocate gfc coefficients");
    }

  status = gfc_read_coef(fp, filename, &hdr, gfc, seen, &lineno, &lseen, msg, nmsg);
  free(seen);

  if (status)
    return status;
  else if (lseen < (long) gfc->lmax)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE,
                            "%s: no coefficient of degree %zu or above (largest degree found: %ld): "
                            "the file is incomplete, or its max_degree is wrong", filename, gfc->lmax, lseen);

  return POTSYNTH_SUCCESS;
}

/*
gfc_read_header()
  Read the header of a gfc file, up to its end_of_head line

Inputs: hdr    - (output) values of the header
        lineno - (input/output) line number
        (the other arguments as gfc_read())

Return: success or error
*/

static int
gfc_read_header(FILE * fp, const char * filename, gfc_header * hdr, size_t * lineno,
                char * msg, const size_t nmsg)
{
  static const gfc_header empty = { -1.0, -1.0, -1, 0, "", "unknown" };
  char line[POTSYNTH_GFC_LINE], tok[POTSYNTH_GFC_TOKEN], val[POTSYNTH_GFC_TOKEN];
  const char * hdr_err = NULL; /* first error of the header, reported when it has been read */
  size_t hdr_errline = 0;
  int end_of_head = 0, status;

  *hdr = empty;

  while ((status = potsynth_read_line(fp, line, sizeof(line), 0, lineno)) == 0)
    {
      const char * p = potsynth_token(line, tok, sizeof(tok));
      const char * err = NULL;

      if (gfc_strieq(tok, "end_of_head"))
        {
          end_of_head = 1;
          break;
        }
      else if (gfc_strieq(tok, "begin_of_head"))
        {
          /* the header proper starts here: forget what the free text before it gave,
           * where a line may begin with a keyword by chance */
          *hdr = empty;
          hdr_err = NULL;
          continue;
        }

      potsynth_token(p, val, sizeof(val));

      if (gfc_strieq(tok, "product_type"))
        {
          if (!gfc_strieq(val, "gravity_field"))
            err = "product_type is not gravity_field";
        }
      else if (gfc_strieq(tok, "modelname"))
        {
          snprintf(hdr->modelname, sizeof(hdr->modelname), "%.127s", val);
        }
      else if (gfc_strieq(tok, "earth_gravity_constant"))
        {
          if (potsynth_parse_double(val, &(hdr->GM)) || !(hdr->GM > 0.0) || !isfinite(hdr->GM))
            err = "invalid earth_gravity_constant";
        }
      else if (gfc_strieq(tok, "radius"))
        {
          if (potsynth_parse_double(val, &(hdr->a)) || !(hdr->a > 0.0) || !isfinite(hdr->a))
            err = "invalid radius";
        }
      else if (gfc_strieq(tok, "max_degree"))
        {
          if (potsynth_parse_long(val, &(hdr->max_degree)) || hdr->max_degree < 0)
            err = "invalid max_degree";
        }
      else if (gfc_strieq(tok, "norm"))
        {
          if (gfc_strieq(val, "unnormalized"))
            hdr->unnormalized = 1;
          else if (!gfc_strieq(val, "fully_normalized"))
            err = "norm must be fully_normalized or unnormalized";
        }
      else if (gfc_strieq(tok, "tide_system"))
        {
          snprintf(hdr->tide_system, sizeof(hdr->tide_system), "%.63s", val);
        }

      /* reported after the header is read: a begin_of_head line cancels it */
      if (err != NULL && hdr_err == NULL)
        {
          hdr_err = err;
          hdr_errline = *lineno;
        }
    }

  if (status > 0 || !end_of_head)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s: %s", filename,
                            (status > 0) ? "line too long in header" : "end_of_head not found");
  else if (hdr_err != NULL)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s:%zu: %s", filename, hdr_errline, hdr_err);
  else if (hdr->GM < 0.0 || hdr->a < 0.0 || hdr->max_degree < 0)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE,
                            "%s: header lacks earth_gravity_constant, radius or max_degree", filename);

  return POTSYNTH_SUCCESS;
}

/*
gfc_read_coef()
  Read the coefficient lines of a gfc file, "gfc l m C S", to the end of the file

Inputs: hdr    - values of the header
        gfc    - model; coefficients above gfc->lmax are skipped
        seen   - 1 for the coefficients read, length nlm, zero on input
        lineno - (input/output) line number
        lseen  - (output) largest degree of a coefficient line, or -1
        (the other arguments as gfc_read())

Return: success or error
*/

static int
gfc_read_coef(FILE * fp, const char * filename, const gfc_header * hdr, potsynth_gfc * gfc,
              unsigned char * seen, size_t * lineno, long * lseen, char * msg, const size_t nmsg)
{
  char line[POTSYNTH_GFC_LINE], tok[POTSYNTH_GFC_TOKEN];
  char tl[POTSYNTH_GFC_TOKEN], tm[POTSYNTH_GFC_TOKEN], tc[POTSYNTH_GFC_TOKEN], ts[POTSYNTH_GFC_TOKEN];
  int status;

  while ((status = potsynth_read_line(fp, line, sizeof(line), 0, lineno)) == 0)
    {
      const char * p = potsynth_token(line, tok, sizeof(tok));
      const char * err = NULL;
      double C = 0.0, S = 0.0;
      long l = -1, m = -1;
      int unsup = 0;

      if (gfc_strieq(tok, "gfct") || gfc_strieq(tok, "trnd") || gfc_strieq(tok, "dot") ||
          gfc_strieq(tok, "acos") || gfc_strieq(tok, "asin"))
        {
          unsup = 1;
          err = "time-variable models are not supported; only static models (gfc)";
        }
      else if (!gfc_strieq(tok, "gfc"))
        {
          err = "unknown keyword (expected gfc)";
        }
      else
        {
          p = potsynth_token(p, tl, sizeof(tl));
          p = potsynth_token(p, tm, sizeof(tm));
          p = potsynth_token(p, tc, sizeof(tc));
          potsynth_token(p, ts, sizeof(ts));

          if (potsynth_parse_long(tl, &l) || potsynth_parse_long(tm, &m))
            err = "expected 'gfc l m C S'";
          else if (potsynth_parse_double(tc, &C) || potsynth_parse_double(ts, &S) ||
                   !isfinite(C) || !isfinite(S))
            err = "invalid coefficient";
          else if (l < 0 || l > hdr->max_degree || m < 0 || m > l)
            err = "degree/order outside 0 <= m <= l <= max_degree";
        }

      if (err == NULL && l > *lseen)
        *lseen = l;

      if (err == NULL && l <= (long) gfc->lmax)
        {
          const size_t ip = potsynth_idx(l, m, 0L, (long) gfc->mmax);
          const size_t im = potsynth_idx(l, -m, 0L, (long) gfc->mmax);
          const double f = hdr->unnormalized ? gfc_unnorm_factor((size_t) l, (size_t) m) : 1.0;

          if (seen[ip])
            {
              err = "duplicate coefficient";
            }
          else if (m == 0 && S != 0.0)
            {
              err = "nonzero S coefficient for m = 0";
            }
          else
            {
              seen[ip] = 1;
              gfc->coef[ip] = f * C;
              if (m > 0)
                gfc->coef[im] = f * S;
            }
        }

      if (err != NULL)
        return potsynth_message(msg, nmsg, unsup ? POTSYNTH_EUNSUP : POTSYNTH_EFILE, "%s:%zu: %s",
                                filename, *lineno, err);
    }

  /* the loop ends at the end of the file, at a line that is too long or at a read error */
  if (status > 0)
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s:%zu: line too long", filename, *lineno);
  else if (ferror(fp))
    return potsynth_message(msg, nmsg, POTSYNTH_EFILE, "%s: read error after line %zu", filename, *lineno);

  return POTSYNTH_SUCCESS;
}

void
potsynth_gfc_free(potsynth_gfc * gfc)
{
  if (gfc == NULL)
    return; /* as free(NULL) */

  free(gfc->coef);
  free(gfc);
}

/*
potsynth_grav_alloc_gfc()
  Read a static model from an ICGEM .gfc file and allocate the gravity field
model

Inputs: filename   - .gfc file
        lmax       - maximum degree (truncation), or 0 for all degrees of the file
        rmin       - minimum radius of evaluation points (m), fast method
        rmax       - maximum radius of evaluation points (m), fast method
        quantities - POTSYNTH_GRAV_xxx flags
        params     - parameters, or NULL for defaults

Return: pointer to workspace, or NULL on error

Notes:
1) GM and the reference radius are taken from the file
*/

potsynth_workspace *
potsynth_grav_alloc_gfc(const char * filename, const size_t lmax, const double rmin, const double rmax,
                        const int quantities, const potsynth_parameters * params)
{
  potsynth_gfc * gfc = potsynth_gfc_read(filename, lmax);
  potsynth_workspace * w;

  if (gfc == NULL)
    return NULL; /* reported by potsynth_gfc_read() */

  w = potsynth_grav_alloc(gfc->lmin, gfc->lmax, gfc->mmax, gfc->coef, gfc->GM, gfc->a,
                          rmin, rmax, quantities, params);

  potsynth_gfc_free(gfc);

  return w;
}

/* case-insensitive string equality */
static int
gfc_strieq(const char * a, const char * b)
{
  while (*a && *b)
    {
      if (tolower((unsigned char) *a) != tolower((unsigned char) *b))
        return 0;

      ++a;
      ++b;
    }

  return (*a == '\0' && *b == '\0');
}

/*
gfc_unnorm_factor()
  Factor converting an unnormalized coefficient to 4-pi fully normalized:

C_lm(normalized) = C_lm(unnormalized) / N_lm,
N_lm = sqrt( (2 - delta_m0) (2l + 1) (l-m)! / (l+m)! )
*/

static double
gfc_unnorm_factor(const size_t l, const size_t m)
{
  const double k = (m == 0) ? 1.0 : 2.0;
  const double logN = 0.5 * (log(k * (2.0 * l + 1.0)) + lgamma(l - m + 1.0) - lgamma(l + m + 1.0));

  return exp(-logN);
}
