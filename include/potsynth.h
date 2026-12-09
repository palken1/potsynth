/*
 * potsynth.h
 *
 * Fast synthesis of internal potential-field models at scattered points:
 * generic (field-agnostic) interface. Physical front-ends (potsynth_mag.h,
 * potsynth_grav.h, potsynth_vsh.h) translate their quantities into the
 * functionals defined here.
 *
 * Each functional c is
 *
 * f_c(r,theta,phi) = \sum_{l=lmin}^{lmax} \sum_{m=0}^{min(l,mmax)}
 *                      rfac_c(l) (a/r)^(l + rpow_c) T_c[ Pbar_l^m(cos theta) ]
 *                      D_c[ C_lm cos(m phi) + S_lm sin(m phi) ]
 *
 * where Pbar_l^m are 4-pi fully normalized associated Legendre functions
 * (no Condon-Shortley phase), T_c an operator in theta and D_c = (d/dphi)^dphi_c.
 * Constant factors (a, GM/a, ...) are folded into rfac.
 *
 * A model may also hold several coefficient sets, with outputs that are sums
 * of such terms of different sets (potsynth_alloc_sets()), and take its radial
 * dependence from radial functions of the caller in place of the powers of
 * a/r (potsynth_radial): fields that are not gradients of one potential.
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#ifndef INCLUDED_potsynth_h
#define INCLUDED_potsynth_h

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* symbol export: only the public API is exported from the shared library */
#if defined(_WIN32) && defined(POTSYNTH_SHARED)
#  ifdef POTSYNTH_BUILDING
#    define POTSYNTH_API __declspec(dllexport)
#  else
#    define POTSYNTH_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) || defined(__clang__)
#  define POTSYNTH_API __attribute__((visibility("default")))
#else
#  define POTSYNTH_API
#endif

#define POTSYNTH_VERSION_MAJOR       0
#define POTSYNTH_VERSION_MINOR       1
#define POTSYNTH_VERSION_PATCH       0
/* layout of the public structs; raised when a struct changes, so that a program (or the
   Python package) can refuse a library built from other headers (potsynth_abi()) */
#define POTSYNTH_ABI                 1

/* largest supported SH degree (double precision Holmes-Featherstone scaling) */
#define POTSYNTH_LMAX                2800

/* status codes */
#define POTSYNTH_SUCCESS             0
#define POTSYNTH_EINVAL              1 /* invalid argument */
#define POTSYNTH_ENOMEM              2 /* memory allocation failed */
#define POTSYNTH_EDOM                3 /* evaluation point outside valid domain */
#define POTSYNTH_EUNSUP              4 /* unsupported option (e.g. lmax too large) */
#define POTSYNTH_ETOL                5 /* requested accuracy not reached: a warning, passed once to the
                                          warning handler by a set-up that succeeds (tol_status and
                                          eps_claim of potsynth_info); no function returns it */
#define POTSYNTH_EFILE               6 /* a file cannot be opened, read or written, or is not valid */

/* tolerances a set-up did not reach (tol_status of potsynth_info) */
#define POTSYNTH_TOL_RADIAL          (1 << 0) /* err_radial is above the tolerance of the radial step */
#define POTSYNTH_TOL_CHECK           (1 << 1) /* err_check is above eps */

/* operators in theta */
#define POTSYNTH_THETA_P             0 /* Pbar_l^m(cos theta) */
#define POTSYNTH_THETA_DP            1 /* d/dtheta Pbar_l^m */
#define POTSYNTH_THETA_PSIN          2 /* Pbar_l^m / sin(theta), m >= 1, computed without dividing by sin(theta) */
#define POTSYNTH_THETA_S2A           3 /* d2Pbar/dtheta2 - cot(theta) dPbar/dtheta + m^2 Pbar / sin^2(theta)
                                          (Hessian T_thth - T_phph), pole-safe */
#define POTSYNTH_THETA_S2B           4 /* (dPbar/dtheta - cot(theta) Pbar) / sin(theta), m >= 1
                                          (Hessian T_thph), pole-safe */

/* evaluation methods */
#define POTSYNTH_METHOD_AUTO         0 /* fast or direct, chosen from lmax (and npts_hint) */
#define POTSYNTH_METHOD_FAST         1 /* gridded transform */
#define POTSYNTH_METHOD_DIRECT       2 /* point-by-point sum */

/*
potsynth_idx()
  Index of SH coefficient (l,m) in a coefficient vector spanning degrees
[lmin,lmax] and orders up to mmax:

[ (lmin,-M) ... (lmin,M) (lmin+1,-M') ... (lmin+1,M') ... (lmax,M'') ]

with M = min(l,mmax). Entry (l,m), m >= 0 holds the cosine coefficient
(C_lm or g_l^m), entry (l,-m) the sine coefficient (S_lm or h_l^m).

Input conditions: lmin <= l, |m| <= min(l,mmax)
*/
static inline size_t
potsynth_idx(const size_t l, const long m, const size_t lmin, const size_t mmax)
{
  if (lmin <= mmax)
    {
      if (l <= mmax)
        return (size_t) ((long) (l * (l + 1) - lmin * lmin) + m);

      return (size_t) ((long) (l * (2 * mmax + 1) - mmax * mmax - lmin * lmin) + m);
    }

  return (size_t) ((long) ((l - lmin) * (2 * mmax + 1) + mmax) + m);
}

typedef struct
{
  int rpow;             /* radial power offset: term carries (a/r)^(l + rpow) */
  const double * rfac;  /* per-degree factors rfac[l], l = 0..lmax, or NULL for 1; copied at allocation */
  int theta;            /* operator in theta (POTSYNTH_THETA_xxx) */
  int dphi;             /* number of phi derivatives: 0 or 1 */
} potsynth_functional;


/* one term of an output of a model with several coefficient sets (potsynth_alloc_sets()):
   fac * rfac[l] * T[Pbar_l^m] D[C_lm cos(m phi) + S_lm sin(m phi)] with the coefficients of one set */
typedef struct
{
  size_t set;           /* coefficient set, 0..nset-1 */
  double fac;           /* constant factor */
  const double * rfac;  /* per-degree factors rfac[l], l = 0..lmax, or NULL for 1; copied at allocation */
  int theta;            /* operator in theta (POTSYNTH_THETA_xxx) */
  int dphi;             /* number of phi derivatives: 0 or 1 */
} potsynth_term;

/* one output of such a model: (a/r)^(l + rpow) times the sum of its terms */
typedef struct
{
  int rpow;                     /* radial power offset of all terms (not used with radial functions
                                   of the caller) */
  size_t nterm;                 /* number of terms */
  const potsynth_term * term;   /* terms, length nterm; copied at allocation */
  int component;                /* field component for the accuracy: outputs with the same value > 0
                                   form one component, and eps is relative to the largest magnitude
                                   of each component; 0: chosen by the library (outputs with the same
                                   radial power, kind of operators and coefficient sets) */
  double weight;                /* weight of the output in the magnitude of its component; 0: chosen
                                   by the library (1, and 2 for POTSYNTH_THETA_S2B outputs) */
} potsynth_output;

/*
 * Radial functions of the caller, in place of the powers of a/r: on output
 * f[0..*n-1] = f_first(r), ..., f_{first+n-1}(r), the functions that are nonzero
 * at r (all others are zero), *n <= number of functions; if df is not NULL, also
 * their derivatives (reserved for radial derivatives; not used at present).
 * Returns POTSYNTH_SUCCESS, or POTSYNTH_EDOM if r is outside of the range of the
 * functions. Must be safe to call from several threads.
 */
typedef int potsynth_radial_fn(const double r, size_t * first, size_t * n,
                               double * f, double * df, void * params);

/*
 * A radial basis of the caller for potsynth_alloc_sets(): each output is
 * \sum_j f_j(r) x (sum of its terms with the coefficient sets set + j), i.e. the
 * set of a term is the first of n consecutive sets, one for each radial function
 */
typedef struct
{
  size_t n;                     /* number of radial functions */
  potsynth_radial_fn * f;       /* the functions; NULL with n = 1: no radial dependence
                                   (a field on the sphere; r is then not used and may be NULL) */
  void * params;                /* passed to f; must remain valid while the model is used */
} potsynth_radial;

typedef struct
{
  double eps;           /* requested accuracy relative to max of each irreducible component;
                           0 = default (1e-10) */
  int method;           /* POTSYNTH_METHOD_xxx, default POTSYNTH_METHOD_AUTO */
  double sigma;         /* grid oversampling factor, at least 1; 0 = default (2) */
  int w;                /* window width, 2 to 32; 0 = chosen from eps */
  double rank_tol;      /* tolerance of the bound of the radial error; 0 = 0.5 * eps */
  int nthreads;         /* OpenMP threads; 0 = all available */
  size_t npts_hint;     /* expected number of evaluation points, used by METHOD_AUTO to
                           choose the faster method including set-up; 0 = unknown */
  double theta_min;     /* smallest colatitude of the evaluation points (radians), default 0 */
  double theta_max;     /* largest colatitude of the evaluation points (radians); 0 = pi (default).
                           The fast method stores only the grid rows of this range, and points
                           outside of it are a domain error; ignored by the direct method */
  double reserved[8];   /* zero (potsynth_default_parameters()); room for later parameters */
} potsynth_parameters;

typedef struct
{
  size_t lmin;          /* minimum SH degree */
  size_t lmax;          /* maximum SH degree */
  size_t mmax;          /* maximum SH order */
  size_t nfunc;         /* number of functionals */
  size_t nout;         /* outputs per point written by potsynth_eval() (= nfunc, or more with
                           a front-end output map, e.g. 6 tensor components from 5 functionals) */
  int method;           /* method selected (POTSYNTH_METHOD_FAST or POTSYNTH_METHOD_DIRECT). The
                           fields w to grid_bytes and err_radial to tol_status describe the
                           fast method, and are 0 for the direct method */
  int w;                /* window width */
  double sigma;         /* oversampling factor */
  size_t rho;           /* number of radial functions */
  size_t ncheb;         /* Chebyshev terms per radial function */
  size_t nf1;           /* fine grid size in theta (doubled sphere) */
  size_t nf2;           /* fine grid size in phi */
  size_t nrows;         /* stored grid rows */
  size_t grid_bytes;    /* memory used by the grid */
  size_t ncomp;         /* number of irreducible components (eps is relative to each) */
  double err_radial;    /* bound of the error of the radial basis over the shell, relative to
                           the size of each component: at most the tolerance of the radial
                           step (rank_tol, by default eps / 2) unless POTSYNTH_TOL_RADIAL is
                           set; -1 if not known (radial functions of the caller) */
  double err_check;     /* largest error of the check after set-up, against the direct sum,
                           relative to the size of each component: at most eps unless
                           POTSYNTH_TOL_CHECK is set; -1 if there was no check (window width
                           given) */
  double eps_claim;     /* smallest eps the set-up supports: the largest of eps, 2 err_radial
                           and err_check (of those that are known). Equal to eps when
                           tol_status is 0 and rank_tol is not above eps / 2; -1 if neither
                           error is known; HUGE_VAL if an error is not a number */
  int tol_status;       /* 0, or the sum of the POTSYNTH_TOL_xxx of the tolerances that were not
                           reached. The set-up then succeeded and reported POTSYNTH_ETOL once
                           through the warning handler */
  int reserved_i;       /* zero */
  double rmin;          /* radial range of the evaluation points given at set-up (0 and 0 if */
  double rmax;          /* none was given: direct method only), also of a model read from a file */
  double eps;           /* requested accuracy */
  double theta_min;     /* colatitude range of the evaluation points (radians): 0 and pi unless */
  double theta_max;     /* a range was given */
  double reserved[8];   /* zero; room for later fields */
} potsynth_info;

/*
 * potsynth_workspace: everything that depends on the model (coefficients,
 * radial basis, grid). Read-only after allocation, so it may be shared by any
 * number of threads.
 *
 * potsynth_eval_workspace: scratch space for evaluation; each thread calling
 * potsynth_eval() concurrently needs its own.
 */
typedef struct potsynth_workspace potsynth_workspace;
typedef struct potsynth_eval_workspace potsynth_eval_workspace;

/*
 * Error handler: called by every function on an error, before it returns its error code
 * (or NULL). The default handler prints the error to stderr and does not abort.
 *
 * Warning handler (same type): called by a function that succeeds but has something to
 * report, at present only POTSYNTH_ETOL of a set-up. The default handler prints to stderr.
 * An error handler is never called for a call that succeeds.
 *
 * reason is valid only during the call of the handler. Both handlers are global to the
 * process: set them before other threads use the library. potsynth_set_xxx_handler(NULL)
 * restores the default handler, and potsynth_set_xxx_handler_off() silences the reports;
 * both return the previous handler.
 */
typedef void potsynth_error_handler_t(const char * reason, const char * file, int line,
                                      int potsynth_errno);

/*
 * Prototypes
 *
 * Conventions of all functions: r in the unit of the reference radius a, theta the
 * geocentric colatitude and phi the longitude in radians. Functions that return int
 * return POTSYNTH_SUCCESS or an error code POTSYNTH_Exxx; functions that return a
 * pointer return NULL on error. In both cases the error handler was called first.
 * Input arrays are copied: the caller keeps and frees its own
 */

/* error.c */

/* Set the handler of errors, or of warnings; NULL restores the default handler, which
 * prints to stderr and does not abort, and _off silences the reports. Each returns the
 * previous handler */
POTSYNTH_API potsynth_error_handler_t * potsynth_set_error_handler(potsynth_error_handler_t * new_handler);
POTSYNTH_API potsynth_error_handler_t * potsynth_set_error_handler_off(void);
POTSYNTH_API potsynth_error_handler_t * potsynth_set_warning_handler(potsynth_error_handler_t * new_handler);
POTSYNTH_API potsynth_error_handler_t * potsynth_set_warning_handler_off(void);

/* Text of an error code (a static string) */
POTSYNTH_API const char * potsynth_strerror(const int potsynth_errno);

/* Version "major.minor.patch" of the library (a static string) and the layout of its
 * public structs, to compare with POTSYNTH_VERSION_xxx and POTSYNTH_ABI of the headers a
 * program was compiled with */
POTSYNTH_API const char * potsynth_version(void);
POTSYNTH_API int potsynth_abi(void);

/* setup.c */

/* The parameters with their defaults, and the reserved fields zero: start from these */
POTSYNTH_API potsynth_parameters potsynth_default_parameters(void);

/* Length of a coefficient vector of degrees lmin..lmax and orders up to mmax, which is
 * indexed by potsynth_idx() */
POTSYNTH_API size_t potsynth_nlm(const size_t lmin, const size_t lmax, const size_t mmax);

/* Set up a model of nfunc functionals of one coefficient set (4-pi normalized, length
 * potsynth_nlm()). rmin, rmax: radial range of the evaluation points, required by the
 * fast method (choose it tight: a narrower shell needs fewer radial functions); with
 * 0, 0 the direct method is used. params NULL: the defaults. Free with potsynth_free() */
POTSYNTH_API potsynth_workspace * potsynth_alloc(const size_t lmin, const size_t lmax, const size_t mmax,
                                                 const double * coef, const double a,
                                                 const double rmin, const double rmax,
                                                 const size_t nfunc, const potsynth_functional * func,
                                                 const potsynth_parameters * params);

/* As potsynth_alloc(), with nset coefficient sets (set s at coef + s * potsynth_nlm())
 * and outputs that are sums of terms of the sets, all on one grid. radial: radial
 * functions of the caller in place of the powers of a/r, or NULL */
POTSYNTH_API potsynth_workspace * potsynth_alloc_sets(const size_t lmin, const size_t lmax, const size_t mmax,
                                                      const size_t nset, const double * coef,
                                                      const double a, const double rmin, const double rmax,
                                                      const potsynth_radial * radial,
                                                      const size_t nout, const potsynth_output * out,
                                                      const potsynth_parameters * params);

/* Free a model (NULL is ignored). Its evaluation workspaces cannot be used afterwards */
POTSYNTH_API void potsynth_free(potsynth_workspace * w);

/* What the set-up chose (method, window, rank, grid size) and its accuracy */
POTSYNTH_API int potsynth_get_info(potsynth_info * info, const potsynth_workspace * w);

/* io.c: files of models of the fast method */

/* Write a model of the fast method to a file, in the binary format of the machine;
 * radial functions of the caller are not stored. POTSYNTH_EFILE if the file cannot be
 * written (no partial file is left) */
POTSYNTH_API int potsynth_write(const char * filename, const potsynth_workspace * w);

/* Read a model in place of its set-up. radial: the radial functions, if the model was
 * set up with any (they are not in the file), or NULL. nthreads: OpenMP threads of its
 * evaluation, 0 = all available. potsynth_get_info() gives the errors and the status of
 * the set-up that was written; its warning is not repeated. Free with potsynth_free() */
POTSYNTH_API potsynth_workspace * potsynth_read(const char * filename, const potsynth_radial * radial,
                                                const int nthreads);

/* frame.c: other frames, in place, for arrays in the layout of potsynth_eval() */

/* A vector V[k*n + i], k = 0..2: (r, theta, phi) to North-East-Center, (-V_theta,
 * V_phi, -V_r) */
POTSYNTH_API void potsynth_vector_rtp2nec(const size_t n, double * V);

/* A symmetric tensor T[k*n + i], k = 0..5: (rr, rt, rp, tt, tp, pp) to North-East-Center
 * (NN, NE, NC, EE, EC, CC), or to Earth-fixed Cartesian (xx, xy, xz, yy, yz, zz) */
POTSYNTH_API void potsynth_tensor_rtp2nec(const size_t n, double * T);
POTSYNTH_API void potsynth_tensor_rtp2xyz(const size_t n, const double * theta, const double * phi, double * T);

/* util.c */

/* 1 if the processor and the operating system support AVX2 and FMA (the Python package
 * chooses its build of the library with it), else 0 */
POTSYNTH_API int potsynth_cpu_avx2_fma(void);

/* eval.c */

/* Scratch space for the evaluation of a model. chunk: points sorted and evaluated
 * together by the fast method, 0 = the default (it does not limit the points of a
 * call). Each thread that evaluates the model at the same time needs its own. Free with
 * potsynth_eval_free() (NULL is ignored) */
POTSYNTH_API potsynth_eval_workspace * potsynth_eval_alloc(const size_t chunk, const potsynth_workspace * w);
POTSYNTH_API void potsynth_eval_free(potsynth_eval_workspace * ew);

/* OpenMP threads of the calls with this workspace; 0 = those of the model */
POTSYNTH_API int potsynth_eval_set_threads(potsynth_eval_workspace * ew, const int nthreads);

/* Evaluate all nout outputs of the model at n points; out has n * nout values (nout of
 * potsynth_get_info(), or of the front-end). potsynth_eval(): output by output,
 * out[k*n + i]; potsynth_eval_rows(): point by point, out[i*nout + k]. r may be NULL
 * for a model without radial dependence.
 *
 * All points are checked before anything is written: POTSYNTH_EDOM, with the first
 * such point in the message, if theta is outside [0, pi] or the colatitude range of the
 * model, r <= 0, or (fast method) r is outside [rmin, rmax]; the whole call then
 * fails. The outputs of a point with a NaN or infinite coordinate are NaN (no error).
 * POTSYNTH_ENOMEM, also before anything is written, if the sort arrays of the fast
 * method cannot be allocated: they are allocated by the first call with that many
 * points, about 10 bytes for each point of a chunk */
POTSYNTH_API int potsynth_eval(const size_t n, const double * r, const double * theta, const double * phi,
                               double * out, potsynth_eval_workspace * ew);
POTSYNTH_API int potsynth_eval_rows(const size_t n, const double * r, const double * theta, const double * phi,
                                    double * out, potsynth_eval_workspace * ew);

#ifdef __cplusplus
}
#endif

#endif /* INCLUDED_potsynth_h */
