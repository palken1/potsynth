/*
 * potsynth_internal.h
 *
 * Internal definitions shared by the library source files
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#ifndef INCLUDED_potsynth_internal_h
#define INCLUDED_potsynth_internal_h

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "potsynth.h"

#ifndef M_PI
#define M_PI   3.14159265358979323846264338327950288
#endif
#ifndef M_LN2
#define M_LN2  0.69314718055994530941723212145817657
#endif

/* The target has a fused multiply-add instruction: fma() is then one instruction, and the
 * compiler may contract a*b + c (-ffp-contract=fast, /fp:contract). One rule for all files:
 * FP_FAST_FMA alone is not enough, since clang with glibc and macOS do not define it, and
 * MSVC defines none of the first four macros but uses the instruction with /arch:AVX2 */
#if defined(FP_FAST_FMA) || defined(__FP_FAST_FMA) || defined(__FMA__) || defined(__ARM_FEATURE_FMA) || \
    (defined(_MSC_VER) && defined(__AVX2__))
#define POTSYNTH_HAVE_FMA            1
#endif

/* GCC/Clang vector extensions for the hot kernels; POTSYNTH_NO_VECEXT forces the
 * portable scalar code (used by other compilers, and tested). On x86 the 4-wide
 * double vectors need AVX: without it they are emulated with SSE2 and passed
 * through memory, about 10x slower than AVX and 2-5x slower than the scalar code */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(POTSYNTH_NO_VECEXT) && \
    (defined(__AVX__) || !(defined(__x86_64__) || defined(__i386__)))
#define POTSYNTH_HAVE_VECEXT         1
#endif

#ifdef POTSYNTH_HAVE_VECEXT
/* 4 doubles, the vector of the vector kernels; aligned(8) permits unaligned access */
typedef double potsynth_v4 __attribute__((vector_size(32), aligned(8)));
#endif

/* request the memory at p for reading (rw = 0) or writing (rw = 1), ahead of its use */
#if defined(__GNUC__) || defined(__clang__)
#define POTSYNTH_PREFETCH(p, rw)     __builtin_prefetch((p), (rw))
#else
#define POTSYNTH_PREFETCH(p, rw)     ((void) 0)
#endif

#define POTSYNTH_NB                  8      /* nodes/points per vectorized block (one cache line of doubles) */
#define POTSYNTH_LAYER_ALIGN          4      /* grid functional dimension padded to a multiple of this */
#define POTSYNTH_ALIGN               64     /* memory alignment in bytes */
#define POTSYNTH_ALF_EXPMAX          960    /* scaled ALF columns stay below 2^EXPMAX */
#define POTSYNTH_ALF_SCALEMAX        1000   /* largest power-of-2 column scaling (bounds the degree) */
#define POTSYNTH_PAR_MIN             4096   /* points below which validation and sort keys run serially */

/* colatitudes up to this far outside [0, pi] (or the colatitude range of a model) are
 * accepted, e.g. pi rounded to single precision (8.7e-8 above pi); both methods give
 * the smooth continuation of the field across the pole there */
#define POTSYNTH_THETA_TOL           1.0e-6

#define POTSYNTH_WMAX                16     /* largest window width in the calibration tables */
#define POTSYNTH_WMAX_GIVEN          32     /* largest window width the caller may give */
#define POTSYNTH_SIGMA_MAX           64.0   /* largest oversampling factor the caller may give */
#define POTSYNTH_AUTO_LMIN           24     /* METHOD_AUTO uses the fast method for lmax >= this */

/* report an error through the error handler and return */
#define POTSYNTH_ERROR(reason, potsynth_errno) \
  do { potsynth_error(reason, __FILE__, __LINE__, potsynth_errno); return potsynth_errno; } while (0)

#define POTSYNTH_ERROR_NULL(reason, potsynth_errno) \
  do { potsynth_error(reason, __FILE__, __LINE__, potsynth_errno); return NULL; } while (0)

/*
 * 4-pi fully normalized ALFs, M-major storage: idx(l,m) = m(2L+1-m)/2 + l
 *
 * For m = 0 the column recursion produces P(l,0) and dP(l,0)/dtheta. For m >= 1
 * it produces the scaled, pole-safe polynomials in cos(theta)
 *
 * Q(l,m) = 2^-scale[m] P(l,m) / sin^m(theta)
 * E(l,m) = 2^-scale[m] (dP(l,m)/dtheta) / sin^(m-1)(theta)
 *
 * so that P = Q s^m 2^scale[m], P/sin = Q s^(m-1) 2^scale[m] and
 * dP/dtheta = E s^(m-1) 2^scale[m]. scale[m] >= 0 is the smallest power of 2
 * keeping |Q|, |E| < 2^POTSYNTH_ALF_EXPMAX, derived from the analytic maximum of
 * P/sin^m (at the poles).
 */
typedef struct
{
  size_t lmax;          /* maximum SH degree */
  double * ab;          /* a(l,m), b(l,m) interleaved, ab[2*idx(l,m)], ab[2*idx(l,m)+1] */
  double * cl;          /* P(m+1,m) = cl[m] x P(m,m), length lmax+1 */
  double * qmm;         /* scaled Q(m,m), length lmax+1; qmm[0] = 1 */
  int * scale;          /* column scaling exponents, length lmax+1 */
} potsynth_alf_workspace;

/* radial basis: u^(l+rpow_c) ~ sum_i beta[c][i][l] b_i(u), u = uc + ud t, t in [-1,1] */
typedef struct
{
  double uc;            /* center of u interval */
  double ud;            /* half width of u interval */
  size_t rho;           /* number of radial functions */
  size_t ncheb;         /* Chebyshev terms per radial function */
  double * basis;       /* Chebyshev coefficients, basis[i*ncheb + k] */
  double * beta;        /* expansion coefficients, beta[(c*rho + i)*(lmax+1) + l] */
  double err;           /* bound of the radial error relative to the size of each component
                           (radial_bounds(), radial_select()); above the tolerance if the
                           tolerance could not be reached; -1 if not known */
} potsynth_radial_workspace;

/* scaled columns of the Legendre recursion (potsynth_alf_column()) */
#define POTSYNTH_COL_Q               0 /* Q(l,m) = Pbar / sin^m */
#define POTSYNTH_COL_E               1 /* E(l,m) = (dPbar/dtheta) / sin^(m-1); dPbar/dtheta for m = 0 */
#define POTSYNTH_COL_G               2 /* G(l,m) = -dQ/dx, x = cos(theta) */

/* one term of a theta operator: a column times x^xpow sin^(m - sdef)(theta), and a
 * factor depending on l and m (potsynth_op_factor()). The sum over l is formed with the
 * column, and the powers are applied to it at the nodes or points */
typedef struct
{
  int col;              /* POTSYNTH_COL_xxx */
  int sdef;             /* 0, 1 or 2; a term with 2 is zero for m < 2, and for m = 0 no
                           power of sin(theta) is applied */
  int xpow;             /* 0 or 1 */
} potsynth_opterm;

/* a theta operator (POTSYNTH_THETA_xxx): all that the library knows of it, in one table
 * (ops.c), besides the factors of its terms (potsynth_op_factor()) and its mean square
 * (potsynth_op_msq()) */
typedef struct
{
  size_t nterm;             /* number of terms */
  potsynth_opterm term[3];  /* terms */
  int family;               /* field family: 0 scalar, 1 horizontal vector, 2 horizontal tensor, */
  int dphi;                 /* to which it belongs with this number of phi derivatives */
  int even;                 /* sign under theta -> 2 pi - theta: 1: (-1)^m (as P), 0: (-1)^(m-1) */
  int swap;                 /* under theta -> pi - theta, with E, O the sums over l - m even, odd:
                               0: E - O (as P), 1: O - E (as dP/dtheta) */
  int m0;                   /* 1 if defined for m = 0; 0: zero there */
} potsynth_op;

struct potsynth_workspace
{
  size_t lmin;          /* minimum SH degree */
  size_t lmax;          /* maximum SH degree */
  size_t mmax;          /* maximum SH order */
  double a;             /* reference radius */
  double rmin;          /* minimum radius of evaluation points (fast method) */
  double rmax;          /* maximum radius of evaluation points (fast method) */
  double th_lo;         /* smallest colatitude of evaluation points (fast method) */
  double th_hi;         /* largest colatitude of evaluation points (fast method) */
  size_t nfunc;         /* number of functionals */
  potsynth_parameters params;
  int method;           /* method selected (POTSYNTH_METHOD_FAST or _DIRECT) */
  int nthreads;         /* number of threads */

  /* functionals: functional c is the sum of its parts pbase[c] .. pbase[c+1]-1, each one
   * theta and phi operator applied to one coefficient set (potsynth_alloc(): one
   * part per functional, set 0) */
  int * rpow;           /* radial power offsets, length nfunc */
  int * ccomp;          /* component label of each functional, > 0, or 0 (chosen here); length nfunc */
  double * cwt;         /* weight of each functional in its component, or 0 (chosen here); length nfunc */
  size_t ncomp;         /* number of irreducible components (potsynth_components()) */
  size_t npart;         /* number of parts */
  size_t * pbase;       /* first part of each functional, length nfunc+1 */
  size_t * pset;        /* coefficient set of each part, length npart */
  int * ptheta;         /* theta operator of each part, length npart */
  int * pdphi;          /* phi derivatives of each part, length npart */
  double * prfac;       /* per-degree factors of each part (with its constant factor),
                           prfac[p*(lmax+1) + l] */
  /* operator terms (potsynth_op_nterm() per part), functional-major, then part, then
   * term: one table for both methods, which expand each term over radial functions
   * (fast) or coefficient sets of radial functions of the caller (direct) */
  size_t nop;           /* number of operator terms */
  size_t * obase;       /* first operator term of each functional, length nfunc+1 */
  size_t * ofunc;       /* functional of each operator term, length nop */
  size_t * opart;       /* part of each operator term */
  size_t * osub;        /* term number within the operator of its part */
  const potsynth_opterm ** oterm; /* each operator term: its column and powers of x and sin(theta) */

  /* outputs: linear combinations of the functionals at each point (front-ends) */
  size_t nout;          /* outputs per point (= nfunc without a map) */
  double * omap;        /* output k = sum_c omap[k*nfunc + c] functional c, or NULL (outputs = functionals) */

  /* coefficients of each set, 4-pi normalized, M-major: C[set*nalf + idx(l,m)],
   * S[set*nalf + idx(l,m)] */
  size_t nset;          /* number of coefficient sets */
  size_t nalf;          /* coefficients per set, (lmax+1)(lmax+2)/2 */
  double * C;
  double * S;

  potsynth_alf_workspace * alf_workspace_p;

  /* radial functions of the caller (potsynth_radial), in place of the powers of a/r:
   * part p then has the coefficient set pset[p] + i for radial function i */
  size_t nrad;          /* number of radial functions of the caller, or 0: powers of a/r */
  potsynth_radial_fn * rfn; /* the functions, or NULL: one function, 1 for all r */
  void * rfn_params;    /* parameters of rfn */

  /* fast method */
  int w;                /* window width */
  double check_err;     /* worst error of the window check after set-up; -1: not checked */
  double sigma;         /* oversampling factor */
  double beta;          /* window shape parameter */
  double half;          /* w / 2 */
  size_t nf1;           /* fine grid size in theta (doubled sphere) */
  size_t nf2;           /* fine grid size in phi */
  double h1;            /* grid spacing in theta */
  double h2;            /* grid spacing in phi */
  double inv_h1;        /* 1 / h1 */
  double inv_h2;        /* 1 / h2 */
  long row_lo;          /* first stored grid row */
  long row_hi;          /* last stored grid row */
  long col_lo;          /* first stored grid column (periodic padding) */
  long col_hi;          /* last stored grid column */
  size_t nrows;         /* number of stored rows */
  size_t ncols;         /* number of stored columns */
  size_t nlay;           /* number of grid functionals, nfunc * rho */
  size_t nlayp;          /* nlay padded to POTSYNTH_LAYER_ALIGN */
  double * grid;        /* grid[((row - row_lo)*ncols + (col - col_lo))*nlayp + q] */
  potsynth_radial_workspace * radial_workspace_p;

  /* direct method: each functional is a sum of terms, each the sum over l of one
   * scaled column (Q, E or G) with a weight row, times a power of sin(theta) */
  size_t dnterm;        /* number of terms of the direct method (operator terms x sets of a radial function) */
  int * tcol;           /* column of each term (POTSYNTH_COL_xxx), length dnterm */
  const potsynth_opterm ** tterm; /* each term (powers of x and sin(theta) applied after the sum), length dnterm */
  size_t * tfunc;       /* functional of each term, length dnterm */
  double * dW;          /* weight rows (A, B per term) of order m at dW + doff[m],
                           rows of length lmax-m+1 */
  size_t * doff;        /* offsets into dW, length lmax+1 */
};


struct potsynth_eval_workspace
{
  const potsynth_workspace * w;
  size_t chunk;         /* points per chunk */
  int nthreads;         /* number of threads */

  /* fast method: sort arrays, allocated when a call needs them */
  uint32_t * key;       /* sort key of each point of a chunk, length ncap */
  uint32_t * order;     /* sorted point order, length ncap */
  uint32_t * hist;      /* counters of the sort bins, one row per thread, length hcap */
  size_t ncap;          /* points the sort arrays hold */
  size_t hcap;          /* counters allocated */

  int nalloc;           /* threads the scratch space is allocated for (>= nthreads) */
  double * tscratch;    /* per-thread scratch space, nalloc * tstride */
  size_t tstride;       /* doubles of scratch per thread */
  double * rscratch;    /* radial functions of the caller at a point (validation), length nrad, or NULL */
  double * oscratch;    /* functional values of a point for the output map, one row of whole cache
                           lines per thread (nalloc rows), or NULL */
};

/* the values of grid node (row, col) of the fast method: nlayp layers */
static inline const double *
potsynth_grid_node(const potsynth_workspace * w, const long row, const long col)
{
  return w->grid + ((size_t) (row - w->row_lo) * w->ncols + (size_t) (col - w->col_lo)) * w->nlayp;
}

/* exponential of semicircle window phi(z) = exp(beta (sqrt(1 - z^2) - 1)) */
static inline double
potsynth_window(const double z, const double beta)
{
  const double t = 1.0 - z * z;
  return (t > 0.0) ? exp(beta * (sqrt(t) - 1.0)) : 0.0;
}

/* index of (l,m) in M-major ALF arrays */
static inline size_t
potsynth_alf_idx(const size_t l, const size_t m, const size_t lmax)
{
  return ((m * (2 * lmax + 1 - m)) >> 1) + l;
}

/*
 * grid layer of functional c and radial function i of rho. Powers of a/r: the
 * radial functions of a functional are next to each other. Radial functions of the
 * caller: the functionals of a radial function are next to each other, so that the
 * window sum of a point covers only the layers of the functions that are
 * nonzero there
 */
static inline size_t
potsynth_layer(const potsynth_workspace * w, const size_t c, const size_t i, const size_t rho)
{
  return (w->nrad > 0) ? i * w->nfunc + c : c * rho + i;
}

/* number of coefficient sets of a part: one for each radial function of the caller */
static inline size_t
potsynth_nsetr(const potsynth_workspace * w)
{
  return (w->nrad > 0) ? w->nrad : 1;
}

/* coefficient set of part p for radial function i */
static inline size_t
potsynth_part_set(const potsynth_workspace * w, const size_t p, const size_t i)
{
  return w->pset[p] + ((w->nrad > 0) ? i : 0);
}

/* shape parameter of the window of width w for oversampling sigma */
static inline double
potsynth_window_beta(const int w, const double sigma)
{
  return M_PI * (1.0 - 1.0 / (2.0 * sigma)) * w;
}

/*
 * Prototypes
 */

/* alf.c */
potsynth_alf_workspace * potsynth_alf_alloc(const size_t lmax);
void potsynth_alf_free(potsynth_alf_workspace * w);
/*
 * One step in degree of the column recursions (alf.c, direct.c), from the values of the
 * two degrees before. a and b are the factors of the degree, x = cos(theta), and t =
 * sin(theta) for m = 0, sin^2(theta) for m > 0. The arguments are doubles or vectors of
 * doubles:
 *
 * Q(l,m) = a x Q(l-1,m) + b Q(l-2,m)
 * E(l,m) = a (x E(l-1,m) - t Q(l-1,m)) + b E(l-2,m)
 * G(l,m) = a (x G(l-1,m) - Q(l-1,m)) + b G(l-2,m),  G = -dQ/dx
 */
#define POTSYNTH_ALF_Q(a, b, x, q1, q2)          ((a) * (x) * (q1) + (b) * (q2))
#define POTSYNTH_ALF_E(a, b, x, t, e1, q1, e2)   ((a) * ((x) * (e1) - (t) * (q1)) + (b) * (e2))
#define POTSYNTH_ALF_G(a, b, x, g1, q1, g2)      ((a) * ((x) * (g1) - (q1)) + (b) * (g2))

void potsynth_alf_column(const size_t m, const double * x, const double * s,
                         double * Q, double * E, double * G, const potsynth_alf_workspace * w);
void potsynth_alf_accum(const size_t nblk, const size_t nn, const size_t npair, const double * W,
                        const size_t ldw, const int * src, const size_t * n0,
                        const double * Q, const double * E, const double * G, const size_t bs,
                        double * acc);

/* check.c */
double potsynth_fast_check(potsynth_workspace * w);

/* components.c */
int potsynth_func_family(const potsynth_workspace * w, const size_t c);
double potsynth_func_weight(const potsynth_workspace * w, const size_t c);
size_t potsynth_components(const potsynth_workspace * w, size_t * grp);
int potsynth_radial_weights(const potsynth_workspace * w, const int normalize, double * wn);
double potsynth_radial_tol(const potsynth_parameters * params);

/* direct.c */
int potsynth_direct_init(potsynth_workspace * w);
void potsynth_direct_free(potsynth_workspace * w);
size_t potsynth_direct_scratch_size(const potsynth_workspace * w);
int potsynth_direct_block(const size_t nb, const double * r, const double * theta, const double * phi,
                          const size_t ldo, double * out, double * scratch, const potsynth_workspace * w);

/* error.c */
void potsynth_error(const char * reason, const char * file, int line, int potsynth_errno);
void potsynth_warning(const char * reason, const char * file, int line, int potsynth_errno);

/* fast.c */
int potsynth_fast_init(potsynth_workspace * w);

/* ops.c */
const potsynth_op * potsynth_op_info(const int op);
size_t potsynth_op_nterm(const int op);
double potsynth_op_factor(const int op, const size_t sub, const size_t l, const size_t m);
double potsynth_op_msq(const int op, const int dphi, const size_t l, const size_t m);
int potsynth_op_family(const int op, const int dphi);
int potsynth_op_table(potsynth_workspace * w);
size_t potsynth_term_weights(const potsynth_workspace * w, const size_t p, const size_t sub, const size_t set,
                             const size_t m, const double * beta, double * wa, double * wb);
size_t potsynth_term_factors(const potsynth_workspace * w, const size_t p, const size_t sub,
                             const size_t m, const double * beta, double * f);

/* radial.c */
potsynth_radial_workspace * potsynth_radial_alloc(const double u0, const double u1,
                                                  const size_t lmin, const size_t lmax,
                                                  const size_t nfunc, const int * rpow,
                                                  const double * wn, const double tol);
potsynth_radial_workspace * potsynth_radial_alloc_caller(const size_t nrad, const size_t lmax,
                                                         const size_t nfunc);
void potsynth_radial_free(potsynth_radial_workspace * w);

/* setup.c */
potsynth_workspace * potsynth_alloc_setp(const size_t lmin, const size_t lmax, const size_t mmax,
                                         const size_t nset, const double * const * sets,
                                         const double a, const double rmin, const double rmax,
                                         const potsynth_radial * radial,
                                         const size_t nout, const potsynth_output * out,
                                         const potsynth_parameters * params);

int potsynth_radial_eval(const potsynth_workspace * w, const double r, size_t * first, size_t * n, double * f);
int potsynth_set_outputs(potsynth_workspace * w, const size_t nout, const double * map);

/* tensor.c */
void potsynth_tensor_functionals(const size_t lmax, const double f, potsynth_functional * func, double * rfac);
void potsynth_shear_functionals(const size_t lmax, const double f, potsynth_functional * func, double * rfac);
size_t potsynth_tensor_nout(const int tensor, const int shear);
size_t potsynth_tensor_add(const size_t lmax, const double f, const int tensor, const int shear,
                           potsynth_functional * func, double * rfac);
int potsynth_tensor_outputs(potsynth_workspace * w, const int tensor, const int shear);

/* text.c */
int potsynth_read_line(FILE * fp, char * line, const size_t size, const char comment, size_t * lineno);
const char * potsynth_token(const char * p, char * tok, const size_t size);
int potsynth_parse_long(const char * tok, long * v);
int potsynth_parse_double(const char * tok, double * x);
int potsynth_message(char * msg, const size_t size, const int code, const char * fmt, ...);

/* util.c */
void * potsynth_aligned_alloc(const size_t nbytes);
void * potsynth_aligned_calloc(const size_t nbytes);
void potsynth_aligned_free(void * ptr);
size_t potsynth_next_smooth(const size_t n, const size_t mult);
int potsynth_max_threads(const int requested);
void potsynth_pow_scaled(const double s, const size_t k, double * mant, int * expo);
void potsynth_sincos_m(const size_t m, const double phi, double * c, double * s);

/* window.c */
int potsynth_window_choose(const double eps, const double sigma);
int potsynth_window_choose_shell(const double eps, const double sigma, const size_t L, const size_t nf,
                                 const size_t lmin, const size_t nfunc, const int * rpow, const double * wn,
                                 const double u0, const double u1);
void potsynth_gauss_legendre(const size_t n, double * x, double * w);
int potsynth_window_ft(const size_t nk, const int w, const double beta, const double h, double * out);

#endif /* INCLUDED_potsynth_internal_h */
