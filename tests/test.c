/*
 * test.c
 *
 * potsynth test suite. The test is compiled from the library sources so that
 * internal components can be tested directly (white-box), as well as the
 * public interface:
 *
 * test_util.c    - scaled powers, cos/sin(m phi), FFT lengths
 * test_quad.c    - Gauss-Legendre quadrature, window transform, window width
 * test_fft.c     - FFT conventions relied on by the set-up (potsynth_fft.h)
 * test_dd.c      - double-double arithmetic of the radial set-up
 * test_svd.c     - triangular factor and Jacobi method of the radial basis
 * test_radial.c  - radial basis
 * test_rule.c    - choice of the rank and the window width, status of a set-up that does not reach eps
 * test_alf.c     - Legendre columns, accumulation kernel, column scaling
 * test_alf_gsl.c - Legendre columns against GSL (if HAVE_GSL)
 * test_shc.c     - SHC file reader
 * test_ref.c     - magnetic field against extended precision reference values
 * test_eval.c    - fast method against direct method
 * test_high.c    - both methods at degree 2190 and POTSYNTH_LMAX against a closed form
 * test_radialfn.c - radial functions used by the tests below
 * test_sets.c    - models with several coefficient sets
 * test_region.c  - colatitude range of the evaluation points
 * test_vsh.c     - vector spherical harmonic front-end
 * test_io.c      - model files
 * test_robust.c  - parameter checks, damaged files, failing radial functions, achieved errors
 * test_grav.c   - gfc reader and gravity front-end
 * test_hess.c    - gradient tensor (second-derivative operators)
 * test_tensor.c  - gradient tensors of the front-ends, frame conversions
 * test_geodesy.c - ellipsoids, normal field, geodetic coordinates
 * test_api.c     - API contract (NaN inputs, domain errors, reproducibility)
 * test_threads.c - one workspace evaluated concurrently from several threads
 *
 * Copyright (C) 2026 Patrick Alken and Johnathan Burchill, BSD 3-Clause License
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <locale.h>

#ifdef HAVE_PTHREADS
#include <pthread.h>
#endif

#ifdef HAVE_GSL
#include <gsl/gsl_sf_alf.h>
#endif

#include "potsynth_internal.h"
#include "potsynth_mag.h"
#include "potsynth_grav.h"
#include "potsynth_vsh.h"
#include "potsynth_fft.h"

#include "test_common.h"

/* directory containing reference data files; normally set by CMake */
#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "data"
#endif

#include "test_util.c"
#include "test_quad.c"
#include "test_fft.c"
#include "test_dd.c"
#include "test_svd.c"
#include "test_radial.c"
#include "test_window.c"
#include "test_rule.c"
#include "test_weights.c"
#include "test_alf.c"
#include "test_alf_gsl.c"
#include "test_shc.c"
#include "test_ref.c"
#include "test_eval.c"
#include "test_high.c"
#include "test_radialfn.c"
#include "test_sets.c"
#include "test_region.c"
#include "test_vsh.c"
#include "test_io.c"
#include "test_robust.c"
#include "test_grav.c"
#include "test_hess.c"
#include "test_tensor.c"
#include "test_geodesy.c"
#include "test_api.c"
#include "test_threads.c"

int
main(void)
{
  /* errors are expected in some tests: record them instead of printing; warnings (set-ups
   * below the floor of the radial bound) are silenced, and counted where they are tested */
  potsynth_set_error_handler(test_error_handler);
  potsynth_set_warning_handler_off();

  test_util();
  test_quad();
  test_fft();
  test_dd();
  test_svd();
  test_radial();
  test_window_shell();
  test_rule();
  test_weights();
  test_alf();
  test_alf_gsl();
  test_shc();
  test_ref();
  test_eval();
  test_high();
  test_sets();
  test_region();
  test_vsh();
  test_io();
  test_robust();
  test_grav();
  test_hess();
  test_tensor();
  test_geodesy();
  test_api();
  test_threads();

  exit (ps_test_summary());
}
