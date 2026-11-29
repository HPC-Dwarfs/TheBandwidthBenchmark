/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include <math.h>
#include <stdio.h>

#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "util.h"

// Relative deviation check, written so that NaN fails instead of passing
static int checkArray(
    const char *name, const double expected, const double observed, const double epsilon)
{
  const double err = expected != 0.0 ? ABS(expected - observed) / ABS(expected)
                                     : ABS(observed);
  if (!(err <= epsilon)) {
    printf("Failed Validation on array %s[]\n", name);
    printf("        Expected  : %e \n", expected);
    printf("        Observed  : %e \n", observed);
    return 0;
  }
  return 1;
}

// Compare the array contents after the benchmark run against the expected
// values (only for constant initialization). On GPUs the arrays have to be
// copied to the host first.
void validateResults(const VectorsType vec, const size_t n, const size_t ITERS)
{
  if (DataInitVariant == RANDOM) {
    return;
  }

  /* reproduce initialization, using the precision of the arrays */
  TBB_FLOAT aj           = INIT_A;
  TBB_FLOAT bj           = INIT_B;
  TBB_FLOAT cj           = INIT_C;
  TBB_FLOAT dj           = INIT_D;
  const TBB_FLOAT scalar = INIT_SCALAR;

  /* now execute timing loop */
  // Kernels repeated KernelReps[] times per measurement (GPU) are reproduced
  // accordingly; idempotent kernels need no repetition.
  for (int k = 0; k < ITERS; k++) {
    bj = scalar;
    cj = aj;
    for (size_t r = 0; r < KernelReps[UPDATE]; r++) {
      aj = aj * scalar;
    }
    aj = bj + (scalar * cj);
    for (size_t r = 0; r < KernelReps[DAXPY]; r++) {
      aj = aj + (scalar * bj);
    }
    aj = bj + (cj * dj);
    for (size_t r = 0; r < KernelReps[SDAXPY]; r++) {
      aj = aj + (bj * cj);
    }
  }

  // Expected sums and observed sums are always computed in double precision
  const double aexp = (double)aj * (double)(n);
  const double bexp = (double)bj * (double)(n);
  const double cexp = (double)cj * (double)(n);
  const double dexp = (double)dj * (double)(n);

  // With many kernel repetitions (-T, -r) the values grow by a factor of about
  // 0.1 * repetitions per iteration and can exceed the floating point range.
  // The arrays then hold inf and cannot be validated.
  if (!isfinite(aexp) || !isfinite(bexp) || !isfinite(cexp) || !isfinite(dexp)) {
    printf("Skipping validation: expected values exceed the %s precision range "
           "with %zu iterations and the chosen repetitions (reduce -n, -T or -r)\n",
        PRECISION_NAME,
        ITERS);
    return;
  }

  double asum = 0.0;
  double bsum = 0.0;
  double csum = 0.0;
  double dsum = 0.0;
  TBB_FLOAT *a = vec.a;
  TBB_FLOAT *b = vec.b;
  TBB_FLOAT *c = vec.c;
  TBB_FLOAT *d = vec.d;

  for (size_t i = 0; i < n; i++) {
    asum += a[i];
    bsum += b[i];
    csum += c[i];
    dsum += d[i];
  }

#ifdef VERBOSE
  printf("Results Comparison: \n");
  printf("        Expected  : %f %f %f \n", aexp, bexp, cexp);
  printf("        Observed  : %f %f %f \n", asum, bsum, csum);
#endif

  // Single precision results may differ in the last bits between host and
  // device (e.g. fused multiply-add), hence the relaxed bound.
#if PRECISION == 1
  double epsilon = CHECK_MAX_EPSILON_SP;
#else
  double epsilon = CHECK_MAX_EPSILON;
#endif

  if (checkArray("a", aexp, asum, epsilon) && checkArray("b", bexp, bsum, epsilon) &&
      checkArray("c", cexp, csum, epsilon) && checkArray("d", dexp, dsum, epsilon)) {
    printf("Solution Validates\n");
  }
}
