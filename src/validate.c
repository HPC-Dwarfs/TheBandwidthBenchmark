/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include <stdio.h>

#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "util.h"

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

  if (ABS(aexp - asum) / asum > epsilon) {
    printf("Failed Validation on array a[]\n");
    printf("        Expected  : %f \n", aexp);
    printf("        Observed  : %f \n", asum);
  } else if (ABS(bexp - bsum) / bsum > epsilon) {
    printf("Failed Validation on array b[]\n");
    printf("        Expected  : %f \n", bexp);
    printf("        Observed  : %f \n", bsum);
  } else if (ABS(cexp - csum) / csum > epsilon) {
    printf("Failed Validation on array c[]\n");
    printf("        Expected  : %f \n", cexp);
    printf("        Observed  : %f \n", csum);
  } else if (ABS(dexp - dsum) / dsum > epsilon) {
    printf("Failed Validation on array d[]\n");
    printf("        Expected  : %f \n", dexp);
    printf("        Observed  : %f \n", dsum);
  } else {
    printf("Solution Validates\n");
  }
}
