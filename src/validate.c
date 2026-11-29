/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "util.h"

int isFiniteValue(const double x)
{
  uint64_t bits;
  memcpy(&bits, &x, sizeof(bits));
  return ((bits >> 52) & 0x7FF) != 0x7FF;
}

// Reproduce the benchmark sequence on scalars to obtain the value every
// element of a, b, c, d must hold after iter iterations (constant
// initialization only). Kernels repeated KernelReps[] times per measurement
// (GPU -T/-r) are reproduced accordingly; idempotent kernels need no
// repetition. Also returns the relative tolerance for the element check,
// which grows with the length of the dependent operation chain because
// rounding (e.g. fused multiply-add on the device) may differ from the host.
// Returns 0 if the expected values exceed the floating point range.
int validationExpected(const size_t iter, TBB_FLOAT expected[4], double *tolerance)
{
  TBB_FLOAT aj           = INIT_A;
  TBB_FLOAT bj           = INIT_B;
  TBB_FLOAT cj           = INIT_C;
  const TBB_FLOAT dj     = INIT_D;
  const TBB_FLOAT scalar = INIT_SCALAR;

  for (size_t k = 0; k < iter; k++) {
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

  expected[0] = aj;
  expected[1] = bj;
  expected[2] = cj;
  expected[3] = dj;

  const double ops = (double)iter * (double)(3 + KernelReps[DAXPY] + KernelReps[SDAXPY]);
#if PRECISION == 1
  *tolerance = MAX(CHECK_MAX_EPSILON_SP, 4.0 * FLT_EPSILON * ops);
#else
  *tolerance = MAX(CHECK_MAX_EPSILON, 4.0 * DBL_EPSILON * ops);
#endif

  for (int i = 0; i < 4; i++) {
    if (!isFiniteValue((double)expected[i])) {
      return 0;
    }
  }
  return 1;
}

// Check every element of x against the expected value. Returns the number of
// mismatching (or non-finite) elements and reports the first one.
size_t validateArray(const char *name,
    const TBB_FLOAT *x,
    const size_t n,
    const TBB_FLOAT expected,
    const double tolerance)
{
  const double e     = (double)expected;
  const double bound = e != 0.0 ? tolerance * fabs(e) : tolerance;
  size_t errors      = 0;
  size_t first       = n;

#pragma omp parallel for reduction(+ : errors) reduction(min : first) schedule(static)
  for (size_t i = 0; i < n; i++) {
    const double v = (double)x[i];
    if (!isFiniteValue(v) || fabs(v - e) > bound) {
      errors++;
      first = MIN(first, i);
    }
  }

  if (errors > 0) {
    printf("Failed Validation on array %s[]: %zu of %zu elements differ\n",
        name,
        errors,
        n);
    printf("        First at  : %zu\n", first);
    printf("        Expected  : %e \n", e);
    printf("        Observed  : %e \n", (double)x[first]);
  }
  return errors;
}

static void printSkipped(const size_t iter)
{
  printf("Skipping validation: expected values exceed the %s precision range "
         "with %zu iterations and the chosen repetitions (reduce -n, -T or -r)\n",
      PRECISION_NAME,
      iter);
}

// Compare the array contents after the benchmark run against the expected
// values (only for constant initialization). The arrays must be accessible
// on the host; GPU builds validate one array at a time (see kernels.cu).
void validateResults(const VectorsType vec, const size_t n, const size_t iter)
{
  if (DataInitVariant == RANDOM) {
    return;
  }

  TBB_FLOAT expected[4];
  double tolerance;
  if (!validationExpected(iter, expected, &tolerance)) {
    printSkipped(iter);
    return;
  }

  const TBB_FLOAT *arrays[4] = { vec.a, vec.b, vec.c, vec.d };
  const char *names[4]       = { "a", "b", "c", "d" };
  size_t errors              = 0;
  for (int i = 0; i < 4; i++) {
    errors += validateArray(names[i], arrays[i], n, expected[i], tolerance);
  }

  if (errors == 0) {
    printf("Solution Validates\n");
  }
}

void validationSkipped(const size_t iter)
{
  printSkipped(iter);
}
