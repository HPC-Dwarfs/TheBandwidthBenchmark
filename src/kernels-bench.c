/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include <stdio.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "util.h"

// CPU benchmark driver: fixed size worksharing run (ws) and the memory
// hierarchy sweeps over problem sizes (tp, seq).

static double runKernel(VectorsType vec, size_t N, size_t iter, int kernel);
static size_t findIter(VectorsType vec, size_t problemSize, int kernel);
static void runMemoryHierarchySweeps(VectorsType vec, size_t N);

// Run kernel once (iter inner repetitions on N elements) in sequential or
// throughput mode and return the runtime. The throughput kernels work on
// private per-thread arrays and do not use vec.
static double runKernel(
    const VectorsType vec, const size_t N, const size_t iter, const int kernel)
{
  const TBB_FLOAT scalar = INIT_SCALAR;
  TBB_FLOAT *a           = vec.a;
  TBB_FLOAT *b           = vec.b;
  TBB_FLOAT *c           = vec.c;
  TBB_FLOAT *d           = vec.d;

  switch (kernel) {
  case INIT:
    return Sequential ? initSeq(a, scalar, N, iter) : initTp(scalar, N, iter);
  case SUM:
    return Sequential ? sumSeq(a, N, iter) : sumTp(N, iter);
  case COPY:
    return Sequential ? copySeq(a, b, N, iter) : copyTp(N, iter);
  case UPDATE:
    return Sequential ? updateSeq(a, scalar, N, iter) : updateTp(scalar, N, iter);
  case TRIAD:
    return Sequential ? triadSeq(a, b, c, scalar, N, iter) : triadTp(scalar, N, iter);
  case DAXPY:
    return Sequential ? daxpySeq(a, b, scalar, N, iter) : daxpyTp(scalar, N, iter);
  case STRIAD:
    return Sequential ? striadSeq(a, b, c, d, N, iter) : striadTp(N, iter);
  case SDAXPY:
    return Sequential ? sdaxpySeq(a, b, c, N, iter) : sdaxpyTp(N, iter);
  default:
    return 0.0;
  }
}

// Find the number of inner repetitions such that one measurement of kernel
// on problemSize elements takes between minTime and targetTime seconds.
static size_t findIter(const VectorsType vec, const size_t problemSize, const int kernel)
{
  const double targetTime   = 0.3;
  const double minTime      = 0.1;
  const double fallbackTime = 0.005;
  const double safetyFactor = 0.9;
  size_t iter               = 2;

  while (1) {
    double newtime = runKernel(vec, problemSize, iter, kernel);

    if (newtime >= minTime) {
      // Acceptable, or already too slow with the minimum iteration count
      break;
    }

    if (newtime == 0.0) {
      newtime = fallbackTime;
    }
    // Too fast, increase iterations proportionally
    const double factor = targetTime / newtime;
    iter                = iter * (size_t)(factor * safetyFactor);
    if (iter < 2) {
      iter = 2;
    }
  }

  return iter;
}

static void runMemoryHierarchySweeps(VectorsType vec, const size_t N)
{
  // Timings was allocated for the -n iterations, resize it for the sweep
  freeTimer();
  Iterations = INCACHE_REPS;
  allocateTimer();

  // In throughput mode every thread allocates private arrays of problemSize
  // elements, limit the sweep so the total footprint does not exceed N.
  size_t maxSize = N;
#ifdef _OPENMP
  if (!Sequential) {
    maxSize = N / (size_t)omp_get_max_threads();
    // The throughput kernels do not use the shared arrays
    free(vec.a);
    free(vec.b);
    free(vec.c);
    free(vec.d);
    vec.a = vec.b = vec.c = vec.d = NULL;
  }
#endif

  printf("Running memory hierarchy sweeps up to %zu elements per %s\n",
      maxSize,
      Sequential ? "array" : "array and thread");
  printf("Using %zu repetitions per measurement.\n", Iterations);

  for (int kernel = 0; kernel < NUMREGIONS; kernel++) {
    size_t problemSize = STARTSIZE;
    profilerOpenFile(kernel);

    while (problemSize < maxSize) {
      const size_t iter = findIter(vec, problemSize, kernel);
      for (size_t k = 0; k < Iterations; k++) {
        Timings[kernel][k] = runKernel(vec, problemSize, iter, kernel);
      }
      profilerPrintLine(problemSize, iter, kernel);
      problemSize = (size_t)((double)problemSize * EXPANSION);
    }

    profilerCloseFile();
  }
  freeTimer();
  exit(EXIT_SUCCESS);
}

void runBenchmarks(VectorsType vec, const size_t N)
{
  if (BenchmarkType == TP || BenchmarkType == SQ) {
    runMemoryHierarchySweeps(vec, N);
  }

  const TBB_FLOAT scalar = INIT_SCALAR;
  TBB_FLOAT *a           = vec.a;
  TBB_FLOAT *b           = vec.b;
  TBB_FLOAT *c           = vec.c;
  TBB_FLOAT *d           = vec.d;
  printf("Doing %zu repetitions per kernel\n", Iterations);

  for (size_t k = 0; k < Iterations; k++) {
    PROFILE(INIT, init(b, scalar, N));
    const TBB_FLOAT tmp = a[10];
    PROFILE(SUM, sum(a, N));
    a[10] = tmp;
    PROFILE(COPY, copy(c, a, N));
    PROFILE(UPDATE, update(a, scalar, N));
    PROFILE(TRIAD, triad(a, b, c, scalar, N));
    PROFILE(DAXPY, daxpy(a, b, scalar, N));
    PROFILE(STRIAD, striad(a, b, c, d, N));
    PROFILE(SDAXPY, sdaxpy(a, b, c, N));
  }

  validateResults(vec, N, Iterations);
}
