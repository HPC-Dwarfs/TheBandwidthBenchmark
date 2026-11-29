/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include <stdio.h>
#include <stdlib.h>

#include "allocate.h"
#include "constants.h"
#include "kernels.h"
#include "timing.h"

// Throughput mode: every thread runs the kernel on its own private copy of
// all arrays (al, bl, cl, dl), so the total working set is numThreads times
// the per-thread size and no data is shared between threads. The kernels
// have the same semantics as in the ws and seq modes (update, daxpy and
// sdaxpy work in place). The private arrays are first touched before the
// timer starts, so neither page faults nor initialization are measured.
#define TP_ALLOC_INIT                                                                    \
  TBB_FLOAT *al = (TBB_FLOAT *)allocate(ARRAY_ALIGNMENT, N * sizeof(TBB_FLOAT));         \
  TBB_FLOAT *bl = (TBB_FLOAT *)allocate(ARRAY_ALIGNMENT, N * sizeof(TBB_FLOAT));         \
  TBB_FLOAT *cl = (TBB_FLOAT *)allocate(ARRAY_ALIGNMENT, N * sizeof(TBB_FLOAT));         \
  TBB_FLOAT *dl = (TBB_FLOAT *)allocate(ARRAY_ALIGNMENT, N * sizeof(TBB_FLOAT));         \
  for (size_t i = 0; i < N; i++) {                                                       \
    al[i] = INIT_A;                                                                      \
    bl[i] = INIT_B;                                                                      \
    cl[i] = INIT_C;                                                                      \
    dl[i] = INIT_D;                                                                      \
  }                                                                                      \
  _Pragma("omp barrier")

#define TP_FREE                                                                          \
  free(al);                                                                              \
  free(bl);                                                                              \
  free(cl);                                                                              \
  free(dl);

#define HARNESS(kernel)                                                                  \
  double S = 0.0;                                                                        \
  double E = 0.0;                                                                        \
  _Pragma("omp parallel")                                                                \
  {                                                                                      \
    TP_ALLOC_INIT                                                                        \
    _Pragma("omp single") S = getTimeStamp();                                            \
    for (size_t j = 0; j < iter; j++) {                                                  \
      _Pragma("omp simd") for (size_t i = 0; i < N; i++)                                 \
      {                                                                                  \
        kernel;                                                                          \
      }                                                                                  \
      if (al[N - 1] < 0.0) {                                                             \
        printf("Ai = %f\n", al[N - 1]);                                                  \
      }                                                                                  \
    }                                                                                    \
    _Pragma("omp barrier") _Pragma("omp single") E = getTimeStamp();                     \
    TP_FREE                                                                              \
  }                                                                                      \
  return E - S;

double initTp(const TBB_FLOAT scalar, const size_t N, const size_t iter)
{
  HARNESS(al[i] = scalar)
}

double updateTp(const TBB_FLOAT scalar, const size_t N, const size_t iter)
{
  HARNESS(al[i] = al[i] * scalar)
}

double copyTp(const size_t N, const size_t iter)
{
  HARNESS(al[i] = bl[i])
}

double triadTp(const TBB_FLOAT scalar, const size_t N, const size_t iter)
{
  HARNESS(al[i] = bl[i] + scalar * cl[i])
}

double striadTp(const size_t N, const size_t iter)
{
  HARNESS(al[i] = bl[i] + dl[i] * cl[i])
}

double daxpyTp(const TBB_FLOAT scalar, const size_t N, const size_t iter)
{
  HARNESS(al[i] = al[i] + scalar * bl[i])
}

double sdaxpyTp(const size_t N, const size_t iter)
{
  HARNESS(al[i] = al[i] + bl[i] * cl[i])
}

double sumTp(const size_t N, const size_t iter)
{
  double S = 0.0;
  double E = 0.0;

  _Pragma("omp parallel")
  {
    TP_ALLOC_INIT
    TBB_FLOAT sum = 0.0;

    _Pragma("omp single") S = getTimeStamp();
    for (size_t j = 0; j < iter; j++) {
      _Pragma("omp simd reduction(+ : sum)") for (size_t i = 0; i < N; i++)
      {
        sum += al[i];
      }
      /* make the compiler think this makes actually sense */
      al[N / 2] += sum;
    }
    _Pragma("omp barrier") _Pragma("omp single") E = getTimeStamp();
    TP_FREE
  }

  return E - S;
}
