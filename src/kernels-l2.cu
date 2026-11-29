/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include "portability.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "timing.h"
#include "util.h"
}

// L2 cache bandwidth sweep, based on the gpu-l2-cache benchmark from
// https://github.com/te42kyfo/gpu-benches. A large grid of thread blocks reads
// a buffer of blockRun distinct chunks; growing blockRun grows the working
// set from well inside the L2 cache to far beyond it.
#define L2_N_ELEMENTS 64
#define L2_BLOCK_COUNT 200000

#ifndef GPU_L2_BLOCKSIZE
#define GPU_L2_BLOCKSIZE 512
#endif

#define GPU_ERROR(ans)                                                         \
  do {                                                                         \
    gpuAssert((ans), __FILE__, __LINE__, true);                                \
  } while (0)

static inline void gpuAssert(cudaError_t code, const char *file, int line,
                             bool abort) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: \"%s\" in %s:%d\n", cudaGetErrorString(code),
            file, line);
    if (abort) {
      exit((int)code);
    }
  }
}

__global__ void l2Kernel(TBB_FLOAT *__restrict__ a,
                         const TBB_FLOAT *__restrict__ b, const int blockRun) {
  TBB_FLOAT localSum = (TBB_FLOAT)0;

  for (int i = 0; i < L2_N_ELEMENTS / 2; i++) {
    const size_t idx = ((size_t)blockDim.x * blockRun * i +
                        (size_t)(blockIdx.x % blockRun) * blockDim.x) *
                           2 +
                       threadIdx.x;
    localSum += b[idx] * b[idx + blockDim.x];
  }

  localSum *= (TBB_FLOAT)1.3;
  // Never true, keeps the computation alive
  if (threadIdx.x > 1233 || localSum == (TBB_FLOAT)23.12) {
    a[threadIdx.x] += localSum;
  }
}

extern "C" {

static double gpuSweepL2Kernel(TBB_FLOAT *a, const TBB_FLOAT *b,
                               const int blockRun) {
  GPU_ERROR(cudaDeviceSynchronize());
  const double start = getTimeStamp();

  l2Kernel<<<L2_BLOCK_COUNT, GPU_L2_BLOCKSIZE>>>(a, b, blockRun);
  GPU_ERROR(cudaGetLastError());
  GPU_ERROR(cudaDeviceSynchronize());

  return getTimeStamp() - start;
}

void runGPUL2Sweep(VectorsType vec) {
  gpuProfilerOpenFile(GPU_REGION_L2, "L2");

  for (int blockRun = 3; blockRun < 10000;
       blockRun += (int)fmax(1.0, blockRun * 0.1)) {

    const size_t bufferCount =
        (size_t)blockRun * GPU_L2_BLOCKSIZE * L2_N_ELEMENTS;
    reinitSweepBuffers(&vec.a, GPU_L2_BLOCKSIZE, &vec.b, bufferCount);

    for (size_t k = 0; k < Iterations; k++) {
      Timings[0][k] = gpuSweepL2Kernel(vec.a, vec.b, blockRun);
    }

    gpuProfilerPrintLine(bufferCount, L2_BLOCK_COUNT, GPU_L2_BLOCKSIZE,
                         blockRun, GPU_REGION_L2);
  }

  gpuProfilerCloseFile();
}

} /* extern "C" */
