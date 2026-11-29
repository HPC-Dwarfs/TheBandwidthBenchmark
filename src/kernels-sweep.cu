/* Copyright (C) NHR@FAU, University Erlangen-Nuremberg.
 * All rights reserved. This file is part of TheBandwidthBenchmark.
 * Use of this source code is governed by a MIT style
 * license that can be found in the LICENSE file. */
#include "portability.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

extern "C" {
#include "cli.h"
#include "constants.h"
#include "kernels.h"
#include "profiler.h"
#include "util.h"
}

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

extern "C" {

static void gpuKernelSwitch(const VectorsType vec, const size_t N,
                            const int kernel) {
  const TBB_FLOAT scalar = INIT_SCALAR;
  TBB_FLOAT *a = vec.a;
  TBB_FLOAT *b = vec.b;
  TBB_FLOAT *c = vec.c;
  TBB_FLOAT *d = vec.d;

  for (size_t k = 0; k < Iterations; k++) {
    switch (kernel) {
    case INIT:
      Timings[INIT][k] = init(b, scalar, N);
      break;
    case SUM:
      Timings[SUM][k] = sum(a, N);
      break;
    case COPY:
      Timings[COPY][k] = copy(c, a, N);
      break;
    case UPDATE:
      Timings[UPDATE][k] = update(a, scalar, N);
      break;
    case TRIAD:
      Timings[TRIAD][k] = triad(a, b, c, scalar, N);
      break;
    case DAXPY:
      Timings[DAXPY][k] = daxpy(a, b, scalar, N);
      break;
    case STRIAD:
      Timings[STRIAD][k] = striad(a, b, c, d, N);
      break;
    case SDAXPY:
      Timings[SDAXPY][k] = sdaxpy(a, b, c, N);
      break;
    default:;
    }
  }
}

// Run every streaming kernel for all launch configurations: thread block
// sizes in steps of 64 and all possible numbers of thread blocks per SM. The
// blocks per SM limit is enforced via dynamic shared memory (see
// getSharedMemSize), which does not apply to the sum kernel: sum is measured
// once per block size and the NumThreadBlocks column holds its actual
// resident blocks per SM.
void runGPUSweep(VectorsType vec, const size_t N) {
  cudaDeviceProp prop;
  int deviceId;
  GPU_ERROR(cudaGetDevice(&deviceId));
  GPU_ERROR(cudaGetDeviceProperties(&prop, deviceId));

  const int maxThreadsPerBlock = prop.maxThreadsPerBlock;
  const int maxThreadsPerSM = prop.maxThreadsPerMultiProcessor;
  const int maxBlocksPerSM = prop.maxBlocksPerMultiProcessor;

  THREAD_BLOCK_SIZE_SET = 1;
  THREAD_BLOCK_PER_SM_SET = 1;

  for (int kernel = 0; kernel < NUMREGIONS; kernel++) {
    gpuProfilerOpenFile(kernel, NULL);

    for (int tbSize = 64; tbSize <= maxThreadsPerBlock; tbSize += 64) {
      if (kernel == SUM) {
        THREAD_BLOCK_SIZE = tbSize;
        THREAD_BLOCK_PER_SM = maxThreadsPerSM / tbSize;
        gpuKernelSwitch(vec, N, kernel);
        gpuProfilerPrintLine(N, Iterations, tbSize,
                             sumActiveBlocksPerSM(tbSize), kernel);
        continue;
      }
      for (int tbPerSM = 1; tbPerSM <= maxBlocksPerSM; tbPerSM++) {
        if (tbSize * tbPerSM > maxThreadsPerSM) {
          break;
        }

        THREAD_BLOCK_SIZE = tbSize;
        THREAD_BLOCK_PER_SM = tbPerSM;

        gpuKernelSwitch(vec, N, kernel);
        gpuProfilerPrintLine(N, Iterations, tbSize, tbPerSM, kernel);
      }
    }
    gpuProfilerCloseFile();
  }
}

} /* extern "C" */
