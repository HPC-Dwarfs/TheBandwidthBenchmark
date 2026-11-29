
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli.h"
#include "constants.h"
#include "util.h"

int BenchmarkType   = WS;
bool Sequential     = false;
int DataInitVariant = CONSTANT;
size_t N            = SIZE;
size_t Iterations   = NTIMES;

#ifdef _GPU
int CUDA_DEVICE             = 0;
int THREAD_BLOCK_PER_SM     = 1024;
int THREAD_BLOCK_SIZE       = 2;
int THREAD_BLOCK_SIZE_SET   = 0;
int THREAD_BLOCK_PER_SM_SET = 0;
int VecWidth                = 1;
#endif
double TargetTime           = 0.0;
size_t FixedReps            = 0;

void parseArguments(int argc, char **argv)
{
  int co;
  opterr = 0;

  while ((co = getopt(argc, argv, "hm:s:n:i:d:t:b:T:r:v:")) != -1) {
    switch (co) {
    case 'h': {
      printf(HELPTEXT);
      exit(EXIT_SUCCESS);
      break;
    }

    case 'm': {
      if (strcmp(optarg, "ws") == 0) {
        BenchmarkType = WS;
#ifndef _GPU
      } else if (strcmp(optarg, "tp") == 0) {
        BenchmarkType = TP;
        Sequential    = false;
      } else if (strcmp(optarg, "seq") == 0) {
        BenchmarkType = SQ;
        Sequential    = true;
      } else {
        printf("Unknown bench type %s. Use: ws, tp, seq\n", optarg);
        exit(EXIT_FAILURE);
      }
#else
      } else if (strcmp(optarg, "l1") == 0) {
        BenchmarkType = GPU_L1;
      } else if (strcmp(optarg, "l2") == 0) {
        BenchmarkType = GPU_L2;
      } else if (strcmp(optarg, "sweep") == 0) {
        BenchmarkType = GPU_SWEEP;
      } else {
        printf("Unknown GPU bench type %s. Use: ws, l1, l2, sweep\n", optarg);
        exit(EXIT_FAILURE);
      }
#endif
      break;
    }

    case 's': {
      char *end;
      errno = 0;
      N     = strtol(optarg, &end, INT_BASE);
      N     = (N * GIGA) / (4 * sizeof(TBB_FLOAT)); // Convert GB to number of elements
      if (*end != '\0' || errno != 0) {
        FPRINTF(stderr, "Invalid numeric value for -s: %s\n", optarg);
        exit(EXIT_FAILURE);
      }
      break;
    }

    case 'n': {
      char *end;
      errno      = 0;
      Iterations = strtol(optarg, &end, INT_BASE);
      if (*end != '\0' || errno != 0) {
        FPRINTF(stderr, "Invalid numeric value for -n: %s\n", optarg);
        exit(EXIT_FAILURE);
      }
      break;
    }

    case 'i': {
      if (strcmp(optarg, "constant") == 0) {
        DataInitVariant = CONSTANT;
      } else if (strcmp(optarg, "random") == 0) {
        DataInitVariant = RANDOM;
      } else {
        printf("Invalid data initialization type %s\n", optarg);
        exit(EXIT_FAILURE);
      }
      break;
    }

#ifdef _GPU
    case 'd': {
      char *end;
      errno          = 0;
      const long val = strtol(optarg, &end, 10);
      if (*end != '\0' || errno != 0 || val < 0 || val > INT_MAX) {
        fprintf(stderr, "Invalid CUDA device ID: %s\n", optarg);
        exit(1);
      }
      CUDA_DEVICE = (int)val;

      break;
    }

    case 't': {
      char *end;
      errno          = 0;
      const long val = strtol(optarg, &end, 10);
      if (*end != '\0' || errno != 0 || val < 0 || val > INT_MAX) {
        fprintf(stderr, "Invalid Thread Block Size: %s\n", optarg);
        exit(1);
      }
      THREAD_BLOCK_SIZE     = (int)val;
      THREAD_BLOCK_SIZE_SET = 1;
      break;
    }

    case 'b': {
      char *end;
      errno          = 0;
      const long val = strtol(optarg, &end, 10);
      if (*end != '\0' || errno != 0 || val < 0 || val > INT_MAX) {
        fprintf(stderr, "Invalid Thread Blocks per SM: %s\n", optarg);
        exit(1);
      }
      THREAD_BLOCK_PER_SM     = (int)val;
      THREAD_BLOCK_PER_SM_SET = 1;
      break;
    }

    case 'T': {
      char *end;
      errno            = 0;
      const double val = strtod(optarg, &end);
      if (*end != '\0' || errno != 0 || val <= 0.0) {
        fprintf(stderr, "Invalid target runtime: %s\n", optarg);
        exit(1);
      }
      TargetTime = val;
      break;
    }

    case 'r': {
      char *end;
      errno          = 0;
      const long val = strtol(optarg, &end, 10);
      if (*end != '\0' || errno != 0 || val < 1) {
        fprintf(stderr, "Invalid number of repetitions: %s\n", optarg);
        exit(1);
      }
      FixedReps = (size_t)val;
      break;
    }

    case 'v': {
      char *end;
      errno          = 0;
      const long val = strtol(optarg, &end, 10);
      if (*end != '\0' || errno != 0 ||
          (val != 0 && val != 1 && val != 2 && val != 4)) {
        fprintf(stderr, "Invalid vector width: %s (allowed: 1, 2, 4)\n", optarg);
        exit(1);
      }
      VecWidth = val == 0 ? 1 : (int)val; /* 0 accepted as alias for 1 */
      break;
    }
#endif

    case '?': {
      if (optopt == 'c') {
        FPRINTF(stderr, "Option -%c requires an argument.\n", optopt);
      } else if (isprint(optopt)) {
        FPRINTF(stderr, "Unknown option `-%c'.\n", optopt);
      } else
        FPRINTF(stderr, "Unknown option character `\\x%x'.\n", optopt);
      exit(1);
    }

    default:
      abort();
    }
  }

  for (int index = optind; index < argc; index++) {
    printf("Non-option argument %s\n", argv[index]);
  }
}
