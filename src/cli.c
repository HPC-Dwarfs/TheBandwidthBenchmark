
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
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

// Parse an unsigned integer option argument in [min, max], exit on error.
static size_t parseSizeT(const int opt, const char *arg, const size_t min, const size_t max)
{
  char *end;
  const char *p = arg;
  while (isspace((unsigned char)*p)) {
    p++;
  }
  errno                        = 0;
  const unsigned long long val = strtoull(p, &end, INT_BASE);
  if (*p == '-' || end == p || *end != '\0' || errno != 0 || val < min || val > max) {
    FPRINTF(stderr, "Invalid value for -%c: %s\n", opt, arg);
    exit(EXIT_FAILURE);
  }
  return (size_t)val;
}

// Parse a positive, finite floating point option argument, exit on error.
static double parsePositiveDouble(const int opt, const char *arg)
{
  char *end;
  errno            = 0;
  const double val = strtod(arg, &end);
  if (end == arg || *end != '\0' || errno != 0 || !isFiniteValue(val) || val <= 0.0) {
    FPRINTF(stderr, "Invalid value for -%c: %s\n", opt, arg);
    exit(EXIT_FAILURE);
  }
  return val;
}

void parseArguments(int argc, char **argv)
{
  int co;
  opterr = 0;

  // Leading ':' makes getopt return ':' for a missing option argument
  while ((co = getopt(argc, argv, ":hm:s:n:i:d:t:b:T:r:v:")) != -1) {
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
        FPRINTF(stderr, "Unknown bench type %s. Use: ws, tp, seq\n", optarg);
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
        FPRINTF(stderr, "Unknown GPU bench type %s. Use: ws, l1, l2, sweep\n", optarg);
        exit(EXIT_FAILURE);
      }
#endif
      break;
    }

    case 's': {
      // Size in GB (2^30 bytes) for all NUMVECTORS arrays together
      const double gb    = parsePositiveDouble(co, optarg);
      const double bytes = gb * (double)GIGA;
      if (bytes >= (double)(SIZE_MAX / 2)) {
        FPRINTF(stderr, "Invalid value for -s: %s (too large)\n", optarg);
        exit(EXIT_FAILURE);
      }
      N = (size_t)(bytes / (NUMVECTORS * sizeof(TBB_FLOAT)));
      if (N < 1) {
        FPRINTF(stderr, "Invalid value for -s: %s (too small)\n", optarg);
        exit(EXIT_FAILURE);
      }
      break;
    }

    case 'n': {
      // The first iteration is a warm-up excluded from the statistics
      Iterations = parseSizeT(co, optarg, 2, INT_MAX);
      break;
    }

    case 'i': {
      if (strcmp(optarg, "constant") == 0) {
        DataInitVariant = CONSTANT;
      } else if (strcmp(optarg, "random") == 0) {
        DataInitVariant = RANDOM;
      } else {
        FPRINTF(stderr, "Invalid data initialization type %s\n", optarg);
        exit(EXIT_FAILURE);
      }
      break;
    }

#ifdef _GPU
    case 'd': {
      CUDA_DEVICE = (int)parseSizeT(co, optarg, 0, INT_MAX);
      break;
    }

    case 't': {
      THREAD_BLOCK_SIZE     = (int)parseSizeT(co, optarg, 1, INT_MAX);
      THREAD_BLOCK_SIZE_SET = 1;
      break;
    }

    case 'b': {
      THREAD_BLOCK_PER_SM     = (int)parseSizeT(co, optarg, 1, INT_MAX);
      THREAD_BLOCK_PER_SM_SET = 1;
      break;
    }

    case 'T': {
      TargetTime = parsePositiveDouble(co, optarg);
      break;
    }

    case 'r': {
      FixedReps = parseSizeT(co, optarg, 1, SIZE_MAX);
      break;
    }

    case 'v': {
      const size_t val = parseSizeT(co, optarg, 0, 4);
      if (val == 3) {
        FPRINTF(stderr, "Invalid vector width: %s (allowed: 1, 2, 4)\n", optarg);
        exit(EXIT_FAILURE);
      }
      VecWidth = val == 0 ? 1 : (int)val; /* 0 accepted as alias for 1 */
      break;
    }
#endif

    case ':': {
      FPRINTF(stderr, "Option -%c requires an argument.\n", optopt);
      exit(EXIT_FAILURE);
    }

    case '?': {
      if (isprint(optopt)) {
        FPRINTF(stderr, "Unknown option `-%c'. Use -h for help.\n", optopt);
      } else {
        FPRINTF(stderr, "Unknown option character `\\x%x'.\n", optopt);
      }
      exit(EXIT_FAILURE);
    }

    default:
      abort();
    }
  }

  if (optind < argc) {
    for (int index = optind; index < argc; index++) {
      FPRINTF(stderr, "Unexpected non-option argument %s\n", argv[index]);
    }
    exit(EXIT_FAILURE);
  }
}
