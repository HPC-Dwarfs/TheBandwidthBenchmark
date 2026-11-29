CC   = clang
LD = $(CC)

ifeq ($(ENABLE_OPENMP),true)
OPENMP   = -fopenmp
# Uncomment for homebrew libomp on MacOS
# OPENMP   = -Xpreprocessor -fopenmp
# LIBS     = -L/opt/homebrew/opt/libomp/lib -lomp
endif

VERSION  = --version
# -march=native enables the host SIMD extensions (AVX2/AVX-512 on x86), without
# it x86 builds are limited to SSE2. On AArch64 -mcpu=native is equivalent.
CFLAGS   = -O3 -ffast-math -march=native -std=c99 $(OPENMP)
#CFLAGS   = -Ofast -fnt-store=aggressive  -std=c99 $(OPENMP) #AMD CLANG
# -ffast-math at link time enables flush-to-zero/denormals-are-zero (GCC)
LFLAGS   = -ffast-math $(OPENMP)
DEFINES  = -D_GNU_SOURCE
INCLUDES =
# Uncomment for homebrew libomp on MacOS
# INCLUDES = -I/opt/homebrew/opt/libomp/include
