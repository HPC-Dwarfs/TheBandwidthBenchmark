# The Bandwidth Benchmark

The Bandwidth Benchmark (`bwbench`) is a collection of simple streaming kernels.
Its main purpose is to measure the maximum sustained main memory bandwidth of
CPU and GPU systems. It also has modes that sweep over problem sizes to measure
the complete memory hierarchy, both single-threaded and multi-threaded.

The benchmark is heavily inspired by John McCalpin's
[STREAM](https://www.cs.virginia.edu/stream/) benchmark. A collection of
results measured with TheBandwidthBenchmark is available in the
[wiki](https://github.com/HPC-Dwarfs/TheBandwidthBenchmark/wiki).

- [Kernels](#kernels)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Building](#building)
- [Running](#running)
- [Benchmark modes](#benchmark-modes)
- [Analysis](#analysis)
- [Development](#development)
- [Caveats](#caveats)
- [License](#license)

## Kernels

All variables are vectors, `s` is a scalar. Notation for the data access
pattern: L - load, S - store, WA - write allocate. Words and flops are per loop
iteration and are used to compute the reported rates; write allocate traffic
is not counted.

| Kernel | Operation        | Access pattern | Words | Flops | Description                                    |
| ------ | ---------------- | -------------- | ----- | ----- | ---------------------------------------------- |
| Init   | `a = s`          | S1, WA         | 1     | 0     | Initialize an array, store only                |
| Sum    | `s += a`         | L1             | 1     | 1     | Vector reduction, load only                    |
| Copy   | `a = b`          | L1, S1, WA     | 2     | 0     | Classic memcopy                                |
| Update | `a = a * s`      | L1, S1         | 2     | 1     | Load and store without write allocate          |
| Triad  | `a = b + c * s`  | L2, S1, WA     | 3     | 2     | STREAM triad                                   |
| Daxpy  | `a = a + b * s`  | L2, S1         | 3     | 2     | Triad without write allocate                   |
| STriad | `a = b + c * d`  | L3, S1, WA     | 4     | 2     | Schönauer triad                                |
| SDaxpy | `a = a + b * c`  | L3, S1         | 4     | 2     | Schönauer triad without write allocate         |

Results are validated after the run (on GPUs the arrays are copied back to the
host for validation).

## Quick start

**Requirements:** a C compiler (GCC, Clang or Intel ICX) or a GPU compiler
(NVIDIA `nvcc` or AMD `hipcc`) and GNU make. Optional: OpenMP for threaded CPU
runs, [LIKWID](https://github.com/RRZE-HPC/likwid) for thread pinning and
hardware performance counters, gnuplot 5.2+ for plots.

```sh
git clone https://github.com/HPC-Dwarfs/TheBandwidthBenchmark.git
cd TheBandwidthBenchmark
make            # first run: creates config.mk and stops
$EDITOR config.mk
make            # builds ./bwbench-<TOOLCHAIN>
./bwbench-GCC   # replace GCC with the configured TOOLCHAIN
./bwbench-GCC -h
```

`config.mk` is not under version control. The first `make` copies it from
`mk/config-default.mk` and stops so you can review it.

## Configuration

All build options are set in `config.mk`. The default is:

```make
# Supported: GCC, CLANG, ICX, NVCC, HIP
TOOLCHAIN ?= GCC
ENABLE_OPENMP ?= true
ENABLE_LIKWID ?= false
# Floating point precision of the benchmark arrays: DP (double) or SP (single)
DATA_TYPE ?= DP

#Feature options
# 4GB dataset for desktop systems
OPTIONS  =  -DSIZE=125000000ull
# 40GB dataset for server systems
# OPTIONS  =  -DSIZE=1250000000ull
OPTIONS +=  -DNTIMES=10
# Enable to enforce AVX512 streaming stores
#OPTIONS +=  -DAVX512_INTRINSICS
OPTIONS +=  -DARRAY_ALIGNMENT=64
#OPTIONS +=  -DVERBOSE_AFFINITY
#OPTIONS +=  -DVERBOSE_DATASIZE
#OPTIONS +=  -DVERBOSE_TIMER
```

| Variable / define      | Description                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `TOOLCHAIN`            | Compiler toolchain: `GCC`, `CLANG`, `ICX` (CPU), `NVCC` (NVIDIA GPU), `HIP` (AMD GPU). See [Toolchains](#toolchains). |
| `ENABLE_OPENMP`        | Build with OpenMP (CPU builds). Required for threaded runs and the throughput mode.                                  |
| `ENABLE_LIKWID`        | Enable the LIKWID marker API. See [Hardware performance counters](#hardware-performance-counters-with-likwid).       |
| `DATA_TYPE`            | `DP` (double, default) or `SP` (single precision) arrays, for CPU and GPU builds.                                   |
| `ENABLE_LTO`           | (`ICX` only, not in the default file) Set to `true` to add `-ipo`.                                                   |
| `-DSIZE=<n>`           | Default number of elements per array. Overridden by `-s`.                                                           |
| `-DNTIMES=<n>`         | Default number of iterations (at least 2). Overridden by `-n`.                                                      |
| `-DARRAY_ALIGNMENT=<n>`| Alignment of the arrays in bytes.                                                                                   |
| `-DAVX512_INTRINSICS`  | Use AVX-512 intrinsics with streaming stores instead of compiler-generated code (x86 with AVX-512, `DP` only).      |
| `-DVERBOSE_AFFINITY`   | Print the processor every thread runs on and its complete affinity mask.                                            |
| `-DVERBOSE_DATASIZE`   | Print the data set size of every kernel.                                                                            |
| `-DVERBOSE_TIMER`      | Print the timer resolution.                                                                                         |
| `-DTHREADBLOCKSIZE=<n>`| (GPU only) Thread block size. See [GPU builds](#gpu-builds-cuda-and-hip).                                           |
| `-DTHREADBLOCKPERSM=<n>`| (GPU only) Requested thread blocks per SM. See [GPU builds](#gpu-builds-cuda-and-hip).                             |

Notes:

- `SIZE` is a number of elements, so an `SP` build with the same `SIZE` uses
  half the memory. The `-s` command line option is always in GB.
- Run `make distclean` after changing `DATA_TYPE`.
- With OpenMP, barriers add significant overhead, especially on systems with
  many memory domains. The default problem size of 4 GB keeps this small
  compared to the work. If you think the result should be better, increase the
  problem size with `SIZE` or `-s`.
- To compare with original STREAM results on x86 systems you must make sure
  that streaming store instructions are used. If your toolchain does not
  generate them, enable `-DAVX512_INTRINSICS` on processors that support
  AVX-512. Check the generated code with `make asm`.

## Building

```sh
make
```

The binary is called `bwbench-<TOOLCHAIN>`. Intermediate build results go to
`./build/<TOOLCHAIN>`. You can build several toolchains in the same directory,
but the Makefile only acts on the one currently set in `config.mk`.

### Toolchains

Compiler flags are set in `mk/include_<TOOLCHAIN>.mk`.

| `TOOLCHAIN` | Compiler | Notes                                                                                                                                |
| ----------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `GCC`       | `gcc`    | `-march=native`. `-fno-tree-loop-distribute-patterns` stops GCC from replacing the Copy and Init loops with `memcpy`/`memset` calls. |
| `CLANG`     | `clang`  | `-march=native`. On macOS with Apple clang see [macOS](#macos).                                                                      |
| `ICX`       | `icx`    | `-xHost -qopt-zmm-usage=high -ffreestanding`, static linking. Set `ENABLE_LTO=true` for `-ipo`. See [Caveats](#caveats).             |
| `NVCC`      | `nvcc`   | Builds for sm_80 (A100), sm_86 (A40), sm_90 (H100), sm_100 (B200), sm_103 (B300, needs CUDA ≥ 12.9) plus PTX. Edit `NVCCFLAGS`.      |
| `HIP`       | `hipcc`  | `HIP_ARCH = --offload-arch=native` by default. Set e.g. `--offload-arch=gfx90a` (MI250X) or `gfx942` (MI300) to cross-compile.       |

### macOS

Apple clang ships without an OpenMP runtime. With `TOOLCHAIN=CLANG` and
`ENABLE_OPENMP=true`, the build looks for `libomp` from Homebrew
(`brew install libomp`) or MacPorts (`port install libomp`) and stops with an
error if it is missing. Set `LIBOMP_PREFIX` to point to a different install
location, or set `ENABLE_OPENMP=false`.

macOS ships GNU make 3.81. The build works, but generating the `.clangd`
configuration needs GNU make 4.0 or newer (e.g. `brew install make` and run
`gmake`).

### GPU builds (CUDA and HIP)

Set `TOOLCHAIN=NVCC` or `TOOLCHAIN=HIP`. `ENABLE_OPENMP` is not used. Example
`config.mk`:

```make
TOOLCHAIN ?= NVCC
ENABLE_OPENMP ?= false
ENABLE_LIKWID ?= false
DATA_TYPE ?= DP

OPTIONS  =  -DSIZE=120000000ull
OPTIONS +=  -DNTIMES=10
OPTIONS +=  -DARRAY_ALIGNMENT=64
OPTIONS +=  -DTHREADBLOCKSIZE=1024
OPTIONS +=  -DTHREADBLOCKPERSM=2
```

The kernel launch configuration can be tuned at compile time or with the
`-t`/`-b` command line options, which take precedence:

- **`THREADBLOCKSIZE`** (`-t`, default: half the maximum threads per SM): the
  number of threads per block. Typical values are 128, 256, 512 and 1024.
  Larger blocks may improve occupancy on some architectures, but not all GPUs
  benefit equally.
- **`THREADBLOCKPERSM`** (`-b`, default: not limited): the _requested_ number of
  resident thread blocks per streaming multiprocessor (SM). It is enforced with
  dynamic shared memory.

The thread block size always takes precedence. The benchmark launches the
kernels with the given block size and then checks whether the requested number
of blocks per SM fits within the hardware limits. If it does, it is used.
Otherwise the benchmark falls back to the maximum feasible number of blocks per
SM for that block size.

### Make targets

| Target              | Description                                                                                  |
| ------------------- | -------------------------------------------------------------------------------------------- |
| `make`              | Build `bwbench-<TOOLCHAIN>` for the active toolchain.                                        |
| `make clean`        | Remove the intermediate build results of the active toolchain (`./build/<TOOLCHAIN>`).       |
| `make distclean`    | Remove all build results, all binaries, `./dat`, `./plots`, `.clangd` and `compile_commands.json`. |
| `make asm`          | Generate assembly files in `./build/<TOOLCHAIN>`.                                            |
| `make info`         | Print the compiler flags and compiler version.                                               |
| `make format`       | Reformat all sources with `clang-format` (must be in your `PATH`).                           |
| `make plot`         | Plot the sweep results, array size vs. bandwidth. See [Plotting](#plotting).                 |
| `make plot_dataset` | Plot the sweep results, data set size vs. bandwidth.                                         |
| `make plot_l2`      | Plot the results of the GPU L2 sweep (`-m l2`).                                              |

## Running

```sh
./bwbench-<TOOLCHAIN> [options]
```

### Command line options

Command line options override the defaults set in `config.mk`.

| Option | Argument     | Description                                                                                                                 |
| ------ | ------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `-h`   | —            | Show help text.                                                                                                             |
| `-m`   | `<type>`     | Benchmark type. CPU builds:<br>• `ws` — Worksharing (default)<br>• `tp` — Throughput<br>• `seq` — Sequential<br>GPU builds:<br>• `ws` — Fixed size run (default)<br>• `l1` — L1 cache sweep<br>• `l2` — L2 cache sweep<br>• `sweep` — Sweep over thread block sizes and thread blocks per SM |
| `-s`   | `<float>`    | Size in GB (2^30 bytes) of all four vectors together, fractions allowed (e.g. `0.5`).                                       |
| `-n`   | `<int>`      | Number of iterations, at least 2 (the first one is a warm-up and excluded from the statistics).                             |
| `-i`   | `<type>`     | Data initialization type. Valid values:<br>• `constant` (default) <br>• `random`                                            |
| `-d`   | `<int>`      | _(GPU builds only)_ GPU ID on which the program should run. (default = 0)                                                   |
| `-t`   | `<int>`      | _(GPU builds only)_ Thread block size (default = half the maximum threads per SM)                                           |
| `-b`   | `<int>`      | _(GPU builds only)_ Limit of resident thread blocks per SM, enforced via dynamic shared memory (default = no limit)         |
| `-T`   | `<seconds>`  | _(GPU builds only)_ Target runtime per measurement. Kernel repetitions are calibrated automatically per kernel.             |
| `-r`   | `<long int>` | _(GPU builds only)_ Fixed number of back-to-back kernel launches per measurement (ignored if `-T` is given).                |
| `-v`   | `<int>`      | _(GPU builds only)_ Vector width in elements per load/store: `1` (default), `2` or `4` (16 or 32 byte in double precision). Not used by `sum`. |

### Default mode

In the default worksharing mode (`-m ws`) all threads work on shared arrays of
fixed size. Every kernel runs `NTIMES` (or `-n`) times. The first iteration is a
warm-up and is excluded. The output is similar to STREAM: the rates are
computed from the minimum time, and average, minimum and maximum times are
listed. Example output (4 threads, `-s 0.5`):

```txt
------------------------------------------------------------------------
Total allocated datasize:   536.87 MB
Floating point precision: double
OpenMP enabled, running with 4 threads
Doing 10 repetitions per kernel
Solution Validates
------------------------------------------------------------------------
Function      Rate(GB/s)  Rate(GFlop/s)  Avg time     Min time     Max time
Init             120.16      -          0.001541     0.001117     0.002644
Sum              113.07       14.13     0.001517     0.001187     0.001977
Copy             153.04      -          0.002005     0.001754     0.002924
Update           182.61       11.41     0.001727     0.001470     0.002130
Triad            134.40       11.20     0.003391     0.002996     0.003887
Daxpy            151.03       12.59     0.003124     0.002666     0.003479
STriad           131.01        8.19     0.004600     0.004098     0.005143
SDaxpy           143.51        8.97     0.004775     0.003741     0.006739
------------------------------------------------------------------------
```

### Thread pinning

For threaded runs you should control thread affinity. On Linux the benchmark
prints a warning if the OpenMP threads are not pinned. We recommend
`likwid-pin` to set the number of threads and pin them:

```sh
likwid-pin -C 0-3 ./bwbench-GCC
```

Without LIKWID, use the standard OpenMP environment variables:

```sh
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close ./bwbench-GCC
```

## Benchmark modes

### CPU: sequential and throughput sweeps

Besides the default worksharing mode with a fixed problem size, there are two
modes that sweep over the problem size to measure the complete memory
hierarchy instead of only main memory:

```sh
./bwbench-<TOOLCHAIN> -m seq   # single thread
./bwbench-<TOOLCHAIN> -m tp    # all OpenMP threads, needs ENABLE_OPENMP=true
```

Both modes run every kernel for array sizes starting at N = 100, growing by a
factor of 1.2 up to the array size given by `SIZE` or `-s`. In throughput mode
every thread works on its own private copy of all arrays, initialized before
the time measurement. The sweep ends at N divided by the number of threads, so
the total data set never exceeds the one of the worksharing mode. The reported
data set size is the total of all threads.

**Note:** these modes can take 30 minutes or more, depending on the system.

The results are written to `./dat/<Kernel>.dat`, one line per array size, with
the columns `N`, data set size in MB, bandwidth in GB/s, (for kernels with
flops) GFlop/s, and average, minimum and maximum time. See
[Plotting](#plotting) to visualize them.

### GPU: long-running measurements

On modern GPUs a single kernel sweep over the default data set takes well below
a millisecond. For power/energy measurements or sampling-based profiling it is
often useful if each timed region runs for seconds. With `-T <seconds>` every
kernel is launched repeatedly back-to-back within one timed region. The number
of repetitions is calibrated per kernel so that each measurement takes roughly
the requested time:

```sh
./bwbench-NVCC -T 1
```

Alternatively, `-r <n>` uses a fixed repetition count for all kernels. The
reported times are then the duration of the complete region (all repetitions),
and the bandwidth accounts for all repetitions. A `Reps` column is added to the
output. Timing on the GPU uses CUDA/HIP events.

### GPU: sweep modes

The GPU sweep modes write their results to `./dat`, one line per measurement.
Each measurement is repeated 50 times and the minimum time is used for the
rate. `-T` and `-r` cannot be combined with these modes.

- `-m l1`: L1 cache bandwidth. One thread block of 512 threads per SM
  repeatedly reads a per-block working set growing from 8 KB to over 200 MB
  (`dat/L1.dat`). Takes several minutes.
- `-m l2`: L2 cache bandwidth. A large grid reads a shared buffer growing
  from below 1 MB to several GB, so the data shows the transition from L2 to
  device memory (`dat/L2.dat`). Needs up to about 2.6 GB (DP) of device memory
  in addition to the benchmark arrays. Plot the result with `make plot_l2`.
- `-m sweep`: runs all streaming kernels with the data set size given by
  `SIZE`/`-s` for every thread block size (steps of 64) and every possible
  number of thread blocks per SM (one file per kernel, e.g. `dat/Triad.dat`).
  The blocks per SM limit is enforced via dynamic shared memory and does not
  apply to `sum`.

The L1 and L2 kernels are based on
[gpu-benches](https://github.com/te42kyfo/gpu-benches).

## Analysis

### Plotting

Requires gnuplot 5.2+. The scripts in `./gnuplot_scripts` plot the files in
`./dat` and write PNG files to `./plots`:

- `make plot`: array size N on the x-axis, bandwidth in GB/s on the y-axis.
  N is the same for all kernels.
- `make plot_dataset`: data set size in MB on the x-axis, bandwidth in GB/s on
  the y-axis. The data set size differs between kernels. For example, the data
  set of Init is a quarter of the one of STriad for the same N.
- `make plot_l2`: results of the GPU L2 sweep.

`plot` and `plot_dataset` also create a combined plot with all kernels.

### Scaling runs

Besides the highest sustained memory bandwidth, the scaling behavior within a
memory domain is an important system property. The helper script
[extractResults.pl](https://github.com/HPC-Dwarfs/TheBandwidthBenchmark/wiki/util/extractResults.pl)
creates a text table from multiple runs that can be used as input for plotting
tools such as gnuplot or xmgrace. This takes two steps: running the benchmark
and creating the data file.

To run the benchmark for different thread counts within a memory domain (bash
or zsh):

```sh
mkdir -p dat
for nt in 1 2 4 6 8 10; do likwid-pin -q -C E:M0:$nt:1:2 ./bwbench-ICX > dat/emmy-$nt.txt; done
```

On processors with SMT (hyperthreading) we recommend using one thread per core.
Use any stepping you like; here a stepping of two was used. The `-q` option
suppresses the output of `likwid-pin`. The command uses the expression based
syntax. On systems with SMT enabled (check with, e.g., `likwid-topology`) you
have to skip the other hardware threads on each core: with 2 hardware threads
per core this is `-C E:M0:$nt:1:2`, with 4 hardware threads per core it is
`-C E:M0:$nt:1:4`. The part of the file name before the dash (here `emmy`) can
be anything, but the extraction script expects the thread count after the dash
and the file extension `.txt`. Check a few result files with a text editor to
make sure everything worked as expected.

To extract the results in a table format:

```sh
./extractResults.pl ./dat
```

The script reads all result files in the given directory and prints one column
per kernel:

```txt
#nt     Init    Sum     Copy    Update  Triad   Daxpy   STriad  SDaxpy
1       4109    11900   5637    8025    7407    9874    8981    11288
2       8057    22696   11011   15174   14821   18786   17599   21475
4       15602   39327   21020   28197   27287   33633   31939   37146
6       22592   45877   29618   37155   36664   40259   39911   41546
8       28641   46878   35763   40111   40106   41293   41022   41950
10      33151   46741   38187   40269   39960   40922   40567   41606
```

Note that both the single core memory bandwidth and the scaling behavior depend
on the frequency settings.

### Hardware performance counters with LIKWID

With `ENABLE_LIKWID=true` every kernel is instrumented with a LIKWID marker
region (`INIT`, `SUM`, `COPY`, `UPDATE`, `TRIAD`, `DAXPY`, `STRIAD`,
`SDAXPY`). The markers are only active in OpenMP builds. LIKWID is expected in
`/usr/local`; override `LIKWID_INC` and `LIKWID_LIB` in `config.mk` otherwise,
e.g.:

```make
ENABLE_LIKWID ?= true
LIKWID_INC = -I/opt/likwid/include
LIKWID_LIB = -L/opt/likwid/lib
```

Measure with `likwid-perfctr` in marker mode:

```sh
likwid-perfctr -C 0-3 -g MEM -m ./bwbench-GCC
```

## Development

The Makefile generates a `.clangd` configuration with all compiler options for
the clangd language server, which is useful if your editor supports LSP. This
needs GNU make 4.0 or newer. Alternatively, generate a compilation database
with [Bear](https://github.com/rizsotto/Bear), which also lets you jump to
definitions in files that are not open yet:

```sh
bear -- make
```

Format the sources with `make format` (uses `.clang-format`) before
submitting changes.

## Caveats

Known issues with specific compilers:

- Intel oneAPI DPC++/C++ Compiler (observed with 2023.2.0, icx/icpx):
  - Non-temporal (streaming) stores are left to the user. To get NT stores
    with `-qopt-streaming-stores=always` you must remove `-ffreestanding`,
    which is set in `mk/include_ICX.mk` by default. With `-ffreestanding`
    the compiler does not emit NT instructions but calls
    `__libirc_nontemporal_store@PLT`.
  - In throughput mode with OpenMP, icx/icpx does not respect the
    `nontemporal()` clause of the OpenMP `simd` directive.

  We recommend not using NT stores when measuring cache bandwidth with the
  sequential or throughput mode.

## License

TheBandwidthBenchmark is released under the MIT license, see
[LICENSE](LICENSE).
