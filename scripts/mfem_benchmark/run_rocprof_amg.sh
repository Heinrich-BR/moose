#!/usr/bin/env bash
#
# Profile the diffusion example's HyprePCG + BoomerAMG solve with rocprofv3 at
# several rank counts, to find what makes hypre's AMG slower per rank as ranks
# are added (run_solver_study.sh: 1.1 s on 1 GPU, 1.4 s on 2, 4.8 s on 4).
#
# For each rank count, the solve runs twice: once without the profiler, as the
# reference time (and, the first time, to absorb the job's one-off setup cost),
# then under rocprofv3, one profiler per rank, each writing to its own
# directory. summarize_rocprof.py then compares the HIP API calls, kernels and
# memory copies per rank across the rank counts.
#
# The profile covers the whole run. Mesh setup does not use the GPU, and the
# assembly of the bilinear form takes well under a second, so hypre's setup and
# solve dominate it.
#
# Usage:
#   ./run_rocprof_amg.sh [results_dir] [MOOSE overrides...]
#
# Environment overrides:
#   MOOSE_ROOT, MOOSE_EXEC, MPI_LAUNCHER, GPU_BIND - as in run_gpu_aware_mpi_benchmark.sh
#   RANK_COUNTS    - space-separated rank counts to profile (default: "2 4")
#   TIMEOUT        - per-run wall-clock limit in seconds (default: 1800)
#   DEVICE         - Executioner/device value (default: hip)
#   ORDER          - polynomial order, 1 to 4 (default: 2)
#   REFINE         - Mesh/parallel_refine value (default: 3)
#   TOL            - relative tolerance of the PCG solve (default: 1e-12)
#   ROCPROF        - rocprofv3 executable (default: rocprofv3)
#   ROCPROF_FLAGS  - what rocprofv3 collects (default: "--hip-trace --kernel-trace
#                    --memory-copy-trace --stats")
#   ROCPROF_FORMATS - rocprofv3 output formats (default: csv, which
#                    summarize_rocprof.py reads); add pftrace for a timeline to open
#                    in Perfetto UI (https://ui.perfetto.dev)
#
# Results: <results_dir>/n<N>/plain.log and rocprof.log hold the two runs' MOOSE
# output; <results_dir>/n<N>/rank<R>/ holds rank R's profile.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCPROF="${ROCPROF:-rocprofv3}"
ROCPROF_FLAGS="${ROCPROF_FLAGS:---hip-trace --kernel-trace --memory-copy-trace --stats}"
ROCPROF_FORMATS="${ROCPROF_FORMATS:-csv}"

# Per-rank mode, started by the launcher (after gpu_bind.sh, if used):
#   run_rocprof_amg.sh --rank <profile_dir> <rocprof> <flags> <formats> -- <command...>
# runs the command under rocprofv3, writing to <profile_dir>/rank<R>. The profiler
# settings come as arguments, so that they do not depend on the launcher passing
# the environment on to the ranks.
if [[ "${1:-}" == --rank ]]; then
  rank="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-}}}"
  if [[ -z "$rank" ]]; then
    echo "run_rocprof_amg.sh: cannot determine the MPI rank" >&2
    exit 1
  fi
  out="$2/rank$rank"
  rocprof="$3"
  read -ra flags <<< "$4"
  read -ra formats <<< "$5"
  shift 6
  mkdir -p "$out"
  echo "run_rocprof_amg.sh: rank $rank runs $rocprof ${flags[*]} --output-format ${formats[*]}" \
       "-d $out -o rank$rank" >&2
  exec "$rocprof" "${flags[@]}" --output-format "${formats[@]}" -d "$out" -o "rank$rank" -- "$@"
fi

MOOSE_ROOT="${MOOSE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MOOSE_EXEC="${MOOSE_EXEC:-$MOOSE_ROOT/test/moose_test-opt}"
TEST_DIR="$MOOSE_ROOT/test"
RESULTS_DIR="${1:-$SCRIPT_DIR/rocprof_amg_results}"
shift $(( $# > 0 ? 1 : 0 ))
MPI_LAUNCHER="${MPI_LAUNCHER:-srun -n}"
GPU_BIND="${GPU_BIND:-0}"
RANK_COUNTS="${RANK_COUNTS:-2 4}"
TIMEOUT="${TIMEOUT:-1800}"
DEVICE="${DEVICE:-hip}"
ORDER="${ORDER:-2}"
REFINE="${REFINE:-3}"
TOL="${TOL:-1e-12}"

if (( ORDER < 1 || ORDER > 4 )); then
  echo "ERROR: ORDER must be 1 to 4, got '$ORDER'." >&2
  exit 1
fi
if [[ ! -x "$MOOSE_EXEC" ]]; then
  echo "ERROR: $MOOSE_EXEC not executable. Set MOOSE_EXEC to the right binary." >&2
  exit 1
fi
if ! command -v "$ROCPROF" > /dev/null; then
  echo "ERROR: $ROCPROF not found. Set ROCPROF to the rocprofv3 executable." >&2
  exit 1
fi

read -ra LAUNCHER <<< "$MPI_LAUNCHER"
BIND=()
if [[ "$GPU_BIND" == 1 ]]; then
  BIND=("$SCRIPT_DIR/gpu_bind.sh")
fi
# One thread per rank, as in run_solver_study.sh.
export OMP_NUM_THREADS=1

mkdir -p "$RESULTS_DIR"
# Made absolute because the runs write their output after changing to $TEST_DIR.
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"
source "$SCRIPT_DIR/timed_run.sh"
cd "$TEST_DIR"

ORDER_NAMES=(CONSTANT FIRST SECOND THIRD FOURTH)
FEC="${ORDER_NAMES[$ORDER]}"
# The diffusion, full assembly, hyprepcg-amg combination of run_solver_study.sh.
MOOSE_ARGS=(-i tests/mfem/kernels/diffusion.i
            Mesh/parallel_refine="$REFINE"
            FESpaces/H1FESpace/fec_order="$FEC" FESpaces/HCurlFESpace/fec_order="$FEC"
            Executioner/device="$DEVICE" Executioner/assembly_level=full
            Executioner/gpu_aware_mpi=true
            Solvers/main/type=MFEMHyprePCG Solvers/main/l_tol="$TOL"
            Solvers/main/l_max_its=100000 Solvers/boomeramg/print_level=0
            "Outputs/active=CSV pgraph"
            Outputs/pgraph/type=PerfGraphOutput Outputs/pgraph/level=2
            "$@")

echo "rocprofv3: $ROCPROF $ROCPROF_FLAGS --output-format $ROCPROF_FORMATS"
failures=()
for ranks in $RANK_COUNTS; do
  dir="$RESULTS_DIR/n$ranks"
  rm -rf "$dir"
  mkdir -p "$dir"
  echo ">>> $ranks ranks, without the profiler"
  timed_run "$TIMEOUT" "$dir/plain.log" \
      "${LAUNCHER[@]}" "$ranks" "${BIND[@]}" "$MOOSE_EXEC" "${MOOSE_ARGS[@]}" \
      Outputs/CSV/file_base="$dir/plain"
  (( $? == 0 )) || failures+=("$ranks ranks, without the profiler: see $dir/plain.log")
  echo ">>> $ranks ranks, under rocprofv3"
  timed_run "$TIMEOUT" "$dir/rocprof.log" \
      "${LAUNCHER[@]}" "$ranks" "${BIND[@]}" "$SCRIPT_DIR/run_rocprof_amg.sh" --rank "$dir" \
      "$ROCPROF" "$ROCPROF_FLAGS" "$ROCPROF_FORMATS" -- \
      "$MOOSE_EXEC" "${MOOSE_ARGS[@]}" Outputs/CSV/file_base="$dir/rocprof"
  (( $? == 0 )) || failures+=("$ranks ranks, under rocprofv3: see $dir/rocprof.log")
done

echo
if (( ${#failures[@]} > 0 )); then
  echo "Some runs failed:"
  printf '  %s\n' "${failures[@]}"
  echo
fi

python3 "$SCRIPT_DIR/summarize_rocprof.py" "$RESULTS_DIR" | tee "$RESULTS_DIR/summary.txt"
