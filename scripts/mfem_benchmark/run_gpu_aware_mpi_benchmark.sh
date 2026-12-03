#!/usr/bin/env bash
#
# Variant of run_benchmark.sh that runs every example/parameter combination with
# MFEM's GPU-aware MPI enabled, disabled, or (by default) both, as selected by GAMS.
# When both are selected, it then calls plot_gpu_aware_mpi_speedup.py to plot, for
# each timed subroutine (and their sum), the speedup gained by enabling GPU-aware
# MPI vs. the number of true DoFs.
#
# GPU-aware MPI is toggled through MFEM's MFEM_GPU_AWARE_MPI environment variable
# (read in mfem::Device's constructor): exported -> enabled, unset -> disabled.
# NOTE: this requires MOOSE to NOT force the flag on. If MooseApp::setMFEMDevice
# calls `_mfem_device->SetGPUAwareMPI(true)` unconditionally, remove that line (or
# guard it) so the environment variable is respected.
#
# Each example runs the solver and preconditioner that won the solver studies for its
# assembly level (see case_args below), so the solvers differ between assembly levels.
#
# Each series (example, device, assembly level, order, rank count) starts with an
# untimed warmup run at the lowest refinement level; see the comment at the call.
#
# Usage:
#   ./run_gpu_aware_mpi_benchmark.sh [results_dir]
#
# Environment overrides (as in run_benchmark.sh, plus TOL):
#   MOOSE_ROOT     — root of the moose checkout (default: parent of scripts/)
#   MOOSE_EXEC     — path to moose_test executable (default: $MOOSE_ROOT/test/moose_test-opt)
#   EXAMPLES       — space-separated list of example names to run, any subset of
#                    "diffusion curlcurl complex heattransfer" (default: all)
#   REFINEMENTS    — space-separated list of parallel_refine values (default: "0 1 2 3 4 5")
#   DEVICES        — space-separated list of Executioner/device values
#                    (default: "cpu hip"). Matrix-free ("none") assembly runs only on
#                    MFEM's libCEED backends, so at that level a device without the
#                    "ceed-" prefix gets it (hip -> ceed-hip), in the log name too
#   ASSEMBLY_LEVELS — space-separated list of Executioner/assembly_level values
#                    (default: "legacy full element partial none")
#   MAX_ITS        — Krylov iteration cap (l_max_its of the main [Solvers] entry) applied to every
#                    iterative-solver run (default: 100000)
#   TOL            — relative tolerance (l_tol) of the main [Solvers] entry of every
#                    iterative-solver run (default: 1e-12, as in run_solver_study.sh; the
#                    inputs' 1e-16 is at round-off level for the larger problems)
#   ORDERS         — space-separated list of polynomial orders (default: "1 2 3 4")
#   RANKS          — space-separated list of MPI rank counts to run (default: "1")
#                    (GPU-aware MPI only matters for >1 rank). With GPU_BIND=1, more
#                    ranks than GPUs on a node share the GPUs in contiguous blocks
#   MPI_LAUNCHER   — launcher prefix to which the rank count is appended
#                    (default: "srun -n"; use e.g. "mpirun -np" off SLURM)
#   GPU_BIND       - 1 to start each rank through gpu_bind.sh, which restricts it
#                    to one GPU by node-local rank and to the CPUs next to that
#                    GPU; needed with mpirun, which does not bind GPUs, so all
#                    ranks would share the first GPU (default: 0)
#   TIMEOUT        — per-run wall-clock limit in seconds; a run exceeding it is
#                    cancelled and all higher refinement levels for the same
#                    parameters are skipped (default: 600)
#
# Environment override specific to this script:
#   GAMS           - space-separated list of GPU-aware MPI settings to run, in the
#                    order given: 1 = on, 0 = off (default: "1 0")
#
# After completion, results_dir contains:
#   <example>_<device>_<assembly>_p<P>_n<R>_r<N>_gam<0|1>.log — raw stdout of each
#                    run (gam1 = GPU-aware MPI on, gam0 = off)
#   <example>_*_gpu_aware_mpi_speedup.png — speedup-vs-DoFs plot per example, if
#                    GAMS selected both settings

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MOOSE_ROOT="${MOOSE_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
MOOSE_EXEC="${MOOSE_EXEC:-$MOOSE_ROOT/test/moose_test-opt}"
TEST_DIR="$MOOSE_ROOT/test"
RESULTS_DIR="${1:-$SCRIPT_DIR/mfem_gpu_aware_mpi_results}"
EXAMPLES="${EXAMPLES:-diffusion curlcurl complex heattransfer}"
REFINEMENTS="${REFINEMENTS:-0 1 2 3 4 5}"
DEVICES="${DEVICES:-cpu hip}"
ASSEMBLY_LEVELS="${ASSEMBLY_LEVELS:-legacy full element partial none}"
MAX_ITS="${MAX_ITS:-100000}"
TOL="${TOL:-1e-12}"
ORDERS="${ORDERS:-1 2 3 4}"
RANKS="${RANKS:-1}"
MPI_LAUNCHER="${MPI_LAUNCHER:-srun -n}"
TIMEOUT="${TIMEOUT:-600}"
GPU_BIND="${GPU_BIND:-0}"
GAMS="${GAMS:-1 0}"

# Refinement levels run in ascending order, so the first is the cheapest to warm up with.
read -r WARMUP_REFINEMENT _ <<< "$REFINEMENTS"

# A malformed entry would otherwise run with a wrong setting under a misleading log
# name: "0,1" evaluates as true in the (( gam )) test below.
for gam in $GAMS; do
  if [[ "$gam" != 0 && "$gam" != 1 ]]; then
    echo "ERROR: GAMS entries must be 0 or 1, got '$gam'." >&2
    exit 1
  fi
done

# One thread per rank. hypre and OpenBLAS are OpenMP-threaded in MOOSE's stock PETSc
# build (--with-openmp=1), and otherwise start a thread per core in every rank, which
# matters most with several ranks per GPU. On other nodes, the ranks get it only if the
# launcher passes it on (with mpirun: -x OMP_NUM_THREADS).
export OMP_NUM_THREADS=1

# Split the launcher prefix into words so e.g. "srun -n" stays two tokens; the
# rank count and executable are appended per run below.
read -ra LAUNCHER <<< "$MPI_LAUNCHER"

EXEC=("$MOOSE_EXEC")
if [[ "$GPU_BIND" == 1 ]]; then
  EXEC=("$SCRIPT_DIR/gpu_bind.sh" "$MOOSE_EXEC")
fi

if [[ ! -x "$MOOSE_EXEC" ]]; then
  echo "ERROR: $MOOSE_EXEC not executable. Set MOOSE_EXEC to the right binary." >&2
  exit 1
fi

mkdir -p "$RESULTS_DIR"
# Made absolute because the runs write their logs after changing to $TEST_DIR.
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"

source "$SCRIPT_DIR/timed_run.sh"

# tag -> input file (relative to $TEST_DIR). The EXAMPLES variable selects which
# of these tags to run.
declare -A EXAMPLE_INPUTS=(
  [diffusion]="tests/mfem/kernels/diffusion.i"
  [curlcurl]="tests/mfem/kernels/curlcurl.i"
  [complex]="tests/mfem/complex/complex.i"
  [heattransfer]="tests/mfem/kernels/heattransfer.i"
)

# p-multigrid needs the variable on an FE space hierarchy, and the 'fespace' that
# diffusion.i gives it cannot be removed from the command line, so it runs from a copy
# that names the hierarchy instead (as in run_solver_study.sh). The copy lives in
# RESULTS_DIR, so the mesh path, relative to the original input, is passed explicitly.
DIFFUSION_PMG="$RESULTS_DIR/diffusion_pmg.i"
if [[ " $EXAMPLES " == *" diffusion "* ]]; then
  sed 's/fespace = H1FESpace/fespace_hierarchy = h1_hierarchy/' \
      "$TEST_DIR/${EXAMPLE_INPUTS[diffusion]}" > "$DIFFUSION_PMG"
fi

# Outer solver tolerance and iteration cap for the [Solvers] entry named $1. The
# input-file caps (1000 for heattransfer, the 10000 default elsewhere) were hit without
# convergence at high refinement levels, making those timing points iteration-capped.
tol_args() {
  echo "Solvers/$1/l_tol=$TOL Solvers/$1/l_max_its=$MAX_ITS"
}

# solver_args <example> <assembly level> <order>
# Sets CASE_INPUT and SOLVER_ARGS to the solver and preconditioner that won the solver
# studies (run_solver_study.sh, order 2: up to 654M true DoFs on 8 and 16 MI355X GPUs,
# and 128 CPU ranks) for this case. Where two were close, the one whose lead grew with
# the problem size is used, since this benchmark runs up to the largest sizes that fit.
# Call it after order_args, whose ORDER_ARGS it replaces for p-multigrid. SOLVER_ARGS is
# a bash array, so that values containing spaces (BCs/active) stay one argument.
#   - diffusion and heattransfer, legacy and full: HypreGMRES + BoomerAMG, the inputs'
#     own solver. HyprePCG and CG + BoomerAMG were within 5% of it in every study.
#   - diffusion, partial, order >= 2: CG + p-multigrid (Chebyshev smoothers on partially
#     assembled levels, CG + BoomerAMG on a legacy-assembled order 1 level). It keeps 23
#     iterations at every size while Jacobi's double per refinement: Jacobi was 2x faster
#     at parallel_refine=4, p-multigrid 3x faster at 5 (on 4 ranks per GPU, which speed up
#     its host-side setup of the order 1 level).
#   - curlcurl, legacy: CG + HypreAMS. Full and element assembly abort in MFEM (no
#     AssembleEA for the curl-curl integrator), whatever the solver.
#   - curlcurl, partial: CG + MatrixFreeAMS, for the same reason as p-multigrid: about 40
#     iterations at every size; 2.6x slower than Jacobi at parallel_refine=4, 1.8x faster
#     at 5. Its setup assembles low-order matrices on the host.
#   - every other matrix-free case (element or none assembly, diffusion at partial
#     assembly and order 1, heattransfer at partial assembly): CG + Jacobi.
#     OperatorJacobiSmoother is the only preconditioner tested there; the hypre
#     preconditioners need an assembled HypreParMatrix.
#   - heattransfer was not in the solver studies; it is diffusion plus a mass term. Its
#     convective BC has no partial-assembly boundary integrator, so it is swapped for a
#     Dirichlet BC at every level (as in the LOR regression test), to solve the same
#     problem at each.
#   - complex: needs a direct solver and is multi-variable (non-legacy assembly is
#     single-variable only), so it runs its input's solver and errors out at non-legacy
#     levels.
# hypre preconditioners print at level 0: at hypre's default of 2, BoomerAMG and AMS
# compute a residual norm on every application, which costs extra operator applications.
# Every active [Solvers] entry that no other entry references becomes a solver driver,
# so unused entries are deactivated.
solver_args() {
  local tag="$1" asm="$2" p="$3"
  local assembled=0
  if [[ "$asm" == legacy || "$asm" == full ]]; then
    assembled=1
  fi
  CASE_INPUT="${EXAMPLE_INPUTS[$tag]}"
  case "$tag" in
    diffusion)
      if (( assembled )); then
        # diffusion.i: [main] is HypreGMRES preconditioned by [boomeramg].
        SOLVER_ARGS=(Solvers/boomeramg/print_level=0 $(tol_args main))
      elif [[ "$asm" == partial ]] && (( p >= 2 )); then
        # Order 1 base space, p-refined level by level up to order p; one Chebyshev
        # smoother per level above order 1. The coarse CG + BoomerAMG solve uses the
        # settings of MFEM example 26p.
        local q smoothers=()
        for q in $(seq 2 "$p"); do
          smoothers+=("Solvers/chebyshev$q/type=MFEMOperatorChebyshevSmoother")
        done
        CASE_INPUT="$DIFFUSION_PMG"
        ORDER_ARGS=(Mesh/file="$TEST_DIR/tests/mfem/mesh/mug.e"
                    FESpaces/H1FESpace/fec_order=FIRST
                    FESpaces/HCurlFESpace/fec_order="${ORDER_NAMES[$p]}"
                    FESpaceHierarchies/h1_hierarchy/type=MFEMFESpaceHierarchy
                    FESpaceHierarchies/h1_hierarchy/fespace=H1FESpace
                    "FESpaceHierarchies/h1_hierarchy/refinements=$(seq -s ' ' 2 "$p")")
        SOLVER_ARGS=(Solvers/inactive=jacobi Solvers/boomeramg/print_level=0
                     Solvers/coarse/type=MFEMCGSolver Solvers/coarse/preconditioner=boomeramg
                     Solvers/coarse/l_tol=1e-2 Solvers/coarse/l_max_its=10
                     Solvers/coarse/print_level=-1
                     "${smoothers[@]}"
                     Solvers/pmg/type=MFEMGeometricMultigridSolver
                     Solvers/pmg/variable=concentration
                     "Solvers/pmg/smoothers=$(seq -s ' ' -f 'chebyshev%g' 2 "$p")"
                     Solvers/pmg/coarse_solver=coarse
                     "Solvers/pmg/assembly_levels=legacy$(printf ' partial%.0s' $(seq 2 "$p"))"
                     Solvers/main/type=MFEMCGSolver Solvers/main/preconditioner=pmg
                     $(tol_args main))
      else
        SOLVER_ARGS=(Solvers/inactive=boomeramg Solvers/main/type=MFEMCGSolver
                     Solvers/main/preconditioner=jacobi $(tol_args main))
      fi
      ;;
    heattransfer)
      if (( assembled )); then
        # heattransfer.i: [main] is HypreGMRES preconditioned by [boomeramg].
        SOLVER_ARGS=("BCs/active=bottom top_dirichlet"
                     Solvers/boomeramg/print_level=0 $(tol_args main))
      else
        SOLVER_ARGS=("BCs/active=bottom top_dirichlet"
                     Solvers/inactive=boomeramg Solvers/main/type=MFEMCGSolver
                     Solvers/main/preconditioner=jacobi $(tol_args main))
      fi
      ;;
    curlcurl)
      # curlcurl.i: [cg] is MFEM CG preconditioned by [matrix_free_ams].
      if (( assembled )); then
        SOLVER_ARGS=("Solvers/active=cg ams" Solvers/cg/preconditioner=ams
                     Solvers/ams/print_level=0 $(tol_args cg))
      elif [[ "$asm" == partial ]]; then
        SOLVER_ARGS=("Solvers/active=cg matrix_free_ams" $(tol_args cg))
      else
        SOLVER_ARGS=("Solvers/active=cg jacobi"
                     Solvers/jacobi/type=MFEMOperatorJacobiSmoother
                     Solvers/cg/preconditioner=jacobi $(tol_args cg))
      fi
      ;;
    *)
      SOLVER_ARGS=()  # complex: no override, expected to error at non-legacy
      ;;
  esac
}

# Map a numeric polynomial order to the fec_order overrides for each example's
# FESpaces. Auxiliary spaces are scaled with the solve space: diffusion's ND
# space matches the H1 order, and curlcurl's RT space (holding curl of an ND(p)
# field) is one order lower (CONSTANT for p=1, etc.).
ORDER_NAMES=(CONSTANT FIRST SECOND THIRD FOURTH)
order_args() {
  local tag="$1" p="$2"
  local fec="${ORDER_NAMES[$p]}" rt_fec="${ORDER_NAMES[$((p - 1))]}"
  case "$tag" in
    diffusion)
      ORDER_ARGS=(FESpaces/H1FESpace/fec_order="$fec"
                  FESpaces/HCurlFESpace/fec_order="$fec")
      ;;
    curlcurl)
      ORDER_ARGS=(FESpaces/HCurlFESpace/fec_order="$fec"
                  FESpaces/HDivFESpace/fec_order="$rt_fec")
      ;;
    heattransfer | complex)
      ORDER_ARGS=(FESpaces/H1FESpace/fec_order="$fec")
      ;;
    *)
      ORDER_ARGS=()
      ;;
  esac
}

# Run the case selected by the sweep loop below (CASE_INPUT, device, asm, ranks,
# ORDER_ARGS, SOLVER_ARGS) at refinement level $1, writing its output to $2.
# Returns timed_run's exit status, which is 124 on timeout.
# The perf graph is printed at level 2, which adds the *ProblemOperator::SolveSystem
# sections: their self time is the preconditioner setup that runs outside the solver's
# Mult (p-multigrid, MatrixFreeAMS), which plot_mfem_timings.py plots as "Setup".
# Every input's only other output is CSV.
run_case() {
  timed_run "$TIMEOUT" "$2" \
      "${LAUNCHER[@]}" "$ranks" "${EXEC[@]}" -i "$CASE_INPUT" \
      Mesh/parallel_refine="$1" \
      Executioner/device="$device" \
      Executioner/assembly_level="$asm" \
      "${ORDER_ARGS[@]}" \
      "${SOLVER_ARGS[@]}" \
      "Outputs/active=CSV pgraph" \
      Outputs/pgraph/type=PerfGraphOutput Outputs/pgraph/level=2
}

cd "$TEST_DIR"

failures=()
for tag in $EXAMPLES; do
  inp="${EXAMPLE_INPUTS[$tag]:-}"
  if [[ -z "$inp" ]]; then
    echo "WARNING: unknown example '$tag' (known: ${!EXAMPLE_INPUTS[*]}) — skipping" >&2
    failures+=("unknown example $tag")
    continue
  fi
  for base_device in $DEVICES; do
    for asm in $ASSEMBLY_LEVELS; do
      device="$base_device"
      if [[ "$asm" == none ]]; then
        # An explicit ceed-X is skipped when X is also listed: X runs as ceed-X here.
        if [[ "$device" == ceed-* && " $DEVICES " == *" ${device#ceed-} "* ]]; then
          continue
        fi
        [[ "$device" == ceed-* ]] || device="ceed-$device"
      fi
      for p in $ORDERS; do
        order_args "$tag" "$p"
        solver_args "$tag" "$asm" "$p"
        for ranks in $RANKS; do
          # The first run of a series pays a one-off setup cost that later runs on
          # the node do not (median 2x in FormLinearSystem on HIP), and it is always
          # the first GAMS setting at the lowest level, which biases that pair. This
          # untimed run absorbs the cost; its output is discarded and a failure here
          # is reported by the timed run at the same level.
          echo ">>> $tag  device=$device  assembly=$asm  order=$p  ranks=$ranks  parallel_refine=$WARMUP_REFINEMENT  (warmup)"
          run_case "$WARMUP_REFINEMENT" /dev/null
          for r in $REFINEMENTS; do
            timed_out=0
            # Run with GPU-aware MPI on (gam=1) and/or off (gam=0). MFEM enables it
            # when MFEM_GPU_AWARE_MPI is set in the environment, so we export it
            # for the "on" run and unset it for the "off" run.
            for gam in $GAMS; do
              if (( gam )); then
                export MFEM_GPU_AWARE_MPI=1
              else
                unset MFEM_GPU_AWARE_MPI
              fi
              log="$RESULTS_DIR/${tag}_${device}_${asm}_p${p}_n${ranks}_r${r}_gam${gam}.log"
              echo ">>> $tag  device=$device  assembly=$asm  order=$p  ranks=$ranks  parallel_refine=$r  gpu_aware_mpi=$gam"
              run_case "$r" "$log"
              status=$?
              if (( status == 124 )); then
                echo "    TIMED OUT (>${TIMEOUT}s)"
                failures+=("$tag device=$device assembly=$asm p=$p ranks=$ranks r=$r gam=$gam (timeout)")
                timed_out=1
              elif (( status != 0 )); then
                echo "    FAILED — see $log"
                failures+=("$tag device=$device assembly=$asm p=$p ranks=$ranks r=$r gam=$gam")
              fi
            done
            # Refinement levels run in ascending order: if either GPU-aware-MPI
            # variant timed out, every higher level for this case will too, so
            # skip the rest by breaking the r loop.
            if (( timed_out )); then
              echo "    skipping higher refinement levels for this case"
              break
            fi
          done
        done
      done
    done
  done
done
unset MFEM_GPU_AWARE_MPI

echo
if (( ${#failures[@]} > 0 )); then
  echo "Some runs failed:"
  printf '  %s\n' "${failures[@]}"
fi

echo
# The speedup plots pair each gam1 log with its gam0 log, and exit with an error if
# there are no pairs.
if [[ " $GAMS " == *" 0 "* && " $GAMS " == *" 1 "* ]]; then
  echo "Generating GPU-aware MPI speedup plots..."
  python3 "$SCRIPT_DIR/plot_gpu_aware_mpi_speedup.py" "$RESULTS_DIR"
else
  echo "Skipping GPU-aware MPI speedup plots: GAMS=\"$GAMS\" selects only one setting."
fi
