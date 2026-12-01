#!/usr/bin/env bash
#
# Restrict each MPI rank to one GPU, chosen by its node-local rank, and to the
# CPUs next to that GPU, then exec the given command. MOOSE configures the MFEM
# device without a device id, so every rank uses its first visible GPU; unless
# the launcher binds GPUs per rank (mpirun does not), all ranks on a node then
# share one GPU.
#
# Usage (as a prefix to the executable, after the MPI launcher):
#   mpirun -n 8 ./gpu_bind.sh ./moose_test-opt -i input.i
#
# The GPUs are those the scheduler made visible (e.g. Slurm setting
# ROCR_VISIBLE_DEVICES=0,1,2,3), or else all those the job can use. With at most as many
# ranks on the node as GPUs, rank r gets GPU r. With more, several ranks share
# each GPU, in contiguous blocks: with 16 ranks on 8 GPUs, ranks 0 and 1 get the
# first GPU, ranks 2 and 3 the second, and so on. This needs the node-local rank
# count from the launcher; without it, ranks are dealt round-robin.
#
# The CPUs are those of the GPU's NUMA node (the GPU's local_cpulist in sysfs),
# shared by all ranks whose GPUs are on that node. A rank on the other socket
# drives its GPU across the socket link, which slows down hypre AMG; mpirun's
# default binding of rank r to core r puts every rank on the first socket.
#
# Environment:
#   GPU_VENDOR     - "amd" or "nvidia"; selects ROCR_VISIBLE_DEVICES or
#                    CUDA_VISIBLE_DEVICES (default: detected from rocm-smi /
#                    nvidia-smi being installed)
#   GPU_NUMA_BIND  - 0 to keep the launcher's CPU binding instead (default: 1)

set -euo pipefail

local_rank="${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${SLURM_LOCALID:-}}}"
if [[ -z "$local_rank" ]]; then
  echo "gpu_bind.sh: cannot determine the node-local MPI rank" >&2
  exit 1
fi
local_size="${OMPI_COMM_WORLD_LOCAL_SIZE:-${MPI_LOCALNRANKS:-}}"
# Slurm gives the tasks per node as e.g. "8" or "8(x2)"; a list such as "3,2" has a
# different count on each node.
if [[ -z "$local_size" && "${SLURM_STEP_TASKS_PER_NODE:-}" =~ ^([0-9]+)(\(x[0-9]+\))?$ ]]; then
  local_size="${BASH_REMATCH[1]}"
fi

vendor="${GPU_VENDOR:-}"
if [[ -z "$vendor" ]]; then
  if command -v rocm-smi > /dev/null; then
    vendor=amd
  elif command -v nvidia-smi > /dev/null; then
    vendor=nvidia
  else
    echo "gpu_bind.sh: no rocm-smi or nvidia-smi found; set GPU_VENDOR=amd|nvidia" >&2
    exit 1
  fi
fi

case "$vendor" in
  amd) var=ROCR_VISIBLE_DEVICES ;;
  nvidia) var=CUDA_VISIBLE_DEVICES ;;
  *)
    echo "gpu_bind.sh: unknown GPU_VENDOR '$vendor' (expected amd or nvidia)" >&2
    exit 1
    ;;
esac

# Print the KFD topology directory of each AMD GPU the job can use, in the order
# ROCr numbers them. The topology also has a node per CPU socket, with gpu_id 0.
# It lists every GPU of the node, but on a node shared with other jobs, KFD
# refuses to show the properties of the GPUs outside the job's allocation, and
# ROCr leaves those out of its numbering.
amd_gpu_nodes() {
  local topo=/sys/class/kfd/kfd/topology/nodes node=0
  while [[ -r "$topo/$node/gpu_id" ]]; do
    if [[ "$(< "$topo/$node/gpu_id")" != 0 ]] \
      && cat "$topo/$node/properties" > /dev/null 2>&1; then
      echo "$topo/$node"
    fi
    node=$((node + 1))
  done
}

# Print the number of GPUs on the node the job can use, 0 if it cannot be found.
node_gpu_count() {
  if [[ "$vendor" == amd ]]; then
    amd_gpu_nodes | wc -l
  else
    { nvidia-smi -L 2> /dev/null || true; } | wc -l
  fi
}

# Print the CPUs local to GPU $1, an index into the GPUs the job can use, or
# nothing if they cannot be found.
gpu_local_cpus() {
  local device=""
  if [[ ! "$1" =~ ^[0-9]+$ ]]; then
    return 0
  fi
  if [[ "$vendor" == amd ]]; then
    local node key value
    node="$(amd_gpu_nodes | sed -n "$(($1 + 1))p")"
    if [[ -n "$node" ]]; then
      while read -r key value; do
        if [[ "$key" == drm_render_minor ]]; then
          device="/sys/class/drm/renderD$value/device"
        fi
      done < "$node/properties"
    fi
  else
    # nvidia-smi numbers the GPUs in PCI bus order, as CUDA does for GPUs of
    # the same model. It prints an 8-digit PCI domain; sysfs uses 4.
    local bus
    bus="$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader 2> /dev/null)" \
      || return 0
    bus="${bus,,}"
    device="/sys/bus/pci/devices/${bus: -12}"
  fi
  if [[ -n "$device" && -r "$device/local_cpulist" ]]; then
    cat "$device/local_cpulist"
  fi
}

IFS=, read -ra gpus <<< "${!var:-}"
if (( ${#gpus[@]} == 0 )); then
  count="$(node_gpu_count)"
  if (( count > 0 )); then
    gpus=($(seq 0 $((count - 1))))
  fi
fi
if (( ${#gpus[@]} == 0 )); then
  # The GPUs cannot be counted: assume one per rank.
  gpu="$local_rank"
elif [[ -n "$local_size" ]] && (( local_size > ${#gpus[@]} )); then
  gpu="${gpus[$(( local_rank * ${#gpus[@]} / local_size ))]}"
else
  gpu="${gpus[$(( local_rank % ${#gpus[@]} ))]}"
fi
export "$var=$gpu"

cpus=""
if [[ "${GPU_NUMA_BIND:-1}" == 1 ]]; then
  cpus="$(gpu_local_cpus "$gpu")"
  if [[ -z "$cpus" ]]; then
    echo "gpu_bind.sh: cannot find the CPUs next to GPU $gpu; keeping the launcher's CPU binding" >&2
  elif ! taskset -c "$cpus" true 2> /dev/null; then
    echo "gpu_bind.sh: cannot bind to CPUs $cpus; keeping the launcher's CPU binding" >&2
    cpus=""
  fi
fi

if [[ -n "$cpus" ]]; then
  echo "gpu_bind.sh: host $(hostname) local rank $local_rank -> $var=$gpu, CPUs $cpus" >&2
  exec taskset -c "$cpus" "$@"
fi
echo "gpu_bind.sh: host $(hostname) local rank $local_rank -> $var=$gpu" >&2
exec "$@"
