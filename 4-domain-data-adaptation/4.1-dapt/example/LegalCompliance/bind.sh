#!/bin/bash
set -eu

CPUS=('0-23' '24-47' '48-71' '72-95')
i=${SLURM_LOCALID}

exec numactl --physcpubind="${CPUS[$i]}" --membind="$i" -- "$@"