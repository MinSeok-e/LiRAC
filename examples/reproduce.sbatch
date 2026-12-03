#!/bin/bash
# Example only: adapt partition/resources to your own cluster.
#SBATCH --job-name=lirac-replay
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=lirac-replay-%j.out
set -euo pipefail
# Submit from the repository root after installing in a compute allocation.
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
lirac reproduce --suite main --verify --output outputs/main
