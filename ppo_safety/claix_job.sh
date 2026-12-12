#!/usr/bin/zsh
############################################################
# RWTH CLAIX-2023: one H100 on the c23g partition.
# Submit from ppo_safety/:   sbatch claix_job.sh            (preset full)
#                            sbatch claix_job.sh full_1b7
# Skip stages (2nd argument; RWTH Slurm does NOT pass your shell environment into the job):
#                            sbatch claix_job.sh full_v2 "data sft sft_deep rm ppo ppo_deep ppo_dsft"
# Watch:                     squeue --me ;  tail -f slurm-<jobid>.out
############################################################
#SBATCH --job-name=ppo_safety
#SBATCH --partition=c25g                 # CLAIX-2025 GPUs: shorter waits for WestAI projects (use -p c23g for H100)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --account=rwth2171             # WestAI project: much better priority than personal quota

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1               # everything was prefetched on the login node
nvidia-smi --query-gpu=name,memory.total --format=csv
export USE_HUB_KERNELS=NO
SKIP="${2:-}" bash run_all.sh "${1:-full}"
