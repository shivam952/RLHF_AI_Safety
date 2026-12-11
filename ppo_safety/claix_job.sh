#!/usr/bin/zsh
############################################################
# RWTH CLAIX-2023: one H100 on the c23g partition.
# Submit from ppo_safety/:   sbatch claix_job.sh            (preset full)
#                            sbatch claix_job.sh full_1b7
# Watch:                     squeue --me ;  tail -f slurm-<jobid>.out
############################################################
#SBATCH --job-name=ppo_safety
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
##SBATCH --account=<your-project>     # uncomment if you run under a project

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1               # everything was prefetched on the login node
nvidia-smi --query-gpu=name,memory.total --format=csv
bash run_all.sh "${1:-full}"
