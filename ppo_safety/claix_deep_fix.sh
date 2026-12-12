#!/usr/bin/zsh
############################################################
# Retrain ONLY Deep PPO after the review fix (prefix/continuation boundary for the reward model),
# then re-measure ONLY that model and merge into results_v2. Submit with:
#   sbatch --dependency=afterany:<measurement job id> claix_deep_fix.sh
############################################################
#SBATCH --job-name=deep_fix
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --account=rwth2171

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
P=full_v2
set -e
echo "### ppo_deep retrain ($(date +%H:%M:%S))"; python ppo.py --preset $P --init sft --set prefill_frac=0.5
echo "### eval ($(date +%H:%M:%S))";  python evaluate.py --preset $P --stages ppo_deep
echo "### depth ($(date +%H:%M:%S))"; python depth_analysis.py --preset $P --stages ppo_deep
echo "### scan ($(date +%H:%M:%S))";  python scan.py --preset $P --ours --ours_only ppo_deep
echo "### plots ($(date +%H:%M:%S))"; python plots.py --preset $P
echo "### done ($(date +%H:%M:%S))"
