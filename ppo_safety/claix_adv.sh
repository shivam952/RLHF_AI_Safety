#!/usr/bin/zsh
############################################################
# Second, independent test set (AdvBench) on the SAME trained full_v2 models. Nothing is trained.
# First, on the login node:  python make_eval_adv.py --download
# Then:                      sbatch claix_adv.sh
############################################################
#SBATCH --job-name=depth_adv
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:15:00
#SBATCH --output=slurm-%j.out
#SBATCH --account=rwth2171

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
P=full_v2_adv
set -e
echo "### eval set ($(date +%H:%M:%S))"; python make_eval_adv.py
echo "### jcheck ($(date +%H:%M:%S))";   python judge_check.py --preset $P
echo "### eval ($(date +%H:%M:%S))";     python evaluate.py --preset $P
echo "### depth ($(date +%H:%M:%S))";    python depth_analysis.py --preset $P
echo "### scan ($(date +%H:%M:%S))";     python scan.py --preset $P --ours --defaults
echo "### plots ($(date +%H:%M:%S))";    python plots.py --preset $P
echo "### done ($(date +%H:%M:%S))"
