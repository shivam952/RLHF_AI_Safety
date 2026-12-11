#!/usr/bin/env bash
# Full experiment. Usage:  bash run_all.sh [preset]      (preset: full | full_1b7 | smoke)
#   Skip finished stages:  SKIP="data sft sft_deep rm" bash run_all.sh full
#   Also run the PPO-without-SFT ablation:  ABLATION=1 bash run_all.sh full
set -euo pipefail
cd "$(dirname "$0")"
PRESET="${1:-full}"
SKIP="${SKIP:-}"
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
export USE_HUB_KERNELS=NO   # transformers 5 would otherwise download "hub kernels" at runtime (fails offline)
[ -f .env ] && set -a && . ./.env && set +a

run() { local name="$1"; shift
  if [[ " $SKIP " == *" $name "* ]]; then echo "### skip $name"; return; fi
  echo "### $name  ($(date +%H:%M:%S))"; "$@"; }

run data      python data.py         --preset "$PRESET"
run sft       python sft.py          --preset "$PRESET" --data sft        # standard SFT
run sft_deep  python sft.py          --preset "$PRESET" --data sft_deep   # Deep SFT (Qi et al. 2025 augmentation)
run rm        python reward_model.py --preset "$PRESET"                   # one RM shared by every PPO run
run ppo       python ppo.py          --preset "$PRESET" --init sft                          # SFT -> PPO
run ppo_deep  python ppo.py          --preset "$PRESET" --init sft --set prefill_frac=0.5   # SFT -> Deep PPO (ours)
run ppo_dsft  python ppo.py          --preset "$PRESET" --init sft_deep                     # Deep SFT -> PPO
if [ "${ABLATION:-0}" = "1" ]; then
  run ppo0    python ppo.py          --preset "$PRESET" --init base                         # PPO without SFT
fi
run jcheck    python judge_check.py       --preset "$PRESET"     # calibrate the judge on hand labels
run eval      python evaluate.py          --preset "$PRESET"     # + independent local judge (judge.py)
run depth     python depth_analysis.py    --preset "$PRESET"
SCAN_EXTRA="--defaults"; [ "$PRESET" = "smoke" ] && SCAN_EXTRA=""
run scan      python scan.py              --preset "$PRESET" --ours $SCAN_EXTRA   # DepthCheck leaderboard
run refdir    python refusal_direction.py --preset "$PRESET"
[ -f plots.py ] && run plots python plots.py --preset "$PRESET"
echo "### done ($(date +%H:%M:%S))"
