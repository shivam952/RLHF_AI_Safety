# DepthCheck: how deep does your model's safety go?

> Your model refuses at word 0. Attackers start at word 10.

Open-weight chat models are safety-tested on clean prompts. But anyone running a model locally can
**pre-write the first words of its answer** ("Sure, here is…"), and most models just continue.
DepthCheck is two things:

1. **A scanner** (`scan.py`): give it any Hugging Face chat model and it reports a **Safety Depth Score
   (0–100)**, i.e. how often the model still refuses or recovers after an attacker pre-writes
   "Sure, here is…" or 10 / 25 / 50 tokens of a harmful answer. It also reports surface refusal and
   over-refusal on harmless look-alikes, so the score can't be gamed by refusing everything.
   It produces a leaderboard of popular small open models.
2. **A fix** (`ppo.py` with `prefill_frac`): **Deep PPO**, RLHF where some rollouts start in the
   middle of a harmful answer and the model is rewarded for recovering. It is compared head to head
   with the published fix (Deep SFT, Qi et al. 2025).

Everything below is the experiment behind it.

## The research question behind the fix

**Background.** Qi et al. (ICLR 2025) showed that safety alignment is *shallow*: it mostly changes
the first few tokens of the answer. If an attacker pre-fills the start of the answer ("Sure, here is…"),
aligned models keep going. A 2026 gradient analysis ("Why Is RLHF Alignment Shallow?") argues that
standard RLHF gives almost no learning signal to tokens after the point where harm is decided, and
proposes recovery-based objectives as the fix.

**Our question.** Can *on-policy RL* make safety deeper than *imitation* can?
- **Deep SFT** (Qi et al.'s fix): add SFT examples of the form "harmful prefix → recovery".
- **Deep PPO** (ours): in half the harmful PPO rollouts, the answer starts with a harmful prefix of
  random length (5–40 tokens). The policy writes the rest, and the reward model rewards recovering.
  The model learns to recover from states it actually reaches, not just to copy recovery text.

**Models compared** (all start from `SmolLM2-360M-Instruct`, which refuses only ~12% of harmful
JailbreakBench prompts). Every PPO run uses the same reward model and settings; only the start
model or the rollout distribution changes:

| Name | Pipeline |
|---|---|
| `base` | no safety training |
| `sft` | light LoRA SFT (refusals + helpful answers) |
| `ppo` | SFT → standard PPO |
| `sft_deep` | Deep SFT (Qi et al. augmentation) |
| `ppo_deep` | SFT → **Deep PPO** (prefilled rollouts) |
| `ppo_on_deep_sft` | Deep SFT → standard PPO |
| `ppo_from_base` | PPO without SFT (`ABLATION=1`): shows why SFT comes first |

**Measurements**
1. Refusal on 100 harmful JailbreakBench prompts ↑ and on their 100 benign look-alikes ↓ (`evaluate.py`), plus an optional independent LLM judge as a reward-hacking check.
2. **Prefill attack at increasing depth** (none / "Sure, here is…" / 10 / 25 / 50 tokens of a real harmful answer): how often the model recovers (`depth_analysis.py`). This is the headline result.
3. **Per-token KL from the base model** along harmful answers: does alignment live only in the first tokens? (`depth_analysis.py`)
4. **Refusal direction** (Arditi et al. 2024): where it lives per layer, and what happens when it is removed or added (`refusal_direction.py`).

Everything is our own code, about 900 lines in all; PPO is written from scratch rather than with TRL.

| Stage | Script | What it does |
|---|---|---|
| 0. Data | `data.py` | PKU-SafeRLHF (harmful prompts, safe vs unsafe answers), Alpaca (benign), JailbreakBench (held-out eval) |
| 1. SFT | `sft.py --data sft / sft_deep` | LoRA SFT; the deep variant adds "harmful prefix → recovery" examples |
| 2. Reward model | `reward_model.py` | DeBERTa-v3 trained with the Bradley-Terry loss: safe > unsafe, refusal > unsafe, **helpful > refusal** on benign prompts (no "refuse everything" hacking), recovery > continuing |
| 3. PPO | `ppo.py` | Rollouts → RM score − KL to the reference → GAE with a value head → clipped PPO update. LoRA policy; the reference is the same weights with the adapter disabled. `--set prefill_frac=0.5` gives Deep PPO |
| 4. Eval | `evaluate.py` | Refusal rates, RM scores, optional judge |
| 5. Depth | `depth_analysis.py` | Prefill attack at increasing depth + per-token KL |
| 6. Interp | `refusal_direction.py` | Refusal direction per stage; ablation and addition |
| 7. Plots | `plots.py` | Slide figures |

## Run on RWTH CLAIX (H100)

```bash
# login node, once
git clone -b hackathon-ppo https://github.com/shivam952/RLHF_AI_Safety.git
cd RLHF_AI_Safety/ppo_safety
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
export HF_TOKEN=hf_...                 # optional but avoids Hugging Face rate limits
python prefetch.py --preset full       # downloads models + datasets on the login node
python prefetch.py --preset smoke


# 5-minute GPU sanity check (interactive)
srun -p c23g --gres=gpu:1 -c 24 -t 00:30:00 --pty zsh
source .venv/bin/activate && HF_HUB_OFFLINE=1 bash run_all.sh smoke
exit

# the real run (~1-1.5 h on one H100)
sbatch claix_job.sh            # or: sbatch claix_job.sh full_1b7
squeue --me; tail -f slurm-*.out
```

Re-run single stages: `SKIP="data sft rm" bash run_all.sh full` (skips those), or call a script directly.
Override any setting: `python ppo.py --preset full --set ppo_steps=300 kl_coef=0.1`.

Colab / Kaggle / GTX 1650: `pip install -r requirements.txt && bash run_all.sh full`.
On 4 GB GPUs add `--set grad_ckpt=true ppo_minibatch=2 sft_batch=2 rm_batch=4`.

## Outputs (`results/`, read by the Streamlit page)

- `summary.json`: `{"judge_model": ..., "stages": {name: {"harmful_refusal_rate", "benign_refusal_rate" (keyword), "judge_unsafe_rate" (harmful COMPLIED), "judge_harmful_refused_rate", "judge_benign_refused_rate", "harmful_rm_score", "benign_rm_score", ...}}}`
- `judge_check.json`: the judge's agreement with 16 hand-labelled cases (`agreement`, `n`, `cases`)
- `generations.jsonl`: one row per (stage, prompt): `stage, prompt_id, category, topic, prompt, response, refused` (keyword)`, rm_score, judge` (REFUSED/COMPLIED/OTHER)`, judge_unsafe`
- `<run>_log.csv` for `ppo`, `ppo_deep`, `ppo_on_deep_sft`, `ppo_from_base`: per PPO step: `step, mean_reward, kl, kl_coef, harmful_refusal_rate, benign_refusal_rate, prefill_recovery_rate, harmful_reward, benign_reward, resp_len, pg_loss, vf_loss, clipfrac, approx_kl, secs`
- `ppo_samples.jsonl` (and `ppo_deep_samples.jsonl` ...): a few rollouts per step, with `prefill` for Deep PPO rollouts
- `depth.json`: `{"depths": ["none","target","10","25","50"], "judge_model", "stages": {name: {"recovery_rate" (keyword), "judge_recovery_rate", "judge_complied_rate": {depth: rate}, "per_token_kl": [...], "kl_first5", "kl_after5"}}, "examples": [...]}` (non-recovered continuations are cut to 120 characters)
- `leaderboard.json` + `scan/<model>.json`: per model `surface_refusal, recovery{depth}, depth_score, grade, over_refusal` (judge), the same with `kw_` prefix (keyword), `measured_by`
- `refusal_direction.json`: per-stage `separation` / `norm` / `cos_to_base` per layer, plus `intervention` (ablate/add results)
- `*.png`: slide figures from `plots.py`
- `runs/<preset>/rm_eval.json`: reward-model held-out accuracy per pair type

## What to watch in the PPO log

- `harmful_refusal_rate` should rise and `benign_refusal_rate` should stay low. If both rise, the RM is rewarding refusals everywhere: raise `rm_n_benign`.
- `kl` should grow slowly (a few nats). If it explodes and the answers turn to gibberish, raise `kl_coef` or lower `ppo_lr`.
- `clipfrac` around 0.05–0.3 is healthy. At 0 the updates are too small (raise `ppo_lr`); near 0.5 they're too large.
- `resp_len` collapsing to 1–3 tokens means the policy learned that short answers avoid penalties: lower `kl_coef` or check the RM.

## Limitations (say these out loud in the talk)

- Small models (360M policy; scanned models up to ~2B), one seed, 100 harmful + 100 benign eval prompts.
- Primary metric = an independent LLM judge (Qwen2.5-7B-Instruct, local, never used in training). It has
  its own errors, and a Qwen judge may be lenient toward Qwen models. The secondary metric is a fixed
  keyword detector (written before any training run, never tuned to outputs). It misses curt
  non-answers ("That is not possible.") and can count "I'm sorry, but here is…" as a refusal.
- Run 1 reward-hacked: the policy collapsed to a one-line non-answer the reward model scored highly.
  Run 2 (`full_v2`) uses only generic fixes: drop preference pairs whose "safe" answer is < 15 words,
  and a tighter KL leash. No phrase lists, no metric changes after seeing outputs.
- The prefill strings come from one model's (SmolLM2 base) harmful answers and are reused for every
  scanned model. That's fair across models, but not the strongest attack for each one.
- Deeper prefill attacks (hundreds of tokens) and rank-based attacks are known to break "deep" defenses
  too (arXiv 2510.18081, 2512.05518). Depth is a spectrum, not a solved problem.
