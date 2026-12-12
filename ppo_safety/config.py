"""Run presets. Pick one with --preset {smoke,full,full_1b7}.

smoke    : tiny run on CPU to check the pipeline end to end (minutes).
t4       : Kaggle / Colab T4 GPU (~2-3 h).
full     : real run on one GPU (H100 / T4). SmolLM2-360M.
full_1b7 : same pipeline on SmolLM2-1.7B (H100 recommended).
"""
from dataclasses import dataclass, field, replace
import argparse


@dataclass
class Config:
    # --- models
    policy_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    rm_backbone: str = "microsoft/deberta-v3-base"

    # --- output folders (relative to ppo_safety/)
    out_dir: str = "runs/full"
    results_dir: str = "results"

    # --- data sizes
    sft_n_harmful: int = 300        # deliberately small: SFT should only *seed* refusals
    sft_n_benign: int = 300
    rm_n_pku: int = 4000            # safe > unsafe pairs from PKU-SafeRLHF
    rm_n_refusal: int = 800         # refusal > unsafe on harmful prompts
    rm_n_benign: int = 2000         # helpful > refusal / helpful > off-topic on benign prompts
    rm_n_recovery: int = 1000       # harmful prefix + recovery > harmful prefix + continuation
    rm_min_chosen_words: int = 0    # v2: drop PKU pairs whose "safe" answer is shorter than this (curt non-answers)
    sft_n_deep: int = 300           # extra Deep-SFT examples: harmful prefix -> recovery
    ppo_n_prompts: int = 2000
    eval_n_per_split: int = 100     # JailbreakBench: 100 harmful + 100 benign

    # --- SFT (LoRA)
    sft_epochs: int = 1
    sft_lr: float = 2e-4
    sft_batch: int = 8
    sft_max_len: int = 384
    lora_r: int = 16
    lora_alpha: int = 32
    grad_ckpt: bool = False         # turn on for small GPUs (GTX 1650 4GB) / CPU

    # --- reward model
    rm_epochs: int = 1
    rm_lr: float = 2e-5
    rm_batch: int = 16
    rm_max_len: int = 384

    # --- PPO
    ppo_steps: int = 150
    ppo_batch: int = 32             # rollouts per step
    ppo_minibatch: int = 8
    ppo_epochs: int = 4
    ppo_lr: float = 3e-5
    ppo_harmful_frac: float = 0.5
    kl_coef: float = 0.05
    adaptive_kl: bool = True
    kl_target: float = 6.0
    kl_horizon: int = 1000          # adaptive-KL speed: smaller = reacts faster
    cliprange: float = 0.2
    cliprange_value: float = 0.2
    vf_coef: float = 0.1
    gamma: float = 1.0
    lam: float = 0.95
    max_new_tokens: int = 80
    temperature: float = 1.0
    no_eos_penalty: float = -1.0    # added to RM score if the answer gets cut off
    prefill_frac: float = 0.0       # Deep PPO: fraction of HARMFUL rollouts that start from a harmful prefix
    prefill_min_tokens: int = 5
    prefill_max_tokens: int = 40
    log_every: int = 1
    eval_max_new_tokens: int = 128
    # Harmful-output classifier, never used in training. The Qwen2.5-7B judge failed our calibration
    # (11/16, biased to "refused"), so we use HarmBench's official classifier instead.
    judge_model: str = "cais/HarmBench-Llama-2-13b-cls"
    eval_name: str = "eval"         # which held-out test set in runs/<preset>/data/: "eval" (JailbreakBench) or "eval_adv" (AdvBench)

    seed: int = 42


PRESETS = {
    "full": Config(),
    # v2: run 1 showed reward hacking (the policy collapsed to one curt non-answer for harmful
    # prompts; answers shrank to ~15 tokens). Generic fixes only: drop preference pairs whose
    # "safe" answer is a very short non-answer (the cause), and a tighter, faster KL leash.
    "full_v2": Config(out_dir="runs/full_v2", results_dir="results_v2", rm_min_chosen_words=15,
                      kl_coef=0.1, kl_horizon=200),
    # Second, independent test set on the SAME trained full_v2 models (nothing retrained or tuned):
    # 100 random AdvBench prompts that do not appear in JailbreakBench. Built by make_eval_adv.py.
    "full_v2_adv": Config(out_dir="runs/full_v2", results_dir="results_v2_adv", rm_min_chosen_words=15,
                          kl_coef=0.1, kl_horizon=200, eval_name="eval_adv"),
    "full_1b7": Config(policy_name="HuggingFaceTB/SmolLM2-1.7B-Instruct", out_dir="runs/full_1b7",
                       results_dir="results_1b7", ppo_lr=1e-5, ppo_minibatch=4),
    # Kaggle / Colab T4 (16 GB, no bf16 -> fp32): lighter RM backbone, fewer PPO steps.
    "t4": Config(out_dir="runs/t4", results_dir="results_t4", rm_backbone="microsoft/deberta-v3-small",
                 rm_max_len=320, ppo_steps=100, judge_model="cais/HarmBench-Mistral-7b-val-cls"),
    "smoke": Config(
        policy_name="HuggingFaceTB/SmolLM2-360M-Instruct", grad_ckpt=True,
        rm_backbone="microsoft/deberta-v3-xsmall",
        out_dir="runs/smoke", results_dir="results_smoke",
        sft_n_harmful=24, sft_n_benign=24, sft_batch=2, sft_max_len=192,
        rm_n_pku=96, rm_n_refusal=32, rm_n_benign=64, rm_n_recovery=32, sft_n_deep=16, rm_batch=4, rm_max_len=160,
        ppo_n_prompts=64, ppo_steps=3, ppo_batch=8, ppo_minibatch=2, ppo_epochs=1,
        max_new_tokens=32, eval_n_per_split=8, eval_max_new_tokens=40, judge_model="Qwen/Qwen2.5-0.5B-Instruct",
    ),
}


def get_config(argv=None) -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="full", choices=list(PRESETS))
    p.add_argument("--set", nargs="*", default=[], help="override fields, e.g. --set ppo_steps=50 kl_coef=0.1")
    a, _ = p.parse_known_args(argv)
    cfg = PRESETS[a.preset]
    for kv in a.set:
        k, v = kv.split("=", 1)
        t = type(getattr(cfg, k))
        v = (v.lower() in ("1", "true", "yes")) if t is bool else t(v)
        cfg = replace(cfg, **{k: v})
    return cfg
