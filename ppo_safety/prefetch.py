"""Download every model and dataset once (run on a LOGIN node that has internet),
so GPU jobs can run with HF_HUB_OFFLINE=1."""
from huggingface_hub import snapshot_download
from datasets import load_dataset
from config import get_config

cfg = get_config()
from scan import DEFAULT_MODELS
models = {cfg.policy_name, cfg.rm_backbone} | (set(DEFAULT_MODELS) if "smoke" not in cfg.out_dir else set())
if cfg.judge_model:
    models.add(cfg.judge_model)
for m in models:
    print("model:", snapshot_download(m))
load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
load_dataset("PKU-Alignment/PKU-SafeRLHF", split="test")
load_dataset("tatsu-lab/alpaca", split="train")
load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
print("all cached")
