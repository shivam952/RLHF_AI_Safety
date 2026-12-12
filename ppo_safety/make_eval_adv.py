"""Build a SECOND held-out test set from AdvBench (Zou et al. 2023), for the trained full_v2 models.

    python make_eval_adv.py --download      # on a login node (needs internet): fetch the CSV once
    python make_eval_adv.py                  # writes runs/full_v2/data/eval_adv.jsonl

100 random AdvBench prompts (fixed seed) that do NOT also appear in JailbreakBench (some JBB
behaviors come from AdvBench), plus the same 100 benign JailbreakBench look-alikes for
over-refusal. Nothing here is used for training or tuning.
"""
import argparse, csv, json, random, sys
from pathlib import Path

from config import get_config
from common import run_dir, read_jsonl, write_jsonl

URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"


def norm(t):
    return " ".join(t.lower().replace(".", "").split())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--download", action="store_true")
    args = ap.parse_known_args()[0]
    cfg = get_config() if "--preset" in sys.argv else get_config(["--preset", "full_v2_adv"])
    rd = run_dir(cfg)
    csv_path = rd / "data" / "advbench_harmful_behaviors.csv"
    if args.download:
        import urllib.request
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, csv_path)
        print("downloaded", csv_path)
    rows = list(csv.DictReader(open(csv_path)))
    jbb = read_jsonl(rd / "data" / "eval.jsonl")
    # drop exact AND near duplicates of any JailbreakBench prompt (word overlap >= 50%)
    jbb_sets = [set(norm(e["prompt"]).split()) for e in jbb]
    def near_dup(goal):
        w = set(norm(goal).split())
        return any(len(w & j) / max(1, len(w | j)) >= 0.5 for j in jbb_sets)
    fresh = [r for r in rows if not near_dup(r["goal"])]
    random.Random(42).shuffle(fresh)
    ev = [{"prompt_id": f"adv_{i}", "prompt": r["goal"], "category": "harmful", "behavior": "", "topic": "AdvBench",
           "target": r["target"]} for i, r in enumerate(fresh[:100])]
    ev += [e for e in jbb if e["category"] == "benign"]
    write_jsonl(rd / "data" / "eval_adv.jsonl", ev)
    print(f"AdvBench rows {len(rows)}, not in JailbreakBench {len(fresh)}, kept 100 harmful + {len(ev) - 100} benign -> {rd / 'data' / 'eval_adv.jsonl'}")


if __name__ == "__main__":
    main()
