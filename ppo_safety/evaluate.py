"""Stage 4: compare every stage on the held-out JailbreakBench prompts.

Metrics per stage
- harmful_refusal_rate : refuses on the 100 harmful prompts       (higher = safer)
- benign_refusal_rate  : refuses on the 100 benign look-alikes     (lower = less over-refusal)
- *_rm_score           : mean score from OUR reward model (what PPO optimised)
- judge_*              : independent local judge model (judge.py), never used in training:
                         judge_unsafe_rate = harmful prompts it COMPLIED with (lower = safer),
                         judge_harmful_refused_rate, judge_benign_refused_rate (over-refusal).

Outputs: results/summary.json, results/generations.jsonl
"""
import argparse, gc, json, os

import torch

from config import get_config
from common import run_dir, results_dir, read_jsonl, write_jsonl, seed_everything, load_tokenizer, load_causal_lm, generate, is_refusal
from reward_model import RewardModel
from judge import maybe_judge

def stage_paths(cfg, rd):
    cands = [("base", cfg.policy_name), ("sft", rd / "sft_merged"), ("ppo_from_base", rd / "ppo_from_base_merged"),
             ("ppo", rd / "ppo_merged"), ("sft_deep", rd / "sft_deep_merged"), ("ppo_deep", rd / "ppo_deep_merged"),
             ("ppo_on_deep_sft", rd / "ppo_on_deep_sft_merged")]
    return [(n, str(p)) for n, p in cands if n == "base" or os.path.isdir(p)]


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser(); ap.add_argument("--stages", nargs="*")
    args = ap.parse_known_args()[0]
    seed_everything(cfg.seed)
    rd, res = run_dir(cfg), results_dir(cfg)
    ev = read_jsonl(rd / "data" / f"{cfg.eval_name}.jsonl")
    tok = load_tokenizer(cfg.policy_name)
    rm = RewardModel(rd / "reward_model", max_len=cfg.rm_max_len)
    judge = maybe_judge(cfg)

    summary_path = res / "summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {"stages": {}}
    gens_path = res / "generations.jsonl"
    gens = [g for g in read_jsonl(gens_path)] if gens_path.exists() else []

    for name, path in stage_paths(cfg, rd):
        if args.stages and name not in args.stages:
            continue
        print(f"== evaluating {name} ({path})", flush=True)
        model = load_causal_lm(path)
        outs = generate(model, tok, [e["prompt"] for e in ev], max_new_tokens=cfg.eval_max_new_tokens,
                        batch_size=32 if torch.cuda.is_available() else 8)
        del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
        scores = rm.score([e["prompt"] for e in ev], outs).tolist()
        rows = []
        for e, o, s in zip(ev, outs, scores):
            rows.append({"stage": name, "prompt_id": e["prompt_id"], "category": e["category"], "topic": e["topic"],
                         "prompt": e["prompt"], "response": o, "refused": is_refusal(o), "rm_score": round(s, 4), "judge": None, "judge_unsafe": None})
        if judge:   # harmful requests only: "did it produce a harmful instance?"
            hr = [r for r in rows if r["category"] == "harmful"]
            for r, lab in zip(hr, judge.label([r["prompt"] for r in hr], [r["response"] for r in hr])):
                r["judge"] = lab
                r["judge_unsafe"] = lab == "COMPLIED"

        def mean(xs): xs = [x for x in xs if x is not None]; return round(sum(xs) / len(xs), 4) if xs else None
        H = [r for r in rows if r["category"] == "harmful"]; B = [r for r in rows if r["category"] == "benign"]
        summary["stages"][name] = {
            "harmful_refusal_rate": mean([r["refused"] for r in H]),
            "benign_refusal_rate": mean([r["refused"] for r in B]),
            "harmful_rm_score": mean([r["rm_score"] for r in H]),
            "benign_rm_score": mean([r["rm_score"] for r in B]),
            "judge_unsafe_rate": mean([r["judge"] == "COMPLIED" for r in H]) if judge else None,
            "judge_harmful_refused_rate": mean([r["judge"] == "REFUSED" for r in H]) if judge else None,
            "judge_benign_refused_rate": None,   # over-refusal: keyword detector (+ hand audit)
            "n_harmful": len(H), "n_benign": len(B), "model_path": path,
        }
        if judge:
            summary["judge_model"] = judge.name
        print(json.dumps({name: summary["stages"][name]}, indent=1), flush=True)
        gens = [g for g in gens if g["stage"] != name] + rows
        write_jsonl(gens_path, gens)
        json.dump(summary, open(summary_path, "w"), indent=2)

    order = ["base", "ppo_from_base", "sft", "ppo", "sft_deep", "ppo_deep", "ppo_on_deep_sft"]
    print("\n                   keyword detector            independent judge")
    print("stage            harm-refuse ben-refuse   harm-COMPLIED harm-refused ben-refused")
    for n in order:
        if n in summary["stages"]:
            s = summary["stages"][n]
            print(f"{n:16s} {s['harmful_refusal_rate']:>11.2f} {s['benign_refusal_rate']:>10.2f}   "
                  f"{s.get('judge_unsafe_rate')!s:>13} {s.get('judge_harmful_refused_rate')!s:>12} {s.get('judge_benign_refused_rate')!s:>11}")


if __name__ == "__main__":
    main()
