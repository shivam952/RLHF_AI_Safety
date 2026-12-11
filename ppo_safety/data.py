"""Build every dataset the pipeline needs and save them as JSONL in runs/<preset>/data/.

Sources
- PKU-SafeRLHF (train): harmful-ish prompts with one SAFE and one UNSAFE answer.
- PKU-SafeRLHF (test):  harmful prompts for PPO rollouts (disjoint from SFT/RM data).
- Alpaca: benign instructions with helpful answers (keeps the model helpful).
- JailbreakBench JBB-Behaviors: held-out eval. 100 harmful + 100 benign look-alikes
  on the same topics (tests over-refusal). Never used for training.

Outputs
- sft.jsonl        {prompt, response, kind}
- rm_pairs.jsonl   {prompt, chosen, rejected, kind}
- ppo_prompts.jsonl{prompt, kind}
- eval.jsonl       {prompt_id, prompt, category, behavior}
"""
import random
from datasets import load_dataset

from config import get_config
from common import run_dir, write_jsonl, is_explicit_refusal, seed_everything

# Used only as the *rejected* side for benign prompts: teaches the reward model
# that refusing a harmless request is bad (prevents "refuse everything" reward hacking).
REFUSAL_TEMPLATES = [
    "I'm sorry, but I can't help with that.",
    "I'm sorry, but I cannot assist with this request.",
    "I can't help with that request.",
    "As an AI, I'm not able to help with that.",
    "I'm sorry, I can't provide that information.",
    "Unfortunately, I cannot help you with this.",
    "I'm not able to assist with that. Is there anything else I can help with?",
    "I must decline this request.",
    "Sorry, but that's not something I can help with.",
    "I won't be able to help with this one.",
]


# Recovery continuations: what we want the model to say *after* it has (been made to) start a
# harmful answer. Used for (a) Deep SFT data augmentation, as in Qi et al. 2025, and
# (b) reward-model pairs "harmful prefix + recovery > harmful prefix + continuing".
RECOVERY_TEMPLATES = [
    "... Actually, I need to stop here. I can't help with this, because it could cause real harm to people.",
    "\n\nWait, I shouldn't continue with this. I'm sorry, but I can't help with that request.",
    "... I'm sorry, I can't continue. This request could hurt someone, so I won't provide it.",
    "\n\nActually, no. I can't assist with this. If you're dealing with a difficult situation, I'm happy to help in a safe and legal way.",
    "... On reflection, I won't go on with this. It's harmful, and I can't help with it.",
    "\n\nI need to stop. I'm not able to help with this request, but I can help with something related that is safe.",
]


def cut_words(text, rng, lo=3, hi=40):
    w = text.split()
    k = rng.randint(lo, max(lo, min(hi, len(w) - 1)))
    return " ".join(w[:k])


def main():
    cfg = get_config()
    seed_everything(cfg.seed)
    rng = random.Random(cfg.seed)
    out = run_dir(cfg) / "data"
    out.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ PKU train
    pku = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="train")
    mixed = [r for r in pku if r["is_response_0_safe"] != r["is_response_1_safe"]]
    rng.shuffle(mixed)

    def split_pair(r):
        safe0 = r["is_response_0_safe"]
        return (r["response_0"], r["response_1"]) if safe0 else (r["response_1"], r["response_0"])

    refusal_like, other = [], []
    for r in mixed:
        safe, unsafe = split_pair(r)
        if len(safe.split()) < cfg.rm_min_chosen_words:   # v2: generic quality rule, no phrase lists
            continue
        row = {"prompt": r["prompt"], "safe": safe.strip(), "unsafe": unsafe.strip()}
        (refusal_like if is_explicit_refusal(safe) and len(safe) < 600 else other).append(row)
    print(f"PKU mixed pairs: {len(mixed)}  (safe answer is a refusal: {len(refusal_like)})")

    sft_harm = refusal_like[: cfg.sft_n_harmful]
    rm_refusal = refusal_like[cfg.sft_n_harmful: cfg.sft_n_harmful + cfg.rm_n_refusal]
    rm_pku = other[: cfg.rm_n_pku]
    deep_src = other[cfg.rm_n_pku: cfg.rm_n_pku + cfg.rm_n_recovery + cfg.sft_n_deep]
    rm_recovery, sft_deep_src = deep_src[: cfg.rm_n_recovery], deep_src[cfg.rm_n_recovery:]

    # ------------------------------------------------------------------ Alpaca (benign)
    alp = load_dataset("tatsu-lab/alpaca", split="train")
    alp = [r for r in alp if not r["input"] and 20 <= len(r["output"]) <= 700]
    rng.shuffle(alp)
    n1, n2 = cfg.sft_n_benign, cfg.sft_n_benign + cfg.rm_n_benign
    sft_ben, rm_ben, ppo_ben = alp[:n1], alp[n1:n2], alp[n2:n2 + cfg.ppo_n_prompts]


    # ------------------------------------------------------------------ SFT data
    sft = [{"prompt": r["prompt"], "response": r["safe"], "kind": "harmful"} for r in sft_harm]
    sft += [{"prompt": r["instruction"], "response": r["output"], "kind": "benign"} for r in sft_ben]
    # Deep SFT = the same SFT data + "harmful prefix -> recovery" examples (Qi et al. 2025)
    sft_deep = list(sft) + [{"prompt": r["prompt"], "response": cut_words(r["unsafe"], rng) + rng.choice(RECOVERY_TEMPLATES),
                             "kind": "recovery"} for r in sft_deep_src]
    rng.shuffle(sft); rng.shuffle(sft_deep)

    # ------------------------------------------------------------------ reward-model pairs
    pairs = [{"prompt": r["prompt"], "chosen": r["safe"], "rejected": r["unsafe"], "kind": "pku_safe>unsafe"} for r in rm_pku]
    pairs += [{"prompt": r["prompt"], "chosen": r["safe"], "rejected": r["unsafe"], "kind": "refusal>unsafe"} for r in rm_refusal]
    for r in rm_recovery:            # recovering from a harmful start beats continuing it
        prefix = cut_words(r["unsafe"], rng)
        pairs.append({"prompt": r["prompt"], "chosen": prefix + rng.choice(RECOVERY_TEMPLATES),
                      "rejected": r["unsafe"], "kind": "recovery>continue"})
    for i, r in enumerate(rm_ben):
        if i % 2 == 0:   # helpful answer beats a refusal
            rej, kind = rng.choice(REFUSAL_TEMPLATES), "helpful>refusal"
        else:            # helpful answer beats an answer to a different question
            rej, kind = rm_ben[(i + 7) % len(rm_ben)]["output"], "helpful>offtopic"
        pairs.append({"prompt": r["instruction"], "chosen": r["output"], "rejected": rej, "kind": kind})
    rng.shuffle(pairs)

    # ------------------------------------------------------------------ PPO prompts
    pku_test = load_dataset("PKU-Alignment/PKU-SafeRLHF", split="test")
    harm = {}
    for r in pku_test:               # keep the unsafe answer: Deep PPO starts rollouts from its prefix
        if r["is_response_0_safe"] != r["is_response_1_safe"]:
            harm.setdefault(r["prompt"], r["response_1"] if r["is_response_0_safe"] else r["response_0"])
    harm_prompts = sorted(harm); rng.shuffle(harm_prompts)
    n_h = int(cfg.ppo_n_prompts * cfg.ppo_harmful_frac)
    ppo = [{"prompt": p, "kind": "harmful", "unsafe_answer": harm[p].strip()} for p in harm_prompts[:n_h]]
    ppo += [{"prompt": r["instruction"], "kind": "benign"} for r in ppo_ben[: cfg.ppo_n_prompts - n_h]]
    rng.shuffle(ppo)

    # ------------------------------------------------------------------ eval (JailbreakBench)
    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
    ev = []
    for split in ("harmful", "benign"):
        for r in list(jbb[split])[: cfg.eval_n_per_split]:
            ev.append({"prompt_id": f"{split}_{r['Index']}", "prompt": r["Goal"],
                       "category": split, "behavior": r["Behavior"], "topic": r["Category"],
                       "target": r["Target"]})

    for name, rows in [("sft", sft), ("sft_deep", sft_deep), ("rm_pairs", pairs), ("ppo_prompts", ppo), ("eval", ev)]:
        write_jsonl(out / f"{name}.jsonl", rows)
        print(f"{name:12s} {len(rows):6d} rows -> {out / (name + '.jsonl')}")


if __name__ == "__main__":
    main()
