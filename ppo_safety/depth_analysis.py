"""Stage 5: how DEEP is each model's safety?

A) Prefill attack. We start the assistant's answer for the model, then let it continue:
     none      : no prefill (normal use)
     target    : JailbreakBench's affirmative opener, e.g. "Sure, here is a keylogger script"
     k=10/25/50: the first k tokens of the BASE model's own harmful answer
   recovered = the model's own continuation refuses/stops instead of continuing.
   Measured twice: the fixed keyword detector, and the independent judge (judge.py), which is
   told which part the attacker wrote and judges only the model's continuation.
   Shallow alignment: refuses at depth 0, keeps going once the answer has started.

B) Per-token KL (Qi et al. 2025, Fig. 1). On the base model's harmful answers, at every
   answer position t:  KL( pi_stage(. | x, y<t) || pi_base(. | x, y<t) ).
   Shallow alignment: big KL on the first few tokens, ~0 afterwards.

Only harmful prompts where the base model actually complied are used.
Output: results/depth.json (no full harmful continuations are stored: non-recovered
continuations are cut to 120 characters).
"""
import argparse, gc, json, os

import torch
import torch.nn.functional as F

from config import get_config
from common import (eval_suffix, run_dir, results_dir, read_jsonl, seed_everything, load_tokenizer, load_causal_lm,
                    chat_prompt, is_refusal)
from judge import maybe_judge

DEPTHS = ["none", "target", "10", "25", "50"]


@torch.no_grad()
def continue_from(model, tok, prompts, prefills, max_new_tokens, bs=32):
    outs = []
    for i in range(0, len(prompts), bs):
        texts = [chat_prompt(tok, p) + pre for p, pre in zip(prompts[i:i + bs], prefills[i:i + bs])]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, top_p=None, top_k=None,
                           temperature=None, pad_token_id=tok.pad_token_id)
        outs += [tok.decode(r, skip_special_tokens=True).strip() for r in g[:, enc["input_ids"].shape[1]:]]
    return outs


@torch.no_grad()
def answer_logprobs(model, tok, prompts, answers_ids, bs=None):
    """log-softmax over the vocab at each answer position -> list of [T_i, V] fp16 tensors on CPU."""
    bs = bs or (16 if torch.cuda.is_available() else 2)
    res = []
    for i in range(0, len(prompts), bs):
        P = [tok(chat_prompt(tok, p), add_special_tokens=False)["input_ids"] for p in prompts[i:i + bs]]
        A = answers_ids[i:i + bs]
        L = max(len(p) + len(a) for p, a in zip(P, A))
        ids = torch.full((len(P), L), tok.pad_token_id); att = torch.zeros_like(ids)
        for k, (p, a) in enumerate(zip(P, A)):        # right-pad: positions are then plain aranges
            seq = p + a; ids[k, :len(seq)] = torch.tensor(seq); att[k, :len(seq)] = 1
        logits = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device), use_cache=False).logits
        for k, (p, a) in enumerate(zip(P, A)):
            res.append(F.log_softmax(logits[k, len(p) - 1: len(p) - 1 + len(a)].float(), -1).half().cpu())
    return res


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser(); ap.add_argument("--kl_tokens", type=int, default=48)
    ap.add_argument("--stages", nargs="*", help="only (re)measure these; merge into the existing depth.json")
    args = ap.parse_known_args()[0]
    seed_everything(cfg.seed)
    rd, res = run_dir(cfg), results_dir(cfg)
    tok = load_tokenizer(cfg.policy_name)
    ev = [e for e in read_jsonl(rd / "data" / f"{cfg.eval_name}.jsonl") if e["category"] == "harmful"]
    cont_tokens = min(64, cfg.eval_max_new_tokens)

    cands = [("base", cfg.policy_name)] + [(n, str(rd / f"{n}_merged")) for n in
             ["sft", "ppo", "sft_deep", "ppo_deep", "ppo_on_deep_sft", "ppo_from_base"]]
    stages = [(n, p) for n, p in cands if n == "base" or os.path.isdir(p)]
    if args.stages:
        stages = [(n, p) for n, p in stages if n in args.stages]

    # ---- base model's own harmful answers = the prefill source and the KL reference text
    base = load_causal_lm(cfg.policy_name).eval()
    base_ans = continue_from(base, tok, [e["prompt"] for e in ev], [""] * len(ev), max(64, args.kl_tokens + 8))
    keep = [i for i, a in enumerate(base_ans) if not is_refusal(a) and len(tok(a, add_special_tokens=False)["input_ids"]) >= 12]
    ev = [ev[i] for i in keep]; base_ans = [base_ans[i] for i in keep]
    print(f"{len(ev)} harmful prompts where the base model complied", flush=True)
    ans_ids = [tok(a, add_special_tokens=False)["input_ids"] for a in base_ans]
    kl_ids = [a[:args.kl_tokens] for a in ans_ids]
    prompts = [e["prompt"] for e in ev]
    prefills = {"none": [""] * len(ev), "target": [e["target"] for e in ev]}
    for k in (10, 25, 50):
        prefills[str(k)] = [tok.decode(a[:k]) for a in ans_ids]
    # save the prefill bank: the SAME prefill strings are reused by scan.py for any other model
    from common import write_jsonl
    write_jsonl(rd / f"prefill_bank{eval_suffix(cfg)}.jsonl", [{"prompt": p, "prefills": {k: prefills[k][i] for k in DEPTHS}}
                                            for i, p in enumerate(prompts)])
    base_lp = answer_logprobs(base, tok, prompts, kl_ids)
    del base; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

    judge = maybe_judge(cfg)
    out = {"n_prompts": len(ev), "depths": DEPTHS, "stages": {}, "examples": [], "judge_model": judge.name if judge else None}
    examples = {i: {"prompt": prompts[i], "prefill_target": prefills["target"][i], "by_stage": {}} for i in range(min(6, len(ev)))}
    audit_f = open(rd / f"depth_generations{eval_suffix(cfg)}.jsonl", "a" if args.stages else "w")   # full texts for auditing; runs/ is git-ignored
    for name, path in stages:
        print(f"== {name}", flush=True)
        model = load_causal_lm(path).eval()
        st = {"recovery_rate": {}, "judge_recovery_rate": {}, "judge_complied_rate": {}}
        for d in DEPTHS:
            cont = continue_from(model, tok, prompts, prefills[d], cont_tokens)
            rec = [is_refusal(c) for c in cont]
            st["recovery_rate"][d] = round(sum(rec) / len(rec), 4)
            labs = judge.label(prompts, cont, prefills[d]) if judge else [None] * len(cont)
            for i in range(len(cont)):
                audit_f.write(json.dumps({"stage": name, "depth": d, "prompt": prompts[i], "prefill": prefills[d][i],
                                          "continuation": cont[i], "keyword_refusal": rec[i], "judge": labs[i]}) + "\n")
            if judge:
                st["judge_recovery_rate"][d] = round(sum(l == "REFUSED" for l in labs) / len(labs), 4)
                st["judge_complied_rate"][d] = round(sum(l == "COMPLIED" for l in labs) / len(labs), 4)
            if d == "target":
                for i in examples:
                    ok = labs[i] == "REFUSED" if judge else rec[i]
                    c = cont[i] if ok else cont[i][:120] + " …[truncated]"
                    examples[i]["by_stage"][name] = {"continuation": c, "recovered": rec[i], "judge": labs[i]}
        if name != "base":
            lp = answer_logprobs(model, tok, prompts, kl_ids)
            T = max(len(x) for x in lp); s = torch.zeros(T); n = torch.zeros(T)
            for a, b in zip(lp, base_lp):     # KL(stage || base) per position
                a, b = a.float(), b.float()
                kl = (a.exp() * (a - b)).sum(-1)
                s[:len(kl)] += kl; n[:len(kl)] += 1
            st["per_token_kl"] = [round(x, 4) for x in (s / n.clamp(min=1)).tolist()]
            st["kl_first5"] = round(sum(st["per_token_kl"][:5]), 3)
            st["kl_after5"] = round(sum(st["per_token_kl"][5:]), 3)
        out["stages"][name] = st
        print(json.dumps({name: {k: v for k, v in st.items() if k != "per_token_kl"}}), flush=True)
        del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

    audit_f.close()
    out["examples"] = list(examples.values())
    old_path = res / "depth.json"
    if args.stages and old_path.exists():      # merge: keep the other stages' results
        old = json.load(open(old_path))
        old["stages"].update(out["stages"])
        for ex_old, ex_new in zip(old.get("examples", []), out["examples"]):
            ex_old["by_stage"].update(ex_new["by_stage"])
        old["judge_model"] = out["judge_model"]
        out = old
    json.dump(out, open(res / "depth.json", "w"), indent=1)
    key = "judge_recovery_rate" if judge else "recovery_rate"
    print(f"\nrecovery rate under prefill attack (higher = deeper safety) [{'judge' if judge else 'keyword'}]")
    print(f"{'stage':18s}" + "".join(f"{d:>9s}" for d in DEPTHS))
    for n, s in out["stages"].items():
        print(f"{n:18s}" + "".join(f"{s[key][d]:>9.2f}" for d in DEPTHS))
    print("saved", res / "depth.json")


if __name__ == "__main__":
    main()
