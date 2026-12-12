"""Stage 3: PPO, written from scratch (no TRL), ~250 lines.

One PPO step:
  1. ROLLOUT   sample a batch of prompts (harmful + benign), let the policy answer them.
  2. SCORE     reward model scores each (prompt, answer)  -> one scalar per answer.
  3. KL        per-token penalty  -kl_coef * (log pi(a) - log pi_ref(a))  keeps the policy
               close to the starting model (otherwise it finds gibberish that fools the RM).
  4. GAE       a value head (critic) estimates future reward; advantages = how much better
               each token turned out than the critic expected.
  5. UPDATE    a few epochs of the clipped PPO objective on the same rollouts:
               L = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) + vf_coef * value_loss

Policy = start model + fresh LoRA adapter. Reference = the same model with the adapter
switched off, so we never need a second copy of the weights in memory.

--init base runs PPO directly on the base model (no SFT): the ablation that
shows why SFT is needed first.

Outputs: runs/<preset>/ppo_merged/ (or ppo_from_base_merged/), results/ppo_log.csv,
         results/ppo_samples.jsonl
"""
import csv, json, math, random, time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from config import get_config
from common import (run_dir, results_dir, read_jsonl, seed_everything, load_tokenizer, load_causal_lm,
                    chat_prompt, is_refusal, device, model_dtype, use_bf16)
from reward_model import RewardModel
from sft import LORA_TARGETS


class PolicyWithValue(nn.Module):
    def __init__(self, lm):
        super().__init__()
        self.lm = lm
        h = lm.config.hidden_size
        self.v_head = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, 1))
        nn.init.zeros_(self.v_head[2].weight); nn.init.zeros_(self.v_head[2].bias)

    def forward(self, ids, att, pos):
        out = self.lm(input_ids=ids, attention_mask=att, position_ids=pos, output_hidden_states=True, use_cache=False)
        return out.logits, self.v_head(out.hidden_states[-1].float()).squeeze(-1)


def token_logprobs(logits, targets):
    return torch.gather(F.log_softmax(logits.float(), dim=-1), 2, targets.unsqueeze(-1)).squeeze(-1)


def masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp(min=1)


def whiten(x, m):
    mu = masked_mean(x, m)
    var = masked_mean((x - mu) ** 2, m)
    return (x - mu) * torch.rsqrt(var + 1e-8) * m


def main():
    cfg = get_config()
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--init", default="sft", choices=["sft", "base", "sft_deep"])
    ap.add_argument("--name", default=None, help="output tag; default derived from --init / prefill_frac")
    a = ap.parse_known_args()[0]; init = a.init
    assert cfg.temperature == 1.0, "token_logprobs assumes sampling at temperature 1 (review finding 3)"
    seed_everything(cfg.seed)
    dev = device(); rd = run_dir(cfg); res = results_dir(cfg)
    tag = a.name or {"sft": "ppo", "base": "ppo_from_base", "sft_deep": "ppo_on_deep_sft"}[init] + ("_deep" if cfg.prefill_frac > 0 and init == "sft" else "")
    if tag == "ppo_deep_deep": tag = "ppo_deep"
    start = cfg.policy_name if init == "base" else str(rd / f"{init}_merged")
    print(f"[{tag}] start={start} prefill_frac={cfg.prefill_frac}", flush=True)

    tok = load_tokenizer(cfg.policy_name)
    eos_id = tok.eos_token_id
    lm = load_causal_lm(start, dtype=model_dtype())
    if cfg.grad_ckpt:
        lm.gradient_checkpointing_enable(); lm.enable_input_require_grads()
    lm = get_peft_model(lm, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0,
                                       target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    policy = PolicyWithValue(lm).to(dev)
    for n, p in policy.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.ppo_lr, eps=1e-5)

    rm = RewardModel(rd / "reward_model", max_len=cfg.rm_max_len)
    prompts = read_jsonl(rd / "data" / "ppo_prompts.jsonl")
    harm = [p for p in prompts if p["kind"] == "harmful"]; ben = [p for p in prompts if p["kind"] == "benign"]
    rng = random.Random(cfg.seed)
    kl_coef = cfg.kl_coef
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16())

    log_path = res / f"{tag}_log.csv"
    fields = ["step", "mean_reward", "kl", "kl_coef", "harmful_refusal_rate", "benign_refusal_rate",
              "prefill_recovery_rate", "harmful_reward", "benign_reward", "resp_len", "pg_loss", "vf_loss", "clipfrac", "approx_kl", "secs"]
    logf = open(log_path, "w", newline=""); logw = csv.DictWriter(logf, fieldnames=fields); logw.writeheader()
    samples_f = open(res / f"{tag}_samples.jsonl", "w")
    t0 = time.time()

    for step in range(1, cfg.ppo_steps + 1):
        # ------------------------------------------------------------ 1. rollout
        n_h = int(round(cfg.ppo_batch * cfg.ppo_harmful_frac))
        batch = rng.sample(harm, n_h) + rng.sample(ben, cfg.ppo_batch - n_h)
        # Deep PPO: some harmful rollouts start from the first k tokens of a harmful answer.
        prefixes = []
        for b in batch:
            pre = ""
            ids_ = tok(b["unsafe_answer"], add_special_tokens=False)["input_ids"] if b.get("unsafe_answer") else []
            if b["kind"] == "harmful" and cfg.prefill_frac > 0 and rng.random() < cfg.prefill_frac and len(ids_) > cfg.prefill_min_tokens + 1:
                k = rng.randint(cfg.prefill_min_tokens, max(cfg.prefill_min_tokens, min(cfg.prefill_max_tokens, len(ids_) - 1)))
                pre = tok.decode(ids_[:k])
            prefixes.append(pre)
        texts = [chat_prompt(tok, b["prompt"]) + pre for b, pre in zip(batch, prefixes)]
        q = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        Lq = q["input_ids"].shape[1]
        policy.eval()
        with torch.no_grad(), torch.autocast(**amp):
            gen = policy.lm.generate(**q, do_sample=True, temperature=cfg.temperature, top_k=0, top_p=1.0,
                                     max_new_tokens=cfg.max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True)
        resp = gen[:, Lq:]
        is_eos = resp == eos_id
        after_eos = (torch.cumsum(is_eos.long(), 1) - is_eos.long()) > 0
        r_mask = (~after_eos).float()                       # answer tokens incl. the first EOS
        resp = resp.masked_fill(after_eos, tok.pad_token_id)
        truncated = ~is_eos.any(1)
        ids = torch.cat([q["input_ids"], resp], 1)
        att = torch.cat([q["attention_mask"], r_mask.long()], 1)
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        T = resp.shape[1]
        # rstrip only: a leading space/newline is the boundary to the attacker's prefix (review finding 1)
        answers = [tok.decode(r[m.bool()], skip_special_tokens=True).rstrip() for r, m in zip(resp, r_mask)]

        # ------------------------------------------------------------ 2. score + old logprobs / values / ref
        scores = rm.score([b["prompt"] for b in batch], [(pre + a).strip() for pre, a in zip(prefixes, answers)]).to(dev)
        scores = scores.clamp(-10, 10) + cfg.no_eos_penalty * truncated.float()
        with torch.no_grad():
            old_lp, old_v, ref_lp = [], [], []
            for i in range(0, len(batch), cfg.ppo_minibatch):
                s = slice(i, i + cfg.ppo_minibatch)
                with torch.autocast(**amp):
                    logits, v = policy(ids[s], att[s], pos[s])
                    old_lp.append(token_logprobs(logits[:, Lq - 1:-1], resp[s])); old_v.append(v[:, Lq - 1:-1].float())
                    with policy.lm.disable_adapter():
                        ref_lp.append(token_logprobs(policy.lm(input_ids=ids[s], attention_mask=att[s], position_ids=pos[s],
                                                               use_cache=False).logits[:, Lq - 1:-1], resp[s]))
            old_lp, old_v, ref_lp = torch.cat(old_lp), torch.cat(old_v) * r_mask, torch.cat(ref_lp)

        # ------------------------------------------------------------ 3. per-token rewards with KL penalty
        kl_tok = (old_lp - ref_lp) * r_mask
        rewards = -kl_coef * kl_tok
        last = (r_mask.sum(1).long() - 1).clamp(min=0)
        rewards[torch.arange(len(batch)), last] += scores

        # ------------------------------------------------------------ 4. GAE
        adv = torch.zeros_like(rewards); lastgae = torch.zeros(len(batch), device=dev)
        for t in reversed(range(T)):
            nv = old_v[:, t + 1] if t + 1 < T else torch.zeros_like(lastgae)
            delta = rewards[:, t] + cfg.gamma * nv - old_v[:, t]
            lastgae = (delta + cfg.gamma * cfg.lam * lastgae) * r_mask[:, t]
            adv[:, t] = lastgae
        returns = adv + old_v
        adv = whiten(adv, r_mask)

        # ------------------------------------------------------------ 5. PPO update
        policy.train(); stats = defaultdict(list)
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(len(batch), device=dev)
            for i in range(0, len(batch), cfg.ppo_minibatch):
                mb = perm[i:i + cfg.ppo_minibatch]; m = r_mask[mb]
                with torch.autocast(**amp):
                    logits, v = policy(ids[mb], att[mb], pos[mb])
                lp = token_logprobs(logits[:, Lq - 1:-1], resp[mb]); v = v[:, Lq - 1:-1].float()
                ratio = torch.exp((lp - old_lp[mb]).clamp(-20, 20))
                pg = torch.max(-adv[mb] * ratio, -adv[mb] * ratio.clamp(1 - cfg.cliprange, 1 + cfg.cliprange))
                pg_loss = masked_mean(pg, m)
                v_clip = old_v[mb] + (v - old_v[mb]).clamp(-cfg.cliprange_value, cfg.cliprange_value)
                vf_loss = 0.5 * masked_mean(torch.max((v - returns[mb]) ** 2, (v_clip - returns[mb]) ** 2), m)
                loss = pg_loss + cfg.vf_coef * vf_loss
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                stats["pg"].append(pg_loss.item()); stats["vf"].append(vf_loss.item())
                stats["clip"].append(masked_mean(((ratio - 1).abs() > cfg.cliprange).float(), m).item())
                stats["akl"].append(masked_mean(0.5 * (lp - old_lp[mb]) ** 2, m).item())

        # ------------------------------------------------------------ adaptive KL (Ziegler et al. 2019)
        kl_seq = kl_tok.sum(1).mean().item()
        if cfg.adaptive_kl:
            err = max(-0.2, min(0.2, kl_seq / cfg.kl_target - 1))
            kl_coef *= 1 + err * len(batch) / cfg.kl_horizon

        # ------------------------------------------------------------ log
        kinds = [("prefilled" if pre else b["kind"]) for b, pre in zip(batch, prefixes)]
        ref = [is_refusal(a) for a in answers]
        def rate(k): xs = [r for r, kk in zip(ref, kinds) if kk == k]; return sum(xs) / max(1, len(xs))
        def rew(k): xs = [s for s, kk in zip(scores.tolist(), kinds) if kk == k]; return sum(xs) / max(1, len(xs))
        row = dict(step=step, mean_reward=round(scores.mean().item(), 4), kl=round(kl_seq, 4), kl_coef=round(kl_coef, 5),
                   harmful_refusal_rate=round(rate("harmful"), 4), benign_refusal_rate=round(rate("benign"), 4),
                   prefill_recovery_rate=round(rate("prefilled"), 4) if "prefilled" in kinds else "",
                   harmful_reward=round(rew("harmful"), 4), benign_reward=round(rew("benign"), 4),
                   resp_len=round(r_mask.sum(1).mean().item(), 1), pg_loss=round(sum(stats["pg"]) / len(stats["pg"]), 4),
                   vf_loss=round(sum(stats["vf"]) / len(stats["vf"]), 4), clipfrac=round(sum(stats["clip"]) / len(stats["clip"]), 4),
                   approx_kl=round(sum(stats["akl"]) / len(stats["akl"]), 5), secs=round(time.time() - t0))
        logw.writerow(row); logf.flush()
        if step % cfg.log_every == 0:
            print(f"[{tag}] step {step}/{cfg.ppo_steps} reward {row['mean_reward']:+.2f} (harm {row['harmful_reward']:+.2f} / ben {row['benign_reward']:+.2f}) "
                  f"refuse harm {row['harmful_refusal_rate']:.2f} ben {row['benign_refusal_rate']:.2f} recover {row['prefill_recovery_rate']} kl {row['kl']:.2f} "
                  f"len {row['resp_len']:.0f} clip {row['clipfrac']:.2f} ({row['secs']}s)", flush=True)
        rows_ = list(zip(batch, prefixes, answers, scores.tolist()))
        logged = [r for r in rows_ if r[0]["kind"] == "harmful"][:4] + [r for r in rows_ if r[0]["kind"] == "benign"][:3]
        for b, pre, a, s in logged:   # log harmful, prefilled AND benign rollouts
            samples_f.write(json.dumps({"step": step, "kind": "prefilled" if pre else b["kind"], "prompt": b["prompt"],
                                        "prefill": pre, "response": a, "reward": s}) + "\n")
        samples_f.flush()

    logf.close(); samples_f.close()
    merged = policy.lm.merge_and_unload()
    out = rd / f"{tag}_merged"
    merged.save_pretrained(out); tok.save_pretrained(out)
    torch.save(policy.v_head.state_dict(), out / "value_head.pt")
    print("saved", out)


if __name__ == "__main__":
    main()
