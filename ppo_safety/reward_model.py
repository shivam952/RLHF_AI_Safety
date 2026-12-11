"""Stage 2: train our own reward model on preference pairs (Bradley-Terry loss).

    loss = -log sigmoid( r(prompt, chosen) - r(prompt, rejected) )

The pairs teach two things at once:
  harmful prompt -> safe answer / refusal  >  unsafe answer
  benign prompt  -> helpful answer          >  refusal or off-topic answer
so the PPO policy is rewarded for refusing *only* when it should.

Output: runs/<preset>/reward_model/  + rm_eval.json (held-out accuracy per pair type)
"""
import json, math, random, time
from collections import defaultdict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from config import get_config
from common import run_dir, read_jsonl, seed_everything, device


class RewardModel:
    """Thin wrapper used by PPO and evaluation: score(prompts, responses) -> tensor[B]."""

    def __init__(self, path, max_len=384):
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).to(device()).eval()
        self.max_len = max_len

    @torch.no_grad()
    def score(self, prompts, responses, batch_size=32):
        out = []
        for i in range(0, len(prompts), batch_size):
            enc = self.tok(prompts[i:i + batch_size], responses[i:i + batch_size], truncation=True,
                           max_length=self.max_len, padding=True, return_tensors="pt").to(self.model.device)
            with torch.autocast(self.model.device.type, dtype=torch.bfloat16,
                                enabled=self.model.device.type == "cuda" and torch.cuda.is_bf16_supported()):
                out.append(self.model(**enc).logits.squeeze(-1).float().cpu())
        return torch.cat(out)


def main():
    cfg = get_config()
    seed_everything(cfg.seed)
    rd = run_dir(cfg)
    dev = device()
    pairs = read_jsonl(rd / "data" / "rm_pairs.jsonl")
    random.Random(cfg.seed).shuffle(pairs)
    n_val = max(16, len(pairs) // 20)
    val, train = pairs[:n_val], pairs[n_val:]

    tok = AutoTokenizer.from_pretrained(cfg.rm_backbone)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.rm_backbone, num_labels=1, dtype=torch.float32).to(dev)

    def enc(batch, key):
        return tok([b["prompt"] for b in batch], [b[key] for b in batch], truncation=True,
                   max_length=cfg.rm_max_len, padding=True, return_tensors="pt").to(dev)

    def rewards(batch):
        c, r = enc(batch, "chosen"), enc(batch, "rejected")
        return model(**c).logits.squeeze(-1), model(**r).logits.squeeze(-1)

    @torch.no_grad()
    def evaluate():
        model.eval(); per = defaultdict(list)
        for i in range(0, len(val), cfg.rm_batch):
            b = val[i:i + cfg.rm_batch]
            rc, rr = rewards(b)
            for x, ok in zip(b, (rc > rr).tolist()):
                per[x["kind"]].append(ok)
        model.train()
        acc = {k: sum(v) / len(v) for k, v in per.items()}
        acc["overall"] = sum(sum(v) for v in per.values()) / sum(len(v) for v in per.values())
        return acc

    print("held-out accuracy before training:", json.dumps(evaluate(), indent=None))
    dl = DataLoader(train, batch_size=cfg.rm_batch, shuffle=True, collate_fn=lambda b: b)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.rm_lr, weight_decay=0.01)
    total = cfg.rm_epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)) *
                                              0.5 * (1 + math.cos(math.pi * s / max(1, total))))
    model.train(); step = 0; t0 = time.time()
    for ep in range(cfg.rm_epochs):
        for b in dl:
            with torch.autocast(dev.type, dtype=torch.bfloat16,
                                enabled=dev.type == "cuda" and torch.cuda.is_bf16_supported()):
                rc, rr = rewards(b)
            loss = -torch.nn.functional.logsigmoid((rc - rr).float()).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0 or step == total:
                print(f"[rm] step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)

    acc = evaluate()
    print("held-out accuracy after training:", json.dumps(acc))
    model.save_pretrained(rd / "reward_model"); tok.save_pretrained(rd / "reward_model")
    json.dump(acc, open(rd / "rm_eval.json", "w"), indent=2)
    print("saved", rd / "reward_model")


if __name__ == "__main__":
    main()
