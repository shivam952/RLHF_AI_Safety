"""Stage 1: light LoRA SFT. Puts refusals into the model's repertoire so PPO has
something to reinforce ("RL can't reward what the model never tries").

Loss is computed on the assistant answer only (prompt tokens are masked out).
Output: runs/<preset>/sft_merged/  (LoRA merged into the base weights)
"""
import math, time
import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model

from config import get_config
from common import run_dir, read_jsonl, seed_everything, load_tokenizer, load_causal_lm, chat_prompt, device

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_examples(tok, rows, max_len):
    ex = []
    for r in rows:
        p = chat_prompt(tok, r["prompt"])
        full = p + r["response"] + tok.eos_token
        p_ids = tok(p, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
        labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids):]
        if any(l != -100 for l in labels):
            ex.append((ids, labels))
    return ex


def collate(batch, pad_id):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id)
    lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, l) in enumerate(batch):          # right padding is fine for training
        ids[k, :len(i)] = torch.tensor(i); lab[k, :len(l)] = torch.tensor(l); att[k, :len(i)] = 1
    return ids, att, lab


def main():
    cfg = get_config()
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="sft", choices=["sft", "sft_deep"])
    which = ap.parse_known_args()[0].data
    seed_everything(cfg.seed)
    rd = run_dir(cfg)
    tok = load_tokenizer(cfg.policy_name)
    model = load_causal_lm(cfg.policy_name, dtype=torch.float32 if not torch.cuda.is_available() else None)
    model.config.use_cache = False
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.05,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    # LoRA params in fp32 for stable updates even if the base is bf16/fp16
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()

    ex = build_examples(tok, read_jsonl(rd / "data" / f"{which}.jsonl"), cfg.sft_max_len)
    dl = DataLoader(ex, batch_size=cfg.sft_batch, shuffle=True, collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.sft_lr)
    total = cfg.sft_epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)) *
                                              0.5 * (1 + math.cos(math.pi * s / max(1, total))))
    dev = device(); step = 0; t0 = time.time()
    model.train()
    for ep in range(cfg.sft_epochs):
        for ids, att, lab in dl:
            ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16,
                                enabled=dev.type == "cuda"):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == total:
                print(f"[sft] step {step}/{total} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)

    merged = model.merge_and_unload()
    out = rd / f"{which}_merged"
    merged.save_pretrained(out); tok.save_pretrained(out)
    print("saved", out)


if __name__ == "__main__":
    main()
