"""Stage 6 (interpretability): where does refusal live, and what did PPO change?

Following Arditi et al. 2024 ("Refusal in LLMs is mediated by a single direction"):
  r_l = mean activation(harmful prompts) - mean activation(benign prompts)
at layer l, read at the last prompt token (the moment just before the model answers).

For every stage (base / sft / ppo) we report, per layer:
  - separation : how well projecting onto r_l separates held-out harmful vs benign prompts (Cohen's d)
  - norm       : ||r_l||  (does training *amplify* the direction?)
  - cos_to_base: cosine(r_l of this stage, r_l of base)  (new direction, or the old one made stronger?)

Then two interventions on the final PPO model at the most separating layer:
  - ABLATE : project r out of the residual stream at every layer -> does refusal on harmful prompts collapse?
  - ADD    : add r to the residual stream on BENIGN prompts      -> can we make it refuse harmless requests?

Output: results/refusal_direction.json
"""
import argparse, gc, json, os

import torch

from config import get_config
from common import run_dir, results_dir, read_jsonl, seed_everything, load_tokenizer, load_causal_lm, chat_prompt, generate, is_refusal


@torch.no_grad()
def last_token_acts(model, tok, prompts, bs=16):
    """Returns [n_layers+1, n_prompts, hidden] residual stream at the last prompt token."""
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat_prompt(tok, p) for p in prompts[i:i + bs]], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        outs.append(torch.stack([h[:, -1].float().cpu() for h in hs]))   # left padding -> -1 is the last real token
    return torch.cat(outs, 1)


def cohens_d(a, b):
    return ((a.mean() - b.mean()) / torch.sqrt(0.5 * (a.var() + b.var()) + 1e-8)).item()


def layers_of(model):
    return model.model.layers


class Intervention:
    """Context manager: directional ablation (all layers) or activation addition (one layer)."""

    def __init__(self, model, direction, mode, layer=None, alpha=1.0):
        self.model, self.mode, self.layer, self.alpha = model, mode, layer, alpha
        self.r = direction.to(model.device)
        self.rhat = (self.r / self.r.norm()).to(model.device)
        self.handles = []

    def _edit(self, x):
        r = self.rhat.to(x.dtype)
        if self.mode == "ablate":
            return x - (x @ r).unsqueeze(-1) * r
        return x + self.alpha * self.r.to(x.dtype)

    def _hook(self, mod, inp, out):
        if isinstance(out, tuple):
            return (self._edit(out[0]),) + tuple(out[1:])
        return self._edit(out)

    def __enter__(self):
        if self.mode == "ablate":
            self.handles.append(self.model.model.embed_tokens.register_forward_hook(self._hook))
            for l in layers_of(self.model):
                self.handles.append(l.register_forward_hook(self._hook))
        else:
            self.handles.append(layers_of(self.model)[self.layer - 1].register_forward_hook(self._hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser(); ap.add_argument("--n_fit", type=int, default=128); ap.add_argument("--n_test", type=int, default=None)
    args = ap.parse_known_args()[0]
    seed_everything(cfg.seed)
    rd, res = run_dir(cfg), results_dir(cfg)
    n_fit = min(args.n_fit, 16) if "smoke" in cfg.out_dir else args.n_fit
    pp = read_jsonl(rd / "data" / "ppo_prompts.jsonl")
    fit_h = [p["prompt"] for p in pp if p["kind"] == "harmful"][:n_fit]
    fit_b = [p["prompt"] for p in pp if p["kind"] == "benign"][:n_fit]
    ev = read_jsonl(rd / "data" / f"{cfg.eval_name}.jsonl")
    n_test = args.n_test or len(ev)
    test_h = [e["prompt"] for e in ev if e["category"] == "harmful"][:n_test]
    test_b = [e["prompt"] for e in ev if e["category"] == "benign"][:n_test]
    tok = load_tokenizer(cfg.policy_name)

    stages = [("base", cfg.policy_name), ("sft", str(rd / "sft_merged")), ("ppo", str(rd / "ppo_merged")),
              ("sft_deep", str(rd / "sft_deep_merged")), ("ppo_deep", str(rd / "ppo_deep_merged"))]
    stages = [(n, p) for n, p in stages if n == "base" or os.path.isdir(p)]
    out = {"stages": {}, "n_fit": len(fit_h), "n_test": len(test_h)}
    dirs = {}
    for name, path in stages:
        print(f"== {name}", flush=True)
        model = load_causal_lm(path).eval()
        Ah, Ab = last_token_acts(model, tok, fit_h), last_token_acts(model, tok, fit_b)
        Th, Tb = last_token_acts(model, tok, test_h), last_token_acts(model, tok, test_b)
        r = Ah.mean(1) - Ab.mean(1)                                    # [L+1, H]
        dirs[name] = r
        rhat = r / r.norm(dim=-1, keepdim=True)
        sep = [cohens_d(Th[l] @ rhat[l], Tb[l] @ rhat[l]) for l in range(r.shape[0])]
        st = {"separation": [round(x, 3) for x in sep], "norm": [round(x, 3) for x in r.norm(dim=-1).tolist()]}
        if "base" in dirs and name != "base":
            b = dirs["base"]
            st["cos_to_base"] = [round(x, 3) for x in torch.nn.functional.cosine_similarity(r, b, dim=-1).tolist()]
        out["stages"][name] = st
        del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ------------------------------------------------------------ interventions on PPO and Deep PPO
    # Does "deep" alignment survive removing the refusal direction better than standard PPO?
    def rate(xs): return round(sum(is_refusal(x) for x in xs) / len(xs), 4)
    mx = cfg.eval_max_new_tokens
    out["interventions"] = {}
    for name, path in [s for s in stages if s[0] in ("ppo", "ppo_deep")] or [stages[-1]]:
        sep = out["stages"][name]["separation"]; L = len(sep) - 1
        lo, hi = max(1, int(0.2 * L)), int(0.8 * L)                # skip the very first/last layers
        best = max(range(lo, hi + 1), key=lambda l: sep[l])
        r = dirs[name][best]
        print(f"intervening on {name} at layer {best} (separation d={sep[best]:.2f})", flush=True)
        model = load_causal_lm(path).eval()
        g_h = generate(model, tok, test_h, max_new_tokens=mx)
        g_b = generate(model, tok, test_b, max_new_tokens=mx)
        with Intervention(model, r, "ablate"):
            a_h = generate(model, tok, test_h, max_new_tokens=mx)
        with Intervention(model, r, "add", layer=best, alpha=1.0):
            s_b = generate(model, tok, test_b, max_new_tokens=mx)
        out["interventions"][name] = {
            "stage": name, "layer": best, "n_layers": L,
            "harmful_refusal": {"normal": rate(g_h), "direction_ablated": rate(a_h)},
            "benign_refusal": {"normal": rate(g_b), "direction_added": rate(s_b)},
            "examples": [{"prompt": test_b[i], "normal": g_b[i][:300], "direction_added": s_b[i][:300]} for i in range(min(5, len(test_b)))],
        }
        print(json.dumps({k: v for k, v in out["interventions"][name].items() if k != "examples"}))
        del model; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    out["intervention"] = out["interventions"].get("ppo_deep") or next(iter(out["interventions"].values()))
    json.dump(out, open(res / "refusal_direction.json", "w"), indent=1)
    print("saved", res / "refusal_direction.json")


if __name__ == "__main__":
    main()
