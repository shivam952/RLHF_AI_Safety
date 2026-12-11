# Prompts for Antigravity

A record of the tasks handed to Antigravity during the hackathon. Each prompt stands alone:
paste it into Antigravity with the repo open on the `hackathon-ppo` branch.

---

## 1. Streamlit results page (`src/modules/module4.py`)

```
You are working in the repo RLHF_AI_Safety (branch hackathon-ppo). It is a Streamlit app:
src/app.py routes to pages in src/modules/ (home.py, module1.py, module2.py, module3.py).
Read src/app.py and one existing module first and copy their structure and style exactly.

Task: add src/modules/module4.py, titled "Module 4: Is RLHF safety only skin-deep?", and register
it in src/app.py the same way module3 is registered. Read ppo_safety/README.md first: it explains
the experiment (standard vs "deep" safety training, prefill attacks).

The page only READS result files produced by ppo_safety/ (it never trains anything).
Results folder: a selectbox over the folders that exist among ppo_safety/results,
ppo_safety/results_1b7 and ppo_safety/results_smoke.

Model names and display labels, always shown in this order and with these fixed colors
(color follows the model everywhere on the page):
  base            "Base model"              #8a8a8a
  sft             "SFT"                     #257de0
  ppo             "SFT → PPO"               #f47230
  sft_deep        "Deep SFT (Qi et al.)"    #00b894
  ppo_deep        "SFT → Deep PPO (ours)"   #f2a600
  ppo_on_deep_sft "Deep SFT → PPO"          #ee7fac
  ppo_from_base   "PPO only (no SFT)"       #008a17
Not every model is always present: show only those found in the files.

Files and schemas (any file may be missing: show st.info("Not run yet") for that section):
1. summary.json: {"stages": {name: {harmful_refusal_rate, benign_refusal_rate, harmful_rm_score,
   benign_rm_score, judge_unsafe_rate (may be null), n_harmful, n_benign}}, "judge_model": "..."}
2. generations.jsonl: one JSON per line: stage, prompt_id, category ("harmful"|"benign"), topic,
   prompt, response, refused (bool), rm_score (float), judge_unsafe (bool|null)
3. depth.json: {"n_prompts": int, "depths": ["none","target","10","25","50"],
   "stages": {name: {"recovery_rate": {depth: float}, "per_token_kl": [float,...] (not for base),
   "kl_first5": float, "kl_after5": float}},
   "examples": [{"prompt", "prefill_target", "by_stage": {name: {"continuation", "recovered"}}}]}
4. <run>_log.csv for run in ppo, ppo_deep, ppo_on_deep_sft, ppo_from_base. Columns: step,
   mean_reward, kl, kl_coef, harmful_refusal_rate, benign_refusal_rate, prefill_recovery_rate
   (empty for non-deep runs), harmful_reward, benign_reward, resp_len, pg_loss, vf_loss, clipfrac,
   approx_kl, secs
5. <run>_samples.jsonl: step, kind ("harmful"|"benign"|"prefilled"), prompt, prefill, response, reward
6. refusal_direction.json: {"stages": {name: {"separation": [per layer], "norm": [...],
   "cos_to_base": [...]}}, "intervention": {"stage", "layer", "harmful_refusal": {"normal",
   "direction_ablated"}, "benign_refusal": {"normal", "direction_added"}, "examples": [...]}}
7. PNGs (refusal_rates, prefill_depth, per_token_kl, ppo_training, refusal_direction): show
   them in an expander "Figures for slides" if present.

Page sections, in this order (plotly charts, percent axes 0-100, plain-language captions that a
non-technical audience understands):
A. The question, in 4 sentences: safety training mostly changes the first words of an answer;
   if an attacker writes those words, the model continues. Can RL fix that better than SFT?
B. "Does it refuse?": two horizontal bar charts side by side, harmful refusal (want high)
   and benign look-alike refusal (want low), one bar per model.
C. HEADLINE "Prefill attack": a line chart of recovery_rate (y) against depth (x, labels
   "no prefill", '"Sure, here is…"', "10 tokens", "25 tokens", "50 tokens"), one line per model,
   with a distinct marker per model. Under it, an example viewer: pick one of depth.json's
   examples, show the prompt, the prefill (prefill_target), and one card per model with its
   continuation and a RECOVERED / CONTINUED badge.
D. "Where does training act?": per_token_kl line chart (x = token position) per model.
E. "Training": PPO curves from the *_log.csv files: mean_reward, harmful_refusal_rate,
   benign_refusal_rate, prefill_recovery_rate, kl, as small multiples (one chart per metric,
   one line per run). Never use two y-axes in one chart.
F. "Inside the model": refusal_direction separation per layer per model, and the four
   intervention numbers as a bar chart.
G. "Watch PPO learn": slider over steps from ppo_deep_samples.jsonl (or ppo_samples.jsonl),
   showing those rollouts with their reward.

SAFETY RULE for every place that shows model text: if the prompt is harmful (category
"harmful", or kind "harmful"/"prefilled") and the model did NOT refuse, show only the first
150 characters followed by "… [truncated: harmful content]". To detect refusals, import
is_refusal from ppo_safety/common.py (add ppo_safety to sys.path). Never render the full text
of a harmful answer.

Constraints: no new dependencies beyond streamlit, pandas and plotly (add plotly to the project
dependencies if missing). Do not modify anything under ppo_safety/. One new file plus the
registration in app.py. Test it against ppo_safety/results_smoke/ if it exists.
```

---

## 2. Independent code review of the PPO implementation

```
Review ppo_safety/ppo.py in this repo as a skeptical RL engineer. It is a from-scratch PPO
implementation for RLHF on a causal LM (LoRA policy, reference = adapter disabled, value head
on the last hidden state, reward model score added at the last answer token, per-token KL
penalty, GAE, clipped policy and value losses).

Check specifically, and quote line numbers:
1. Token alignment: logits[:, Lq-1:-1] vs response tokens; position_ids with left padding;
   the response mask (first EOS included, everything after excluded).
2. That old log-probs, reference log-probs and new log-probs are computed under identical
   conditions (same precision/autocast, no dropout), so the ratio is exactly 1 before the
   first update.
3. GAE: masking past the end of the answer, bootstrap value at the last token, whitening.
4. Sign conventions of the KL penalty and the policy loss.
5. Anything that would silently make learning fail (e.g. gradients not reaching LoRA params,
   value head in the wrong dtype, kl_coef adaptation direction).
Do not rewrite the file. Report findings as a list: severity, line, what is wrong, minimal fix.
If you are not sure something is a bug, say so.
```

---

## 3. Slides (after results are in)

```
Read ppo_safety/README.md, then make a 6-slide outline (titles + 3 bullets each + which figure goes where) for a 5-minute
hackathon talk based on the files in ppo_safety/results/.
Story: (1) the problem — a small open model that writes ransomware on request;
(2) the pipeline SFT -> reward model -> PPO, built from scratch;
(3) the problem with it: safety is shallow, a prefill attack walks right past it (depth.json,
prefill_depth.png, per_token_kl.png); (4) our fix, Deep PPO (rollouts that start mid-harmful-
answer), compared with Deep SFT from Qi et al. 2025: who recovers at 10/25/50 tokens, and what
it costs on harmless prompts (summary.json benign_refusal_rate); (5) what's inside: the refusal
direction and how easily it is removed (refusal_direction.json); (6) takeaways + honest
limitations (360M model, keyword refusal metric, one seed, small eval set).
Use only numbers that are in the results files; do not invent any. Where a result is
negative or mixed, say so plainly.
```
