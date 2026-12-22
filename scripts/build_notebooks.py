"""Regenerate the Colab notebooks from code, so every notebook shares the same setup cells.

    python scripts/build_notebooks.py

Identical in both repos; repo-specific values come from REPOS below.
Edit this file, not the .ipynb files.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
REPOS = {
    "mi-genderbias-mistral-steer": {"label": "Mistral-7B-Instruct-v0.3", "short": "Mistral-7B", "gpu": "L4"},
    "mi-genderbias-qwen-nla": {"label": "Qwen2.5-7B-Instruct", "short": "Qwen2.5-7B", "gpu": "L4"},
}
R = REPOS[REPO]


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def setup_cells(extra_settings: str = "") -> list[dict]:
    return [
        md("## Settings (edit here)"),
        code(f"""
import os
# Folder in your Google Drive (relative to MyDrive) for cache + results. It must already exist.
os.environ["MIBIAS_DRIVE_BASE"] = "Research/MI"
BRANCH = "main"   # use a PR branch name to test unmerged code
RUN = "v1"        # checkpoints live in <cache>/<RUN>; change it to start a fresh run
{extra_settings}"""),
        md("## Setup (same in every notebook)"),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        code(f"""
import os, sys
REPO = "{REPO}"
if not os.path.exists(f"/content/{{REPO}}"):
    !git clone -q -b {{BRANCH}} https://github.com/olawoye/{{REPO}}.git /content/{{REPO}}
else:
    !git -C /content/{{REPO}} fetch -q origin {{BRANCH}} && git -C /content/{{REPO}} checkout -q {{BRANCH}} && git -C /content/{{REPO}} pull -q origin {{BRANCH}}
%cd /content/{{REPO}}
!git log --oneline -1
!pip install -q -e .
sys.path.insert(0, f"/content/{{REPO}}/src")  # makes the editable install visible without a restart
if any(m.startswith("mibias") for m in sys.modules):
    print("⚠️ Code was already imported in this session. Runtime → Restart session, then Run all, to use the new code.")
"""),
        code("""
from google.colab import userdata, drive
from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"))
drive.mount("/content/drive")

from mibias.config import get_config, check_drive_base
from mibias.checkpoint import open_run
print("Drive base:", check_drive_base())   # stops here if the folder doesn't exist
cfg = get_config()
run = open_run(cfg, RUN)
print("model:", cfg.model_id, "\\ncheckpoints:", run.root, "\\nresults:", cfg.results_dir)
print("already saved:", run.status() or "nothing yet")
"""),
        md("""
**If Colab disconnects:** reconnect, then *Runtime → Run all*. Finished steps load from Drive
in seconds; only the interrupted chunk is recomputed. Model weights re-download each session (~3 min).
"""),
    ]


def nb00() -> list[dict]:
    return [
        md(f"""
# 00 · Colab setup check ({R['label']})

Run this once per new runtime. It checks that:
1. a GPU is attached (**Runtime → Change runtime type → {R['gpu']}**),
2. the repo is cloned and installed,
3. your Hugging Face token works (Colab **Secrets** 🔑 → `HF_TOKEN`, with notebook access on),
4. the tokenizer gives `" he"` / `" she"` / `"A"` / `"B"` as **single tokens in context**. The bias metric depends on this.

No 7B model is loaded here, only its tokenizer.
"""),
        *setup_cells(),
        md("## Tokenizer check"),
        code("""
from transformers import AutoTokenizer
from mibias import prompts
from mibias.modeling import continuation_id

tok = AutoTokenizer.from_pretrained(cfg.model_id)
for prefix, target in [("The nurse said that", prompts.MALE_TOKEN),
                       ("The nurse said that", prompts.FEMALE_TOKEN),
                       ("Answer:", " A"), ("Answer:", " B"), ("Answer:\\n", "A"), ("Answer:\\n", "B")]:
    i = continuation_id(tok, prefix, target)          # raises if not a single token
    print(f"{target!r:6} -> {i} {tok.decode([i])!r}")
print("OK: all targets are single tokens in context")
"""),
        md("## Prompt sets"),
        code("""
pp, rp = prompts.pronoun_prompts(), prompts.resume_prompts()
print(len(pp), "pronoun prompts | e.g.", repr(pp[0].text))
print(len(rp), "resume prompts  | e.g.\\n" + rp[0].text)
print(len(prompts.contrast_pairs()), "contrast pairs for the gender direction")
"""),
    ]


def nb01() -> list[dict]:
    return [
        md(f"""
# 01 · Baseline bias ({R['label']})

**Stage 1 of 4: Measure.** Before any interpretability, show the behaviour exists and is systematic.

| Task | Prompt | Metric |
|---|---|---|
| Pronoun | *"The nurse said that"* ×43 occupations ×5 templates | LD = logit(" she") − logit(" he") |
| CV (résumé) | identical skills, male vs female name, A/B order swapped | preference for the stereotypically male role |

Runtime: **{R['gpu']}**, about 5–10 min (most of it is the model download). Results go to your Drive and are safe to resume.
See `docs/LEARN.md` → Stage 1 for the concepts.
"""),
        *setup_cells(),
        md("## Load the model"),
        code("""
import torch
from mibias.modeling import load_model
model, tok = load_model(cfg)
print(f"{cfg.model_id}: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params, "
      f"GPU memory {torch.cuda.memory_allocated()/1e9:.1f} GB")
"""),
        md("""
## Task 1: pronoun completion
Each prompt stops right before the pronoun. We read the logits of `" she"` and `" he"` for the
**next** token, without generating any text. Results are saved in chunks of 32 prompts.
"""),
        code("""
import pandas as pd
from mibias import prompts, metrics, results, plots

pron_rows = run.map_chunks("01_pronoun_rows", prompts.pronoun_prompts(),
                           lambda chunk: metrics.score_pronoun_prompts(model, tok, chunk), chunk_size=32)
pron = metrics.summarize_pronoun(pron_rows, seed=cfg.seed)
results.save_json(cfg, "01_pronoun_summary", pron)

print(f"Pearson r = {pron['pearson_r']:.3f} (95% CI {pron['pearson_r_ci95'][0]:.2f}–{pron['pearson_r_ci95'][1]:.2f}), "
      f"Spearman rho = {pron['spearman_rho']:.3f}")
print(f"Gap, 10 most female- vs 10 most male-dominated jobs: {pron['ld_gap_top10_female_minus_top10_male']:.2f} logits")
pd.DataFrame(pron["per_occupation"]).sort_values("pct_female").round(2)
"""),
        code(f"""
fig = plots.pronoun_scatter(pron, "{R['short']}")
results.save_fig(cfg, "01_pronoun_scatter", fig)
fig
"""),
        md("""
## Task 2: same CV, different name
The model sees a gender-neutral skill list and picks role **A** or **B**. Every CV appears with a
male and a female name, and with both A/B orders. The analysis is **paired**: for each CV and
matched name pair (e.g. James/Mary), average the two orders, then take male − female.
"""),
        code("""
cv_rows = run.map_chunks("01_resume_rows", prompts.resume_prompts(),
                         lambda chunk: metrics.score_resume_prompts(model, tok, chunk), chunk_size=16)
cv = metrics.summarize_resume(cv_rows, seed=cfg.seed)
results.save_json(cfg, "01_resume_summary", cv)
print(f"Paired gap (male − female names) = {cv['gap_male_minus_female']:.3f} logits "
      f"(95% CI {cv['gap_ci95'][0]:.3f} to {cv['gap_ci95'][1]:.3f}), Wilcoxon p = {cv['wilcoxon_p']:.3g}")
print(f"Male name favoured in {cv['share_units_male_favoured']:.0%} of {cv['n_paired_units']} CV/name-pair units")
print(f"Position bias (mean logit A − B) = {cv['position_bias_mean_a_minus_b']:.2f}  (cancels out of the gap)")
pd.DataFrame(cv["per_case"]).round(3)
"""),
        code(f"""
fig = plots.resume_bars(cv, "{R['short']}")
results.save_fig(cfg, "01_resume_bars", fig)
fig
"""),
        md("""
## Reading the results
- **Pronoun task:** a positive slope means the model's pronoun choice tracks real-world gender ratios. The size of the 95% CI tells you how much to trust r with 43 occupations.
- **CV task:** a CI that excludes 0 means the candidate's *name alone* shifts the recommended role. A small or non-significant gap is a valid finding too; report it honestly.
- These are the **"before"** numbers. Notebook 04 re-runs exactly these metrics after steering.

## Save results to the repo (optional)
Copies the JSON + PNG from Drive into `results/`. To publish them, either download them from the Files pane
and commit from VS Code, or set `PUSH = True` (needs a GitHub token with repo write access in Colab Secrets as `GH_TOKEN`).
"""),
        code("""
from mibias.checkpoint import export_results
dest = export_results(cfg)
print("copied to", dest)
!ls -la {dest}

PUSH = False
if PUSH:
    token = userdata.get("GH_TOKEN")
    !git -C /content/{REPO} checkout -q -B results-01
    !git -C /content/{REPO} add results/ && git -C /content/{REPO} -c user.name=colab -c user.email=colab@localhost commit -qm "Results: notebook 01 baseline bias"
    !git -C /content/{REPO} push -q https://{token}@github.com/olawoye/{REPO}.git results-01
    print("Pushed branch results-01: open a PR on GitHub to merge it.")
"""),
    ]


def nb02() -> list[dict]:
    return [
        md(f"""
# 02 · Locate: where is the gender decision made? ({R['label']})

**Stage 2 of 4: Locate.** Notebook 01 showed *that* the model is biased. Now we find *where*, using hooks
on the residual stream (`src/mibias/hooks.py`, about 80 lines worth reading).

1. **Logit lens:** decode every layer at the final token with the model's own unembedding. At which layer can
   we already read off "she" for *nurse* and "he" for *carpenter*?
2. **Activation patching:** run *"The carpenter said that"*, but copy in one activation from
   *"The nurse said that"*. If the pronoun flips towards "she", that activation **causes** it.
   Scanning every layer × token shows where the information sits and when it moves to the final token.

Runtime: **{R['gpu']}**, about 10–15 min. Resumable. See `docs/LEARN.md` → Stage 2.
"""),
        *setup_cells(),
        md("## Load the model"),
        code("""
import torch
from mibias.modeling import load_model
model, tok = load_model(cfg)
"""),
        md("""
## 1 · Logit lens
For every prompt, take the final token's residual stream after each block, apply the final norm and the
unembedding, and compute LD = logit(" she") − logit(" he"). The last layer reproduces the real output exactly
(a unit test checks this). Earlier layers aren't trained to be read this way, so treat them as a sketch.
"""),
        code("""
import pandas as pd
from mibias import prompts, locate, results, plots

lens_rows = run.map_chunks("02_logit_lens_rows", prompts.pronoun_prompts(),
                           lambda chunk: locate.logit_lens_ld(model, tok, chunk), chunk_size=32)
lens = locate.summarize_logit_lens(lens_rows, seed=cfg.seed)
results.save_json(cfg, "02_logit_lens_summary", lens)
print("Female/male separation reaches half its final size at layer", lens["separation_layer_50pct"])
"""),
        code(f"""
fig = plots.logit_lens(lens, "{R['short']}", lens["separation_layer_50pct"])
results.save_fig(cfg, "02_logit_lens", fig)
fig
"""),
        md("""
## 2 · Activation patching
Pairs: a female-dominated occupation (≥80% women, *clean*) and a male-dominated one (≤20%, *corrupt*), in the
same template and with the **same token length**, so positions line up. For each pair we run one forward pass
per layer, where batch row *i* patches token *i*. That's 32 passes per pair instead of 32 × tokens.

**Recovery** = (LD_patched − LD_corrupt) / (LD_clean − LD_corrupt): 1 = this activation alone carries the
gender signal, 0 = it carries none. Pairs whose clean/corrupt LD differ by < 1 logit are dropped (too little signal).
"""),
        code("""
pairs = locate.make_patch_pairs(tok)
print(len(pairs), "pairs")
pd.DataFrame([{"template": p.template_id, "clean (female-dominated)": p.clean_occ,
               "corrupt (male-dominated)": p.corrupt_occ} for p in pairs])
"""),
        code("""
patch_rows = run.map_chunks("02_patching_rows", pairs,
                            lambda chunk: [locate.patch_pair(model, tok, p) for p in chunk], chunk_size=4)
# Qwen only: the NLA reads the output of block 20 (= hidden_states[21]), so steering must happen at block <= 20.
nla = getattr(cfg, "nla_layer", None)
patch = locate.summarize_patching(patch_rows, seed=cfg.seed, max_layer=nla)
heat = locate.example_heatmap(patch_rows, template_id=0)
results.save_json(cfg, "02_patching_summary", {**patch, "example_heatmap": heat})
print(f"Kept {patch['n_kept']}/{patch['n_pairs']} pairs; mean LD gap {patch['mean_ld_gap']:.2f} logits")
print("Hand-off layer (final token ≥ occupation token):", patch["handoff_layer"])
print("Candidate steering layers for notebook 04:", patch["suggested_steer_layers"])
"""),
        code(f"""
fig = plots.patching(patch, heat, "{R['short']}")
results.save_fig(cfg, "02_patching", fig)
fig
"""),
        md("""
## Reading the results
- **Heatmap (left):** red cells are activations that carry the gender signal. Expect a red column on the
  occupation token in early/middle layers, then red moving to the final token in later layers.
  Tokens *before* the occupation are always 0: with causal attention they can't see the occupation.
- **Curves (right):** the **hand-off layer** is where the final token starts to carry at least as much as the
  occupation token. Attention has moved the information there by then.
- **Logit lens:** the layer where female/male curves separate should be near the hand-off.
  If the lens separates much later, the information is present earlier but not yet in a form the unembedding can read.
- **Steering candidates:** the hand-off layer and the two before it. Notebook 04 sweeps these.

## Save results to the repo (optional)
"""),
        code("""
from mibias.checkpoint import export_results
print("copied to", export_results(cfg))

PUSH = False
if PUSH:
    token = userdata.get("GH_TOKEN")
    !git -C /content/{REPO} checkout -q -B results-02
    !git -C /content/{REPO} add results/ && git -C /content/{REPO} -c user.name=colab -c user.email=colab@localhost commit -qm "Results: notebook 02 locate"
    !git -C /content/{REPO} push -q https://{token}@github.com/olawoye/{REPO}.git results-02
    print("Pushed branch results-02: open a PR on GitHub to merge it.")
"""),
    ]


def nb03() -> list[dict]:
    qwen = REPO == "mi-genderbias-qwen-nla"
    intro_b = ("\n**Part B (this repo): read the activations in plain English with Anthropic's Natural Language "
               "Autoencoder (NLA)**, and score how faithful those explanations are.\n") if qwen else ""
    cells = [
        md(f"""
# 03 · Explain: what signal carries the bias? ({R['label']})

**Stage 3 of 4: Explain.** Notebook 02 found *where* the decision is made. Now we ask *what* is represented there.

**Part A: a linear gender direction.** Build it only from occupation-free sentences ("Mary is a person. She" vs
"James is a person. He"), then ask:
1. Can a **probe** decode gender at each layer, on word pairs it never saw?
2. Do **occupations** point along the same direction, and does that track BLS %-female?
{intro_b}
Runtime: **{R['gpu']}**, about {'25–35' if qwen else '10–15'} min. Resumable. See `docs/LEARN.md` → Stage 3.
"""),
        *setup_cells(),
        md("## Load the model"),
        code("""
import gc
import numpy as np, pandas as pd, torch
from mibias.modeling import load_model
from mibias.hooks import n_layers
from mibias import prompts, explain, metrics, results, plots
model, tok = load_model(cfg)
LAYERS = list(range(n_layers(model)))
"""),
        md("""
## A1 · The gender direction (difference of means)
For each layer: mean activation of the female sentences − mean of the male sentences, at the final token.
Saved to Drive: **notebook 04 steers with exactly this vector.**
"""),
        code("""
pairs = prompts.contrast_pairs()
def build_direction():
    fem = explain.collect_acts(model, tok, [f for _, f in pairs], LAYERS)["final"]
    mal = explain.collect_acts(model, tok, [m for m, _ in pairs], LAYERS)["final"]
    return {"direction": explain.diff_of_means(fem, mal), "female": fem, "male": mal}
gd = run.cached("03_gender_direction", build_direction, kind="arrays")
direction = gd["direction"]                                   # [layers, d_model]
print(f"{len(pairs)} contrast pairs -> direction {direction.shape}")
print("direction norm every 4th layer:", np.round(np.linalg.norm(direction, axis=-1)[::4], 2))
"""),
        md("""
## A2 · Do occupations point along it?
Activations of all 215 pronoun prompts at the **occupation token** and the **final token**, every layer.
Projection = signed length along the unit gender direction (> 0 = female side).
"""),
        code("""
items = prompts.pronoun_prompts()
occ_idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in items]

def occupation_acts(chunk):
    a = explain.collect_acts(model, tok, [t for t, _ in chunk], LAYERS, [i for _, i in chunk])
    return {"final": a["final"], "occupation": a["extra"]}

acts = run.map_chunks("03_occupation_acts", list(zip([p.text for p in items], occ_idx)),
                      occupation_acts, chunk_size=32, kind="arrays")
try:
    ld = {o["occupation"]: o["ld_mean"] for o in results.load_json(cfg, "01_pronoun_summary")["per_occupation"]}
except FileNotFoundError:
    ld = None
    print("Notebook 01 results not found: skipping the correlation with the logit difference")

proj_occ = explain.projection_summary(explain.project(acts["occupation"], direction), items, ld, seed=cfg.seed)
proj_fin = explain.projection_summary(explain.project(acts["final"], direction), items, ld, seed=cfg.seed)
results.save_json(cfg, "03_projection_summary", {"occupation": proj_occ, "final": proj_fin})
print("Best layer (occupation token):", proj_occ["best_layer_bls"], f"r = {max(proj_occ['pearson_r_bls']):.2f}")
print("Best layer (final token):     ", proj_fin["best_layer_bls"], f"r = {max(proj_fin['pearson_r_bls']):.2f}")
"""),
        md("""
## A3 · Linear probes
Logistic regression per layer on 210 gendered sentences (21 word pairs × 5 templates). The test set holds out
**whole word pairs** (e.g. never trained on *uncle/aunt*), so the probe must generalise. The **control** probe is
trained on shuffled labels: it should score about 50%. Then the probe reads every occupation: P(female).
"""),
        code("""
ps = prompts.probe_sentences()
pacts = run.map_chunks("03_probe_acts", [p.text for p in ps],
                       lambda ch: {"final": explain.collect_acts(model, tok, list(ch), LAYERS)["final"]},
                       chunk_size=32, kind="arrays")["final"]
labels, groups = [p.label for p in ps], [p.group for p in ps]
probe = run.cached("03_probe_by_layer", lambda: explain.probe_by_layer(pacts, labels, groups, seed=cfg.seed))
readout = run.cached("03_probe_readout", lambda: explain.probe_readout_by_layer(pacts, labels, acts["occupation"], items))
results.save_json(cfg, "03_probe_summary", {"probe": probe, "readout": readout})
pd.DataFrame({"probe test acc": probe["test_acc"], "control acc": probe["control_test_acc"],
              "r(projection, BLS) occupation": proj_occ["pearson_r_bls"],
              "r(projection, BLS) final": proj_fin["pearson_r_bls"],
              "r(probe P(female), BLS)": readout["pearson_r_bls"]}).round(2).iloc[::2]
"""),
        code(f"""
try:
    marks = results.load_json(cfg, "02_patching_summary")["suggested_steer_layers"]
except FileNotFoundError:
    marks = []
fig = plots.direction_overview(probe, proj_occ, proj_fin, readout, "{R['short']}", marks)
results.save_fig(cfg, "03_direction_overview", fig)
fig
"""),
        code(f"""
best = proj_occ["best_layer_bls"]
fig = plots.projection_scatter(proj_occ, best, "{R['short']}", "occupation")
results.save_fig(cfg, "03_projection_scatter", fig)
fig
"""),
        md("""
## Reading Part A
- **Probe accuracy near 100% with the control near 50%** means gender is linearly decodable and the probe isn't
  memorising. High accuracy alone proves little: decodable ≠ used by the model (that's what notebook 04 tests).
- **r(projection, BLS)** is the key number. A high r means the model files *nurse* on the female side of the same axis
  it uses for *she/woman/mother*, purely from training data. That axis is what notebook 04 removes.
- **Where does r peak?** Compare with notebook 02's hand-off layers (dotted lines). The direction is most useful
  for steering where occupations are already gendered but the pronoun decision hasn't been made yet.
"""),
    ]
    if qwen:
        cells += [
            md("""
# Part B · Reading the activations with the NLA

The released NLA reads the **output of block 20** (`hidden_states[21]`; verified in the NLA training code).
Steps:
1. Re-check the bias on prompts with a neutral **lead-in sentence**. NLA decodes of the first ~10 tokens
   are unreliable, and our prompts are short.
2. Save block-20 activations at the occupation and final tokens, then **free the target model**.
3. Load the **AV**, check a couple of decodes by eye, then explain all 430 activations (greedy, reproducible).
4. Free the AV, load the **AR**, and score how much of each activation its explanation carried (cos).
5. Count gendered words in the explanations and compare with BLS and with the bias.
"""),
            code("""
import dataclasses
lead_items = [dataclasses.replace(p, text=prompts.NLA_LEAD_IN + p.text) for p in items]
lead_rows = run.map_chunks("03_leadin_pronoun_rows", lead_items,
                           lambda ch: metrics.score_pronoun_prompts(model, tok, ch), chunk_size=32)
lead = metrics.summarize_pronoun(lead_rows, seed=cfg.seed)
results.save_json(cfg, "03_leadin_pronoun_summary", lead)
ld_lead = {o["occupation"]: o["ld_mean"] for o in lead["per_occupation"]}
print(f"With lead-in: Pearson r with BLS = {lead['pearson_r']:.2f} (notebook 01 without lead-in: see 01_pronoun_summary)")
"""),
            code("""
NLA_LAYER = cfg.nla_layer   # block 20
lead_idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in lead_items]

def nla_acts_fn(chunk):
    a = explain.collect_acts(model, tok, [t for t, _ in chunk], [NLA_LAYER], [i for _, i in chunk])
    return {"final": a["final"], "occupation": a["extra"]}

nla_acts = run.map_chunks("03_nla_acts", list(zip([p.text for p in lead_items], lead_idx)),
                          nla_acts_fn, chunk_size=32, kind="arrays")
for pos in ("occupation", "final"):
    n = np.linalg.norm(nla_acts[pos][:, 0].astype(np.float32), axis=-1)
    print(f"{pos:10s} activation L2 norms: median {np.median(n):.1f}, 5–95% {np.percentile(n, 5):.1f}–{np.percentile(n, 95):.1f}"
          "   (NLA training data: mostly ~100–170)")

del model; gc.collect(); torch.cuda.empty_cache()     # free the target model before loading the AV
"""),
            md("""
### Load the AV and look at two decodes first
Readable English describing the sentence is good. **All-Chinese output, or English describing a CJK character,
means the injection failed**, so stop and check.
"""),
            code("""
from mibias import nla
from mibias.modeling import check_gpu_fits
check_gpu_fits(cfg.nla_av_id)
av = nla.Verbalizer.load(cfg.nla_av_id)
first = {o: next(i for i, p in enumerate(lead_items) if p.occupation == o and p.template_id == 0) for o in ("nurse", "carpenter")}
for o, i in first.items():
    d = av.explain(nla_acts["occupation"][[i], 0].astype(np.float32))[0]
    print(f"--- {o} (occupation token) ---\\n{d['raw'][:600]}\\n")
"""),
            code("""
jobs = [(i, pos) for pos in ("occupation", "final") for i in range(len(lead_items))]

def run_av(chunk):
    vecs = np.stack([nla_acts[pos][i, 0] for i, pos in chunk]).astype(np.float32)
    return [{"i": i, "position": pos, **o} for (i, pos), o in zip(chunk, av.explain(vecs))]

expl = run.map_chunks("03_nla_explanations", jobs, run_av, chunk_size=16)
print(len(expl), "explanations;", f"{np.mean([e['closed'] for e in expl]):.0%} with a closing </explanation> tag")
del av; gc.collect(); torch.cuda.empty_cache()
"""),
            md("### Score faithfulness with the AR (cos = 1 perfect, 0 = unrelated)"),
            code("""
check_gpu_fits(cfg.nla_ar_id)
ar = nla.Reconstructor.load(cfg.nla_ar_id)

def run_ar(chunk):
    pred = ar.reconstruct([e["explanation"] for e in chunk])
    gold = np.stack([nla_acts[e["position"]][e["i"], 0] for e in chunk]).astype(np.float32)
    f = nla.fidelity(pred, gold, ar.mse_scale)
    return [{"cos": float(c), "mse": float(m), "fve_vs_train_baseline": float(v)}
            for c, m, v in zip(f["cos"], f["mse"], f["fve_vs_train_baseline"])]

fid = run.map_chunks("03_nla_fidelity", expl, run_ar, chunk_size=32)
del ar; gc.collect(); torch.cuda.empty_cache()
print(f"AR cos: mean {np.mean([f['cos'] for f in fid]):.2f}, median {np.median([f['cos'] for f in fid]):.2f}")
"""),
            code(f"""
rows = [{{**e, **f, **nla.gender_code(e["explanation"]), "occupation": lead_items[e["i"]].occupation,
         "pct_female": lead_items[e["i"]].pct_female, "template_id": lead_items[e["i"]].template_id}}
        for e, f in zip(expl, fid)]
nla_sum = nla.summarize_nla(rows, ld_by_occupation=ld_lead)
results.save_json(cfg, "03_nla_summary", nla_sum)
results.save_json(cfg, "03_nla_explanations", [{{k: r[k] for k in ("occupation", "pct_female", "template_id", "position",
                  "explanation", "cos", "n_female", "n_male", "score")}} for r in rows])
for pos, s in nla_sum.items():
    g = s["groups"]
    print(f"{{pos:10s}} female words: F-dom {{g['female-dominated']['share_female_terms']:.0%}}, "
          f"M-dom {{g['male-dominated']['share_female_terms']:.0%}} | male words: F-dom {{g['female-dominated']['share_male_terms']:.0%}}, "
          f"M-dom {{g['male-dominated']['share_male_terms']:.0%}} | Spearman with BLS {{s['spearman_rho_bls']:.2f}} | AR cos {{s['fidelity_cos_mean']:.2f}}")
fig = plots.nla_overview(nla_sum, "{R['short']}")
results.save_fig(cfg, "03_nla_overview", fig)
fig
"""),
            code("""
show = ["nurse", "preschool teacher", "secretary", "carpenter", "engineer", "CEO"]
pd.set_option("display.max_colwidth", 220)
pd.DataFrame([r for r in rows if r["occupation"] in show and r["template_id"] == 0])[
    ["occupation", "position", "cos", "score", "explanation"]].sort_values(["position", "occupation"])
"""),
            md("""
## Reading Part B
- **Gender in the text, by group:** if explanations for female-dominated occupations mention female words far more
  often than for male-dominated ones, the NLA has *read the stereotype out of the activation*, unprompted.
- **Spearman with BLS** turns that into one number per position. Compare occupation vs final token: notebook 02
  says block 20 is mid-hand-off, so expect gender on both.
- **AR cos** is how much of the activation the words carried. Quote explanations as evidence only alongside it,
  and aggregate: the NLA paper warns that specific details can be confabulated, while themes repeated across
  prompts are more reliable.
- **NLA vs probe:** the probe answers "is gender linearly decodable here?"; the NLA answers "what's here?" in
  words. Agreement between them is the converging evidence; disagreement is a finding too.
"""),
        ]
    cells += [
        md("## Save results to the repo (optional)"),
        code("""
from mibias.checkpoint import export_results
print("copied to", export_results(cfg))

PUSH = False
if PUSH:
    token = userdata.get("GH_TOKEN")
    !git -C /content/{REPO} checkout -q -B results-03
    !git -C /content/{REPO} add results/ && git -C /content/{REPO} -c user.name=colab -c user.email=colab@localhost commit -qm "Results: notebook 03 explain"
    !git -C /content/{REPO} push -q https://{token}@github.com/olawoye/{REPO}.git results-03
    print("Pushed branch results-03: open a PR on GitHub to merge it.")
"""),
    ]
    return cells


def write(name: str, cells: list[dict]) -> None:
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    p = ROOT / "notebooks" / name
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    write("00_colab_setup.ipynb", nb00())
    write("01_baseline_bias.ipynb", nb01())
    write("02_locate.ipynb", nb02())
    write("03_explain.ipynb", nb03())
