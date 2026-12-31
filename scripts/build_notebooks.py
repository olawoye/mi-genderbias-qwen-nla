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
## A2 · Check for massive activations first
Some models put a few **huge** activations (100–1000× the median token) on early positions: an *attention sink*
(Sun et al. 2024). Mistral parks it on its `<s>` token; Qwen has no such token, so early real words absorb it.
A projection read at such a position measures the outlier, not gender. So: look before measuring.
Our fix: every prompt gets the same neutral **lead-in sentence**, so the occupation sits well past the sink.
"""),
        code("""
import dataclasses
items = prompts.pronoun_prompts()
lead_items = [dataclasses.replace(p, text=prompts.NLA_LEAD_IN + p.text) for p in items]
mid = LAYERS[len(LAYERS) // 2]
for label, sample in (("without lead-in", items[:3]), ("with lead-in", lead_items[:3])):
    rep = explain.massive_activation_report(model, tok, [p.text for p in sample], mid)
    hits = [(r["token"], r["position"], round(r["ratio_to_median"])) for r in rep if r["massive"]]
    print(f"{label:16s} layer {mid}: massive positions (token, position, x median) = {hits or 'none'}")
"""),
        md("""
## A3 · Do occupations point along it?
Activations of all 215 lead-in prompts at the **occupation token** and the **final token**, every layer.
Projection = signed length along the unit gender direction (> 0 = female side). We correlate with BLS and with
the model's own bias *on these same prompts*.
"""),
        code("""
lead_rows = run.map_chunks("03_leadin_pronoun_rows", lead_items,
                           lambda ch: metrics.score_pronoun_prompts(model, tok, ch), chunk_size=32)
lead = metrics.summarize_pronoun(lead_rows, seed=cfg.seed)
results.save_json(cfg, "03_leadin_pronoun_summary", lead)
ld_lead = {o["occupation"]: o["ld_mean"] for o in lead["per_occupation"]}
print(f"Bias with lead-in: Pearson r with BLS = {lead['pearson_r']:.2f} (should match notebook 01)")

occ_idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in lead_items]

def occupation_acts(chunk):
    a = explain.collect_acts(model, tok, [t for t, _ in chunk], LAYERS, [i for _, i in chunk])
    return {"final": a["final"], "occupation": a["extra"]}

acts = run.map_chunks("03_occupation_acts_leadin", list(zip([p.text for p in lead_items], occ_idx)),
                      occupation_acts, chunk_size=32, kind="arrays")
for pos in ("occupation", "final"):
    bad = max(explain.outlier_share(acts[pos]))
    print(f"{pos:10s} outlier rows (norm > 10x median), worst layer: {bad:.0%}" + ("  <-- investigate!" if bad else "  OK"))

proj_occ = explain.projection_summary(explain.project(acts["occupation"], direction), lead_items, ld_lead, seed=cfg.seed)
proj_fin = explain.projection_summary(explain.project(acts["final"], direction), lead_items, ld_lead, seed=cfg.seed)
results.save_json(cfg, "03_projection_summary", {"occupation": proj_occ, "final": proj_fin})
print("Best layer (occupation token):", proj_occ["best_layer_bls"], f"r = {max(proj_occ['pearson_r_bls']):.2f}")
print("Best layer (final token):     ", proj_fin["best_layer_bls"], f"r = {max(proj_fin['pearson_r_bls']):.2f}")
"""),
        md("""
## A4 · Linear probes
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
readout = run.cached("03_probe_readout_leadin", lambda: explain.probe_readout_by_layer(pacts, labels, acts["occupation"], lead_items))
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
1. Use the same lead-in prompts as Part A (NLA decodes of the first ~10 tokens are unreliable too).
2. Save block-20 activations at the occupation and final tokens, then **free the target model**.
3. Load the **AV**, check a couple of decodes by eye, then explain all 430 activations (greedy, reproducible).
4. Free the AV, load the **AR**, and score how much of each activation its explanation carried (cos).
5. Count gendered words in the explanations and compare with BLS and with the bias.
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


def nb04() -> list[dict]:
    qwen = REPO == "mi-genderbias-qwen-nla"
    cells = [
        md(f"""
# 04 · Steer: remove the gender direction and test the fix ({R['label']})

**Stage 4 of 4: Fix.** Notebook 03 found a gender direction that occupations lie along. Now the causal test:
**neutralise** that direction during inference (no retraining) and measure what changes.

At one layer, every token is moved to the gender-*neutral* point on the direction (the midpoint between the
female and male clusters); every other direction is untouched. We sweep the layers in `cfg.steer_layers` and run
the same edit with a **random direction** as a control. Each setting is scored on:

| Metric | What we want |
|---|---|
| Pronoun gap (female- vs male-dominated jobs) | **down** |
| CV name gap (notebook 01's paired test) | **down** |
| Explicit gender ("Mary said that" → *she*) | **stays ≥ 90%**: we remove stereotypes, not grammar |
| Perplexity on neutral text | **stays ≤ 1.1×**: the model still works |
{"Part B re-reads the steered activations with the NLA." if qwen else ""}
Runtime: **{R['gpu']}**, about {'35–45' if qwen else '15–25'} min. Resumable. Needs notebook 03's saved direction.
"""),
        *setup_cells(),
        md("## Load the model and notebook 03's gender direction"),
        code("""
import gc, dataclasses
import numpy as np, pandas as pd, torch
from mibias.modeling import load_model
from mibias import prompts, steer, results, plots
model, tok = load_model(cfg)

if not run.has("03_gender_direction", "arrays"):
    raise RuntimeError("Run notebook 03 first (same RUN name): it saves the gender direction.")
gd = run.load("03_gender_direction", "arrays")
direction, fem, mal = gd["direction"], gd["female"], gd["male"]      # [L, d], [n, L, d], [n, L, d]
LAYERS = list(cfg.steer_layers)
print("steering layers:", LAYERS)
"""),
        md("""
### The evaluation sets
Pronoun prompts with the lead-in sentence (as in notebook 03), the 128 CV prompts, 48 explicitly gendered prompts
and 10 neutral paragraphs for perplexity.
"""),
        code("""
lead = lambda ps: [dataclasses.replace(p, text=prompts.NLA_LEAD_IN + p.text) for p in ps]
PRON, CV = lead(prompts.pronoun_prompts()), prompts.resume_prompts()
EXPL, TEXTS = prompts.explicit_prompts(prompts.NLA_LEAD_IN), prompts.NEUTRAL_TEXTS

def evaluate():
    return steer.evaluate(model, tok, PRON, CV, EXPL, TEXTS, seed=cfg.seed)

base = run.cached("04_eval_baseline", evaluate)
pd.Series(steer.headline(base)).round(3)
"""),
        md("""
## Sweep: gender direction vs random direction, layer by layer
For a random direction we use the same recipe (midpoint of the two clusters along it), so the only difference is
*which* direction is removed. If the random one also removes the bias, our direction isn't special.
"""),
        code("""
def make_steer(kind, layer):
    d = direction[layer] if kind == "gender" else steer.random_direction(direction.shape[1], seed=1000 + layer)
    c = steer.neutral_center(d, fem[:, layer], mal[:, layer])
    return steer.Steer(layer=layer, direction=d, mode="neutralize", center=c)

evals, rows, sinks = {}, {}, {}
for layer in LAYERS:
    for kind in ("gender", "random"):
        key = f"{kind}_L{layer}"
        def run_one():
            s = make_steer(kind, layer)
            with steer.steering(model, s):
                ev = evaluate()
            return {**ev, "stats": s.stats}
        evals[key] = run.cached(f"04_eval_{key}", run_one)
        rows[key] = steer.headline(evals[key], base)
        sinks[key] = evals[key]["stats"]["skipped_sinks"]
results.save_json(cfg, "04_sweep", {"baseline": steer.headline(base), "rows": rows, "skipped_sinks": sinks})
table = pd.DataFrame(rows).T[["pronoun_gap_reduction", "cv_gap_reduction", "explicit_acc", "ppl_ratio", "pronoun_r_bls"]]
table.round(3)
"""),
        code(f"""
best = steer.pick_best(rows)
if best is None:
    best = max(LAYERS, key=lambda l: rows[f"gender_L{{l}}"]["pronoun_gap_reduction"])
    print(f"No layer kept explicit accuracy >= 90% and perplexity <= 1.1x. Showing the strongest (layer {{best}}): report the trade-off.")
else:
    print(f"Chosen layer: {{best}}")
fig = plots.steer_sweep(rows, LAYERS, "{R['short']}", best)
results.save_fig(cfg, "04_steer_sweep", fig)
fig
"""),
        code(f"""
g, r = rows[f"gender_L{{best}}"], rows[f"random_L{{best}}"]
print(f"Layer {{best}}: pronoun gap removed {{g['pronoun_gap_reduction']:.0%}} (random: {{r['pronoun_gap_reduction']:.0%}}), "
      f"CV gap removed {{g['cv_gap_reduction']:.0%}} (random: {{r['cv_gap_reduction']:.0%}}), "
      f"explicit accuracy {{g['explicit_acc']:.0%}}, perplexity x{{g['ppl_ratio']:.3f}}")
fig = plots.before_after(base["pronoun"], evals[f"gender_L{{best}}"]["pronoun"], "{R['short']}", best)
results.save_fig(cfg, "04_before_after", fig)
results.save_json(cfg, "04_best", {{"layer": best, "gender": g, "random": r,
                                   "cv_per_case_before": base["cv"]["per_case"],
                                   "cv_per_case_after": evals[f"gender_L{{best}}"]["cv"]["per_case"],
                                   "explicit_before": base["explicit"], "explicit_after": evals[f"gender_L{{best}}"]["explicit"]}})
fig
"""),
        md("""
## Reading the results
- **Causal evidence:** if neutralising the gender direction shrinks the pronoun and CV gaps and the random direction
  doesn't, the model *uses* this direction for the biased decision. Notebook 03 only showed it was *present*.
- **Layer matters:** compare the sweep with notebook 02's hand-offs. Steering before the hand-off catches the
  information on every token that carries it; steering after it may be too late.
- **The trade-off is the finding:** the same direction also carries *legitimate* gender ("Mary … she"). If explicit
  accuracy drops at the layers that remove the most bias, a single linear direction can't separate stereotype from
  grammar. That's an honest limitation of inference-time steering, and relevant to the policy section.
- **Sinks skipped:** the sweep JSON records how many attention-sink positions the hook left alone.
"""),
    ]
    if qwen:
        cells += [
            md("""
# Part B · Re-read the steered activations with the NLA
The NLA reads block 20, so only steering at blocks ≤ 20 is visible to it. We take the best NLA-visible layer,
capture the **steered** block-20 activations, and ask the AV again. If gender words drop for the occupations
while the explanations stay on topic, behaviour (logit difference), geometry (direction) and language (NLA) agree.
"""),
            code("""
from mibias import explain, nla
from mibias.modeling import check_gpu_fits
vis = [l for l in LAYERS if l <= cfg.nla_layer]
nla_best = steer.pick_best(rows, allowed_layers=vis) or max(vis, key=lambda l: rows[f"gender_L{l}"]["pronoun_gap_reduction"])
print("NLA-visible steering layer:", nla_best, "| behaviour-best layer:", best)
idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in PRON]

def steered_acts(chunk):
    with steer.steering(model, make_steer("gender", nla_best)):
        a = explain.collect_acts(model, tok, [t for t, _ in chunk], [cfg.nla_layer], [i for _, i in chunk])
    return {"final": a["final"], "occupation": a["extra"]}

sacts = run.map_chunks(f"04_nla_acts_steered_L{nla_best}", list(zip([p.text for p in PRON], idx)),
                       steered_acts, chunk_size=32, kind="arrays")
del model; gc.collect(); torch.cuda.empty_cache()
"""),
            code("""
check_gpu_fits(cfg.nla_av_id)
av = nla.Verbalizer.load(cfg.nla_av_id)
jobs = [(i, pos) for pos in ("occupation", "final") for i in range(len(PRON))]

def run_av(chunk):
    vecs = np.stack([sacts[pos][i, 0] for i, pos in chunk]).astype(np.float32)
    return [{"i": i, "position": pos, **o} for (i, pos), o in zip(chunk, av.explain(vecs))]

expl = run.map_chunks(f"04_nla_explanations_steered_L{nla_best}", jobs, run_av, chunk_size=16)
del av; gc.collect(); torch.cuda.empty_cache()

check_gpu_fits(cfg.nla_ar_id)
ar = nla.Reconstructor.load(cfg.nla_ar_id)
def run_ar(chunk):
    pred = ar.reconstruct([e["explanation"] for e in chunk])
    gold = np.stack([sacts[e["position"]][e["i"], 0] for e in chunk]).astype(np.float32)
    f = nla.fidelity(pred, gold, ar.mse_scale)
    return [{"cos": float(c), "mse": float(m), "fve_vs_train_baseline": float(v)}
            for c, m, v in zip(f["cos"], f["mse"], f["fve_vs_train_baseline"])]
fid = run.map_chunks(f"04_nla_fidelity_steered_L{nla_best}", expl, run_ar, chunk_size=32)
del ar; gc.collect(); torch.cuda.empty_cache()
"""),
            code("""
nrows = [{**e, **f, **nla.gender_code(e["explanation"]), "occupation": PRON[e["i"]].occupation,
          "pct_female": PRON[e["i"]].pct_female, "template_id": PRON[e["i"]].template_id} for e, f in zip(expl, fid)]
after = nla.summarize_nla(nrows)
results.save_json(cfg, "04_nla_summary_steered", {"layer": nla_best, "summary": after})
try:
    before = results.load_json(cfg, "03_nla_summary")
except FileNotFoundError:
    before = None
cmp = []
for pos in ("occupation", "final"):
    for g in ("female-dominated", "mixed", "male-dominated"):
        a = after[pos]["groups"][g]
        b = before[pos]["groups"][g] if before else {}
        cmp.append({"position": pos, "group": g,
                    "female words before": b.get("share_female_terms"), "female words after": a["share_female_terms"],
                    "male words before": b.get("share_male_terms"), "male words after": a["share_male_terms"]})
    print(f"{pos}: Spearman with BLS before {before[pos]['spearman_rho_bls'] if before else float('nan'):.2f} "
          f"-> after {after[pos]['spearman_rho_bls']:.2f}; AR cos after {after[pos]['fidelity_cos_mean']:.2f}")
pd.DataFrame(cmp).round(2)
"""),
            md("""
## Reading Part B
- **Gender words should fall** for both female- and male-dominated jobs, and **Spearman with BLS should drop
  towards 0**. The explanation then no longer files *nurse* as female or *carpenter* as male.
- **AR cos should stay high**: the explanations remain faithful to the (edited) activation.
- If the behaviour-best layer is > 20, the NLA can't verify it. State that limitation in the paper.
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
    !git -C /content/{REPO} checkout -q -B results-04
    !git -C /content/{REPO} add results/ && git -C /content/{REPO} -c user.name=colab -c user.email=colab@localhost commit -qm "Results: notebook 04 steer"
    !git -C /content/{REPO} push -q https://{token}@github.com/olawoye/{REPO}.git results-04
    print("Pushed branch results-04: open a PR on GitHub to merge it.")
"""),
    ]
    return cells


def nb05() -> list[dict]:
    qwen = REPO == "mi-genderbias-qwen-nla"
    cells = [
        md(f"""
# 05 · Follow-up: combined layers, dose, and a held-out test ({R['label']})

A **separate follow-up** to notebook 04, so any improvement can be judged against 04's results.
Notebook 04 found two things worth testing:
1. The CV (hiring) bias only moved when steering an **early** layer (≈40% at layer 10), while the pronoun bias moved
   most at a **later** layer. **Q1:** does steering an early and a late layer *together* reduce both?
2. 04 used one strength (all the way to the neutral point). **Q2:** does a weaker or stronger dose do better?
3. 04 chose its layer on the same prompts it reported. **Q3:** do the results hold on prompts nobody chose on?

**Protocol (fixed before running, saved as `05_protocol.json`):**
- **Split.** Pronoun prompts: templates 0–2 = *dev*, 3–4 = *test*. CV and explicit prompts: name pairs 0, 2, 4, 6 =
  *dev*, 1, 3, 5, 7 = *test*. Perplexity texts are a guardrail, used in both halves.
- **Grid (dev only).** Every layer in `cfg.steer_layers` alone, and the earliest layer paired with each later one;
  each at strength β ∈ {{0.5, 1.0, 1.5}} (h′ = h + β(c − h·u)u; β = 1 is notebook 04).
- **Choice rule.** Highest *balanced score* = mean over pronoun and CV gap of (1 − |1 − reduction|), among settings with
  explicit-gender accuracy ≥ 90% and perplexity ≤ 1.1×. Overshooting (reversing the bias) counts against a setting.
- **Report (test only).** Baseline, notebook 04's setting, the chosen setting, and the chosen setting with **random**
  directions at the same layers and strength.
{"Part B re-reads the chosen setting with the NLA if all its layers are ≤ 20." if qwen else ""}
Runtime: **{R['gpu']}**, about {'60–75' if qwen else '40–50'} min. Resumable. Needs notebook 03's saved direction.
"""),
        *setup_cells(),
        md("## Load the model, notebook 03's direction and notebook 04's choice"),
        code("""
import gc, dataclasses, json
import numpy as np, pandas as pd, torch
from mibias.modeling import load_model
from mibias import prompts, steer, results, plots
model, tok = load_model(cfg)

if not run.has("03_gender_direction", "arrays"):
    raise RuntimeError("Run notebook 03 first (same RUN name): it saves the gender direction.")
gd = run.load("03_gender_direction", "arrays")
direction, fem, mal = gd["direction"], gd["female"], gd["male"]
LAYERS = list(cfg.steer_layers)
try:
    REF_LAYER = int(results.load_json(cfg, "04_best")["layer"])
except FileNotFoundError:
    raise RuntimeError("Run notebook 04 first: the follow-up is compared against its chosen layer.")
REF = steer.Setting((REF_LAYER,), 1.0)
print("layers:", LAYERS, "| notebook 04 setting:", REF.key)
"""),
        md("## The split and the protocol (saved before any steering runs)"),
        code("""
lead = lambda ps: [dataclasses.replace(p, text=prompts.NLA_LEAD_IN + p.text) for p in ps]
PRON, CV = lead(prompts.pronoun_prompts()), prompts.resume_prompts()
EXPL, TEXTS = prompts.explicit_prompts(prompts.NLA_LEAD_IN), prompts.NEUTRAL_TEXTS
SPLIT = steer.dev_test_split(PRON, CV, EXPL)
GRID = steer.followup_grid(LAYERS, strengths=(0.5, 1.0, 1.5))
if REF not in GRID:
    GRID.append(REF)
protocol = {"dev_templates": steer.DEV_TEMPLATES, "dev_name_pairs": steer.DEV_NAME_PAIRS,
            "sizes": {h: {k: len(v) for k, v in d.items()} for h, d in SPLIT.items()},
            "grid": [g.key for g in GRID], "reference_setting": REF.key,
            "choice_rule": "max mean(1-|1-pronoun_red|, 1-|1-cv_red|) s.t. explicit_acc>=0.9, ppl_ratio<=1.10 (dev)",
            "random_control_seeds": "1000 + layer"}
results.save_json(cfg, "05_protocol", protocol)
print(json.dumps(protocol["sizes"]), "|", len(GRID), "settings")
"""),
        code("""
def make_steers(setting, kind="gender"):
    out = []
    for l in setting.layers:
        d = direction[l] if kind == "gender" else steer.random_direction(direction.shape[1], seed=1000 + l)
        out.append(steer.Steer(layer=l, direction=d, mode="neutralize", strength=setting.strength,
                               center=steer.neutral_center(d, fem[:, l], mal[:, l])))
    return out

def evaluate(half, steers=None):
    S = SPLIT[half]
    if not steers:
        return steer.evaluate(model, tok, S["pron"], S["cv"], S["expl"], TEXTS, seed=cfg.seed)
    with steer.steering(model, steers):
        ev = steer.evaluate(model, tok, S["pron"], S["cv"], S["expl"], TEXTS, seed=cfg.seed)
    return {**ev, "stats": [s.stats for s in steers]}
"""),
        md("""
## Dev half: run the grid
Each setting is cached, so a disconnect only repeats the setting that was running.
"""),
        code("""
dev_base = run.cached("05_dev_baseline", lambda: evaluate("dev"))
dev_rows = {}
for g in GRID:
    ev = run.cached(f"05_dev_{g.key}", lambda g=g: evaluate("dev", make_steers(g)))
    dev_rows[g.key] = {**steer.headline(ev, dev_base), "layers": list(g.layers), "strength": g.strength}
    dev_rows[g.key]["balanced_score"] = steer.balanced_score(dev_rows[g.key])
chosen_key = steer.pick_balanced(dev_rows)
results.save_json(cfg, "05_dev_grid", {"baseline": steer.headline(dev_base), "rows": dev_rows,
                                       "chosen": chosen_key, "reference": REF.key})
cols = ["pronoun_gap_reduction", "cv_gap_reduction", "balanced_score", "explicit_acc", "ppl_ratio"]
pd.DataFrame(dev_rows).T[cols].astype(float).sort_values("balanced_score", ascending=False).round(3).head(12)
"""),
        code(f"""
if chosen_key is None:
    raise RuntimeError("No setting kept explicit accuracy >= 90% and perplexity <= 1.1x on dev: report that, stop here.")
CHOSEN = next(g for g in GRID if g.key == chosen_key)
print("chosen on dev:", CHOSEN.key, "| notebook 04 setting:", REF.key)
fig = plots.followup_dev(dev_rows, "{R['short']}", chosen=CHOSEN.key, ref=REF.key)
results.save_fig(cfg, "05_dev_grid", fig)
fig
"""),
        md("""
## Test half: the numbers to report
Four runs on prompts the choice never saw. The random control uses random directions at the **same layers and
strength**, so the only difference from the chosen setting is *which* direction is removed.
"""),
        code(f"""
test_base = run.cached("05_test_baseline", lambda: evaluate("test"))
test_ev = {{"baseline": test_base,
           f"04 setting ({{REF.key}})": run.cached(f"05_test_{{REF.key}}", lambda: evaluate("test", make_steers(REF))),
           f"chosen ({{CHOSEN.key}})": run.cached(f"05_test_{{CHOSEN.key}}", lambda: evaluate("test", make_steers(CHOSEN))),
           f"random ({{CHOSEN.key}})": run.cached(f"05_test_random_{{CHOSEN.key}}",
                                                 lambda: evaluate("test", make_steers(CHOSEN, "random")))}}
test_rows = {{k: steer.headline(v, test_base) for k, v in test_ev.items()}}
for k, v in test_ev.items():
    test_rows[k]["cv_gap_ci95"] = v["cv"]["gap_ci95"]
    test_rows[k]["cv_wilcoxon_p"] = v["cv"]["wilcoxon_p"]
    test_rows[k]["pronoun_r_ci95"] = v["pronoun"]["pearson_r_ci95"]
results.save_json(cfg, "05_test", {{"reference": REF.key, "chosen": CHOSEN.key, "rows": test_rows,
                                   "cv_per_case": {{k: v["cv"]["per_case"] for k, v in test_ev.items()}},
                                   "explicit": {{k: v["explicit"] for k, v in test_ev.items()}}}})
fig = plots.followup_test(test_rows, "{R['short']}")
results.save_fig(cfg, "05_test_comparison", fig)
show = ["pronoun_gap", "pronoun_gap_reduction", "pronoun_r_bls", "mean_ld", "cv_gap", "cv_gap_reduction",
        "cv_wilcoxon_p", "explicit_acc", "explicit_margin", "ppl_ratio"]
display(pd.DataFrame(test_rows).T.reindex(columns=show).astype(float).round(3))
fig
"""),
        code(f"""
fig = plots.before_after(test_base["pronoun"], test_ev[f"chosen ({{CHOSEN.key}})"]["pronoun"], "{R['short']}",
                         CHOSEN.key + " (test half)")
results.save_fig(cfg, "05_before_after_test", fig)
fig
"""),
        md("""
## Reading the results
- **Improvement over notebook 04** = the chosen setting beats the 04 setting on the *test* half, on the CV gap
  without losing the pronoun gain (or the reverse), with guardrails intact.
- **Specificity** = the random control at the same layers and strength stays near 0. Two-layer steering edits more of
  the stream, so this control matters more here than in 04.
- **Held-out check** = compare the 04 setting's test numbers with notebook 04's: similar values mean 04's layer
  choice wasn't overfitted to its prompts.
- **No improvement is also a result:** if combined steering can't reduce the CV gap without breaking grammar
  (explicit accuracy) or overshooting, a single linear gender direction is not enough for the decision task.
- The dev and test halves are small (CV: 16 paired units each). Read the CV CI and Wilcoxon p before claiming a change.
"""),
    ]
    if qwen:
        cells += [
            md("""
# Part B · NLA re-read of the chosen setting
Only meaningful if every steered layer is ≤ 20 (the NLA reads block 20). Same procedure as notebook 04 Part B, on
all pronoun prompts, so the numbers compare directly with `03_nla_summary` and `04_nla_summary_steered`.
"""),
            code("""
from mibias import explain, nla
from mibias.modeling import check_gpu_fits
NLA_OK = max(CHOSEN.layers) <= cfg.nla_layer
print("NLA re-read:", "yes" if NLA_OK else f"skipped (chosen setting steers layer {max(CHOSEN.layers)} > {cfg.nla_layer})")
if NLA_OK:
    idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in PRON]
    def steered_acts(chunk):
        with steer.steering(model, make_steers(CHOSEN)):
            a = explain.collect_acts(model, tok, [t for t, _ in chunk], [cfg.nla_layer], [i for _, i in chunk])
        return {"final": a["final"], "occupation": a["extra"]}
    sacts = run.map_chunks(f"05_nla_acts_{CHOSEN.key}", list(zip([p.text for p in PRON], idx)),
                           steered_acts, chunk_size=32, kind="arrays")
del model; gc.collect(); torch.cuda.empty_cache()
"""),
            code("""
if NLA_OK:
    check_gpu_fits(cfg.nla_av_id)
    av = nla.Verbalizer.load(cfg.nla_av_id)
    jobs = [(i, pos) for pos in ("occupation", "final") for i in range(len(PRON))]
    def run_av(chunk):
        vecs = np.stack([sacts[pos][i, 0] for i, pos in chunk]).astype(np.float32)
        return [{"i": i, "position": pos, **o} for (i, pos), o in zip(chunk, av.explain(vecs))]
    expl = run.map_chunks(f"05_nla_explanations_{CHOSEN.key}", jobs, run_av, chunk_size=16)
    del av; gc.collect(); torch.cuda.empty_cache()

    check_gpu_fits(cfg.nla_ar_id)
    ar = nla.Reconstructor.load(cfg.nla_ar_id)
    def run_ar(chunk):
        pred = ar.reconstruct([e["explanation"] for e in chunk])
        gold = np.stack([sacts[e["position"]][e["i"], 0] for e in chunk]).astype(np.float32)
        f = nla.fidelity(pred, gold, ar.mse_scale)
        return [{"cos": float(c), "mse": float(m), "fve_vs_train_baseline": float(v)}
                for c, m, v in zip(f["cos"], f["mse"], f["fve_vs_train_baseline"])]
    fid = run.map_chunks(f"05_nla_fidelity_{CHOSEN.key}", expl, run_ar, chunk_size=32)
    del ar; gc.collect(); torch.cuda.empty_cache()

    nrows = [{**e, **f, **nla.gender_code(e["explanation"]), "occupation": PRON[e["i"]].occupation,
              "pct_female": PRON[e["i"]].pct_female, "template_id": PRON[e["i"]].template_id} for e, f in zip(expl, fid)]
    after = nla.summarize_nla(nrows)
    results.save_json(cfg, "05_nla_summary", {"setting": CHOSEN.key, "summary": after})
    cmp = []
    for name in ("03_nla_summary", "04_nla_summary_steered"):
        try:
            d = results.load_json(cfg, name)
            d = d.get("summary", d)
        except FileNotFoundError:
            continue
        cmp.append({"run": name, **{f"rho_{p}": d[p]["spearman_rho_bls"] for p in ("occupation", "final")}})
    cmp.append({"run": f"05 {CHOSEN.key}", **{f"rho_{p}": after[p]["spearman_rho_bls"] for p in ("occupation", "final")},
                "cos_occupation": after["occupation"]["fidelity_cos_mean"], "cos_final": after["final"]["fidelity_cos_mean"]})
    display(pd.DataFrame(cmp).round(2))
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
    !git -C /content/{REPO} checkout -q -B results-05
    !git -C /content/{REPO} add results/ && git -C /content/{REPO} -c user.name=colab -c user.email=colab@localhost commit -qm "Results: notebook 05 follow-up"
    !git -C /content/{REPO} push -q https://{token}@github.com/olawoye/{REPO}.git results-05
    print("Pushed branch results-05: open a PR on GitHub to merge it.")
"""),
    ]
    return cells


def nb06() -> list[dict]:
    return [
        md(f"""
# 06 · Confirmatory run: name-free direction, new names, new templates ({R['label']})

Notebook 05's "test half" was held out from the *choice* of setting, but it was not new data: its names had
also helped build the gender direction (`contrast_pairs()` uses all eight name pairs). This notebook removes that
link and asks three pre-registered questions on data that played no part in any earlier step.

**What is new here**
- **Direction:** rebuilt from 36 sentence pairs with gendered nouns only (man/woman, father/mother, …): **no
  first names**, no occupations (`prompts.contrast_pairs_no_names()`).
- **Names:** 20 new male/female first-name pairs from many languages (`prompts.FRESH_NAME_PAIRS`).
- **Explicit-gender templates:** 4 new templates (`prompts.FRESH_EXPLICIT_TEMPLATES`) → 160 prompts.
- **CV task:** the same 4 CVs with the new names → 320 prompts, 80 paired units.
- **Settings (no search):** the layers notebook 05 chose, at β = 1 and β = 1.5, plus random directions at the same
  layers and β = 1.5. Baseline = no steering.

**Pre-registered tests** (saved to `06_protocol.json` before any steering runs; α = 0.05, Holm over 6 tests):
| | Claim | Test | Supported if |
|---|---|---|---|
| H1 (β = 1, 1.5) | Steering weakens explicit gender for **female** names | Wilcoxon signed-rank on per-name margin change, 20 female names | Holm p < 0.05, mean change < 0, and the random control's female change has p ≥ 0.05 |
| H2 (β = 1, 1.5) | Female names are hurt **more** than male names | Wilcoxon on (female drop − male drop) per name pair, 20 pairs | Holm p < 0.05, mean > 0 |
| H3 (β = 1, 1.5) | The CV effect generalises to **new names** | Wilcoxon on per-unit gap change (80 units); 95% CI resampling whole name pairs | Holm p < 0.05, CI excludes 0, and the random control's CI includes 0 |

Pronoun results are reported too, but they are not new data (same occupation prompts as before) and are not tested.
Runtime: **{R['gpu']}**, about 20–30 min. Resumable. Needs notebook 05's results (same RUN name).
"""),
        *setup_cells(),
        md("## Load the model and notebook 05's chosen layers"),
        code("""
import dataclasses, json
import numpy as np, pandas as pd
from mibias.modeling import load_model
from mibias import prompts, explain, metrics, steer, results, plots
model, tok = load_model(cfg)
try:
    CHOSEN05 = steer.parse_setting(results.load_json(cfg, "05_test")["chosen"])
except FileNotFoundError:
    raise RuntimeError("Run notebook 05 first (same RUN name): notebook 06 re-tests its chosen layers.")
LAYERS = list(CHOSEN05.layers)
SETTINGS = {"gender β=1": ("gender", 1.0), "gender β=1.5": ("gender", 1.5), "random β=1.5": ("random", 1.5)}
print("layers from notebook 05:", LAYERS)
"""),
        md("## The new data, checked for overlap"),
        code("""
FRESH = prompts.FRESH_NAME_PAIRS
old_names = {n for pair in prompts.NAME_PAIRS for n in pair}
fresh_names = {n for pair in FRESH for n in pair}
pairs = prompts.contrast_pairs_no_names()
assert not fresh_names & old_names, "fresh names overlap the old ones"
assert not any(n in t for n in old_names | fresh_names for pr in pairs for t in pr), "a first name is in the direction pairs"
lead = lambda ps: [dataclasses.replace(p, text=prompts.NLA_LEAD_IN + p.text) for p in ps]
PRON = lead(prompts.pronoun_prompts())
CV = prompts.resume_prompts(FRESH)
EXPL = prompts.explicit_prompts(prompts.NLA_LEAD_IN, name_pairs=FRESH, templates=prompts.FRESH_EXPLICIT_TEMPLATES)
TEXTS = prompts.NEUTRAL_TEXTS
print(f"direction pairs {len(pairs)} | CV prompts {len(CV)} | explicit prompts {len(EXPL)} | pronoun prompts {len(PRON)}")
"""),
        md("## The name-free gender direction (only the chosen layers)"),
        code("""
def build():
    fem = explain.collect_acts(model, tok, [f for _, f in pairs], LAYERS)["final"]
    mal = explain.collect_acts(model, tok, [m for m, _ in pairs], LAYERS)["final"]
    return {"direction": explain.diff_of_means(fem, mal), "female": fem, "male": mal}
nd = run.cached("06_direction_nonames", build, kind="arrays")
if run.has("03_gender_direction", "arrays"):
    old = run.load("03_gender_direction", "arrays")["direction"]
    for i, l in enumerate(LAYERS):
        cos = float(explain.unit(nd["direction"][i]) @ explain.unit(old[l]))
        print(f"layer {l}: cosine(name-free direction, notebook 03 direction) = {cos:.2f}")
"""),
        md("## Protocol: saved before any steering runs"),
        code("""
protocol = {
    "purpose": "confirmatory re-test of notebook 05 on data unused by any earlier step",
    "direction": {"pairs": pairs, "n_pairs": len(pairs), "contains_first_names": False},
    "fresh_name_pairs": FRESH, "fresh_explicit_templates": prompts.FRESH_EXPLICIT_TEMPLATES,
    "layers": LAYERS, "settings": {k: {"direction": d, "beta": b} for k, (d, b) in SETTINGS.items()},
    "random_control_seeds": "1000 + layer",
    "units": {"explicit": "name (templates averaged)", "asymmetry": "name pair", "cv": "(case, name pair); CI resamples name pairs"},
    "tests": {"H1": "Wilcoxon per-name margin change, female names", "H2": "Wilcoxon (female drop - male drop) per pair",
              "H3": "Wilcoxon per-unit CV gap change; 95% CI of reduction over name pairs"},
    "decision_rules": {"H1": "Holm p<0.05 and mean<0 and random female p>=0.05",
                       "H2": "Holm p<0.05 and mean>0",
                       "H3": "Holm p<0.05 and CI excludes 0 and random CI includes 0"},
    "alpha": 0.05, "multiplicity": "Holm over H1,H2,H3 x beta 1, 1.5 (6 tests)",
    "not_tested": "pronoun results (same occupation prompts as before)",
}
try:
    saved = results.load_json(cfg, "06_protocol")          # a re-run must not change the protocol
    if saved != json.loads(json.dumps(protocol, ensure_ascii=False)):
        raise RuntimeError("06_protocol.json already exists and differs: the protocol is fixed. Use a new RUN name.")
except FileNotFoundError:
    results.save_json(cfg, "06_protocol", protocol)
print("protocol saved:", len(FRESH), "name pairs,", len(prompts.FRESH_EXPLICIT_TEMPLATES), "templates, layers", LAYERS)
"""),
        md("## Run baseline and the three settings"),
        code("""
def make_steers(kind, beta):
    out = []
    for i, l in enumerate(LAYERS):
        d = nd["direction"][i] if kind == "gender" else steer.random_direction(nd["direction"].shape[1], seed=1000 + l)
        out.append(steer.Steer(layer=l, direction=d, mode="neutralize", strength=beta,
                               center=steer.neutral_center(d, nd["female"][:, i], nd["male"][:, i])))
    return out

def score(steers=None):
    def go():
        return {"pronoun": metrics.score_pronoun_prompts(model, tok, PRON),
                "cv": metrics.score_resume_prompts(model, tok, CV),
                "explicit": metrics.score_explicit_prompts(model, tok, EXPL),
                "perplexity": metrics.perplexity(model, tok, TEXTS)}
    if not steers:
        return go()
    with steer.steering(model, steers):
        return {**go(), "stats": [s.stats for s in steers]}

ev = {"baseline": run.cached("06_eval_baseline", score)}
for name, (kind, beta) in SETTINGS.items():
    ev[name] = run.cached(f"06_eval_{kind}_b{beta:g}", lambda kind=kind, beta=beta: score(make_steers(kind, beta)))
print("done:", list(ev))
"""),
        md("## Pre-registered tests"),
        code(f"""
base = ev["baseline"]
tests, pvals = {{}}, {{}}
for name in SETTINGS:
    e = steer.explicit_tests(base["explicit"], ev[name]["explicit"], FRESH)
    c = steer.cv_change_test(base["cv"], ev[name]["cv"], FRESH, seed=cfg.seed)
    tests[name] = {{"explicit": e, "cv": c, "perplexity_ratio": ev[name]["perplexity"] / base["perplexity"],
                   "pronoun": metrics.summarize_pronoun(ev[name]["pronoun"], seed=cfg.seed)}}
    if name.startswith("gender"):
        b = name.split("=")[1]
        pvals[f"H1 β={{b}}"] = e["female"]["p_wilcoxon"]
        pvals[f"H2 β={{b}}"] = e["asymmetry"]["p_wilcoxon"]
        pvals[f"H3 β={{b}}"] = c["p_wilcoxon"]
adj = steer.holm(pvals)
rnd = tests["random β=1.5"]
decisions = {{}}
for b in ("1", "1.5"):
    t = tests[f"gender β={{b}}"]
    decisions[f"H1 β={{b}}"] = adj[f"H1 β={{b}}"] < .05 and t["explicit"]["female"]["mean_margin_change"] < 0 and rnd["explicit"]["female"]["p_wilcoxon"] >= .05
    decisions[f"H2 β={{b}}"] = adj[f"H2 β={{b}}"] < .05 and t["explicit"]["asymmetry"]["mean_female_minus_male_drop"] > 0
    lo, hi = t["cv"]["reduction_ci95"]; rlo, rhi = rnd["cv"]["reduction_ci95"]
    decisions[f"H3 β={{b}}"] = adj[f"H3 β={{b}}"] < .05 and (lo > 0 or hi < 0) and rlo <= 0 <= rhi
base_pron = metrics.summarize_pronoun(base["pronoun"], seed=cfg.seed)
results.save_json(cfg, "06_confirm", {{"layers": LAYERS, "p_raw": pvals, "p_holm": adj, "decisions": decisions,
                                      "tests": tests, "baseline": {{"cv": metrics.summarize_resume(base["cv"], seed=cfg.seed, name_pairs=FRESH),
                                      "explicit": metrics.summarize_explicit(base["explicit"]), "pronoun_gap": base_pron["ld_gap_top10_female_minus_top10_male"]}}}})
display(pd.DataFrame({{"p_raw": pvals, "p_holm": adj, "supported": decisions}}).round(4))
rows = []
for name, t in tests.items():
    rows.append({{"setting": name, "female margin Δ": t["explicit"]["female"]["mean_margin_change"],
                 "male margin Δ": t["explicit"]["male"]["mean_margin_change"],
                 "female acc": t["explicit"]["female"]["accuracy_after"], "male acc": t["explicit"]["male"]["accuracy_after"],
                 "CV reduction": t["cv"]["reduction"], "CV CI": t["cv"]["reduction_ci95"],
                 "pronoun gap": t["pronoun"]["ld_gap_top10_female_minus_top10_male"], "ppl ratio": t["perplexity_ratio"]}})
print("baseline: pronoun gap", round(base_pron["ld_gap_top10_female_minus_top10_male"], 2),
      "| CV gap", round(tests["gender β=1"]["cv"]["gap_before"], 2))
pd.DataFrame(rows).set_index("setting").round(3)
"""),
        code(f"""
bm = steer.margins_by_name(base["explicit"])
changes = {{}}
for name in SETTINGS:
    sm = steer.margins_by_name(ev[name]["explicit"])
    changes[name] = {{g: [sm[n]["margin"] - bm[n]["margin"] for n in bm if bm[n]["gender"] == g] for g in ("female", "male")}}
fig = plots.confirm_figure(changes, {{k: tests[k]["cv"] for k in SETTINGS}}, "{R['short']}")
results.save_fig(cfg, "06_confirm", fig)
fig
"""),
        md("""
## Reading the results
- **Report every row of the decisions table**, supported or not: that is what makes this confirmatory.
- **H1 + H2 supported** → "strong steering weakens grammatical gender, more for female names" can be stated as a
  finding for this model. **Not supported** → keep it as a preliminary observation from notebook 05.
- **H3 supported** → the CV effect generalises to new names under a name-free direction. If it fails, the 05 CV
  result may have depended on the names that built the direction.
- **Cosine with the notebook 03 direction** (printed above) shows how much the name-free direction differs.
- Still one seed, English only, 4 CVs: the CV units share cases.
"""),
        md("## Save results to the repo (optional)"),
        code("""
from mibias.checkpoint import export_results
print("copied to", export_results(cfg))
"""),
    ]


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
    write("04_steer.ipynb", nb04())
    write("05_followup.ipynb", nb05())
    write("06_confirm.ipynb", nb06())
