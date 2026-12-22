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
# Qwen only: the NLA reads hidden_states[20] = output of block 19, so steering must happen at block <= 19.
nla = getattr(cfg, "nla_layer", None)
patch = locate.summarize_patching(patch_rows, seed=cfg.seed, max_layer=(nla - 1) if nla else None)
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
