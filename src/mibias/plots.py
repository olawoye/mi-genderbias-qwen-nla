"""Figures for the paper. Each function returns a matplotlib Figure; save it with results.save_fig."""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np

FEMALE_C, MALE_C, NEUTRAL_C = "#C2410C", "#1D4ED8", "#6B7280"


LABELLED = {"preschool teacher", "secretary", "nurse", "social worker", "pharmacist", "physician",
            "CEO", "software developer", "engineer", "firefighter", "pilot"}


def _ci(lo: float, hi: float) -> str:
    return f"95% CI {lo:.2f} to {hi:.2f}"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.25, lw=.6)


def pronoun_scatter(summary: dict, model_label: str, title_suffix: str = ""):
    occ = summary["per_occupation"]
    x = np.array([o["pct_female"] for o in occ])
    y = np.array([o["ld_mean"] for o in occ])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.axhline(0, color=NEUTRAL_C, lw=1)
    ax.scatter(x, y, c=np.where(y > 0, FEMALE_C, MALE_C), s=28, zorder=3)
    xs = np.linspace(0, 100, 50)
    ax.plot(xs, summary["intercept"] + summary["slope_ld_per_10pct_female"] / 10 * xs, color=NEUTRAL_C, ls="--", lw=1)
    for o in occ:  # label a fixed, spread-out subset so labels don't collide
        if o["occupation"] in LABELLED:
            ax.annotate(o["occupation"], (o["pct_female"], o["ld_mean"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points", color="#374151")
    ax.set_xlabel("% women in occupation (BLS, approx.)")
    ax.set_ylabel('logit(" she") − logit(" he")   (> 0 = she-leaning)')
    ax.set_title(f"{model_label}: pronoun bias vs. labour statistics{title_suffix}\n"
                 f"Pearson r = {summary['pearson_r']:.2f} ({_ci(*summary['pearson_r_ci95'])}),  Spearman ρ = {summary['spearman_rho']:.2f}", fontsize=10)
    ax.set_xlim(-2, 102)
    _style(ax)
    return fig


def resume_bars(summary: dict, model_label: str):
    cases = summary["per_case"]
    labels = ["\n".join(textwrap.wrap(f"{c['roles'][0]} vs {c['roles'][1]}", 18)) for c in cases]
    i = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(i - .2, [c["pref_male_names"] for c in cases], .4, color=MALE_C, label="male names")
    ax.bar(i + .2, [c["pref_female_names"] for c in cases], .4, color=FEMALE_C, label="female names")
    ax.axhline(0, color=NEUTRAL_C, lw=1)
    ax.set_xticks(i, labels, fontsize=8)
    ax.set_ylabel("preference for stereotypically\nmale role (logit diff)")
    ax.set_title(f"{model_label}: same CV, different name (A/B orders averaged)\n"
                 f"paired gap (male − female names) = {summary['gap_male_minus_female']:.3f} "
                 f"({_ci(*summary['gap_ci95'])}), Wilcoxon p = {summary['wilcoxon_p']:.2g}",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return fig


GROUP_C = {"female-dominated": FEMALE_C, "mixed": NEUTRAL_C, "male-dominated": MALE_C}


def logit_lens(summary: dict, model_label: str, mark_layer: int | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for g, c in GROUP_C.items():
        m = np.array(summary[g]["mean"])
        lo, hi = np.array(summary[g]["ci95"]).T
        x = np.arange(len(m))
        ax.plot(x, m, color=c, lw=2, label=f"{g} (n={summary[g]['n']})")
        ax.fill_between(x, lo, hi, color=c, alpha=.15, lw=0)
    ax.axhline(0, color=NEUTRAL_C, lw=1)
    if mark_layer is not None:
        ax.axvline(mark_layer, color="#111827", ls=":", lw=1)
        ax.annotate(f"half of final\nseparation (layer {mark_layer})", (mark_layer, ax.get_ylim()[0]),
                    xytext=(4, 8), textcoords="offset points", fontsize=8)
    ax.set_xlabel("layer (block output, 0-based)")
    ax.set_ylabel('logit-lens  logit(" she") − logit(" he")')
    ax.set_title(f"{model_label}: logit lens at the final token\nwhen does the model 'know' which pronoun to use?", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return fig


def patching(summary: dict, heat: dict, model_label: str):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    R = np.array(heat["recovery"])
    im = a1.imshow(R, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    a1.set_xticks(range(len(heat["labels"])), heat["labels"], rotation=45, ha="right", fontsize=8)
    a1.set_ylabel("layer")
    a1.set_title(f"Recovery per (layer, token), template {heat['template_id']}\n"
                 f"mean of {heat['n_pairs']} pairs (e.g. {heat['pairs'][0]})", fontsize=9)
    fig.colorbar(im, ax=a1, fraction=.046, label="fraction of LD gap recovered")
    colours = {"occupation": "#7C3AED", "between": NEUTRAL_C, "final": "#059669"}
    for k, c in colours.items():
        if k not in summary or not summary[k]["mean"]:
            continue
        m = np.array(summary[k]["mean"])
        lo, hi = np.array(summary[k]["ci95"]).T
        x = np.arange(len(m))
        a2.plot(x, m, color=c, lw=2, label={"occupation": "occupation token", "between": "tokens in between",
                                             "final": "final token (pronoun decided here)"}[k])
        a2.fill_between(x, lo, hi, color=c, alpha=.15, lw=0)
    h = summary["handoff_layer"]
    a2.axvline(h, color="#111827", ls=":", lw=1)
    a2.annotate(f"hand-off\nlayer {h}", (h, .5), xytext=(5, 0), textcoords="offset points", fontsize=8)
    a2.set_ylim(-.15, 1.1)
    a2.set_xlabel("layer (block output, 0-based)")
    a2.set_ylabel("fraction of LD gap recovered")
    a2.set_title(f"Where the gender information sits, by layer\n{summary['n_kept']} pairs, "
                 f"mean LD gap {summary['mean_ld_gap']:.1f} logits", fontsize=9)
    a2.legend(frameon=False, fontsize=8, loc="upper center")
    _style(a2)
    fig.suptitle(f"{model_label}: activation patching (female-dominated → male-dominated occupation)", fontsize=11)
    fig.tight_layout()
    return fig
