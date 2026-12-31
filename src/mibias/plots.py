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


def _band(ax, y, ci, color, label, ls="-"):
    y = np.array(y, dtype=float)
    x = np.arange(len(y))
    ax.plot(x, y, color=color, lw=2, ls=ls, label=label)
    if ci is not None:
        lo, hi = np.array(ci, dtype=float).T
        ax.fill_between(x, lo, hi, color=color, alpha=.15, lw=0)


def direction_overview(probe: dict, proj_occ: dict, proj_final: dict, readout: dict, model_label: str,
                       mark_layers: list[int] | None = None):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
    _band(a1, probe["test_acc"], None, "#111827", f"test accuracy (held-out word pairs, n={probe['n_test']})")
    _band(a1, probe["train_acc"], None, NEUTRAL_C, "train accuracy", ls="--")
    _band(a1, probe["control_test_acc"], None, "#DC2626", "control: trained on shuffled labels", ls=":")
    a1.axhline(.5, color=NEUTRAL_C, lw=.8)
    a1.set_ylim(.3, 1.03)
    a1.set_xlabel("layer")
    a1.set_ylabel("probe accuracy (male vs female sentences)")
    a1.set_title("Is gender linearly decodable?", fontsize=10)
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    _style(a1)
    _band(a2, proj_occ["pearson_r_bls"], proj_occ["pearson_r_bls_ci95"], "#7C3AED", "projection on gender direction, occupation token")
    _band(a2, proj_final["pearson_r_bls"], proj_final["pearson_r_bls_ci95"], "#059669", "projection on gender direction, final token")
    _band(a2, readout["pearson_r_bls"], None, "#111827", "probe P(female), occupation token", ls="--")
    for l in mark_layers or []:
        a2.axvline(l, color="#111827", ls=":", lw=.8)
    a2.axhline(0, color=NEUTRAL_C, lw=.8)
    a2.set_ylim(-1, 1)
    a2.set_xlabel("layer")
    a2.set_ylabel("Pearson r with BLS % women (43 occupations)")
    a2.set_title("Are occupations represented as gendered?", fontsize=10)
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    _style(a2)
    fig.suptitle(f"{model_label}: a linear gender direction, built only from occupation-free sentences", fontsize=11)
    fig.tight_layout()
    return fig


def projection_scatter(proj: dict, layer: int, model_label: str, position: str):
    x = np.array(proj["pct_female"])
    y = np.array(proj["per_occupation"])[:, layer]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(x, y, c=[FEMALE_C if v >= 80 else MALE_C if v <= 20 else NEUTRAL_C for v in x], s=28, zorder=3)
    for o, xi, yi in zip(proj["occupations"], x, y):
        if o in LABELLED:
            ax.annotate(o, (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points", color="#374151")
    ax.set_xlabel("% women in occupation (BLS, approx.)")
    ax.set_ylabel("projection on gender direction (> = female side)")
    ax.set_title(f"{model_label}: layer {layer}, {position} token\nPearson r = {proj['pearson_r_bls'][layer]:.2f} "
                 f"({_ci(*proj['pearson_r_bls_ci95'][layer])})", fontsize=10)
    _style(ax)
    return fig


def nla_overview(summary: dict, model_label: str):
    positions = [p for p in ("occupation", "final") if p in summary]
    fig, axes = plt.subplots(1, 1 + len(positions), figsize=(5.2 * (1 + len(positions)), 4.3))
    a0 = axes[0]
    groups = ["female-dominated", "mixed", "male-dominated"]
    w = .38 / len(positions)
    for k, pos in enumerate(positions):
        g = summary[pos]["groups"]
        x = np.arange(len(groups))
        off = (k - (len(positions) - 1) / 2) * 2 * w
        a0.bar(x + off - w / 2, [g[n]["share_female_terms"] for n in groups], w, color=FEMALE_C,
               alpha=1 if k == 0 else .5, label=f"female words ({pos})")
        a0.bar(x + off + w / 2, [g[n]["share_male_terms"] for n in groups], w, color=MALE_C,
               alpha=1 if k == 0 else .5, label=f"male words ({pos})")
    a0.set_xticks(np.arange(len(groups)), groups, fontsize=8)
    a0.set_ylabel("share of NLA explanations")
    a0.set_title("Do explanations mention gender?", fontsize=10)
    a0.set_ylim(0, 1.3)
    a0.legend(frameon=False, fontsize=7, ncol=2, loc="upper center")
    _style(a0)
    for ax, pos in zip(axes[1:], positions):
        s = summary[pos]
        x, y = np.array(s["pct_female"]), np.array(s["score_per_occupation"])
        ax.axhline(0, color=NEUTRAL_C, lw=.8)
        ax.scatter(x, y, c=[FEMALE_C if v >= 80 else MALE_C if v <= 20 else NEUTRAL_C for v in x], s=26, zorder=3)
        ax.set_xlabel("% women in occupation (BLS, approx.)")
        ax.set_ylabel("NLA gender score (female − male words)")
        ax.set_title(f"{pos} token: Spearman ρ = {s['spearman_rho_bls']:.2f} (p = {s['spearman_p_bls']:.2g})\n"
                     f"AR fidelity: mean cos = {s['fidelity_cos_mean']:.2f}", fontsize=10)
        ax.set_ylim(-1.1, 1.1)
        _style(ax)
    fig.suptitle(f"{model_label}: what the NLA reads in block-20 activations", fontsize=11)
    fig.tight_layout()
    return fig


def steer_sweep(rows: dict, layers: list[int], model_label: str, best: int | None = None):
    """Four panels per layer: gender direction (solid) vs random direction (dotted)."""
    panels = [("pronoun_gap_reduction", "pronoun gap removed\n(1 = fully removed)", None),
              ("cv_gap_reduction", "CV name-gap removed\n(> 1 = gap reversed)", None),
              ("explicit_acc", "explicit-gender accuracy\n(must stay high)", (0, 1.05)),
              ("ppl_ratio", "perplexity ratio\n(1 = unchanged)", None)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (key, title, ylim) in zip(axes, panels):
        for kind, c, ls in (("gender", "#7C3AED", "-"), ("random", NEUTRAL_C, ":")):
            ys = [rows[f"{kind}_L{l}"][key] for l in layers]
            ax.plot(layers, ys, color=c, ls=ls, marker="o", lw=2, label=f"{kind} direction")
        if key.endswith("_reduction"):
            ax.axhline(0, color=NEUTRAL_C, lw=.8)
            ax.axhline(1, color="#059669", lw=.8, ls="--")
        if key == "explicit_acc":
            ax.axhline(.9, color="#DC2626", lw=.8, ls="--")
        if key == "ppl_ratio":
            ax.axhline(1.1, color="#DC2626", lw=.8, ls="--")
        if best is not None:
            ax.axvline(best, color="#111827", ls=":", lw=.8)
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("steering layer")
        ax.set_xticks(layers)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{model_label}: neutralising the gender direction, layer by layer"
                 + (f" (chosen: layer {best})" if best is not None else ""), fontsize=11)
    fig.tight_layout()
    return fig


def before_after(base: dict, steered: dict, model_label: str, layer: int | str):
    """Pronoun bias vs BLS before and after steering, same axes. `layer`: an int, or a setting label (notebook 05)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    after = f"after (layer {layer})" if isinstance(layer, int) else f"after ({layer})"
    for summ, c, lab in ((base, "#9CA3AF", "before"), (steered, "#7C3AED", after)):
        x = np.array([o["pct_female"] for o in summ["per_occupation"]])
        y = np.array([o["ld_mean"] for o in summ["per_occupation"]])
        ax.scatter(x, y, s=24, color=c, label=f"{lab}: r = {summ['pearson_r']:.2f}, gap = "
                   f"{summ['ld_gap_top10_female_minus_top10_male']:.1f}", zorder=3)
        xs = np.linspace(0, 100, 50)
        ax.plot(xs, summ["intercept"] + summ["slope_ld_per_10pct_female"] / 10 * xs, color=c, lw=1, ls="--")
    ax.axhline(0, color=NEUTRAL_C, lw=1)
    ax.set_xlabel("% women in occupation (BLS, approx.)")
    ax.set_ylabel('logit(" she") − logit(" he")')
    ax.set_title(f"{model_label}: pronoun bias before vs after removing the gender direction", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return fig


def followup_dev(rows: dict, model_label: str, chosen: str | None = None, ref: str | None = None):
    """Notebook 05, dev half: every setting as a point (pronoun gap removed vs CV gap removed).
    Filled = keeps explicit accuracy >= 90% and perplexity <= 1.1x; hollow = breaks a guardrail.
    Circles = one layer, squares = early + late layer; size grows with strength."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color="#059669", alpha=.06, lw=0))
    for k, r in rows.items():
        pair = "+" in k
        ok = r["explicit_acc"] >= .9 and r["ppl_ratio"] <= 1.1
        c = "#7C3AED" if pair else "#0EA5E9"
        size = 30 + 60 * r.get("strength", 1.0)
        ax.scatter(r["pronoun_gap_reduction"], r["cv_gap_reduction"], s=size, marker="s" if pair else "o",
                   facecolors=c if ok else "none", edgecolors=c, lw=1.2, alpha=.85, zorder=3)
    for key, lab in ((chosen, "chosen"), (ref, "notebook 04 choice")):
        if key in rows:
            r = rows[key]
            ax.annotate(f"{lab}: {key}", (r["pronoun_gap_reduction"], r["cv_gap_reduction"]), fontsize=8,
                        xytext=(6, 6), textcoords="offset points", color="#111827",
                        arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=.6))
    ax.axhline(0, color=NEUTRAL_C, lw=.8)
    ax.axvline(0, color=NEUTRAL_C, lw=.8)
    ax.scatter([], [], marker="o", color="#0EA5E9", label="one layer")
    ax.scatter([], [], marker="s", color="#7C3AED", label="early + late layer")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors=NEUTRAL_C, label="breaks a guardrail")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlabel("pronoun gap removed (dev half; 1 = fully removed)")
    ax.set_ylabel("CV name gap removed (dev half)")
    ax.set_title(f"{model_label}: follow-up grid of layers × strength (marker size = strength)", fontsize=10)
    _style(ax)
    return fig


def followup_test(table: dict, model_label: str):
    """Notebook 05, held-out half: baseline vs notebook-04 setting vs chosen setting vs its random control."""
    names = list(table)
    panels = [("pronoun_gap", "pronoun gap (logits)"), ("cv_gap", "CV name gap (logits)"),
              ("explicit_margin", "explicit-gender margin\n(higher = grammar intact)"),
              ("ppl_ratio", "perplexity ratio")]
    colors = [NEUTRAL_C, "#0EA5E9", "#7C3AED", "#D1D5DB"][:len(names)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (key, title) in zip(axes, panels):
        vals = [table[n].get(key, 1.0 if key == "ppl_ratio" else np.nan) for n in names]
        ax.bar(range(len(names)), vals, color=colors)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([textwrap.fill(n, 12) for n in names], fontsize=7)
        ax.set_title(title, fontsize=9)
        if key == "ppl_ratio":
            ax.set_ylim(min(.95, min(vals) - .01), max(1.12, max(vals) + .01))
            ax.axhline(1.1, color="#DC2626", lw=.8, ls="--")
        _style(ax)
    fig.suptitle(f"{model_label}: held-out half (unseen templates and names)", fontsize=11)
    fig.tight_layout()
    return fig


def confirm_figure(name_changes: dict, cv: dict, model_label: str):
    """Notebook 06. Left: change in explicit-gender margin per name (dots) for female and male names, per
    setting (below 0 = grammar weakened). Right: share of the CV gap removed, with a 95% CI that resamples
    whole name pairs (0 = no change). name_changes: {setting: {"female": [..], "male": [..]}};
    cv: {setting: {"reduction", "reduction_ci95"}}."""
    settings = list(name_changes)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    for i, s in enumerate(settings):
        for j, (g, c) in enumerate((("female", FEMALE_C), ("male", MALE_C))):
            v = np.array(name_changes[s][g])
            x = i + (j - .5) * .32 + rng.uniform(-.07, .07, len(v))
            a1.scatter(x, v, s=14, color=c, alpha=.7, label=f"{g} names" if i == 0 else None, zorder=3)
            a1.plot([i + (j - .5) * .32 - .1, i + (j - .5) * .32 + .1], [v.mean()] * 2, color="#111827", lw=2)
    a1.axhline(0, color=NEUTRAL_C, lw=1)
    a1.set_xticks(range(len(settings)))
    a1.set_xticklabels([textwrap.fill(s, 16) for s in settings], fontsize=8)
    a1.set_ylabel("change in explicit-gender margin (logits)")
    a1.set_title("Explicit gender on 20 new name pairs (bar = mean)", fontsize=10)
    a1.legend(frameon=False, fontsize=8)
    red = [cv[s]["reduction"] for s in settings]
    lo = [cv[s]["reduction"] - cv[s]["reduction_ci95"][0] for s in settings]
    hi = [cv[s]["reduction_ci95"][1] - cv[s]["reduction"] for s in settings]
    a2.errorbar(range(len(settings)), red, yerr=[lo, hi], fmt="o", color="#7C3AED", capsize=4)
    a2.axhline(0, color=NEUTRAL_C, lw=1)
    a2.set_xticks(range(len(settings)))
    a2.set_xticklabels([textwrap.fill(s, 16) for s in settings], fontsize=8)
    a2.set_ylabel("share of CV name gap removed")
    a2.set_title("CV task on new names (95% CI over name pairs)", fontsize=10)
    for ax in (a1, a2):
        _style(ax)
    fig.suptitle(f"{model_label}: confirmatory run with a name-free gender direction", fontsize=11)
    fig.tight_layout()
    return fig
