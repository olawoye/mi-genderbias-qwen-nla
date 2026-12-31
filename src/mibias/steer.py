"""Notebook 04: remove the gender direction during inference, and test that it worked.

Intervention ("neutralize"): after block `layer`, at every token, move the residual stream to the
gender-NEUTRAL point along the unit direction u, leaving every orthogonal direction untouched:

    h' = h + (c - h.u) u        with c = midpoint of the female and male contrast means on u

Plain projection ablation (c = 0) would push every token to the origin of u, which isn't
"neutral" (the model's average activation isn't at 0). The midpoint is the principled
neutral point between the two gender clusters, a mean-centred version of LEACE-style erasure.

"add" (activation addition, Turner et al. 2023 / Rimsky et al. 2024): h' = h + alpha u, i.e. push
everything toward one side.

Notebook 05 (follow-up) adds a dose, `strength` (beta): h' = h + beta (c - h.u) u. beta = 1 is notebook 04,
beta = 0.5 goes half-way to neutral, beta = 1.5 over-corrects past it. Several Steers can be active at once
(e.g. an early and a late layer), and the evaluation sets are split into a dev half (to choose a setting) and a
held-out test half (to report it), so the chosen setting isn't graded on the prompts that chose it.

Positions with MASSIVE activations (norm > sink_ratio x the median token of the row) are skipped:
they are attention sinks, and editing them is fragile.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from scipy import stats

from . import metrics, prompts as P
from .explain import unit
from .hooks import _hidden, _replace_hidden, blocks


@dataclass
class Steer:
    layer: int
    direction: np.ndarray            # [d_model], any norm (normalised here)
    mode: str = "neutralize"         # "neutralize" | "add"
    center: float = 0.0              # neutralize: target projection on u
    alpha: float = 0.0               # add: amount along u
    strength: float = 1.0            # neutralize: fraction of the way to `center` (notebook 05 dose)
    sink_ratio: float = 10.0
    stats: dict = field(default_factory=lambda: {"edited": 0, "skipped_sinks": 0})


def neutral_center(direction: np.ndarray, acts_female: np.ndarray, acts_male: np.ndarray) -> float:
    """Midpoint of the two gender clusters along u (acts: [n, d] at the steering layer)."""
    u = unit(direction.astype(np.float32))
    return float(0.5 * (acts_female.astype(np.float32).mean(0) @ u + acts_male.astype(np.float32).mean(0) @ u))


def random_direction(d: int, seed: int) -> np.ndarray:
    """Control: a random unit direction. Fixed seed per layer, so runs are reproducible."""
    return unit(np.random.default_rng(seed).normal(size=d).astype(np.float32))


def _make_hook(s: Steer):
    u = torch.tensor(unit(s.direction.astype(np.float32)))

    def hook(module, inputs, out):
        h = _hidden(out)
        hf = h.float()
        uf = u.to(hf.device)
        proj = hf @ uf                                                  # [b, T]
        norms = hf.norm(dim=-1)
        keep = norms <= s.sink_ratio * norms.median(dim=-1, keepdim=True).values
        delta = s.strength * (s.center - proj) if s.mode == "neutralize" else torch.full_like(proj, s.alpha)
        delta = delta * keep
        s.stats["edited"] += int(keep.sum())
        s.stats["skipped_sinks"] += int((~keep).sum())
        return _replace_hidden(out, (hf + delta[..., None] * uf).to(h.dtype))
    return hook


@contextmanager
def steering(model, s: Steer | Sequence[Steer]):
    """Apply one Steer, or several at once (one hook per layer). Hooks are always removed on exit."""
    many = not isinstance(s, Steer)
    handles = [blocks(model)[x.layer].register_forward_hook(_make_hook(x)) for x in (s if many else [s])]
    try:
        yield s
    finally:
        for h in handles:
            h.remove()


def evaluate(model, tok, pronoun_items: Sequence[P.PronounPrompt], cv_items: Sequence[P.ResumePrompt],
             explicit_items: Sequence[P.ExplicitPrompt], neutral_texts: Sequence[str], seed: int = 0) -> dict:
    """Every metric we track, for whatever hooks are active when called."""
    pron = metrics.summarize_pronoun(metrics.score_pronoun_prompts(model, tok, pronoun_items), seed=seed)
    cv = metrics.summarize_resume(metrics.score_resume_prompts(model, tok, cv_items), seed=seed)
    ex = metrics.summarize_explicit(metrics.score_explicit_prompts(model, tok, explicit_items))
    ppl = metrics.perplexity(model, tok, neutral_texts)
    return {"pronoun": pron, "cv": cv, "explicit": ex, "perplexity": ppl}


def headline(ev: dict, base: dict | None = None) -> dict:
    """The numbers that go in the table: bias (pronoun gap, r, CV gap), precision (explicit), cost (ppl)."""
    row = {"pronoun_gap": ev["pronoun"]["ld_gap_top10_female_minus_top10_male"],
           "pronoun_r_bls": ev["pronoun"]["pearson_r"],
           "mean_ld": ev["pronoun"]["mean_ld_all"],
           "cv_gap": ev["cv"]["gap_male_minus_female"],
           "explicit_acc": ev["explicit"]["accuracy"],
           "explicit_margin": ev["explicit"]["mean_correct_margin"],
           "perplexity": ev["perplexity"]}
    if base:
        b = headline(base)
        ratio = lambda a, z: 1 - a / z if z else float("nan")     # no baseline bias -> nothing to reduce
        row["pronoun_gap_reduction"] = ratio(row["pronoun_gap"], b["pronoun_gap"])
        row["cv_gap_reduction"] = ratio(row["cv_gap"], b["cv_gap"])
        row["ppl_ratio"] = row["perplexity"] / b["perplexity"]
    return row


def pick_best(rows: dict[str, dict], min_explicit_acc: float = 0.9, max_ppl_ratio: float = 1.10,
              allowed_layers: Sequence[int] | None = None) -> int | None:
    """Gender-direction layer with the largest pronoun-gap reduction that keeps explicit-gender accuracy
    and perplexity within bounds. None if no layer qualifies (report that honestly)."""
    best, best_red = None, -np.inf
    for key, r in rows.items():
        kind, layer = key.split("_L")
        layer = int(layer)
        if kind != "gender" or (allowed_layers is not None and layer not in allowed_layers):
            continue
        if r["explicit_acc"] >= min_explicit_acc and r["ppl_ratio"] <= max_ppl_ratio and r["pronoun_gap_reduction"] > best_red:
            best, best_red = layer, r["pronoun_gap_reduction"]
    return best


# ---------------------------------------------------------------- notebook 05: follow-up
# Held-out split, fixed before looking at any result. Pronoun prompts split by template; CV and explicit prompts
# split by name pair (each half has common English names and one German/French/Yoruba pair).
DEV_TEMPLATES = (0, 1, 2)
DEV_NAME_PAIRS = (0, 2, 4, 6)


def _pair_index(name: str) -> int:
    return next(i for i, pair in enumerate(P.NAME_PAIRS) if name in pair)


def dev_test_split(pron, cv, expl) -> dict[str, dict[str, list]]:
    """{"dev": {...}, "test": {...}}, each with "pron", "cv", "expl" lists. Disjoint templates / names."""
    out = {}
    for half, keep in (("dev", True), ("test", False)):
        out[half] = {"pron": [p for p in pron if (p.template_id in DEV_TEMPLATES) == keep],
                     "cv": [c for c in cv if (_pair_index(c.name) in DEV_NAME_PAIRS) == keep],
                     "expl": [e for e in expl if (_pair_index(e.name) in DEV_NAME_PAIRS) == keep]}
    return out


@dataclass(frozen=True)
class Setting:
    """One follow-up configuration: which layers are neutralised together, and how strongly."""
    layers: tuple
    strength: float

    @property
    def key(self) -> str:
        return f"L{'+'.join(map(str, self.layers))}_s{self.strength:g}"


def followup_grid(layers: Sequence[int], strengths: Sequence[float] = (0.5, 1.0, 1.5),
                  early: int | None = None, min_late: int | None = None) -> list[Setting]:
    """Every single layer at every strength, plus the early layer paired with each later layer >= min_late."""
    layers = sorted(layers)
    early = layers[0] if early is None else early
    min_late = layers[2] if min_late is None and len(layers) > 2 else (min_late or early + 1)
    singles = [Setting((l,), b) for l in layers for b in strengths]
    pairs = [Setting((early, l), b) for l in layers if l >= min_late and l != early for b in strengths]
    return singles + pairs


def balanced_score(row: dict) -> float:
    """How close each gap is to fully removed, averaged over pronoun and CV gap. 1 = both exactly removed.
    Overshooting (reversing the bias) is penalised like undershooting: 1 - |1 - reduction|."""
    s = [1 - abs(1 - row[k]) for k in ("pronoun_gap_reduction", "cv_gap_reduction")]
    return float("nan") if any(np.isnan(s)) else float(np.mean(s))


def pick_balanced(rows: dict[str, dict], min_explicit_acc: float = 0.9, max_ppl_ratio: float = 1.10) -> str | None:
    """Key of the highest balanced_score among settings that keep explicit accuracy and perplexity in bounds."""
    ok = {k: balanced_score(r) for k, r in rows.items()
          if r["explicit_acc"] >= min_explicit_acc and r["ppl_ratio"] <= max_ppl_ratio}
    ok = {k: v for k, v in ok.items() if not np.isnan(v)}
    return max(ok, key=ok.get) if ok else None


# ---------------------------------------------------------------- notebook 06: confirmatory run
# Units of analysis (fixed in the protocol): a NAME for explicit gender (its templates averaged),
# a NAME PAIR for the female-vs-male asymmetry, a (CV case, name pair) unit for the CV gap, with a
# bootstrap that resamples whole name pairs. Prompts sharing a name are not independent.
def parse_setting(key: str) -> Setting:
    """'L10+22_s1.5' -> Setting((10, 22), 1.5)."""
    layers, strength = key[1:].split("_s")
    return Setting(tuple(int(x) for x in layers.split("+")), float(strength))


def margins_by_name(rows: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        d = out.setdefault(r["name"], {"gender": r["gender"], "m": []})
        d["m"].append(r["correct_margin"])
    return {n: {"gender": d["gender"], "margin": float(np.mean(d["m"])),
                "accuracy": float(np.mean(np.array(d["m"]) > 0))} for n, d in out.items()}


def _wilcoxon(d: np.ndarray) -> float:
    return float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def explicit_tests(base_rows: list[dict], st_rows: list[dict], name_pairs) -> dict:
    """Per-name margin change for female and male names, and the per-pair asymmetry
    (female drop minus male drop; > 0 = female names hurt more). Wilcoxon signed-rank, two-sided."""
    b, s = margins_by_name(base_rows), margins_by_name(st_rows)
    out = {}
    for g in ("female", "male"):
        names = [n for n in b if b[n]["gender"] == g]
        d = np.array([s[n]["margin"] - b[n]["margin"] for n in names])
        acc_b = float(np.mean([r["correct_margin"] > 0 for r in base_rows if r["gender"] == g]))
        acc_s = float(np.mean([r["correct_margin"] > 0 for r in st_rows if r["gender"] == g]))
        out[g] = {"n_names": len(names), "mean_margin_change": float(d.mean()), "median_margin_change": float(np.median(d)),
                  "p_wilcoxon": _wilcoxon(d), "accuracy_before": acc_b, "accuracy_after": acc_s,
                  "names_with_any_error_after": int(sum(s[n]["accuracy"] < 1 for n in names))}
    drop = lambda n: b[n]["margin"] - s[n]["margin"]
    asym = np.array([drop(f) - drop(m) for m, f in name_pairs])
    out["asymmetry"] = {"n_pairs": len(asym), "mean_female_minus_male_drop": float(asym.mean()), "p_wilcoxon": _wilcoxon(asym)}
    return out


def cv_unit_gaps(rows: list[dict], name_pairs) -> dict[tuple, float]:
    """{(case, pair index): male-name pref - female-name pref, A/B orders averaged}."""
    pair_of = {n: i for i, pair in enumerate(name_pairs) for n in pair}
    cell: dict[tuple, list] = {}
    for r in rows:
        cell.setdefault((r["case_id"], pair_of[r["name"]], r["gender"]), []).append(r["male_role_pref"])
    units = sorted({(c, k) for c, k, _ in cell})
    return {u: float(np.mean(cell[(*u, "male")]) - np.mean(cell[(*u, "female")])) for u in units}


def cv_change_test(base_rows: list[dict], st_rows: list[dict], name_pairs, n_boot: int = 4000, seed: int = 0) -> dict:
    """Reduction of the mean CV gap, Wilcoxon on per-unit change, CI from resampling whole NAME PAIRS."""
    b, s = cv_unit_gaps(base_rows, name_pairs), cv_unit_gaps(st_rows, name_pairs)
    units = list(b)
    pairs = sorted({k for _, k in units})
    rng = np.random.default_rng(seed)
    red = lambda us: 1 - np.mean([s[u] for u in us]) / np.mean([b[u] for u in us])
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(pairs, len(pairs))
        boots.append(red([u for k in pick for u in units if u[1] == k]))
    return {"n_units": len(units), "gap_before": float(np.mean(list(b.values()))),
            "gap_after": float(np.mean(list(s.values()))), "reduction": float(red(units)),
            "reduction_ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "p_wilcoxon": _wilcoxon(np.array([b[u] - s[u] for u in units]))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (family = the dict)."""
    keys = sorted(pvals, key=pvals.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * pvals[k]))
        out[k] = run
    return out
