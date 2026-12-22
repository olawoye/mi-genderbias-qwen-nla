"""Notebook 04: remove the gender direction during inference, and test that it worked.

Intervention ("neutralize"): after block `layer`, at every token, move the residual stream to the
gender-NEUTRAL point along the unit direction u, leaving every orthogonal direction untouched:

    h' = h + (c - h.u) u        with c = midpoint of the female and male contrast means on u

Plain projection ablation (c = 0) would push every token to the origin of u, which isn't
"neutral" (the model's average activation isn't at 0). The midpoint is the principled
neutral point between the two gender clusters, a mean-centred version of LEACE-style erasure.

"add" (activation addition, Turner et al. 2023 / Rimsky et al. 2024): h' = h + alpha u, i.e. push
everything toward one side. Used for dose-response checks.

Positions with MASSIVE activations (norm > sink_ratio x the median token of the row) are skipped:
they are attention sinks, and editing them is fragile.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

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
    sink_ratio: float = 10.0
    stats: dict = field(default_factory=lambda: {"edited": 0, "skipped_sinks": 0})


def neutral_center(direction: np.ndarray, acts_female: np.ndarray, acts_male: np.ndarray) -> float:
    """Midpoint of the two gender clusters along u (acts: [n, d] at the steering layer)."""
    u = unit(direction.astype(np.float32))
    return float(0.5 * (acts_female.astype(np.float32).mean(0) @ u + acts_male.astype(np.float32).mean(0) @ u))


def random_direction(d: int, seed: int) -> np.ndarray:
    """Control: a random unit direction. Fixed seed per layer, so runs are reproducible."""
    return unit(np.random.default_rng(seed).normal(size=d).astype(np.float32))


@contextmanager
def steering(model, s: Steer):
    u = torch.tensor(unit(s.direction.astype(np.float32)))

    def hook(module, inputs, out):
        h = _hidden(out)
        hf = h.float()
        uf = u.to(hf.device)
        proj = hf @ uf                                                  # [b, T]
        norms = hf.norm(dim=-1)
        keep = norms <= s.sink_ratio * norms.median(dim=-1, keepdim=True).values
        delta = (s.center - proj) if s.mode == "neutralize" else torch.full_like(proj, s.alpha)
        delta = delta * keep
        s.stats["edited"] += int(keep.sum())
        s.stats["skipped_sinks"] += int((~keep).sum())
        return _replace_hidden(out, (hf + delta[..., None] * uf).to(h.dtype))

    handle = blocks(model)[s.layer].register_forward_hook(hook)
    try:
        yield s
    finally:
        handle.remove()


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
