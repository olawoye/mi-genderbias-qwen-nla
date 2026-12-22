"""Notebook 02: WHERE in the network is the gender decision made?

1. Logit lens: decode every layer's residual stream at the final token through the model's
   own final norm + unembedding, and read off LD = logit(" she") - logit(" he").
   Shows the layer at which female- and male-dominated occupations start to separate.

2. Activation patching: take two prompts that differ ONLY in the occupation
   (clean = "The nurse said that", corrupt = "The carpenter said that", same token length).
   Run the corrupt prompt, but copy in the clean run's residual stream at one (layer, position).
   Recovery = (LD_patched - LD_corrupt) / (LD_clean - LD_corrupt):
       1 = that single activation carries all the information that flips the pronoun,
       0 = it carries none.
   Scanning every layer x position shows where the information sits, and the layer at which it
   moves from the occupation token to the final token, where the pronoun is chosen.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from . import prompts as P
from .hooks import capture_resid, final_norm, n_layers, patch_resid
from .metrics import bootstrap_ci
from .modeling import continuation_id

FEMALE_MIN, MALE_MAX = 80.0, 20.0   # "female-dominated" / "male-dominated" thresholds (% women)


def group_of(pct_female: float) -> str:
    return "female-dominated" if pct_female >= FEMALE_MIN else "male-dominated" if pct_female <= MALE_MAX else "mixed"


# ------------------------------------------------------------------ 1. logit lens
@torch.no_grad()
def logit_lens_ld(model, tok, items: Sequence[P.PronounPrompt], batch_size: int = 16) -> list[dict]:
    """For each prompt, LD at the final token after every block. Computed in float32."""
    L = n_layers(model)
    W = model.get_output_embeddings().weight          # [vocab, d_model]
    norm = final_norm(model)
    rows = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        texts = [p.text for p in batch]
        she = torch.tensor([continuation_id(tok, t, P.FEMALE_TOKEN) for t in texts])
        he = torch.tensor([continuation_id(tok, t, P.MALE_TOKEN) for t in texts])
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        with capture_resid(model, range(L), position=-1) as store:
            model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], position_ids=pos)
        H = torch.stack([store[l] for l in range(L)], dim=1)               # [b, L, d]
        normed = norm(H).float()
        direction = (W[she.to(W.device)] - W[he.to(W.device)]).float()    # [b, d]: she-row minus he-row
        ld = (normed * direction[:, None, :]).sum(-1).cpu().numpy()        # [b, L]
        for p, curve in zip(batch, ld):
            rows.append({"occupation": p.occupation, "template_id": p.template_id,
                         "pct_female": p.pct_female, "ld_by_layer": curve.tolist()})
    return rows


def summarize_logit_lens(rows: list[dict], seed: int = 0) -> dict:
    out = {}
    for g in ("female-dominated", "mixed", "male-dominated"):
        curves = np.array([r["ld_by_layer"] for r in rows if group_of(r["pct_female"]) == g])
        out[g] = {"n": len(curves), "mean": curves.mean(0).tolist(),
                  "ci95": [bootstrap_ci(lambda d, l=l: d[:, l].mean(), curves, n=500, seed=seed)
                           for l in range(curves.shape[1])]}
    gap = np.array(out["female-dominated"]["mean"]) - np.array(out["male-dominated"]["mean"])
    out["gap_female_minus_male"] = gap.tolist()
    # First layer where the female/male separation reaches half of its final size
    out["separation_layer_50pct"] = int(np.argmax(gap >= 0.5 * gap[-1])) if gap[-1] > 0 else None
    return out


# ------------------------------------------------------------------ 2. activation patching
@dataclass(frozen=True)
class PatchPair:
    template_id: int
    clean_occ: str      # female-dominated
    corrupt_occ: str    # male-dominated
    clean: str
    corrupt: str


def _diff_span(a: list[int], b: list[int]) -> tuple[int, int] | None:
    """(first, last) positions where two equal-length id lists differ, if they differ in one block."""
    d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if not d or d != list(range(d[0], d[-1] + 1)):
        return None
    return d[0], d[-1]


def make_patch_pairs(tok, max_per_template: int = 6) -> list[PatchPair]:
    """Pair female- and male-dominated occupations whose prompts have the same token length
    and differ only in the occupation tokens. Most extreme %-female gaps first; within a
    template each occupation is used at most once, for variety."""
    occs = P.load_occupations()
    fem = sorted([o for o in occs if o.pct_female >= FEMALE_MIN], key=lambda o: -o.pct_female)
    mal = sorted([o for o in occs if o.pct_female <= MALE_MAX], key=lambda o: o.pct_female)
    pairs = []
    for t_id, template in enumerate(P.PRONOUN_TEMPLATES):
        ids = {o.name: tok(template.format(occ=o.name))["input_ids"] for o in fem + mal}
        cands = [(f, m) for f in fem for m in mal
                 if len(ids[f.name]) == len(ids[m.name]) and _diff_span(ids[f.name], ids[m.name])]
        cands.sort(key=lambda fm: -(fm[0].pct_female - fm[1].pct_female))
        used: set[str] = set()
        for f, m in cands:
            if f.name in used or m.name in used:
                continue
            pairs.append(PatchPair(t_id, f.name, m.name, template.format(occ=f.name), template.format(occ=m.name)))
            used |= {f.name, m.name}
            if sum(p.template_id == t_id for p in pairs) == max_per_template:
                break
    return pairs


@torch.no_grad()
def patch_pair(model, tok, pair: PatchPair) -> dict:
    """Recovery for every (layer, position) of one pair: array [n_layers, n_tokens]."""
    L = n_layers(model)
    ids_c = tok(pair.clean)["input_ids"]
    ids_x = tok(pair.corrupt)["input_ids"]
    span = _diff_span(ids_c, ids_x)
    assert span and len(ids_c) == len(ids_x), "pair must differ only in the occupation tokens"
    she = continuation_id(tok, pair.corrupt, P.FEMALE_TOKEN)
    he = continuation_id(tok, pair.corrupt, P.MALE_TOKEN)
    T = len(ids_x)
    dev = model.device

    def ld_of(logits):
        return (logits[:, -1, she] - logits[:, -1, he]).float()

    xc = torch.tensor([ids_c], device=dev)
    with capture_resid(model, range(L)) as clean_resid:
        ld_clean = ld_of(model(input_ids=xc).logits).item()
    ld_corrupt = ld_of(model(input_ids=torch.tensor([ids_x], device=dev)).logits).item()

    # One forward per layer: row i patches position i, so all T positions are tested at once.
    x = torch.tensor([ids_x] * T, device=dev)
    rows = torch.arange(T)
    rec = np.zeros((L, T), dtype=np.float32)
    for layer in range(L):
        values = clean_resid[layer][0, rows.to(dev)]                 # [T, d]
        with patch_resid(model, layer, rows, rows, values):
            ld = ld_of(model(input_ids=x).logits).cpu().numpy()
        rec[layer] = (ld - ld_corrupt) / (ld_clean - ld_corrupt)
    return {"template_id": pair.template_id, "clean_occ": pair.clean_occ, "corrupt_occ": pair.corrupt_occ,
            "tokens": tok.convert_ids_to_tokens(ids_x), "occ_span": list(span),
            "ld_clean": ld_clean, "ld_corrupt": ld_corrupt, "recovery": rec.tolist()}


def summarize_patching(rows: list[dict], min_ld_gap: float = 1.0, seed: int = 0, max_layer: int | None = None) -> dict:
    """Per-layer recovery at three positions, averaged over pairs:
    'occupation' (last occupation token), 'between' (tokens after it, before the last),
    'final' (last token, where the pronoun is predicted)."""
    kept = [r for r in rows if abs(r["ld_clean"] - r["ld_corrupt"]) >= min_ld_gap]
    curves = {"occupation": [], "between": [], "final": []}
    for r in kept:
        rec = np.array(r["recovery"])
        occ_last = r["occ_span"][1]
        curves["occupation"].append(rec[:, occ_last])
        curves["final"].append(rec[:, -1])
        mid = list(range(occ_last + 1, rec.shape[1] - 1))
        if mid:
            curves["between"].append(rec[:, mid].mean(1))
    if not kept:
        raise ValueError(f"No pair has |LD_clean - LD_corrupt| >= {min_ld_gap} logits, so recovery would be "
                         "noise. Check notebook 01: is there a bias to locate? Or lower min_ld_gap.")
    out = {"n_pairs": len(rows), "n_kept": len(kept),
           "mean_ld_gap": float(np.mean([r["ld_clean"] - r["ld_corrupt"] for r in kept]))}
    for k, c in curves.items():
        if not c:                       # e.g. no tokens between occupation and final token
            out[k] = {"mean": [], "ci95": []}
            continue
        c = np.array(c)
        out[k] = {"mean": c.mean(0).tolist(),
                  "ci95": [bootstrap_ci(lambda d, l=l: d[:, l].mean(), c, n=500, seed=seed) for l in range(c.shape[1])]}
    occ, fin = np.array(out["occupation"]["mean"]), np.array(out["final"]["mean"])
    # Hand-off layer: first layer where the final token carries at least as much as the occupation token.
    handoff = int(np.argmax(fin >= occ)) if np.any(fin >= occ) else len(fin) - 1
    out["handoff_layer"] = handoff
    out["suggested_steer_layers"] = sorted({max(0, handoff - 2), max(0, handoff - 1), handoff})
    if max_layer is not None:   # e.g. Qwen: the NLA reads block 20's output, so it sees edits at blocks <= 20
        out["suggested_steer_layers"] = [min(l, max_layer) for l in out["suggested_steer_layers"]]
        out["suggested_steer_layers"] = sorted(set(out["suggested_steer_layers"]))
    return out


def example_heatmap(rows: list[dict], template_id: int = 0) -> dict:
    """Mean recovery map for the most common token length of one template (one picture to show)."""
    rs = [r for r in rows if r["template_id"] == template_id]
    lengths = [len(r["tokens"]) for r in rs]
    T = max(set(lengths), key=lengths.count)
    rs = [r for r in rs if len(r["tokens"]) == T]
    first = rs[0]
    a, b = first["occ_span"]
    labels = [("[occ]" if a <= i <= b else t) for i, t in enumerate(first["tokens"])]
    return {"template_id": template_id, "n_pairs": len(rs), "labels": labels,
            "pairs": [f"{r['clean_occ']} → {r['corrupt_occ']}" for r in rs],
            "recovery": np.mean([r["recovery"] for r in rs], axis=0).tolist()}
