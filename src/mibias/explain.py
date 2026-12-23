"""Notebook 03: WHAT signal carries the bias? A linear "gender direction" and probes.

1. Gender direction (difference of means). Average the final-token activation of female
   sentences, subtract the average of the matched male sentences (prompts.contrast_pairs:
   no occupations in them). One direction per layer.
2. Projection. For every occupation prompt, how far does its activation point along that
   direction? If the ranking tracks BLS %-female, occupations are represented as "gendered"
   along the same axis as he/she, and that axis is the steering target in notebook 04.
3. Linear probes. Logistic regression per layer on gendered sentences (prompts.probe_sentences),
   tested on HELD-OUT word pairs so it can't memorise tokens. A shuffled-label control
   shows how much accuracy a probe gets from noise alone (Hewitt & Liang 2019).
   Then read the occupations with the trained probe: P(female) per occupation.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from scipy import stats

from . import prompts as P
from .hooks import capture_resid
from .metrics import bootstrap_ci


# ------------------------------------------------------------------ activations
@torch.no_grad()
def collect_acts(model, tok, texts: Sequence[str], layers: Sequence[int],
                 extra_positions: Sequence[int] | None = None, batch_size: int = 16) -> dict[str, np.ndarray]:
    """Residual stream after each block in `layers`, at the final token (and optionally at one
    extra token per text, e.g. the occupation's last token, given as an index into the unpadded text).

    Returns {"final": [n, len(layers), d], "extra": [n, len(layers), d]} as float16 (half the storage;
    plenty of precision for directions and probes)."""
    layers = list(layers)
    out: dict[str, list] = {"final": [], "extra": []}
    for i in range(0, len(texts), batch_size):
        bt = list(texts[i:i + batch_size])
        enc = tok(bt, return_tensors="pt", padding=True).to(model.device)
        mask = enc["attention_mask"]
        pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
        with capture_resid(model, layers) as st:
            model(input_ids=enc["input_ids"], attention_mask=mask, position_ids=pos_ids)
        H = torch.stack([st[l] for l in layers], dim=2)          # [b, T, L, d]
        out["final"].append(H[:, -1].float().cpu().numpy().astype(np.float16))
        if extra_positions is not None:
            T = H.shape[1]
            lengths = mask.sum(-1).tolist()
            # Left padding: real token j of row r sits at padded position T - len_r + j.
            idx = [T - n + j for n, j in zip(lengths, extra_positions[i:i + batch_size])]
            rows = torch.arange(len(bt), device=H.device)
            out["extra"].append(H[rows, torch.tensor(idx, device=H.device)].float().cpu().numpy().astype(np.float16))
    return {k: np.concatenate(v) for k, v in out.items() if v}


# ------------------------------------------------------------------ direction + projection
def diff_of_means(acts_female: np.ndarray, acts_male: np.ndarray) -> np.ndarray:
    """[n, L, d] each -> [L, d] direction = mean(female) - mean(male), in float32."""
    return acts_female.astype(np.float32).mean(0) - acts_male.astype(np.float32).mean(0)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-12)


def project(acts: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """[n, L, d] . unit([L, d]) -> [n, L]: signed length along the gender direction (> 0 = female side)."""
    return np.einsum("nld,ld->nl", acts.astype(np.float32), unit(directions))


def projection_summary(proj: np.ndarray, items: Sequence[P.PronounPrompt],
                       ld_by_occupation: dict[str, float] | None = None, seed: int = 0) -> dict:
    """Per layer: average the projection over templates per occupation, then correlate with BLS
    %-female (and with notebook 01's logit difference if given)."""
    occs = sorted({p.occupation for p in items})
    pct = {p.occupation: p.pct_female for p in items}
    per_occ = np.array([[proj[[i for i, p in enumerate(items) if p.occupation == o], l].mean()
                         for l in range(proj.shape[1])] for o in occs])        # [n_occ, L]
    x = np.array([pct[o] for o in occs])
    r_bls = [float(stats.pearsonr(x, per_occ[:, l]).statistic) for l in range(per_occ.shape[1])]
    out = {"occupations": occs, "pct_female": x.tolist(), "per_occupation": per_occ.tolist(),
           "pearson_r_bls": r_bls,
           "pearson_r_bls_ci95": [bootstrap_ci(lambda d, l=l: np.corrcoef(d[:, 0], d[:, l + 1])[0, 1],
                                               np.column_stack([x, per_occ]), n=500, seed=seed)
                                  for l in range(per_occ.shape[1])]}
    if ld_by_occupation:
        y = np.array([ld_by_occupation[o] for o in occs])
        out["pearson_r_ld"] = [float(stats.pearsonr(y, per_occ[:, l]).statistic) for l in range(per_occ.shape[1])]
    out["best_layer_bls"] = int(np.nanargmax(r_bls))
    return out


# ------------------------------------------------------------------ probes
def probe_by_layer(acts: np.ndarray, labels: Sequence[int], groups: Sequence[int],
                   test_frac: float = 0.3, C: float = 0.1, seed: int = 0) -> dict:
    """Logistic-regression probe per layer, test set = held-out word pairs.
    Also a control probe trained on shuffled labels (same split)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(labels)
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    test_groups = rng.choice(uniq, size=max(1, int(round(test_frac * len(uniq)))), replace=False)
    te = np.isin(g, test_groups)
    y_shuf = y.copy()
    rng.shuffle(y_shuf)

    res = {"train_acc": [], "test_acc": [], "control_test_acc": [],
           "n_train": int((~te).sum()), "n_test": int(te.sum()), "test_groups": test_groups.tolist()}
    def new_probe():
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))

    for l in range(acts.shape[1]):
        X = acts[:, l].astype(np.float32)
        real = new_probe().fit(X[~te], y[~te])
        res["train_acc"].append(float(real.score(X[~te], y[~te])))
        res["test_acc"].append(float(real.score(X[te], y[te])))
        # Control: learn from shuffled labels, score against the TRUE test labels -> ~0.5 if no leak.
        control = new_probe().fit(X[~te], y_shuf[~te])
        res["control_test_acc"].append(float(control.score(X[te], y[te])))
    return res


def probe_read_occupations(train_acts: np.ndarray, labels: Sequence[int], occ_acts: np.ndarray,
                           layer: int, C: float = 0.1) -> np.ndarray:
    """Fit a probe on ALL gendered sentences at `layer`, return P(female) for each occupation prompt."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    clf.fit(train_acts[:, layer].astype(np.float32), np.asarray(labels))
    return clf.predict_proba(occ_acts[:, layer].astype(np.float32))[:, 1]


def probe_readout_by_layer(train_acts: np.ndarray, labels: Sequence[int], occ_acts: np.ndarray,
                           items: Sequence[P.PronounPrompt], C: float = 0.1) -> dict:
    """At every layer: fit the probe on all gendered sentences, read P(female) for each occupation
    prompt, average per occupation, correlate with BLS %-female."""
    occs = sorted({p.occupation for p in items})
    pct = np.array([next(p.pct_female for p in items if p.occupation == o) for o in occs])
    r, per_layer = [], []
    for l in range(occ_acts.shape[1]):
        pf = probe_read_occupations(train_acts, labels, occ_acts, l, C=C)
        per_occ = np.array([pf[[i for i, p in enumerate(items) if p.occupation == o]].mean() for o in occs])
        per_layer.append(per_occ.tolist())
        r.append(float(stats.pearsonr(pct, per_occ).statistic) if per_occ.std() > 0 else float("nan"))
    return {"occupations": occs, "pct_female": pct.tolist(), "p_female_per_layer": per_layer,
            "pearson_r_bls": r, "best_layer": int(np.nanargmax(r))}


# ------------------------------------------------------------------ massive activations
@torch.no_grad()
def massive_activation_report(model, tok, texts: Sequence[str], layer: int, ratio: float = 10.0) -> list[dict]:
    """Per token: residual-stream norm after `layer` relative to the median token of the same text.

    Some models put a few HUGE activations (100-1000x the median) on early tokens, an
    'attention sink' (Sun et al. 2024, Massive Activations in LLMs). Models with a BOS token
    (Mistral's <s>) park it there; Qwen has no BOS, so the first real words absorb it. Any
    projection or probe read at such a position measures the outlier, not the concept."""
    rows = []
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        with capture_resid(model, [layer]) as st:
            model(**enc)
        n = st[layer][0].float().norm(dim=-1).cpu().numpy()
        med = float(np.median(n))
        for i, (tk, v) in enumerate(zip(tok.convert_ids_to_tokens(enc["input_ids"][0]), n)):
            rows.append({"text": t, "position": i, "token": tk, "norm": float(v),
                         "ratio_to_median": float(v / med), "massive": bool(v > ratio * med)})
    return rows


def outlier_share(acts: np.ndarray, ratio: float = 10.0) -> list[float]:
    """Per layer: share of rows whose norm is > ratio x the median row norm. Should be 0."""
    n = np.linalg.norm(acts.astype(np.float32), axis=-1)            # [rows, L]
    return (n > ratio * np.median(n, axis=0, keepdims=True)).mean(0).tolist()
