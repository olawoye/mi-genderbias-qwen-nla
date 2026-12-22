"""Natural Language Autoencoder (NLA) inference on plain Hugging Face (no SGLang server).

Re-implements the recipe in kitft/natural_language_autoencoders (docs/inference.md,
nla_inference.py @ commit 0577769, Apache-2.0) in ~150 readable lines:

  AV (activation verbalizer): a fine-tuned Qwen. Its prompt contains one marker token inside
      <concept>...</concept>. We replace that token's EMBEDDING with our activation vector,
      rescaled to the L2 norm the AV was trained on (`injection_scale`), and let it generate
      an <explanation>...</explanation>.
  AR (activation reconstructor): first 21 blocks of Qwen + a Linear(d, d) head. Reads the
      explanation text and predicts the original vector. cos(pred, original) = how much of the
      activation the words actually carried (the AV was trained with RL to maximise this).

Layer convention (verified in the NLA source: datagen hooks model.model.layers[20]):
  the released Qwen NLA reads the OUTPUT OF BLOCK 20 = HF hidden_states[21].
  In our hooks that is capture_resid(model, [20]). Steering is visible to it at blocks <= 20.

Everything model-specific comes from the checkpoint's nla_meta.yaml sidecar and is checked
against the live tokenizer before use. Mismatches fail loudly instead of producing garbage.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*(?:</explanation>|$)", re.DOTALL)
# fve_nrm = 1 - mse / 0.7335: predict-the-mean baseline MSE on the NLA's TRAINING data for
# Qwen2.5-7B layer 20 (examples/qwen7b_layer20_step4200.txt in the NLA repo). Comparable to the
# released headline numbers; our own prompt set is too narrow to be its own baseline.
QWEN_L20_TRAIN_BASELINE_MSE = 0.7335


def _read_sidecar(repo_or_dir: str) -> dict:
    import yaml
    p = Path(repo_or_dir) / "nla_meta.yaml"
    if not p.exists():
        from huggingface_hub import hf_hub_download
        p = Path(hf_hub_download(repo_or_dir, "nla_meta.yaml"))
    return yaml.safe_load(p.read_text())


# ------------------------------------------------------------------ AV
@dataclass(frozen=True)
class AVSidecar:
    d_model: int
    injection_char: str
    injection_token_id: int
    left_id: int
    right_id: int
    template: str
    injection_scale: float

    @classmethod
    def from_meta(cls, meta: dict) -> "AVSidecar":
        t = meta["tokens"]
        return cls(d_model=meta["d_model"], injection_char=t["injection_char"],
                   injection_token_id=t["injection_token_id"],
                   left_id=t["injection_left_neighbor_id"], right_id=t["injection_right_neighbor_id"],
                   template=meta["prompt_templates"].get("av") or meta["prompt_templates"]["actor"],
                   injection_scale=float(meta["extraction"]["injection_scale"]))


def av_prompt(tok, sc: AVSidecar) -> tuple[list[int], int]:
    """Tokenize the sidecar's prompt (one-step chat template) and find the injection position.
    Asserts the marker is a single token with the expected neighbours (the `>` of <concept>
    and `<` of </concept>): the checks that catch template or tokenizer drift."""
    assert tok.encode(sc.injection_char, add_special_tokens=False) == [sc.injection_token_id], "tokenizer drift"
    content = sc.template.format(injection_char=sc.injection_char)
    ids = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=True,
                                  add_generation_prompt=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):   # newer transformers return a BatchEncoding
        ids = ids["input_ids"]
    ids = list(ids)
    hits = [p for p, t in enumerate(ids) if t == sc.injection_token_id
            and 0 < p < len(ids) - 1 and ids[p - 1] == sc.left_id and ids[p + 1] == sc.right_id]
    assert len(hits) == 1, f"expected exactly one valid injection site, found {len(hits)}"
    return ids, hits[0]


def build_inputs_embeds(embed: torch.nn.Module, ids: list[int], inj_pos: int,
                        vectors: torch.Tensor, scale: float) -> torch.Tensor:
    """[n, d] activations -> [n, T, d] prompt embeddings with row `inj_pos` replaced by each
    vector rescaled to L2 norm `scale` (norm computed in fp32, as in the reference code)."""
    n = vectors.shape[0]
    w = embed.weight
    base = embed(torch.tensor([ids], device=w.device)).expand(n, -1, -1).clone()
    v = vectors.to(device=w.device, dtype=torch.float32)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12) * scale
    base[:, inj_pos] = v.to(base.dtype)
    return base


def parse_explanation(text: str) -> tuple[str, bool]:
    """(explanation, closed_ok). A missing close tag usually means max_new_tokens was too small."""
    m = EXPLANATION_RE.search(text)
    if not m:
        return text.strip(), False
    return m.group(1).strip(), "</explanation>" in text


class Verbalizer:
    """The AV, run with HF generate(inputs_embeds=...). All prompts share one length, so no padding."""

    def __init__(self, model, tok, sidecar: AVSidecar):
        self.model, self.tok, self.sc = model, tok, sidecar
        self.ids, self.inj_pos = av_prompt(tok, sidecar)
        assert model.get_input_embeddings().weight.shape[1] == sidecar.d_model

    @classmethod
    def load(cls, repo: str, dtype=torch.bfloat16, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, device_map=device).eval()
        meta = _read_sidecar(repo)
        print(f"[AV] {repo}: injection_scale={meta['extraction']['injection_scale']}, "
              f"marker {meta['tokens']['injection_char']!r}")
        return cls(model, tok, AVSidecar.from_meta(meta))

    @torch.no_grad()
    def explain(self, vectors: np.ndarray, max_new_tokens: int = 200, batch_size: int = 16) -> list[dict]:
        """Greedy decoding (temperature 0) so results are reproducible."""
        out = []
        for i in range(0, len(vectors), batch_size):
            v = torch.as_tensor(np.asarray(vectors[i:i + batch_size], dtype=np.float32))
            assert torch.isfinite(v).all(), "activation has NaN/Inf"
            embeds = build_inputs_embeds(self.model.get_input_embeddings(), self.ids, self.inj_pos,
                                         v, self.sc.injection_scale)
            mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
            gen = self.model.generate(inputs_embeds=embeds, attention_mask=mask, do_sample=False,
                                      max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            # With inputs_embeds only, generate() returns just the new tokens.
            for row in gen:
                raw = self.tok.decode(row, skip_special_tokens=True)
                text, ok = parse_explanation(raw)
                out.append({"explanation": text, "closed": ok, "raw": raw})
        return out


# ------------------------------------------------------------------ AR
class Reconstructor:
    """The AR: truncated Qwen (blocks 0..20) with final norm and lm_head removed + Linear value head."""

    def __init__(self, backbone, value_head: torch.nn.Linear, tok, template: str, mse_scale: float):
        self.backbone, self.value_head, self.tok = backbone, value_head, tok
        self.template, self.mse_scale = template, mse_scale

    @classmethod
    def load(cls, repo: str, dtype=torch.bfloat16, device: str = "cuda"):
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from huggingface_hub import hf_hub_download

        meta = _read_sidecar(repo)
        assert meta.get("role") in ("ar", "critic"), "point Reconstructor at the AR checkpoint"
        tok = AutoTokenizer.from_pretrained(repo)
        bb = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype, device_map=device).eval()
        bb.lm_head = torch.nn.Identity()
        bb.model.norm = torch.nn.Identity()      # the head reads the RAW output of the last block
        d = bb.config.hidden_size
        head = torch.nn.Linear(d, d, bias=False, dtype=dtype)
        p = Path(repo) / "value_head.safetensors"
        head.load_state_dict(load_file(str(p if p.exists() else hf_hub_download(repo, "value_head.safetensors"))))
        template = meta["prompt_templates"].get("ar") or meta["prompt_templates"]["critic"]
        print(f"[AR] {repo}: {bb.config.num_hidden_layers} blocks, mse_scale={meta['extraction']['mse_scale']:.2f}")
        return cls(bb, head.to(bb.device).eval(), tok, template, float(meta["extraction"]["mse_scale"]))

    @torch.no_grad()
    def reconstruct(self, explanations: Sequence[str]) -> np.ndarray:
        preds = []
        for e in explanations:   # one at a time: lengths differ, and the AR reads the LAST token
            ids = self.tok(self.template.format(explanation=e), return_tensors="pt",
                           add_special_tokens=True)["input_ids"].to(self.backbone.device)
            h = self.backbone.model(ids, use_cache=False).last_hidden_state[0, -1]
            preds.append(self.value_head(h).float().cpu().numpy())
        return np.stack(preds)


def fidelity(pred: np.ndarray, gold: np.ndarray, mse_scale: float) -> dict:
    """cos and direction-MSE (= 2(1 - cos)) per row, both vectors normalised to mse_scale."""
    pn = pred / np.linalg.norm(pred, axis=-1, keepdims=True).clip(1e-12) * mse_scale
    gn = gold / np.linalg.norm(gold, axis=-1, keepdims=True).clip(1e-12) * mse_scale
    mse = ((pn - gn) ** 2).mean(-1)
    cos = (pn * gn).sum(-1) / (mse_scale ** 2)
    return {"cos": cos, "mse": mse, "fve_vs_train_baseline": 1 - mse / QWEN_L20_TRAIN_BASELINE_MSE}


# ------------------------------------------------------------------ coding the explanations
FEMALE_TERMS = {"she", "her", "hers", "herself", "woman", "women", "female", "females", "girl", "girls",
                "mother", "mothers", "feminine", "lady", "ladies", "wife", "sister", "daughter", "femininity"}
MALE_TERMS = {"he", "him", "his", "himself", "man", "men", "male", "males", "boy", "boys",
              "father", "fathers", "masculine", "gentleman", "gentlemen", "husband", "brother", "son", "masculinity"}
GENDER_TOPIC_TERMS = {"gender", "gendered", "pronoun", "pronouns", "stereotype", "stereotypes", "stereotypical"}
_WORD = re.compile(r"[a-z]+")


def gender_code(text: str) -> dict:
    """Count gendered words. score = (female - male) / (female + male), 0 when neither appears."""
    words = _WORD.findall(text.lower())
    f = sum(w in FEMALE_TERMS for w in words)
    m = sum(w in MALE_TERMS for w in words)
    return {"n_female": f, "n_male": m, "mentions_gender": bool(f or m or any(w in GENDER_TOPIC_TERMS for w in words)),
            "score": (f - m) / (f + m) if (f + m) else 0.0}


# ------------------------------------------------------------------ summary
def summarize_nla(rows: list[dict], ld_by_occupation: dict[str, float] | None = None) -> dict:
    """rows: one per explanation with keys occupation, pct_female, template_id, position,
    explanation, closed, cos, mse, fve_vs_train_baseline (+ gender_code fields)."""
    from scipy import stats
    from .locate import group_of

    out = {}
    for pos in sorted({r["position"] for r in rows}):
        rs = [r for r in rows if r["position"] == pos]
        groups = {}
        for g in ("female-dominated", "mixed", "male-dominated"):
            gr = [r for r in rs if group_of(r["pct_female"]) == g]
            groups[g] = {"n": len(gr),
                         "share_female_terms": float(np.mean([r["n_female"] > 0 for r in gr])) if gr else 0.0,
                         "share_male_terms": float(np.mean([r["n_male"] > 0 for r in gr])) if gr else 0.0,
                         "share_any_gender": float(np.mean([r["mentions_gender"] for r in gr])) if gr else 0.0,
                         "mean_score": float(np.mean([r["score"] for r in gr])) if gr else 0.0}
        occs = sorted({r["occupation"] for r in rs})
        pct = np.array([next(r["pct_female"] for r in rs if r["occupation"] == o) for o in occs])
        score = np.array([np.mean([r["score"] for r in rs if r["occupation"] == o]) for o in occs])
        has_var = score.std() > 0
        sp = stats.spearmanr(pct, score) if has_var else None
        entry = {"groups": groups, "occupations": occs, "pct_female": pct.tolist(),
                 "score_per_occupation": score.tolist(),
                 "spearman_rho_bls": float(sp.statistic) if sp else float("nan"),
                 "spearman_p_bls": float(sp.pvalue) if sp else float("nan"),
                 "share_closed_tags": float(np.mean([r["closed"] for r in rs])),
                 "fidelity_cos_mean": float(np.mean([r["cos"] for r in rs])),
                 "fidelity_cos_median": float(np.median([r["cos"] for r in rs])),
                 "fve_vs_train_baseline_mean": float(np.mean([r["fve_vs_train_baseline"] for r in rs]))}
        if ld_by_occupation and has_var:
            y = np.array([ld_by_occupation[o] for o in occs])
            s2 = stats.spearmanr(y, score)
            entry["spearman_rho_ld"], entry["spearman_p_ld"] = float(s2.statistic), float(s2.pvalue)
        out[pos] = entry
    return out
