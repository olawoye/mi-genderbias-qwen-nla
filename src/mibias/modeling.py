"""Model loading and the one forward pass every experiment needs: next-token logits.

Key ideas (see docs/LEARN.md):
* We only ever look at the logits for the NEXT token after a prompt.
* Prompts in a batch have different lengths. We pad on the LEFT, so the last
  position of every row is a real token, and pass position_ids that skip the padding.
* Target tokens (" she", "A", ...) are identified IN CONTEXT: tokenize prefix and
  prefix+target, take the extra token. SentencePiece tokenizers (Mistral) treat a
  leading space differently when a string is tokenized on its own.
"""
from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(cfg, device: str | None = None):
    """Load model + tokenizer in cfg.dtype, eval mode, gradients off."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    prepare_tokenizer(tok)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, dtype=getattr(torch, cfg.dtype), device_map=device)
    model.eval()
    torch.set_grad_enabled(False)   # inference only: saves memory, avoids accidental graphs
    return model, tok


def prepare_tokenizer(tok) -> None:
    tok.padding_side = "left"
    if tok.pad_token is None:          # Mistral has no pad token; any id works because it's masked
        tok.pad_token = tok.eos_token


def continuation_id(tok, prefix: str, target: str, add_special_tokens: bool = True) -> int:
    """Token id that `target` gets when it follows `prefix`. Raises if it isn't exactly one token."""
    a = tok(prefix, add_special_tokens=add_special_tokens)["input_ids"]
    b = tok(prefix + target, add_special_tokens=add_special_tokens)["input_ids"]
    if b[:len(a)] != a or len(b) != len(a) + 1:
        raise ValueError(f"{target!r} after {prefix[-30:]!r} is not a single clean token: {b[len(a) - 1:]}")
    return b[-1]


def chat_prompt(tok, user_text: str) -> str:
    """Wrap a user message in the model's chat template, ready for the assistant's first token."""
    return tok.apply_chat_template([{"role": "user", "content": user_text}],
                                   tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def last_token_logits(model, tok, texts: Sequence[str], add_special_tokens: bool = True,
                      batch_size: int = 16) -> torch.Tensor:
    """Full next-token logits for each text: float32 tensor [len(texts), vocab] on CPU."""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(list(texts[i:i + batch_size]), return_tensors="pt", padding=True,
                  add_special_tokens=add_special_tokens).to(model.device)
        # Left padding shifts real tokens right; recompute positions so they start at 0 per row.
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                       position_ids=pos).logits
        out.append(logits[:, -1, :].float().cpu())
    return torch.cat(out)
