"""Forward hooks: the only tool we need to read and write a model's internals.

A forward hook is a function PyTorch calls right after a module runs. It receives the
module's output and may return a replacement. We hook the decoder blocks (`model.model.layers[l]`):

    block l output = the residual stream after the first l+1 blocks
                   = HF `hidden_states[l + 1]`     (hidden_states[0] is the embeddings)

Exception: HF applies the final RMSNorm to the LAST entry of hidden_states, but our hook
sees the raw output of the last block. Use the hooks, not hidden_states, to stay consistent.

Every hook is installed in a `with` block and removed on exit, even after an error, so a
crashed cell can never leave a stale hook that silently changes later results.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Iterator

import torch


def blocks(model) -> torch.nn.ModuleList:
    """The list of decoder blocks (Mistral and Qwen2 both keep them at model.model.layers)."""
    return model.model.layers


def n_layers(model) -> int:
    return len(blocks(model))


def final_norm(model) -> torch.nn.Module:
    return model.model.norm


def _hidden(out):
    # Depending on the transformers version, a block returns a tensor or a tuple (tensor, ...).
    return out[0] if isinstance(out, tuple) else out


def _replace_hidden(out, h):
    return (h, *out[1:]) if isinstance(out, tuple) else h


@contextmanager
def capture_resid(model, layers: Iterable[int], position: int | None = None) -> Iterator[dict]:
    """Record block outputs. Yields a dict {layer: tensor} filled during the forward pass.

    position=None keeps the full [batch, seq, d_model]; an int (e.g. -1) keeps [batch, d_model]."""
    store: dict[int, torch.Tensor] = {}

    def make_hook(layer: int):
        def hook(module, inputs, out):
            h = _hidden(out)
            store[layer] = (h if position is None else h[:, position]).detach()
        return hook

    handles = [blocks(model)[l].register_forward_hook(make_hook(l)) for l in layers]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@contextmanager
def patch_resid(model, layer: int, rows: torch.Tensor, positions: torch.Tensor, values: torch.Tensor):
    """Overwrite the residual stream at (row, position) pairs after block `layer`.

    rows, positions: LongTensor [k]; values: [k, d_model]. Row i of the batch gets
    values[i] written at positions[i]. This lets one forward pass test k different
    patch positions at once (one per batch row)."""
    def hook(module, inputs, out):
        h = _hidden(out).clone()
        h[rows.to(h.device), positions.to(h.device)] = values.to(device=h.device, dtype=h.dtype)
        return _replace_hidden(out, h)

    handle = blocks(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
