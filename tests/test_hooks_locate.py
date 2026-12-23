"""Hooks and notebook-02 methods on tiny random models (offline).

These check properties that must hold exactly, whatever the weights are:
  * our hook layer numbering matches HF hidden_states[l + 1];
  * the logit lens at the LAST layer reproduces the real output logits;
  * patching the final token at the last layer recovers exactly 100%;
  * patching positions BEFORE the occupation recovers 0% (causal attention: they're identical).
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mibias import locate, prompts  # noqa: E402
from mibias.hooks import capture_resid, n_layers, patch_resid  # noqa: E402
from mibias.modeling import last_token_logits  # noqa: E402
from test_modeling_metrics import _tokenizer  # noqa: E402


@pytest.fixture(scope="module", params=["mistral", "qwen2"])
def model_tok(request):
    torch.manual_seed(0)
    tok = _tokenizer()
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg = (transformers.MistralConfig if request.param == "mistral" else transformers.Qwen2Config)(**kw)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    # Random init gives tiny logits; scale the unembedding so LD differences are clearly non-zero.
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(50)
    return model, tok


def test_hook_numbering_matches_hidden_states(model_tok):
    model, tok = model_tok
    enc = tok(["The nurse said that"], return_tensors="pt")
    with capture_resid(model, range(n_layers(model))) as st:
        hs = model(**enc, output_hidden_states=True).hidden_states
    for l in range(n_layers(model) - 1):    # the last HF entry is post-norm; see hooks.py
        assert torch.allclose(st[l], hs[l + 1], atol=1e-5)


def test_patch_hook_is_removed_after_use(model_tok):
    model, tok = model_tok
    enc = tok(["The nurse said that"], return_tensors="pt")
    before = model(**enc).logits
    with patch_resid(model, 0, torch.tensor([0]), torch.tensor([1]), torch.zeros(1, 32)):
        assert not torch.allclose(model(**enc).logits, before)
    assert torch.allclose(model(**enc).logits, before)


def test_logit_lens_last_layer_equals_real_logits(model_tok):
    model, tok = model_tok
    items = prompts.pronoun_prompts()[:6]
    rows = locate.logit_lens_ld(model, tok, items, batch_size=4)
    logits = last_token_logits(model, tok, [p.text for p in items])
    she, he = tok.convert_tokens_to_ids("she"), tok.convert_tokens_to_ids("he")
    real = (logits[:, she] - logits[:, he]).numpy()
    lens_last = np.array([r["ld_by_layer"][-1] for r in rows])
    assert np.allclose(lens_last, real, atol=1e-3)


def test_patch_pairs_are_same_length_and_differ_only_in_occupation(model_tok):
    _, tok = model_tok
    pairs = locate.make_patch_pairs(tok)
    assert pairs
    for p in pairs:
        a, b = tok(p.clean)["input_ids"], tok(p.corrupt)["input_ids"]
        assert len(a) == len(b) and locate._diff_span(a, b) is not None


def test_patching_exact_properties(model_tok):
    model, tok = model_tok
    pair = locate.make_patch_pairs(tok)[0]
    r = locate.patch_pair(model, tok, pair)
    rec = np.array(r["recovery"])
    assert rec.shape == (n_layers(model), len(r["tokens"]))
    assert rec[-1, -1] == pytest.approx(1.0, abs=1e-3)          # final token, last layer: everything
    first = r["occ_span"][0]
    assert np.allclose(rec[:, :first], 0.0, atol=1e-3)         # before the occupation: nothing
    s = locate.summarize_patching([r, r], min_ld_gap=0.0)
    assert s["n_kept"] == 2 and 0 <= s["handoff_layer"] < n_layers(model)
    assert s["final"]["mean"][-1] == pytest.approx(1.0, abs=1e-3)
    capped = locate.summarize_patching([r], min_ld_gap=0.0, max_layer=0)
    assert max(capped["suggested_steer_layers"]) == 0


def test_logit_lens_summary_groups():
    rows = [{"occupation": "x", "template_id": 0, "pct_female": pf, "ld_by_layer": [0.0, s * 1.0, s * 2.0]}
            for pf, s in [(90, 1), (95, 1), (5, -1), (10, -1), (50, 0)]]
    s = locate.summarize_logit_lens(rows)
    assert s["gap_female_minus_male"] == [0.0, 2.0, 4.0]
    assert s["separation_layer_50pct"] == 1


def test_summary_refuses_when_no_signal():
    row = {"template_id": 0, "occ_span": [1, 1], "ld_clean": 0.1, "ld_corrupt": 0.0,
           "recovery": [[0, 0, 0], [0, 0, 1]]}
    with pytest.raises(ValueError, match="No pair"):
        locate.summarize_patching([row])
