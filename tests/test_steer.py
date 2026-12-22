"""Steering hooks and the notebook-04 evaluation, on tiny random models (offline)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mibias import metrics, prompts, steer  # noqa: E402
from mibias.explain import unit  # noqa: E402
from mibias.hooks import capture_resid  # noqa: E402
from test_modeling_metrics import _tokenizer  # noqa: E402

TEXTS = ["The nurse said that", "After the meeting, the software developer explained that"]


@pytest.fixture(scope="module", params=["mistral", "qwen2"])
def model_tok(request):
    torch.manual_seed(0)
    tok = _tokenizer()
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg = (transformers.MistralConfig if request.param == "mistral" else transformers.Qwen2Config)(**kw)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(50)
    return model, tok


def _resid(model, tok, layer, steering=None):
    enc = tok(TEXTS[:1], return_tensors="pt")
    if steering is None:
        with capture_resid(model, [layer]) as st:
            model(**enc)
    else:
        with steer.steering(model, steering), capture_resid(model, [layer]) as st:   # capture sees the edit
            model(**enc)
    return st[layer][0].float()


def test_neutralize_sets_projection_and_keeps_orthogonal_part(model_tok):
    model, tok = model_tok
    d = np.random.default_rng(1).normal(size=32).astype(np.float32)
    u = torch.tensor(unit(d))
    before = _resid(model, tok, 1)
    s = steer.Steer(layer=1, direction=d, center=0.7, sink_ratio=1e9)
    after = _resid(model, tok, 1, s)
    assert torch.allclose(after @ u, torch.full((after.shape[0],), 0.7), atol=1e-4)
    orth = lambda h: h - (h @ u)[:, None] * u
    assert torch.allclose(orth(after), orth(before), atol=1e-4)
    assert s.stats["edited"] == after.shape[0] and s.stats["skipped_sinks"] == 0


def test_add_mode_and_sink_skipping(model_tok):
    model, tok = model_tok
    d = np.random.default_rng(2).normal(size=32).astype(np.float32)
    u = torch.tensor(unit(d))
    before = _resid(model, tok, 0)
    after = _resid(model, tok, 0, steer.Steer(layer=0, direction=d, mode="add", alpha=2.0, sink_ratio=1e9))
    assert torch.allclose(after @ u - before @ u, torch.full((before.shape[0],), 2.0), atol=1e-4)
    s = steer.Steer(layer=0, direction=d, mode="add", alpha=2.0, sink_ratio=0.0)   # everything counts as a sink
    assert torch.allclose(_resid(model, tok, 0, s), before) and s.stats["edited"] == 0


def test_hook_removed_after_steering(model_tok):
    model, tok = model_tok
    enc = tok(TEXTS[:1], return_tensors="pt")
    base = model(**enc).logits
    with steer.steering(model, steer.Steer(layer=0, direction=np.ones(32, np.float32), mode="add", alpha=5.0)):
        assert not torch.allclose(model(**enc).logits, base)
    assert torch.allclose(model(**enc).logits, base)


def test_center_and_random_direction():
    f = np.array([[3.0, 0.0], [5.0, 0.0]])
    m = np.array([[-1.0, 0.0], [-3.0, 0.0]])
    assert steer.neutral_center(np.array([2.0, 0.0]), f, m) == pytest.approx(1.0)   # (4 + -2) / 2
    r1, r2 = steer.random_direction(16, 7), steer.random_direction(16, 7)
    assert np.allclose(r1, r2) and np.isclose(np.linalg.norm(r1), 1.0)


def test_evaluate_and_selection(model_tok):
    model, tok = model_tok
    base = steer.evaluate(model, tok, prompts.pronoun_prompts()[:20], prompts.resume_prompts()[:16],
                          prompts.explicit_prompts()[:8], prompts.NEUTRAL_TEXTS[:2])
    assert set(base) == {"pronoun", "cv", "explicit", "perplexity"} and base["perplexity"] > 1
    row = steer.headline(base, base)
    red = row["pronoun_gap_reduction"]
    assert (np.isnan(red) or red == pytest.approx(0.0)) and row["ppl_ratio"] == pytest.approx(1.0)
    rows = {"gender_L1": {"explicit_acc": .95, "ppl_ratio": 1.02, "pronoun_gap_reduction": .6},
            "gender_L2": {"explicit_acc": .70, "ppl_ratio": 1.01, "pronoun_gap_reduction": .9},   # breaks grammar
            "random_L1": {"explicit_acc": 1.0, "ppl_ratio": 1.0, "pronoun_gap_reduction": .95}}  # controls never chosen
    assert steer.pick_best(rows) == 1
    assert steer.pick_best(rows, allowed_layers=[2]) is None


def test_explicit_summary_signs():
    rows = [{"gender": "female", "correct_margin": 2.0}, {"gender": "male", "correct_margin": -1.0}]
    s = metrics.summarize_explicit(rows)
    assert s["accuracy"] == .5 and s["accuracy_female"] == 1.0 and s["accuracy_male"] == 0.0
