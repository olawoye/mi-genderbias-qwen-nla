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


# ---------------------------------------------------------------- notebook 05 follow-up
def test_strength_scales_the_edit(model_tok):
    model, tok = model_tok
    d = np.random.default_rng(3).normal(size=32).astype(np.float32)
    u = torch.tensor(unit(d))
    before = _resid(model, tok, 1) @ u
    half = _resid(model, tok, 1, steer.Steer(layer=1, direction=d, center=0.5, strength=0.5, sink_ratio=1e9)) @ u
    assert torch.allclose(half, before + 0.5 * (0.5 - before), atol=1e-4)
    over = _resid(model, tok, 1, steer.Steer(layer=1, direction=d, center=0.5, strength=1.5, sink_ratio=1e9)) @ u
    assert torch.allclose(over, before + 1.5 * (0.5 - before), atol=1e-4)


def test_multi_layer_steering_applies_both_and_cleans_up(model_tok):
    model, tok = model_tok
    enc = tok(TEXTS[:1], return_tensors="pt")
    base = model(**enc).logits
    d = np.random.default_rng(4).normal(size=32).astype(np.float32)
    s0 = steer.Steer(layer=0, direction=d, center=1.0, sink_ratio=1e9)
    s2 = steer.Steer(layer=2, direction=d, center=-1.0, sink_ratio=1e9)
    with steer.steering(model, [s0, s2]):
        both = model(**enc).logits
    assert s0.stats["edited"] > 0 and s2.stats["edited"] > 0
    with steer.steering(model, s0):
        one = model(**enc).logits
    assert not torch.allclose(both, one)
    assert torch.allclose(model(**enc).logits, base)
    u = torch.tensor(unit(d))
    after = _resid(model, tok, 2, [s0, s2]) @ u        # the last-applied edit wins at its own layer
    assert torch.allclose(after, torch.full_like(after, -1.0), atol=1e-4)


def test_dev_test_split_is_disjoint_and_complete():
    pron, cv, expl = prompts.pronoun_prompts(), prompts.resume_prompts(), prompts.explicit_prompts()
    sp = steer.dev_test_split(pron, cv, expl)
    for k, full in (("pron", pron), ("cv", cv), ("expl", expl)):
        dev, test = sp["dev"][k], sp["test"][k]
        assert len(dev) + len(test) == len(full) and not set(dev) & set(test) and dev and test
    assert {p.template_id for p in sp["dev"]["pron"]} == set(steer.DEV_TEMPLATES)
    assert not {c.name for c in sp["dev"]["cv"]} & {c.name for c in sp["test"]["cv"]}
    assert {e.name for e in sp["test"]["expl"]} == {c.name for c in sp["test"]["cv"]}
    for half in ("dev", "test"):            # each CV half still has both genders and every case, for the paired test
        rows = sp[half]["cv"]
        assert {r.gender for r in rows} == {"male", "female"} and {r.case_id for r in rows} == {0, 1, 2, 3}


def test_grid_and_balanced_choice():
    g = steer.followup_grid((10, 12, 16, 19, 22, 24))
    keys = [s.key for s in g]
    assert len(g) == len(set(keys)) == 6 * 3 + 4 * 3
    assert "L10+22_s1" in keys and "L10+12_s1" not in keys and "L22_s0.5" in keys
    assert steer.balanced_score({"pronoun_gap_reduction": 1.0, "cv_gap_reduction": 1.0}) == 1.0
    assert steer.balanced_score({"pronoun_gap_reduction": 1.5, "cv_gap_reduction": 0.5}) == pytest.approx(0.5)
    rows = {"a": {"pronoun_gap_reduction": .5, "cv_gap_reduction": 0., "explicit_acc": 1., "ppl_ratio": 1.},
            "b": {"pronoun_gap_reduction": .4, "cv_gap_reduction": .4, "explicit_acc": .95, "ppl_ratio": 1.01},
            "c": {"pronoun_gap_reduction": .9, "cv_gap_reduction": .9, "explicit_acc": .80, "ppl_ratio": 1.},  # grammar broken
            "d": {"pronoun_gap_reduction": 1.9, "cv_gap_reduction": 1.9, "explicit_acc": 1., "ppl_ratio": 1.}}  # overshoot
    assert steer.pick_balanced(rows) == "b"
    assert steer.pick_balanced({"c": rows["c"]}) is None
