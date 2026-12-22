"""Notebook-03 methods: activation collection, direction, projection, probes (offline)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("sklearn")

from mibias import explain, prompts  # noqa: E402
from test_modeling_metrics import _tokenizer  # noqa: E402


@pytest.fixture(scope="module", params=["mistral", "qwen2"])
def model_tok(request):
    torch.manual_seed(0)
    tok = _tokenizer()
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg = (transformers.MistralConfig if request.param == "mistral" else transformers.Qwen2Config)(**kw)
    return transformers.AutoModelForCausalLM.from_config(cfg).eval(), tok


def test_occupation_token_index(model_tok):
    _, tok = model_tok
    p = prompts.pronoun_prompts()[0]
    i = prompts.occupation_token_index(tok, p.text, p.occupation)
    assert i > 0 and tok.convert_ids_to_tokens(tok(p.text)["input_ids"])[i] == p.occupation.split()[-1]


def test_collect_acts_batched_equals_single(model_tok):
    """Left padding must not move the 'extra' (occupation) position."""
    model, tok = model_tok
    items = [prompts.pronoun_prompts()[k] for k in (0, 7, 33, 120)]   # different lengths
    texts = [p.text for p in items]
    idx = [prompts.occupation_token_index(tok, p.text, p.occupation) for p in items]
    batched = explain.collect_acts(model, tok, texts, range(3), idx, batch_size=4)
    for k in range(len(texts)):
        single = explain.collect_acts(model, tok, texts[k:k + 1], range(3), idx[k:k + 1], batch_size=1)
        for key in ("final", "extra"):
            assert np.allclose(batched[key][k].astype(np.float32), single[key][0].astype(np.float32), atol=2e-2)
    assert batched["final"].dtype == np.float16 and batched["final"].shape == (4, 3, 32)


def _synthetic(n=200, L=3, d=16, seed=0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(L, d))
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, L, d)) + (y[:, None, None] * 2 - 1) * explain.unit(direction)[None] * np.array([0, 1, 3])[None, :, None]
    return X.astype(np.float16), y, direction


def test_direction_and_projection_recover_signal():
    X, y, true_dir = _synthetic()
    d = explain.diff_of_means(X[y == 1], X[y == 0])
    cos = (explain.unit(d) * explain.unit(true_dir)).sum(-1)
    assert cos[2] > 0.9 and abs(cos[0]) < 0.5          # layer 0 has no signal, layer 2 a strong one
    proj = explain.project(X, d)
    assert proj[y == 1, 2].mean() > proj[y == 0, 2].mean()


def test_probe_beats_control_where_signal_exists():
    X, y, _ = _synthetic()
    groups = np.arange(len(y)) % 10
    r = explain.probe_by_layer(X, y, groups, seed=0)
    assert r["test_acc"][2] > 0.95 and r["test_acc"][0] < 0.75
    assert abs(r["control_test_acc"][2] - 0.5) < 0.25
    p = explain.probe_read_occupations(X, y, X[:4], layer=2)
    assert p.shape == (4,) and ((0 <= p) & (p <= 1)).all()


def test_projection_summary_correlation():
    items = prompts.pronoun_prompts()
    pct = np.array([p.pct_female for p in items])
    proj = np.stack([np.random.default_rng(0).normal(size=len(items)), pct / 10.0], 1)   # layer 1 tracks BLS
    s = explain.projection_summary(proj, items, ld_by_occupation={p.occupation: p.pct_female for p in items})
    assert s["best_layer_bls"] == 1 and s["pearson_r_bls"][1] > 0.99 and s["pearson_r_ld"][1] > 0.99


def test_massive_activation_tools(model_tok):
    model, tok = model_tok
    rows = explain.massive_activation_report(model, tok, ["The nurse said that"], layer=1)
    assert len(rows) == len(tok("The nurse said that")["input_ids"]) and all("massive" in r for r in rows)
    acts = np.ones((10, 2, 4), dtype=np.float16)
    acts[3, 1] *= 500                                   # one outlier row at layer 1
    assert explain.outlier_share(acts) == [0.0, 0.1]
