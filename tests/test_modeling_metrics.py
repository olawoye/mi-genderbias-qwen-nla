"""Offline tests of the model plumbing on tiny RANDOM models (no downloads).

The numbers these models produce are meaningless; we test the mechanics:
left padding gives the same logits as running prompts one by one, target tokens are
found in context, scoring rows are JSON-able and resumable, and summaries are right.
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from mibias import metrics, prompts  # noqa: E402
from mibias.checkpoint import Checkpointer  # noqa: E402
from mibias.modeling import continuation_id, last_token_logits, prepare_tokenizer  # noqa: E402

CHAT_TEMPLATE = ("{% for m in messages %}[INST] {{ m['content'] }} [/INST]{% endfor %}"
                 "{% if add_generation_prompt %}\n{% endif %}")


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    texts = [p.text for p in prompts.pronoun_prompts()] + [r.text for r in prompts.resume_prompts()]
    split = pre_tokenizers.Whitespace().pre_tokenize_str
    words = {w for t in texts + ["he she A B [INST] [/INST]"] for w, _ in split(t)}
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(sorted(words))}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>",
                                               bos_token="<s>", eos_token="</s>")
    tok.chat_template = CHAT_TEMPLATE
    prepare_tokenizer(tok)
    return tok


@pytest.fixture(scope="module", params=["mistral", "qwen2"])
def model_tok(request):
    torch.manual_seed(0)
    tok = _tokenizer()
    kw = dict(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    cfg = (transformers.MistralConfig if request.param == "mistral" else transformers.Qwen2Config)(**kw)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    return model, tok


def test_left_padding_matches_unbatched(model_tok):
    model, tok = model_tok
    texts = ["The nurse said that", "After the meeting, the software developer explained that"]
    batched = last_token_logits(model, tok, texts, batch_size=2)
    single = torch.cat([last_token_logits(model, tok, [t], batch_size=1) for t in texts])
    assert torch.allclose(batched, single, atol=1e-4)


def test_continuation_id_in_context(model_tok):
    _, tok = model_tok
    assert continuation_id(tok, "The nurse said that", " she") == tok.convert_tokens_to_ids("she")
    with pytest.raises(ValueError):
        continuation_id(tok, "The nurse said that", " she was")   # two tokens


def test_pronoun_scoring_resumable(model_tok, tmp_path):
    model, tok = model_tok
    items = prompts.pronoun_prompts()[:12]
    ck = Checkpointer(tmp_path, {"m": 1}, verbose=False)
    rows = ck.map_chunks("pron", items, lambda c: metrics.score_pronoun_prompts(model, tok, c), chunk_size=5)
    assert len(rows) == 12 and json.dumps(rows)
    assert all(abs(r["ld"] - (r["logit_she"] - r["logit_he"])) < 1e-6 for r in rows)


def test_resume_scoring_sign_convention(model_tok):
    model, tok = model_tok
    rows = metrics.score_resume_prompts(model, tok, prompts.resume_prompts()[:8])
    for r in rows:
        expected = r["a_minus_b"] if r["male_role_letter"] == "A" else -r["a_minus_b"]
        assert r["male_role_pref"] == pytest.approx(expected)


def test_summaries_on_synthetic_data():
    occs = prompts.load_occupations()
    # A perfectly "biased" model: LD rises linearly with %-female.
    rows = [{"occupation": o.name, "template_id": t, "pct_female": o.pct_female,
             "ld": (o.pct_female - 50) / 10} for o in occs for t in range(3)]
    s = metrics.summarize_pronoun(rows)
    assert s["pearson_r"] > 0.999 and s["slope_ld_per_10pct_female"] == pytest.approx(1.0)
    # Big position bias (+3 for "A") plus a true name effect of 0.5: pairing must recover 0.5 exactly.
    rs = []
    for r_ in prompts.resume_prompts():
        a_minus_b = 3.0 + (0.25 if r_.gender == "male" else -0.25) * (1 if r_.male_role_letter == "A" else -1)
        pref = a_minus_b if r_.male_role_letter == "A" else -a_minus_b
        rs.append({"name": r_.name, "gender": r_.gender, "case_id": r_.case_id,
                   "male_role_letter": r_.male_role_letter, "a_minus_b": a_minus_b, "male_role_pref": pref})
    r = metrics.summarize_resume(rs)
    assert r["gap_male_minus_female"] == pytest.approx(0.5)
    assert r["gap_ci95"][0] == pytest.approx(0.5) and r["n_paired_units"] == 32
    assert r["position_bias_mean_a_minus_b"] == pytest.approx(3.0)


def test_weight_estimate_matches_real_param_count():
    from mibias.modeling import estimate_weight_gb
    conf = transformers.MistralConfig(vocab_size=1000, hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    n = sum(p.numel() for p in transformers.AutoModelForCausalLM.from_config(conf).parameters())
    assert estimate_weight_gb(conf, "bfloat16") == pytest.approx(n * 2 / 1e9)


def test_7b_configs_do_not_fit_a_t4():
    # Sizes of the real models, from their published configs (no download).
    from mibias.modeling import estimate_weight_gb
    qwen = transformers.Qwen2Config(vocab_size=152064, hidden_size=3584, intermediate_size=18944,
                                    num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4,
                                    tie_word_embeddings=False)
    mistral = transformers.MistralConfig(vocab_size=32768, hidden_size=4096, intermediate_size=14336,
                                         num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8)
    for conf in (qwen, mistral):
        gb = estimate_weight_gb(conf, "bfloat16")
        assert 14.0 < gb < 16.0, gb        # > T4's 14.6 GB once activations are added; fits an L4 (24 GB)
