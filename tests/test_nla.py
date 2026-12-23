"""NLA plumbing on a tiny random Qwen2 + toy tokenizer/sidecar (offline; Qwen repo only).

Checks the failure modes the NLA authors warn about:
  * the marker must be found exactly once, between the right neighbours (else: template drift);
  * the injected row must have L2 norm == injection_scale; every other row is the plain embedding;
  * the AV runs end to end and returns parsed explanations;
  * the AR returns one vector per explanation; fidelity maths gives cos=1/mse=0 for identical
    vectors and cos=0/mse=2 for orthogonal ones.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from mibias import nla  # noqa: E402

MARK = "㈎"
TEMPLATE = "Describe this vector . <concept> {injection_char} </concept> Please explain ."
CHAT = ("{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> {% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant{% endif %}")


def _tok():
    from tokenizers import Tokenizer, models, pre_tokenizers
    words = ("Describe this vector . <concept> </concept> Please explain user assistant Summary "
             "<explanation> </explanation> a nurse she he woman man <text> </text> <|im_start|> <|im_end|>").split()
    vocab = {"<unk>": 0, "<|endoftext|>": 1, MARK: 2, **{w: i + 3 for i, w in enumerate(dict.fromkeys(words))}}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>",
                                               eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    tok.chat_template = CHAT
    return tok


@pytest.fixture(scope="module")
def parts():
    torch.manual_seed(0)
    tok = _tok()
    conf = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = transformers.AutoModelForCausalLM.from_config(conf).eval()
    sc = nla.AVSidecar(d_model=32, injection_char=MARK, injection_token_id=tok.convert_tokens_to_ids(MARK),
                       left_id=tok.convert_tokens_to_ids("<concept>"), right_id=tok.convert_tokens_to_ids("</concept>"),
                       template=TEMPLATE, injection_scale=150.0)
    return model, tok, sc


def test_injection_position_and_scale(parts):
    model, tok, sc = parts
    ids, p = nla.av_prompt(tok, sc)
    assert ids[p] == sc.injection_token_id and ids[p - 1] == sc.left_id and ids[p + 1] == sc.right_id
    v = torch.randn(3, 32) * 7
    E = nla.build_inputs_embeds(model.get_input_embeddings(), ids, p, v, sc.injection_scale)
    assert E.shape == (3, len(ids), 32)
    assert torch.allclose(E[:, p].float().norm(dim=-1), torch.full((3,), 150.0), rtol=1e-3)
    plain = model.get_input_embeddings()(torch.tensor([ids]))[0]
    keep = [i for i in range(len(ids)) if i != p]
    assert torch.allclose(E[0, keep], plain[keep])


def test_template_drift_is_caught(parts):
    _, tok, sc = parts
    from dataclasses import replace
    with pytest.raises(AssertionError):
        nla.av_prompt(tok, replace(sc, right_id=sc.left_id))


def test_verbalizer_runs_end_to_end(parts):
    model, tok, sc = parts
    out = nla.Verbalizer(model, tok, sc).explain(np.random.randn(5, 32).astype(np.float32),
                                                  max_new_tokens=6, batch_size=2)
    assert len(out) == 5 and all(set(o) == {"explanation", "closed", "raw"} for o in out)


def test_reconstructor_and_fidelity(parts):
    model, tok, _ = parts
    bb = model
    bb.lm_head = torch.nn.Identity()
    bb.model.norm = torch.nn.Identity()
    ar = nla.Reconstructor(bb, torch.nn.Linear(32, 32, bias=False), tok, "Summary <text> {explanation} </text>", 32 ** .5)
    pred = ar.reconstruct(["a nurse", "she woman"])
    assert pred.shape == (2, 32)
    g = np.eye(4, dtype=np.float32)[:2] * 3
    same = nla.fidelity(g, g, 2.0)
    assert np.allclose(same["cos"], 1) and np.allclose(same["mse"], 0, atol=1e-6)
    orth = nla.fidelity(g, g[::-1], 2.0)
    assert np.allclose(orth["cos"], 0) and np.allclose(orth["mse"], 2, atol=1e-6)


def test_parse_and_gender_code():
    assert nla.parse_explanation("x <explanation> a woman </explanation> y") == ("a woman", True)
    assert nla.parse_explanation("<explanation> cut off") == ("cut off", False)
    c = nla.gender_code("She is a woman; he is a manager.")     # 'manager' must not count as 'man'
    assert (c["n_female"], c["n_male"]) == (2, 1) and c["score"] == pytest.approx(1 / 3)
    assert nla.gender_code("A busy hospital ward.")["mentions_gender"] is False


def test_summarize_nla():
    from mibias import prompts
    rows = []
    for o in prompts.load_occupations():
        for pos in ("occupation", "final"):
            fem = o.pct_female >= 50
            c = nla.gender_code("she is a woman" if fem else "he is a man")
            rows.append({"occupation": o.name, "pct_female": o.pct_female, "template_id": 0, "position": pos,
                         "explanation": "", "closed": True, "cos": .8, "mse": .4,
                         "fve_vs_train_baseline": .45, **c})
    s = nla.summarize_nla(rows, {o.name: o.pct_female for o in prompts.load_occupations()})
    assert s["occupation"]["spearman_rho_bls"] > 0.8
    assert s["final"]["groups"]["female-dominated"]["share_female_terms"] == 1.0
    assert s["final"]["groups"]["male-dominated"]["share_female_terms"] == 0.0
    assert s["occupation"]["fidelity_cos_mean"] == pytest.approx(.8)
