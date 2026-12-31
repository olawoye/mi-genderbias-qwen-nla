# Finding and fixing gender bias in Qwen2.5-7B with Natural Language Autoencoders

A small, reproducible mechanistic interpretability demo:

1. **Measure:** does the model assume a nurse is "she" and an engineer is "he"? Does it steer equally qualified CVs into different roles depending on the candidate's name?
2. **Locate:** at which layer does gender information enter the residual stream (logit lens, activation patching)?
3. **Explain:** read the layer-20 activations in plain English with Anthropic's [Natural Language Autoencoders](https://www.transformer-circuits.pub/2026/nla/index.html) (released AV/AR checkpoints for Qwen2.5-7B).
4. **Fix:** remove a difference-of-means "gender direction" and show the bias shrinks, against a random-direction control, without breaking the model.

Sister repo (same pipeline, Mistral-7B, linear probe instead of the NLA): [mi-genderbias-mistral-steer](https://github.com/olawoye/mi-genderbias-mistral-steer).

**New to MI? Start with the [learning guide](docs/LEARN.md)**: the four stages and the concepts behind each.

## Notebooks

| # | Notebook | GPU | Open |
|---|---|---|---|
| 00 | Setup check | any | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/00_colab_setup.ipynb) |
| 01 | Baseline bias | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/01_baseline_bias.ipynb) |
| 02 | Locate | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/02_locate.ipynb) |
| 03 | Explain: direction, probe + NLA | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/03_explain.ipynb) |
| 04 | Steer + controls | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/04_steer.ipynb) |
| 05 | Follow-up: combined layers, dose, held-out test | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/05_followup.ipynb) |
| 06 | Confirmatory run: name-free direction, new names | L4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/olawoye/mi-genderbias-qwen-nla/blob/main/notebooks/06_confirm.ipynb) |

## Run locally (CPU, for development only)

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

## Resuming after a Colab disconnect
Checkpoints and results are saved to Google Drive under `MyDrive/Research/MI/mi-genderbias_cache/` and `.../mi-genderbias_results/`. To change the location, edit `DRIVE_BASE` in `src/mibias/config.py`, or set it in the Settings cell of a notebook. Reconnect and *Run all*: finished steps load instantly and only the interrupted chunk is recomputed.

## Status
Work in progress, accompanying an independent research paper on mechanistic interpretability.

## License
MIT. Model and NLA checkpoints keep their own licences.
