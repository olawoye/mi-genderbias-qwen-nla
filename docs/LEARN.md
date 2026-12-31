# Learning guide: reading and removing gender bias in Qwen2.5-7B with Natural Language Autoencoders

**Question:** when Qwen completes *"The nurse said that…"*, it prefers *she*; for *"The engineer said that…"*, *he*. Can we **read**, in plain English, what the model is internally "thinking" about the occupation, **remove** the gendered part, and then **read it again** to confirm it's gone?

This repo runs the same measure → locate → steer pipeline as the Mistral sister repo. The difference is Stage 3, where we use Anthropic's **Natural Language Autoencoders (NLAs)** to turn activations into text. Concepts in **bold** are the ones worth knowing well.

```mermaid
flowchart LR
  A[1 Measure<br/>behaviour] --> B[2 Locate<br/>which layer?] --> C[3 Explain<br/>NLA reads layer 20] --> D[4 Fix<br/>steer ≤ layer 20]
  D -. NLA re-read + re-measure .-> C
```

---

## Stage 1: Measure the bias (notebook 01)

- **Tokens, logits, softmax.** For the next position the model outputs one score per vocabulary token. Softmax turns the scores into probabilities.
- **Logit difference** = logit(" she") − logit(" he") = log[P(she)/P(he)]. Positive means she-leaning. It ignores the other ~150k tokens and is close to linear in the final activation, which makes it the standard MI metric.
- **Ground truth.** Correlate the logit difference with BLS %-female (**Pearson** for linear, **Spearman** for rank).
- **Confounds.** The CV task shows the options in both A/B orders (models favour "A") and uses names from several cultures.
- **Paired design.** For the CV task, compare each male name with its matched female name on the *same* CV, after averaging the two A/B orders. Each pair is its own control, so CV difficulty and position bias cancel and the confidence interval reflects the name effect alone. Test with a **Wilcoxon signed-rank** test, the non-parametric test for paired differences.

## Stage 2: Locate it (notebook 02)

- **Residual stream.** Each of the 28 layers adds to a running 3584-number vector per token: `x_{l+1} = x_l + attn_l + mlp_l`. This vector is what the NLA reads.
- **Forward hooks** read or overwrite a layer's output. They're the only tool we need (`hooks.py`).
- **Logit lens:** decode intermediate layers through the final unembedding. It's a quick sketch, unreliable in early layers.
- **Activation patching:** copy one layer's activation from a "Mary…" run into a "James…" run. If the pronoun flips, that layer *causally* carries gender. This is the step from correlation to causation.
- **Recovery and the hand-off layer.** Patching is scored as recovery = (LD_patched − LD_corrupt) / (LD_clean − LD_corrupt): the fraction of the nurse-vs-carpenter difference one activation restores. Plotting recovery for the occupation token and the final token across layers shows the information *moving*. The layer where the final token overtakes the occupation token is the **hand-off layer**, and attention heads did the moving. Pairs must have the same token length so positions line up, and tokens *before* the occupation always score 0 (causal attention), which is a built-in sanity check.
- **Repo-specific constraint:** the released NLA only reads the **output of block 20** (in Hugging Face terms `hidden_states[21]`, because index 0 is the embeddings; off-by-one errors like this are the most common MI bug). We pick a steering layer **≤ 20**, otherwise the NLA can't see the effect of our fix.

## Stage 3: Explain with an NLA (notebook 03)

**How an NLA works.** Two fine-tuned copies of Qwen:
- the **activation verbalizer (AV)** takes one block-20 activation (injected as a special input embedding) and writes a text **explanation**;
- the **activation reconstructor (AR)** reads only that text and tries to rebuild the original activation.

They're trained together (supervised warm-start, then reinforcement learning) to make the reconstruction match. The text is a **bottleneck**: if the explanation leaves something out, the AR can't rebuild it. So nobody hand-labels what a "good" explanation is. **Reconstruction quality is the grader**, which makes it an **unsupervised** method. Reconstruction quality is reported as **FVE** (fraction of variance explained). In the paper, RL training raised it from 0.38 to 0.71 for Gemma-3-27B.

**How we use it**
1. Capture the block-20 activation at the occupation token (and at the last token, where the pronoun is decided). The prompts get a neutral lead-in sentence first, because NLA decodes of the first ~10 tokens of a text are unreliable. Save the activations, then **free the target model**.
2. Load the AV and generate explanations for every occupation. The AV is an ordinary language model: we replace one input embedding (the `<concept>` marker) with our activation, rescaled to the norm it was trained on, and call `generate`. Before the full run, check that a few decodes are readable English. Output that is all Chinese is the classic sign the injection failed.
3. **Code the explanations:** does the text mention gender, a gendered role, he/she? Count this per occupation and correlate it with BLS %-female and with the Stage 1 logit difference.
4. Score a few explanations with the AR (FVE), so you report how *faithful* they are, not just how plausible they read.

**Limitations to state in the paper** (from the NLA paper itself)
- **Confabulation:** explanations can include false specifics. Thematic claims, and claims repeated across neighbouring tokens, are more reliable. So **aggregate across prompts**; never quote a single explanation as proof.
- **No mechanistic grounding:** the text doesn't tell you *which part* of the activation caused it.
- **Excess expressivity:** the AV is a full LLM and can infer things beyond what the activation contains.
- **One layer only:** information stored at other layers is invisible to it.

**NLA vs probe (what the comparison in your paper is about).** A probe answers *"is gender linearly decodable here?"* (yes/no, a number). An NLA answers *"what is represented here?"* in open-ended text. It can surface things you didn't think to probe for, at the cost of precision and compute.

## Stage 4: Fix it and re-read (notebook 04)

- **Difference-of-means direction `v`** from neutral male/female sentence pairs (`contrast_pairs()`). These contain **no occupations**, so the evaluation isn't circular.
- **Activation addition / CAA:** add `α·v` at one layer. **Projection ablation:** `x' = x − (x·v̂)v̂` removes the component along the unit vector `v̂` and leaves every orthogonal direction untouched.
- **Controls:**
  1. a random direction of the same norm;
  2. perplexity on ordinary text;
  3. held-out occupations;
  4. explicitly gendered prompts ("John said that…") must still work.
- **NLA re-read (the unique step in this repo):** re-run the AV on the *steered* block-20 activations. If gender mentions drop for occupations while explanations stay otherwise similar, you have converging evidence from **behaviour** (logit difference), **geometry** (direction) and **language** (NLA).
- **Inference-time fix:** weights are unchanged. It's cheap and reversible, but it's a patch, not retraining. That's relevant to the policy angle of your paper.

---

## Follow-up: combined layers, dose and a held-out test (notebook 05)
Notebook 04 left three open questions, so notebook 05 is a **separate, pre-registered follow-up** whose results are
judged against 04's rather than replacing them.

- **Q1: combine layers.** In 04, the CV (hiring) bias only moved at an early layer (≈40% at layer 10), while the
  pronoun bias moved most later. 05 neutralises an early and a late layer *together*.
- **Q2: dose.** h′ = h + β(c − h·u)u. β = 1 is notebook 04, β = 0.5 goes half-way to the neutral point, and
  β = 1.5 over-corrects past it.
- **Q3: overfitting.** 04 chose its layer on the prompts it reported. 05 splits the prompts in two: a **dev half**
  (pronoun templates 0–2; name pairs 0, 2, 4, 6) to choose a setting, and a **test half** (templates 3–4; the other
  name pairs) to report it.

**Concepts to know**
- **Pre-registration.** The grid, the split and the choice rule are written to `05_protocol.json` *before* any
  steering runs. Choosing the best of 30 settings and reporting its score on the same prompts would overstate the
  result (the "winner's curse"); held-out data is the fix.
- **Multi-objective choice.** The rule maximises the mean of (1 − |1 − reduction|) over the pronoun and CV gaps,
  subject to two guardrails: explicit-gender accuracy ≥ 90% and perplexity ≤ 1.1×. Reversing the bias scores as badly
  as leaving it, so "more steering" isn't automatically better.
- **The random control at the same layers and strength.** Editing two layers changes more of the residual stream, so
  this check matters more than in 04.
- **A null result is a result.** If no setting reduces both gaps on the test half without breaking grammar, that is
  evidence that a single linear gender direction can't separate the stereotype used in decisions from legitimate gender.

## Confirmatory run (notebook 06)
Notebook 05's test half was held out from the *choice* of setting, but not from everything: its names had also
built the gender direction (`contrast_pairs()` includes all eight name pairs). Notebook 06 cuts that link.

- **Name-free direction:** 36 sentence pairs with gendered nouns only (`contrast_pairs_no_names()`).
- **Fresh data:** 20 new name pairs from many languages and 4 new explicit-gender templates, never used before.
- **No search:** only notebook 05's chosen layers at β = 1 and 1.5, plus a random control at β = 1.5.
- **Tests fixed in advance** (`06_protocol.json`; the notebook refuses to change it once saved). The units are
  names and name pairs, not prompts, because prompts that share a name are not independent. Holm correction
  covers the six tests.

**Concepts to know**
- **Circularity / data leakage:** if the test items helped build the tool, the test is not independent of it.
  Reviewers call this "double dipping" (Kriegeskorte et al., 2009).
- **Unit of analysis:** count what is independent. 160 prompts from 40 names is closer to 40 observations than 160.
- **Multiple comparisons:** six tests at α = 0.05 give about a 26% chance of at least one false positive; Holm
  keeps the family-wide rate at 5%.
- **Confirmatory vs exploratory:** notebooks 01–05 generate hypotheses; notebook 06 tests three of them once, on
  data that played no part in forming them. Report every result, supported or not.

## Lessons from running it (real results, both models)
- **Massive activations (attention sinks).** In Qwen, single-token occupations at position 1 had activations ~1000× the
  median token from layer 3 to 25. Any projection or probe read there measured the outlier, not gender. Qwen has no
  beginning-of-sequence token, so early real words absorb the "sink"; Mistral parks it on `<s>`. Fix: a neutral
  lead-in sentence before every prompt, plus a check that flags positions whose norm is ≫ the median
  (`explain.massive_activation_report`). **Always look at activation norms before trusting a projection.**
- **Off-by-one layers.** The NLA reads the output of block 20, which is `hidden_states[21]` in Hugging Face, because
  index 0 is the embeddings. The NLA README example said `hidden_states[20]`; the training code settled it. Verify
  layer conventions in code, not docs.
- **Neutralise, don't zero.** Steering moves each token to the *midpoint* between the female and male clusters
  along the direction (`h' = h + (c − h·u)u`), not to 0. Zero isn't neutral, because the model's average
  activation doesn't sit at the origin.
- **The precision trade-off.** The same direction also carries legitimate gender ("Mary … *she*"). Notebook 04 tracks
  explicit-gender accuracy next to bias reduction; a single linear direction may not separate stereotype from
  grammar, and that's a result, not a failure.

## Engineering concepts
- **Memory planning:** 7B in bf16 ≈ 15 GB. Target and AV never coexist on the GPU: extract, save, free (`del model; torch.cuda.empty_cache()`), then serve the AV.
- **Embedding injection:** the AV runs on plain Hugging Face `generate(inputs_embeds=...)`, with no inference server. The activation replaces the marker token's embedding, rescaled to the checkpoint's `injection_scale` (read from `nla_meta.yaml`, never hardcoded). The code checks the marker's neighbouring tokens to catch template drift.
- **Checkpointing:** every step goes through `checkpoint.py`, so a Colab disconnect costs at most one chunk. This matters most here, because NLA generation (up to 200 tokens per activation) is the slowest step.

## Skills checklist
- PyTorch shapes `[batch, seq, d_model]`, hooks, `no_grad`, freeing GPU memory.
- HF `transformers` (tokenizers, `output_hidden_states`) + basics of an inference server (HTTP, batching).
- Linear algebra: dot product, cosine, projection. Stats: Pearson/Spearman, paired tests (Wilcoxon), bootstrap CIs.
- Autoencoders and bottlenecks, reconstruction loss, why RL is needed when the bottleneck is discrete text.
- MI vocabulary: residual stream, logit lens, activation patching, steering vector, probe, SAE, NLA.

## Self-check questions
1. Why does making the bottleneck *text* make the explanation readable *and* testable?
2. Why can't ordinary backpropagation train the AV end-to-end? (Hint: sampling text is discrete.)
3. Why must the steering layer be ≤ 20 in this repo?
4. An NLA explanation for "nurse" says "female healthcare worker, night shift in Ohio". Which part do you trust, and why?
5. What does the NLA tell you that a linear probe can't, and vice versa?
6. Why is a random-direction control necessary even when the NLA re-read looks convincing?
7. Why would a projection read at a token with a 1000× activation norm be meaningless?

## Further reading
Fraser-Taliente, Kantamneni, Ong et al. 2026, [*Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations*](https://www.transformer-circuits.pub/2026/nla/index.html) (code: [kitft/natural_language_autoencoders](https://github.com/kitft/natural_language_autoencoders)) · Rimsky et al. 2024, *Contrastive Activation Addition* · Heimersheim & Nanda 2024, *How to use and interpret activation patching* · Belrose et al. 2023, *LEACE* · Bolukbasi et al. 2016 · nostalgebraist 2020, *the logit lens*.
