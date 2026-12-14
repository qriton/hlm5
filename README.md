# HLM5 — Certified Knowledge Editing

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21258598-blue.svg)](https://doi.org/10.5281/zenodo.21258598)

**Certified Knowledge Editing: Closed-Form Reachability Guarantees for Additive
Edits to a Frozen Language Model.**
Marius Dima (Qriton) · 14 December 2026 · Paper version 1.2.0

[Paper](paper/hlm5-paper.pdf) · [Two-column PDF](paper/hlm5-paper-twocol.pdf) · [LaTeX source](paper/v1.2.0/hlm5-paper-v1.2.0-source.zip) · [Figure guide](paper/v1.2.0/hlm5-sequential-figures.pdf) · [Study supplement](paper/v1.2.0/hlm5-sequential-supplement.zip)

[Version 1.2.0 on Zenodo](https://doi.org/10.5281/zenodo.25190346) · [All versions](https://doi.org/10.5281/zenodo.21258598) · [Previous version 1.1.0](https://doi.org/10.5281/zenodo.23103486)

HLM5 attaches a slot memory to a *frozen* decoder-only transformer and asks the
reverse of the usual editing question: instead of installing a fact and checking
afterward whether it took and stayed local, it computes — in closed form, before
the edit — a certificate that accepts or refuses each single-token edit and, if it
accepts, doses it at the certified strength. Because the gate and the read see only
the unperturbed hidden state, the post-edit logits are affine in the edit strength,
so single-token reachability is one-dimensional linear feasibility solvable in one
pass over the head matrix. Every edit, forget, and rollback happens outside the
trunk weights and emits a verifiable receipt.

## What changed in paper version 1.2.0

We tested 1,000 sequential requests on 1,000 synthetic records. Direct HLM5 immediately matched 954 requests on the Qriton 1B model and 910 on the Qriton 3B model. Synthesis raised the counts to 1,000 and 983. Static logit bias matched every request under the same exact-prompt restriction. Section 8.10 distinguishes immediate matches from answers that became correct during later rounds.

The research study used one schedule. The [supplement](paper/v1.2.0/hlm5-sequential-supplement.zip) provides aggregate tables and code to reproduce Figures 12–16. It supports checks of the reported totals and plots. It does not support replay of individual predictions.

Appendix B corrects the interpretation of eight calibration prompts in the 17-fact study and the threshold comparison in the separate gate study. The mathematical results and original observations are unchanged. The version number applies to the paper. Model weights and the installed package are unchanged.

## Quickstart

```bash
git clone https://github.com/qriton/hlm5.git
cd hlm5
pip install -e .                 # add [experiments] for the GPT-2 / figure scripts
```

Download the frozen 1B trunk (~4.2 GB) from Hugging Face into `models/`:

```bash
huggingface-cli download qriton/hlm5-1b-trunk \
  hlm5_lm_baseline_fineweb_g3_final.pt \
  --local-dir models
```

Both trunks are hosted there — add `hlm5_lm_hybrid_fineweb_g3_final.pt` to the
command above if you also want the matched co-trained arm (needed only for
`run_hybrid_energy_ops.py` and the hybrid rows of `run_notax_params.py`).
(The 65,536-token BPE tokenizer already ships in this repository at
`models/tokenizers/fineweb-65536-compat.json` — no download needed.)

Then run the read-and-memorize demo — it reads a briefing, admits each candidate
fact through the certificate, memorizes the admitted ones at their certified
strength, and verifies recall, locality, and rollback (CPU, ~45 s):

```bash
python scripts/read_and_memorize.py
```

See [`models/README.md`](models/README.md) for checkpoint hashes and loading, and
the loader in [`hlm5/io.py`](hlm5/io.py) (`load_trunk`, `load_tokenizer`).

## Validated memory primitives (CPU)

The self-contained
[`research/validated_memory_primitives`](research/validated_memory_primitives/README.md)
workbench replays the two bounded HLM5 memory results that survived matched
controls on 2026-08-10. Exact-address create/edit/deactivate/restore/reactivate/
delete works and is bit-identical to a matched cache. The registered synthetic
multi-support task is real but narrow: degree-5 reaches 40%, cosine-soft reaches
60%, and hard top-1 reaches 0%; the HLM5 degree-5 reader is bit-identical to an
independently coded degree-5 cache.

```bash
cd research/validated_memory_primitives
python -B run_workbench.py
```

This is mechanism evidence, not an HLM-specific retrieval advantage, semantic
routing result, language-model gain, or authorization to train or scale.

## Certificate implementation note

The packaged certificate engine in [`hlm5/certify.py`](hlm5/certify.py) uses
float64 certificate arithmetic and exact sign tests for the affine slopes
(`EPS = 0.0`). Negative slopes are always treated as upper-bound constraints, so a
near-zero negative slope cannot be hidden by a numerical dead-zone and produce a
false-positive reachability certificate. The regression test
`test_certificate_tiny_negative_slope_is_not_hidden_by_eps_floor` covers this
case.

## Headline results

Every row cites the JSON under [`results/`](results/) it is read from. The deployed
pipeline is the certificate-governed 17-fact evaluation in
`hlm5_1b_faithful_certdosed.json` (frozen 1B trunk, whitened degree-5 gate,
threshold 0.95). The efficacy intervals use a bootstrap over facts. Locality is a count on eight calibration prompts.

The 2026-08-10 exact-sign refresh reran all six certificate/dosing families with
`eps: 0.0`, float64 certificate arithmetic, native float32 model forwards, and
hash-bound inputs/producers. The formal comparison verdict is
`VALID_REFRESH_CHANGED_CLAIMS`: 15 of 16 registered headlines survived exactly;
the synthesized faithful arm corrected from 17/17 to 15/17. The immutable run
inputs and comparison are recorded in `certificate_refresh_preflight.json` and
`certificate_refresh_comparison.json`; the publication manifest binds the
promoted payload bytes.

| Result | Value | Artifact |
| --- | --- | --- |
| Certificate-dosed efficacy | **0.765** (13/17), 95% CI [0.529, 0.941] | `hlm5_1b_faithful_certdosed.json` (`cert_naive` arm) |
| + residual-synthesis rescue | **0.882** (15/17), 95% CI [0.706, 1.000] | `hlm5_1b_faithful_certdosed.json` (`cert_synth` arm) |
| Global-boost dosing ablation | 0.529 (9/17) | `hlm5_1b_faithful_certdosed.json` (`global_repro` arm) |
| Locality (calibration prompts) | **8/8** unchanged score vectors | `hlm5_1b_faithful_certdosed.json` |
| Paraphrase matches | 1/51 already correct at baseline, zero gate activations | `hlm5_1b_faithful_certdosed.json` |
| Operating envelope, single key | 78.4% of 1,200 targets reachable | `cert_envelope_synth.json` |
| Operating envelope, 60 keys | 79.4% ± 2.2% reachable | `cert_envelope_multikey.json` |
| Readout-level synthesis rescue | First 40/40 unreachable targets in token ID order flip (median β = 20) | `synth_verify.json`, `cert_envelope_synth.json` |
| No-tax (matched baseline vs. hybrid) | \|ΔPPL\| = 0.018% at 136M, 0.116% at 1B | `g2a_no_tax.json`, `g3a_no_tax.json`, `notax_params.json` |
| Gate selectivity | 12/12 exact keys and 0/92 other prompts fired at each of seven tested thresholds | `gate_roc.json`, `ownslot_weight_certdosed.json` |
| GPT-2 controlled study (incl. ROME) | HLM5 vs. logit-bias McNemar p = 6e-5; ROME re-impl 0.815/0.854, EasyEdit ref 0.972/0.771 | `gpt2_table1_v2.json`, `rome_gpt2.json`, `rome_easyedit_gpt2.json` |
| Certificate predicts editors (CounterFact, gpt2-xl; **confirmatory**: 600 untouched records, five registered tests, Holm-corrected) | Required strength L vs paraphrase success: ROME ρ = −0.14 (p = 4.7e-4), MEMIT ρ = −0.18 (p = 7.8e-6); FT (dose margin) ρ = −0.18 (p = 6.6e-6). L vs neighbor log-odds lost against the unedited model: ROME ρ = +0.12 (p = 0.0035), MEMIT ρ = +0.11 (p = 0.005). Small effects: AUC 0.59 for flagging zero-paraphrase edits; neighbor flip rates do not differ. The earlier GRACE neighborhood line is withdrawn (it tracked the unedited model, not the edit) | `research/certificate_confirmatory/` (`confirm_analysis.json`); exploratory: `cert_vs_editors_analysis.json` |
| Frozen public 3B portability (strict registered verdict) | **Valid FAIL:** 1,027/1,028 direct certificates survive ordinary BF16; 11/11 admitted faithful edits succeed; 0/69 off-support gates; 8/8 neutral outputs bit-identical | `e7_3b_result.json`, `e7_3b_verdict.json` |

A shared strength succeeded on 9 of 17 facts. Individual certified strengths succeeded on 13 and synthesis rescued two further facts. Static bias succeeded on all 17. All three HLM5 settings preserved every score on the eight calibration prompts. Static bias preserved their top predictions. The single matching paraphrase was already correct before editing. The certificate tests the feasibility of a proposed hidden-state change.

The registered E7 adapter test used the pinned, frozen
`HuggingFaceTB/SmolLM3-3B-Base` revision with no training and no attention
replacement. Its formal verdict is `FAIL_3B_PORTABILITY`, with every
implementation-validity bar passing. The sole direct miss was target token
`" about"`: its float64 certified margin was +2.2586, but the ordinary BF16 head
rounded the decision to a zero-margin tie. The full exact-key memory path still
passed 11/11 admitted facts, refused 7/18, opened no off-support gate across 7
refused keys, 54 paraphrases, and 8 neutral prompts, and preserved all 8 neutral
logit tensors bit-for-bit. This is evidence that the adapter and gate transfer,
but also that a float64 point certificate is not yet a deployment certificate at
BF16. A finite-precision-aware admission bound is the next bounded target. The
3B co-training/no-tax experiment remains unmeasured.

## Repository layout

```
hlm5-release/
  hlm5/        installed package: model.py, memory.py, certify.py,
               edit_audit.py, key_value.py, io.py (loaders)
  scripts/     every experiment script + producers (see scripts/README.md)
  results/     every result JSON the paper cites + RESULTS.md (honest log)
  paper/       hlm5-paper.tex/.pdf, twocol; docx via paper/build.py; figures/
  models/      1B checkpoints (gitignored; download from HF) + tokenizer
  tests/       test_certify.py, test_smoke.py (CPU)
  LICENSE  CITATION.cff  pyproject.toml  RELEASING.md
```

## Scripts → artifact → finding

The table below covers the original experiments. Section 8.10 uses the [sequential supplement](paper/v1.2.0/hlm5-sequential-supplement.zip). Requirements legend: **CPU** runs without a GPU; **GPU**
wants CUDA; **1B** needs the released baseline checkpoint; **hybrid** needs the
co-trained checkpoint (download from HF like the baseline; see `models/README.md`);
**136M** needs the unreleased 136M gate checkpoints; **GPT-2**/**GPT-2-XL**
auto-download from Hugging Face; **EasyEdit** needs an external clone;
**CounterFact** needs `fetch_counterfact.py` first; FineWeb injection scripts need
local FineWeb uint16 shards supplied with `--val-bin`/`--train-bin`.

### On-trunk certificate, gate, and dosing (frozen 1B)

| Script | Output (`results/`) | Requirements | Finding |
| --- | --- | --- | --- |
| `run_1b_certificate.py` | `cert_envelope_synth.json` | 1B, GPU | Operating envelope: 78.4% of 1,200 targets reachable; residual synthesis rescues 40/40 sampled unreachable |
| `run_1b_envelope_multikey.py` | `cert_envelope_multikey.json` | 1B, GPU | Envelope is stable across keys: 79.4% ± 2.2% reachable over 60 keys |
| `run_1b_betastar.py` | `betastar.json` | 1B, GPU | beta-star selection lifts worst-case margin 1.08 -> 18.39 (~17x; +17.31 logits) |
| `run_1b_synth_verify.py` | `synth_verify.json` | 1B, GPU | End-to-end rescue: 0/40 flip with `unit(W_y)`, 40/40 flip with synthesized r★ (median β = 20) |
| `run_1b_headgeom_metrics.py` | `headgeom_metrics.json` | 1B, GPU | Reachability is head-geometry (norm-dependent), not a memory property |
| `run_1b_gate_roc.py` | `gate_roc.json` | 1B, GPU | 12/12 keys and 0/92 other prompts activated at each tested threshold |
| `run_ownslot_weight.py` | `ownslot_weight_certdosed.json` | 1B, GPU | Own-slot softmax weight 0.9993 at the deployed 17-fact setting (gate fires 17/17) |
| `run_1b_faithful_certdosed.py` | `hlm5_1b_faithful_certdosed.json` | 1B, GPU | **Deployed pipeline:** dosing ablation 0.529 → certified 0.765 → +synthesis 0.882, locality 1.000 |
| `run_1b_faithful.py` | `hlm5_1b_faithful.json` | 1B, GPU | Source of the 0.529 global-boost row (dosing ablation; superseded by certdosed) |
| `run_1b_gate_sweep.py` | `hlm5_1b_gate_sweep.json` | 1B, GPU | Generalization-vs-locality trade-off curve as the gate threshold varies |
| `run_1b_table_row.py` | `hlm5_1b_table_row.json` | 1B, GPU | On-trunk HLM5 vs. logit-bias vs. retrieval (efficacy 0.765) |
| `run_multikey_category_test.py` | `multikey_category_test.json` | 1B, GPU | Reachable fraction does not differ across novel/real/generic keys (KW p = 0.86) |
| `run_notax_params.py` | `notax_params.json` | 1B, hybrid, 136M | Parameter counts for the matched-pair no-tax table (baseline 1B ≈ 1.045B params) |
| `run_seq_edit_stream.py` | `seq_edit_stream.json` | 1B, GPU | Latency flat to 1,024 edits (~2.3 ms/query); efficacy confounded — see `RESULTS.md` |
| `read_and_memorize.py` | `read_and_memorize_receipts.json` | 1B, CPU | End-to-end governed read→admit→memorize→verify demo with receipts |

### Frozen public 3B adapter portability

| Script | Output (`results/`) | Requirements | Finding |
| --- | --- | --- | --- |
| `preflight_e7_3b.py` | `e7_3b_preflight.json`, `e7_3b_execution_receipt.json` | pinned SmolLM3 3B, GPU | Outcome-blind architecture/head check and post-test source receipt |
| `run_e7_3b.py` | `e7_3b_result.json` | pinned SmolLM3 3B, GPU | 60×1,200 envelope; direct ordinary-head check; faithful gate/memory/locality run |
| `verify_e7_3b.py` | `e7_3b_verdict.json` | CPU + promoted receipts | Implementation-valid `FAIL_3B_PORTABILITY`: one BF16 tie among 1,028 direct accepts |

### GPT-2 controlled study and locate-and-edit baselines

| Script | Output (`results/`) | Requirements | Finding |
| --- | --- | --- | --- |
| `run_gpt2_table1_v2.py` | `gpt2_table1_v2.json` | GPT-2, GPU | Hardened study: HLM5 vs. logit-bias McNemar p = 6e-5; vs. FT-full/FT-L/RAG |
| `run_gpt2_table1.py` | `gpt2_table1.json` | GPT-2, GPU | First-pass GPT-2 study — **superseded** by `run_gpt2_table1_v2.py` |
| `run_rome_gpt2.py` | `rome_gpt2.json` | GPT-2, GPU | Our ROME re-implementation: 1.0 / 0.815 / 0.854 |
| `run_rome_easyedit.py` | `rome_easyedit_gpt2.json` | GPT-2, EasyEdit, GPU | Reference EasyEdit ROME: 1.0 / 0.972 / 0.771 (external clone, not bundled) |
| `run_headgeom_gpt2xl.py` | `headgeom_gpt2xl.json` | GPT-2-XL, GPU | Head-geometry census: 99.82% of tokens are their own nearest head neighbor |

### Certificate-predicts-editors on CounterFact (exploratory)

| Script | Output (`results/`) | Requirements | Finding |
| --- | --- | --- | --- |
| `fetch_counterfact.py` | `data/counterfact.json` (local) | CounterFact | Downloads the CounterFact records the trio below consume |
| `run_cert_counterfact_gpt2xl.py` | `cert_counterfact_gpt2xl*.json*` | GPT-2-XL, CounterFact, GPU | Phase A: certificate features per CounterFact record |
| `run_editors_counterfact.py` | `editors_counterfact_gpt2xl.jsonl` | GPT-2-XL, EasyEdit, CounterFact, GPU | Phase B: run FT/ROME/GRACE editors on the same records |
| `analyze_cert_vs_editors.py` | `cert_vs_editors_analysis.json` | CPU | Phase C: pre-edit difficulty predicts editor paraphrase/neighborhood outcomes (exploratory) |

### Producers

See [`scripts/README.md`](scripts/README.md) for reproducibility notes on
producers that require external data.

| Script | Output (`results/`) | Requirements | Finding |
| --- | --- | --- | --- |
| `run_hlm5_capacity_search.py` | `hlm5_capacity_search_report.json`, `capacity_search/` | CPU/GPU | Slot-memory capacity search |
| `run_train_key_value.py` | `capacity_search/random_p*.json` | CPU/GPU | Capacity-search trainer invoked by the search above |
| `run_hlm5_scale_suite.py` | `hlm5_scale_suite_report.json` | CPU/GPU | Scale suite of the key-value memory |
| `run_lm_kb_inject.py` | `lm_kb_inject*.json` | CPU/GPU | HLM5 as an editable, auditable knowledge base in a trained LM |
| `run_incontext_mqar.py` | `incontext_mqar.json` | CPU/GPU | In-context associative recall (MQAR) |
| `run_edit_receipt_demo.py` | `edit_receipts.json` | CPU/GPU | Replay-verifiable edit receipts |
| `run_fineweb_kb_inject.py` | `g2c_rare.json` (+ G2/G3 gate JSONs) | FineWeb shards, GPU | FineWeb-trunk fact injection; source of the 136M/1B gate JSONs |
| `run_hybrid_energy_ops.py` | `hybrid_energy_ops.json` | hybrid, GPU | Energy-language operators on the co-trained memory |

### Reproduce and figures

| Script | Output | Requirements | Finding |
| --- | --- | --- | --- |
| `verify_artifacts.py` | (assertions) | CPU | Loads every cited JSON and asserts the paper's load-bearing numbers |
| `make_figures.py` | `paper/figures/*.pdf` | CPU | Regenerates the data figures from `results/` |
| `make_schematics.py` | `paper/figures/fig-arch-forward.pdf`, `fig1-pipeline-a-b.pdf` | CPU | Regenerates the two hand-made schematic figures |

## Determinism

The paper reports single-seed studies. Bootstrap intervals over facts describe sampling variation within a study. They cannot estimate variation across runs. For shared controls, use the eight descriptive counts in Tables 4 and 12. The legacy intervals repeat the same eight-prompt result across facts.

## Honest status (read before citing)

Adapted from [`results/RESULTS.md`](results/RESULTS.md); no inflation.

- **Readout study.** Synthesis recovered the first 40 tested unreachable targets. The separate 17-fact study recovered two of four direct failures.
- **Scope.** The 1B gate did not fire on any of the 51 paraphrases in the 17-fact test. Agreement on calibration prompts does not establish accuracy on fresh questions.
- **Confirmed, small:** the certificate-predicts-editors correlations on CounterFact
  (paraphrase: required strength L for ROME/MEMIT, dose margin for FT; neighbor
  margins: ROME/MEMIT) — registered and confirmed on 600 untouched records, with
  small effects (|ρ| 0.11–0.18): a real signal, not a practical pre-edit screen.
  It does not predict rewrite failure, and the earlier GRACE neighborhood
  correlation is withdrawn: it tracked the unedited model's neighborhood score.
- **Measured strict failure:** the frozen-public-3B adapter test is
  implementation-valid but misses its all-direct-target bar by one BF16 tie
  (1,027/1,028); its full faithful path is 11/11 with zero off-support gates and
  exact neutral locality. This closes the adapter subtest, not 3B co-training or
  no-tax.
- **Planned, not measured:** the robust certificate's drift and
  finite-precision calibration (ε_h, ε_r), and the full public-benchmark sweep
  (CounterFact/zsRE/MQuAKE × MEMIT/MEND/SERAC). The paper's Limitations section
  states each as a named
  falsification experiment (E1–E8). Full head-to-head evaluation against MEMIT,
  MEND, and SERAC on standard benchmarks remains open.

## Reproduce the figures

Run the following commands at the repository root to verify the archived measurements and regenerate the original figures with the corrected labels.

```bash
python scripts/verify_artifacts.py
python scripts/make_figures.py
python scripts/make_schematics.py
python paper/build.py --skip-docx
```

The [versioned files](paper/v1.2.0/) include the [complete set of figures](paper/v1.2.0/hlm5-v1.2.0-figures.zip) and a [standalone script for the seven corrected charts](paper/v1.2.0/hlm5-v1.2.0-revised-charts.zip). For Figures 12–16, extract the sequential supplement and run `python plot.py` inside it. The script uses NumPy and Matplotlib. No model weights are needed for plotting. To verify the downloadable files, run `shasum -a 256 -c SHA256SUMS` inside `paper/v1.2.0/`.

## Citing

```bibtex
@misc{dima2026certified,
  title   = {Certified Knowledge Editing: Closed-Form Reachability Guarantees
             for Additive Edits to a Frozen Language Model},
  author  = {Dima, Marius},
  year    = {2026},
  doi     = {10.5281/zenodo.25190346},
  note    = {Preprint, version 1.2.0}
}
```

See [CITATION.cff](CITATION.cff) for the preferred citation.

## License

Business Source License 1.1 (BSL 1.1), © 2026 Qriton Technologies S.R.L. Use for
academic research, education, personal projects, internal evaluation, and
publishing research results is expressly permitted; commercial use is not.
The license converts to Apache-2.0 on **2030-01-01**. See [`LICENSE`](LICENSE);
for commercial use contact license@qriton.com.
