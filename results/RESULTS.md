# Sequential study in paper version 1.2.0

The [paper](../paper/hlm5-paper.pdf) reports 1,000 sequential requests on the Qriton HLM5 1B and 3B models in FP32. The [aggregate tables and plotting script](../paper/v1.2.0/hlm5-sequential-supplement.zip) accompany Section 8.10 and Appendix E. The Qriton 3B study is separate from the earlier BF16 portability test below.

# E7 frozen-public-3B portability — valid scientific FAIL

Date: 2026-08-10 · Trunk: pinned
`HuggingFaceTB/SmolLM3-3B-Base` revision
`d78a42f79198603e614095753484a04c10c2b940` · Protocol:
`docs/e7-3b-portability-protocol-2026-08-10.md` · Result:
`e7_3b_result.json` · Verdict: `e7_3b_verdict.json`.

This was a frozen-adapter portability test, not 3B training and not attention
replacement. All implementation bars passed: exact model/source/sample hashes,
3,075,098,624 frozen BF16 parameters, tied bias-free head, 60 keys × 1,200
targets, scalar/vector agreement, float64 certificate evidence, ordinary BF16
head checks, and 80 gate/locality rows with actual tensor hashes.

| Registered measurement | Result |
| --- | ---: |
| Mean reachable fraction over 60 keys | 0.85965 (population SD 0.00896) |
| Original-key direct certificates admitted | 1,028 / 1,200 |
| Direct certificates surviving ordinary BF16 | 1,027 / 1,028 |
| Faithful facts admitted / refused | 11 / 7 |
| Admitted exact-key full-memory successes | 11 / 11 |
| False gates: refused exact + paraphrase + neutral | 0 / 69 |
| Neutral bit-identical logits | 8 / 8 |

The sole direct miss was target id 922 (`" about"`). Its float64 certificate had
margin +2.258567 at beta 217.078, but the ordinary BF16 head produced a
zero-margin tie and selected id 220 (`" "`). Therefore the preregistered all-target
bar fails: `FAIL_3B_PORTABILITY`, with zero validity failures. The constructive
reading is narrow: the adapter, routing, full faithful path, and exact off-support
identity transferred; the unqualified float64 point certificate did not transfer
perfectly across the BF16 deployment boundary. The next bounded problem is a
finite-precision-aware admission bound or dose, preregistered before rerun. The
3B co-training/no-tax question remains unmeasured.

# Path B — head-to-head results

## Hardened study (v2) — paper-grade controlled comparison

Date: 2026-06-30 · Script: `scripts/run_gpt2_table1_v2.py` · Artifact:
`results/gpt2_table1_v2.json`. GPT-2 124M, 24 single-token
counterfactual facts, 3 paraphrases each (72 trials), controls = the other facts'
prompts. 95% bootstrap CIs over facts; McNemar exact paired test.

| Method | Efficacy | Generalization (95% CI) | Locality (95% CI) |
| --- | ---: | ---: | ---: |
| HLM5 (additive gated read) | 1.000 | 0.556 [0.40, 0.71] | 0.949 [0.93, 0.97] |
| Static logit-bias (same gate) | 1.000 | 0.347 [0.22, 0.49] | 0.980 [0.97, 0.99] |
| ROME (EasyEdit reference, `run_rome_easyedit.py`)* | 1.000 | 0.972 | 0.771 |
| ROME (our re-impl, `run_rome_gpt2.py`) | 1.000 | 0.815 | 0.854 |
| FT-full (fine-tune) | 1.000 | 0.889 [0.81, 0.96] | 0.118 [0.08, 0.16] |
| FT-L (last-block, constrained) | 1.000 | 0.847 [0.76, 0.93] | 0.752 [0.70, 0.80] |
| RAG (oracle in context) | 0.667 | 0.375 [0.24, 0.53] | 0.531 [0.49, 0.56] |

On the 24 GPT-2 facts, the additive read and the static bias used the
same gate. Of 72 paraphrase trials, 15 were matches only for HLM5 and
none only for the bias (paired McNemar p = 0.00006). The full and
last-block fine-tuning runs matched more paraphrases and preserved fewer
control predictions. The separate ROME point estimates used 12 facts for
EasyEdit and 18 for the alternative implementation.

### On-trunk replication (frozen HLM5 1B, `run_1b_table_row.py` -> `hlm5_1b_table_row.json`)

| Method (1B trunk, 17 facts) | Efficacy | Generalization | Locality |
| --- | ---: | ---: | ---: |
| HLM5 (additive gated read) | 0.765 [0.53,0.94] | 0.353 [0.20,0.53] | 0.955 [0.92,0.98] |
| Static logit-bias (same gate) | 1.000 | 0.333 [0.18,0.49] | 0.993 [0.98,1.00] |
| RAG (oracle) | 0.294 | 0.176 | 0.640 |

**The GPT-2 advantage does NOT replicate on the 1B trunk** (McNemar HLM5 vs
logit-bias 4 vs 3, p=1.0). Instead the additive read respects the reachability
frontier (efficacy 0.765 -- ~24% of targets unflippable by the unit-embedding
read, consistent with Cor 1 / the rare-token story), while the logit-bias bypasses
it (efficacy 1.000). Honest reading: the additive-read-vs-logit-bias advantage is
established on GPT-2 but OPEN on the 1B trunk; the harness HLM5 is simplified
(single slot, no whitening). Next: whitened/multi-slot full-pipeline on 1B, more
facts, EasyEdit ROME/MEMIT.

### Faithful pipeline on 1B (`run_1b_faithful.py` -> `hlm5_1b_faithful.json`)

The frozen 1B trunk uses 17 facts in one memory with ZCA whitening,
degree 5, temperature 0.10 and a gate threshold of 0.95. The HLM5 rows below
come from hlm5_1b_faithful_certdosed.json. The two comparisons come from
hlm5_1b_faithful.json.

| Method | Exact targets | Paraphrase match rate | Control preservation |
| --- | ---: | ---: | --- |
| HLM5, common strength | 9/17 | 0.020 | 8/8 full logit vectors |
| HLM5, certified strengths | 13/17 | 0.020 | 8/8 full logit vectors |
| HLM5, certified strengths and synthesis | 15/17 | 0.020 | 8/8 full logit vectors |
| Static logit bias, same gate | 17/17 | 0.020 | 8/8 top predictions |
| Retrieval with the fact in context | 5/17 | 0.176 | 0.507 mean top prediction agreement |

**Correction in v1.2.0.** Each HLM5 configuration was tested on eight
distinct controls that contributed to whitening. The archived analysis
repeated a single aggregate value across the 17 facts. The static bias
comparison also reused the same eight controls and recorded only the top
prediction. Disregard the resulting zero-width locality intervals in the
archived JSON files. Retrieval varied the prepended fact and reports a
mean over those contexts.

The gate stayed closed on all 51 paraphrases. HLM5 and the static bias
each matched the target once there. No edit was responsible for that
match. Generalization to fresh prompts requires a separate evaluation.

*Reference EasyEdit ROME runs on this box after bypassing its multimodal import
chain (neutralize torchaudio, stub LLM-API clients zhipuai/dashscope/vllm/anthropic/
rouge, comment out the multimodal trainer imports in the local clone's
`easyeditor/trainer/__init__.py`); gpt2-xl ROME hparams use mom2_adjustment=False so
no covariance download is needed. Run on a 12-fact capital subset (ROME needs the
subject in the prompt). Reference (0.972/0.771) and our re-impl (0.815/0.854) agree
on the profile: high generalization, moderate locality, gradient-based weight edit
-- vs HLM5's high locality (0.949), zero gradients.

**MEMIT/MEND/SERAC/GRACE** still NOT run here: MEMIT imports like ROME (should run
with the same bypass); MEND/SERAC need a one-time editor-training step first. The
full CounterFact/zsRE reference sweep is the Linux/Leonardo job
(`EASYEDIT_LINUX_JOB.md`). FT-full and FT-L are the additional weight-editing
baselines already run here.

Caveats: GPT-2 124M (not the 1B trunk), single-token targets, controlled facts
(not CounterFact/zsRE), one configuration of the gate. Strong and significant as a
controlled study; the next steps below scale it.

---

## First run (v1, superseded by v2)

Date: 2026-06-30 · Script: `scripts/run_gpt2_table1.py` · Artifact:
`results/gpt2_table1.json`

Model: pretrained GPT-2 (124M). 6 single-token counterfactual facts; 3 paraphrases
each (generalization); 8 unrelated control prompts (locality). Single seed.
Gate: cosine threshold 0.40, kernel degree 5, background-mean centring.

| Method | Efficacy | Generalization | Locality |
| --- | ---: | ---: | ---: |
| HLM5 (additive gated read) | 1.000 | 0.667 | 0.979 |
| Static logit-bias (same gate) | 1.000 | 0.389 | 0.979 |
| SFT (fine-tune, 30 steps) | 1.000 | 0.944 | 0.167 |
| RAG (oracle fact in context) | 1.000 | 0.389 | 0.312 |

## Reading

- **HLM5 vs static logit-bias** is the decisive control (reviewer question: "is it
  more than a key-conditioned logit bias?"). At equal efficacy and locality, HLM5
  generalizes to paraphrases **1.7x** better (0.667 vs 0.389). Preliminary but
  suggestive that the additive pre-head read carries information a pure target-logit
  bump does not.
- **SFT** maximizes generalization (0.944) but collapses locality (0.167) — the
  classic specificity cost of weight editing.
- **RAG** prepends the fact to every prompt, so it both under-generalizes (0.389)
  and leaks into controls (locality 0.312) in this naive oracle form.

## Caveats (do not over-read)

Single seed; only 6 facts (18 paraphrase trials); GPT-2 124M, not the 1B trunk;
single-token targets; gate hyperparameters set heuristically; this is a controlled
study, not CounterFact/zsRE; ROME/MEMIT/MEND/SERAC via EasyEdit are not yet
included. Treat the HLM5-vs-logit-bias gap as a promising signal to harden, not a
final number.

## Next to harden into Table 1

1. Scale to 50-100 facts + 5 seeds; report mean +/- std and a paired test on the
   HLM5-vs-bias generalization gap.
2. Add ROME/MEMIT/MEND/SERAC via EasyEdit on the same facts.
3. Swap GPT-2 for CounterFact/zsRE splits with their paraphrase/neighborhood sets.
4. Repeat on the 1B trunk for the on-trunk row.

## Gate ROC / collision (`run_1b_gate_roc.py` -> `gate_roc.json`)

The separate gate test used 12 exact keys, 24 paraphrases, 36 questions
about other relations, 24 typos and eight generic calibration prompts.
The archived field random_heldout refers to those eight prompts used in
whitening. At each of the seven tested thresholds (0.05, 0.10, 0.20,
0.40, 0.60, 0.80 and 0.95), the gate opened on 12/12 keys and 0/92
other prompts. The archived score summary rounds to four decimals.
A printed zero can represent a positive score. The result covers the
tested prompts at their final position and the seven measured settings.

## Sequential-edit stream (`run_seq_edit_stream.py` -> `seq_edit_stream.json`)

create K -> edit 10% -> forget 10% -> re-add, K=64..1024. RELIABLE signal: flat
latency ~2.3 ms/query, ~0.2 ms/inject up to 1024 slots. NOT paper-grade: create_flip
~0.12-0.25 and edit_ok/readd_ok=0.0 are CONFOUNDED (8 cycled targets mostly not
head-reachable at synthetic-entity hiddens) + a real softmax read-dilution effect at
large K (own-slot weight drops e.g. 0.997@K64 -> 0.956@K1024). Needs a controlled
reachable-target-per-fact redesign before the efficacy numbers can be reported.

## Figure corrections for the 1B experiments

Figure 4 uses the archived interval for token 2333 and the recorded
competitor coefficients for token 267. Figure 6 uses the per-target
observations for 941 reachable targets. The difference of the two median
margins is 17.31 logits. The median paired difference is 17.29 logits.

Figure 10 shows 9, 13 and 15 successes on the same 17 facts. After the
direct edit, facts 2, 5, 9 and 16 remained unsuccessful. Synthesis then
recovered facts 5 and 16. The separate 40-target readout test uses
different examples and a different evaluation protocol.
