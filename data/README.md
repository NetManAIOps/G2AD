# Data included in this package

Only generated examples are included. They exercise the same schemas as the full training corpora without redistributing benchmark data or making the repository unnecessarily large.

## Training views

| File | Role | Bundled rows | Full experiment rows |
|---|---|---:|---:|
| `examples/stage1_train.jsonl` | Global chart to terminal anomaly answer | 6 | 20,000 |
| `examples/stage2_warmup_train.jsonl` | Trajectory prefix to the next same-round `inspect` continuation or terminal answer | 15 | 20,000 |
| `examples/stage2_grpo_train.jsonl` | Initial chart prompt for on-policy rollouts | 6 | 10,000 |
| `examples/evaluation.jsonl` | Synthetic inference/evaluation examples | 6 | -- |

Stage-1 and warm-up rows contain `messages`, ordered `images`, an `image_manifest`, retained source factors/numerical values, and the current assistant `target`. Each local manifest entry records its candidate ID and requested/executed inclusive bounds. The source fields are never inserted into the chat template. The training collator masks every prompt, image, previous assistant turn, and tool response token; only `target` contributes to the loss.

GRPO rows contain an initial `prompt` plus one global chart. `solution` is read only by reward functions, while `private_values` is read only by the online `inspect` environment. Neither field is inserted into the model prompt. `multivariate_example.jsonl` separately demonstrates aligned-channel rendering and channel-selective inspection.

Regenerate all JSONL and PNG examples with:

```bash
python code/scripts/generate_examples.py
```

## Synthetic data engine

`code/g2ad/data_engine.py` first samples a signal category, value range, trend, seasonality, and low/noisy setting. Lengths are primarily sampled from 288, 400, 1,152, and 4,320 points, with remaining lengths drawn between 288 and 4,320; sampling intervals come from 60, 300, 345, 600, 864, 1,200, and 3,600 seconds. Hourly or daily periodicity is used only when the requested duration shows more than two cycles. The completed normal signal is clipped to its sampled value range.

The engine then injects zero to five non-overlapping intervals with at most four pattern types. Pattern weights and duration bounds are listed in `anomaly_patterns/README.md`. Periodic breaks require a low-noise periodic base; frequency breaks change only local frequency while retaining the center, seasonal amplitude, and exact noise samples. Numerical values, construction factors, and labels remain distinct fields.

`code/g2ad/trajectory.py` converts the resulting numerical records into four data products:

1. a global-chart terminal continuation for Stage 1;
2. continuation-level trajectory prefixes for Stage-2 warm-up SFT;
3. label-private initial prompts for Stage-2 GRPO;
4. evaluation rows with reference intervals kept outside the prompt.

The scalable builder writes one selected schema at a time and streams rows to disk:

```bash
python code/scripts/build_training_data.py --stage stage1 --count 20000 --output generated/stage1
python code/scripts/build_training_data.py --stage warmup --count 20000 --output generated/warmup
python code/scripts/build_training_data.py --stage grpo --count 10000 --output generated/grpo
```

At 20,000 warm-up rows, the default fraction yields 7,870 next-`inspect` continuations and 12,130 terminal continuations. Candidate depth is sampled as easy/medium/hard with probabilities 0.70/0.22/0.08 and one/two/three accepted local views. A 0.05 false-candidate probability supplies explicit drop examples. Every unresolved candidate at the same depth is serialized in one assistant continuation, and each row retains only the prefix required to predict its current target.

The ten active anomaly types and vector examples are documented in [`anomaly_patterns/README.md`](anomaly_patterns/README.md).

## Evaluation datasets

The paper evaluates zero-shot on processed AIOps, SMAP, WSD, and Yahoo test splits. Those benchmark files remain under their original distribution terms and are not included here.
