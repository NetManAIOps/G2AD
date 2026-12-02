<p align="center">
  <img src="assets/g2ad_icon.png" alt="G2AD Icon" width="104" />
</p>

<h1 align="center">G2AD: Teaching Vision-Language Models to Glance-then-Gaze for Time Series Anomaly Detection</h1>

<p align="center">
  <b>Accepted at AAAI 2027</b>
</p>

<p align="center">
  Longlong Xu, Linzhi Wang, Zijie Chen, Zhe Xie, Zhirui Zhang, Dan Pei<sup>*</sup><br/>
  Tsinghua University<br/>
  <sub><sup>*</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="docs/G2AD_Appendix.pdf"><b>Appendix (PDF)</b></a> &nbsp;|&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;|&nbsp;
  <a href="#two-stage-training"><b>Training</b></a> &nbsp;|&nbsp;
  <a href="#citation"><b>Citation</b></a>
</p>

---

Official implementation, synthetic data engine, and appendix for the AAAI 2027 paper ***"Teaching Vision-Language Models to Glance-then-Gaze for Time Series Anomaly Detection"***.

**G2AD** (**G**lance-then-**G**aze for **A**nomaly **D**etection) addresses the fixed-view bottleneck in time series anomaly detection through adaptive visual inspection. It first performs a global *Glance* over the full series to propose suspicious regions, and then applies multi-candidate *Gaze* to concurrently request high-resolution local plots and iteratively refine each candidate.

<p align="center">
  <img src="assets/overview.png" alt="G2AD Glance-then-Gaze Inference Pipeline" width="92%" />
  <br/>
  <em>Overview of the G2AD inference process: a global Glance proposes suspicious candidate regions, and Gaze concurrently inspects all candidates in an iterative mechanism.</em>
</p>

## Appendix

The complete appendix referenced by the AAAI 2027 paper is available in [`docs/G2AD_Appendix.pdf`](docs/G2AD_Appendix.pdf) and includes:

- **Appendix A**: Details of Glance-then-Gaze Inference (`inspect` execution and Algorithm S1)
- **Appendix B**: Details of G2AD Training (SFT and GRPO objectives and corpora)
- **Appendix C**: Details of Synthetic Data Engine (base series, anomaly patterns, rendering, and trajectories)
- **Appendix D**: Experimental Details (datasets, metrics, training and inference configurations, and prompts)
- **Appendix E**: Additional Experimental Results (RQ1 extended metrics/datasets/stability, RQ2 ablations, RQ3 inference efficiency and rerendering cost, RQ4 parameter sensitivity and InternVL3.5-8B transfer, and Stage-2 GRPO reward curve)
- **Appendix F**: Analysis of Failure Cases
- **Appendix G**: Multivariate Extension
- **Appendix H**: Limitation and Future Work

## Repository layout

This repository contains the runnable components of G2AD: synthetic data construction, both training stages, candidate-bound `inspect`, reward functions, strict terminal parsing, and Standard-F1/Range-F1 evaluation, together with generated examples and the appendix.

```text
README.md
assets/
  g2ad_icon.png               G2AD project icon
  overview.png                Main framework overview figure (Figure 2)
docs/
  G2AD_Appendix.pdf           Complete appendix
code/
  configs/                    Stage-1 SFT, Stage-2 warm-up, and GRPO settings
  g2ad/                       Data, rendering, tool, reward, and metric modules
  prompts/                    Task and univariate/multivariate tool schemas
  scripts/                    Example generation, training, demo, and evaluation
data/
  examples/                   Small examples for every training phase
  anomaly_patterns/           Pattern definitions and vector illustrations
  dataset_statistics.tex      Evaluation-dataset statistics
environment/                  CPU and multimodal-training dependencies
```

## Quick start

Python 3.11 is recommended. The CPU path does not download a model.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r environment/requirements.txt
python code/scripts/generate_examples.py
python code/scripts/preflight.py
python code/scripts/run_demo.py --output demo_output
python code/scripts/plot_patterns.py
```

The demo rerenders a candidate-specific local view from numerical values, parses a terminal continuation, and evaluates it. Global and local charts use inclusive original integer coordinates; local views are rerendered rather than cropped from the global image.

`code/prompts/task_template.txt` preserves the shared task with its `<ts><ts/>` carrier. The vision trajectory builder replaces that carrier with the global image and a note that its horizontal axis uses original indices.

## Two-stage training

### Stage 1: Global Glance SFT

Stage 1 maps one global line chart to a structured anomaly list. The full experiment uses 20,000 synthetic records, 200 optimizer steps, global batch size 64, and learning rate `1e-5`. The collator masks the instruction, image, and chat prefix so that only the current assistant continuation contributes to the loss.

### Stage 2: active inspection learning

Stage 2 has two phases.

1. **Warm-up SFT.** Each record is a trajectory prefix whose target is either the next assistant continuation containing all same-round candidate-bound `inspect` calls, or a terminal answer. Earlier assistant turns, tool responses, and returned images stay visible but are loss-masked. The full corpus has 20,000 targets: 7,870 next-`inspect` and 12,130 terminal continuations, with 20,000 global and 55,826 local image references. Training runs for 50 steps with global batch size 512, maximum sequence length 12,288, and warm-up ratio 0.05 (three scheduler warm-up steps).
2. **Group-relative optimization.** Each of 10,000 records supplies only the initial task, one global image, private numerical tool state, and a hidden structured label. Rollouts construct their own trajectories. Nine reward terms cover reasoning structure, terminal format, anomaly count, position, Range-F1, Standard-F1, pattern, amplitude, and accepted-inspection count.

The online environment never receives labels. A successful `inspect(anomaly,start,end)` response includes the stable candidate ID, requested and executed inclusive bounds, local value range, and a newly rendered image. Invalid requests are recoverable and do not consume an accepted inspection. The limit of three applies independently to each candidate; there is no fixed trajectory-level tool-loop limit. One continuation contains tool calls or a terminal answer, never both.

## Training commands

Install a GPU stack appropriate for the host, then install the multimodal dependencies:

```bash
python -m pip install -r environment/requirements-training.txt
```

Calling an entry point without `--run` validates its configuration and dataset:

```bash
python code/scripts/train_stage1.py
python code/scripts/train_stage2_warmup.py
python code/scripts/train_stage2_grpo.py
```

Eight-process launches are:

```bash
accelerate launch --num_processes 8 code/scripts/train_stage1.py --run
accelerate launch --num_processes 8 code/scripts/train_stage2_warmup.py --run
accelerate launch --num_processes 8 code/scripts/train_stage2_grpo.py --run
```

Stage-2 warm-up reads the Stage-1 checkpoint, and GRPO reads the warm-up checkpoint. The bundled JSONL files are intentionally small. `code/scripts/build_training_data.py` streams the same schemas at full scale; commands and field boundaries are in [`data/README.md`](data/README.md).

## Terminal output and evaluation

A single canonical guide is stored in `code/prompts/output_format.txt`. For untrained-model baselines, the guide is appended verbatim to the end of the original user task; the system prompt and every other inference setting remain unchanged. The helper below performs only that append operation:

```python
from g2ad.prompting import append_output_format_guide

guided_user_prompt = append_output_format_guide(original_user_prompt)
```

The trajectory builders use the same file, avoiding a second embedded version of the contract.

A terminal continuation may use one `<think>...</think>` block followed by exactly one answer block. The scored content is:

```text
<answer>
[(start, end, "pattern", amplitude), ...]
</answer>
```

The empty prediction is `<answer>[]</answer>`. Bounds are inclusive original indices, intervals are sorted, patterns are non-empty strings, and amplitudes are finite non-negative magnitudes in the original value scale. Any strict-format violation fails closed to an empty prediction.

`code/scripts/evaluate.py` accepts JSONL rows containing `sample_id`, `completion`, `truth`, and `sequence_length`:

```bash
python code/scripts/evaluate.py predictions.jsonl
```

Standard-F1 is point-wise. Range-F1 merges adjacent ranges, uses flat-overlap precision, and uses existence-reward recall. Raw and Oracle Standard-F1/Range-F1 are computed independently for every complete source series, then macro-averaged. Oracle thresholds are selected independently for the two metrics from the distinct predicted amplitudes plus the empty-prediction threshold.

## Multivariate extension

`code/g2ad/multivariate.py` keeps the same candidate and terminal schemas while changing only the visual evidence. It draws one aligned 4:1 panel per channel with a shared original-index x-axis and independent vertical scales. Channel-selective Gaze may request a synchronized subset, but channel IDs do not enter candidate consistency or the final answer. A five-channel generated example is included in `data/examples/multivariate_example.jsonl`.

## Scope

This repository provides core method code, generated examples, dependency specifications, and the appendix. Full model training requires access to the named backbone (`Qwen3.5-9B`) and an eight-GPU environment. Evaluation benchmark files remain under their original distribution terms and are not redistributed.

## Citation

If you find G2AD useful in your research, please consider citing our paper:

```bibtex
@inproceedings{xu2027g2ad,
  title={Teaching Vision-Language Models to Glance-then-Gaze for Time Series Anomaly Detection},
  author={Xu, Longlong and Wang, Linzhi and Chen, Zijie and Xie, Zhe and Zhang, Zhirui and Pei, Dan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
