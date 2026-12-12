<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/wordmark-dark.png 3x">
    <img src="docs/assets/readme/wordmark-light.png" width="212" alt="RSPrune">
  </picture>
</h1>

<p align="center">
  <picture>
    <source media="(max-width: 540px) and (prefers-color-scheme: dark)" srcset="docs/assets/readme/paper-title-compact-dark.png 3x">
    <source media="(max-width: 540px)" srcset="docs/assets/readme/paper-title-compact-light.png 3x">
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/paper-title-dark.png 3x">
    <source srcset="docs/assets/readme/paper-title-light.png 3x">
    <img src="docs/assets/readme/paper-title-light.png" alt="Removal-Sensitivity-Guided Visual Token Pruning for Ultra-High-Resolution Remote Sensing MLLMs">
  </picture>
</p>

<p align="center">
  Sihang Zhao<sup>1,*</sup> · Chengjie Jiang<sup>2,*</sup> · Jing Li<sup>1,*,†</sup> ·
  Yunqi Zhou<sup>3</sup> · Jiafeng Yan<sup>4</sup> · Jonathan Li<sup>1,5,†</sup>
</p>

<p align="center">
  <img src="docs/assets/affiliations/east-china-normal.png" height="26" align="absmiddle" alt="">&nbsp;<sup>1</sup>&nbsp;East China Normal University ·
  <img src="docs/assets/affiliations/tsinghua.png" height="26" align="absmiddle" alt="">&nbsp;<sup>2</sup>&nbsp;Tsinghua&nbsp;University
</p>

<p align="center">
  <img src="docs/assets/affiliations/zhejiang.png" height="26" align="absmiddle" alt="">&nbsp;<sup>3</sup>&nbsp;Zhejiang&nbsp;University ·
  <img src="docs/assets/affiliations/central-university-of-finance-and-economics.png" height="26" align="absmiddle" alt="">&nbsp;<sup>4</sup>&nbsp;Central University of Finance and Economics
</p>

<p align="center">
  <img src="docs/assets/affiliations/waterloo.png" height="26" align="absmiddle" alt="">&nbsp;<sup>5</sup>&nbsp;University of Waterloo
</p>

<p align="center">
  <sub><em>* Equal contribution · † Corresponding author</em></sub>
</p>

<p align="center">
  <a href="https://sihang-ok.github.io/RSPrune/"><img src="docs/assets/mark.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Project Page</a>
  &emsp;&emsp;
  <a href="https://github.com/sihang-ok/RSPrune"><img src="docs/assets/readme/github.png" width="16" height="16" align="absmiddle" alt="">&nbsp;GitHub</a>
  &emsp;&emsp;
  <a href="https://arxiv.org/abs/2612.06109"><img src="docs/assets/readme/arxiv.png" width="16" height="16" align="absmiddle" alt="">&nbsp;arXiv</a>
</p>

## Abstract

Processing ultra-high-resolution remote sensing images with multimodal large language models incurs substantial computational overhead due to long visual token sequences. Existing pruning methods typically discard visual tokens after encoding to reduce the cost of downstream reasoning. For ultra-high-resolution inputs, the full prefilling stage remains time-consuming. Pruning at an intermediate encoder layer could reduce this cost. However, removing visual tokens at this stage may disrupt subsequent feature interactions. To investigate this challenge, we conduct a layer-wise group-removal analysis and uncover three key observations. (1) Text–vision relevance alone can overlook visual groups whose removal substantially affects subsequent feature encoding. (2) These removal-sensitive groups often correspond to important task-relevant visual regions. (3) Their relative removal sensitivity exhibits strong consistency across layers. Motivated by these observations, we propose **RSPrune**, a training-free, **R**emoval-**S**ensitivity-guided visual token pruning method that performs a single pruning operation at an intermediate ViT layer. Specifically, it simulates group removal to estimate query-conditioned removal sensitivity, which then guides token selection. We further formulate fixed-budget selection as a spatially constrained evidence coverage problem, jointly preserving semantic relevance and removal-sensitive contextual information. Compared with unpruned Qwen3-VL-8B, RSPrune improves average accuracy across three datasets from 41.6% to 47.1%. On XLRS-Bench, RSPrune prunes 80% of visual tokens, achieving a 6.43× inference speedup and reducing FLOPs by 55.8% relative to the same baseline.

## Overview

<p align="center">
  <a href="docs/assets/motivation.webp"><img src="docs/assets/motivation.webp" width="920" alt="Motivation for pruning inside the vision encoder. Existing pipelines prune after encoding, while RSPrune retains selected groups within the encoder."></a><br>
  <em>Figure 1. Motivation for pruning visual tokens within the vision encoder.</em>
</p>

RSPrune is a training-free method for visual question answering on ultra-high-resolution remote sensing images. It uses text–vision similarity to select question-relevant queries, scores visual groups by how their simulated removal changes attention readouts, and retains a fixed budget of groups with Spatial Evidence Coverage (SEC). In the default setup, block 18 runs on the full visual sequence and the later blocks process the groups retained after block 18.

This repository includes CUDA inference and evaluation for RSPrune and the unpruned dense Qwen3-VL baseline.


### Method workflow

<p align="center">
  <a href="docs/assets/method.webp"><img src="docs/assets/method.webp" width="920" alt="RSPrune workflow showing semantic relevance, query-conditioned removal sensitivity, and spatial evidence coverage."></a>
</p>

## Qualitative example

<p align="center">
  <a href="docs/assets/qualitative/showcase0.gif"><img src="docs/assets/qualitative/showcase0.gif" width="920" alt="RSPrune factory-counting example at 90% pruning, showing the original image, retained visual tokens, LLM attention, and prediction."></a><br>
  <em>Factory counting at 90% pruning: original image, retained visual tokens, LLM attention, and prediction.</em><br>
  <a href="https://sihang-ok.github.io/RSPrune/#qualitative">More qualitative examples</a>
</p>

## Installation

Use Linux, Python 3.11, and an NVIDIA GPU. The commands below use the CUDA 12.6 PyTorch wheels from the recorded experimental setup.

```bash
git clone https://github.com/sihang-ok/RSPrune.git
cd RSPrune
python -m pip install torch==2.14.1 torchvision==0.29.1 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r environment/requirements.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

RSPrune uses CUDA and Triton for visual token selection. The experimental setup is recorded in [environment/versions.json](environment/versions.json).

## Demo

Use the [Qwen3-VL-8B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) by model ID or supply a local checkpoint directory. Use a local image for the example.

```bash
python examples/inference.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --image /path/to/scene.jpg \
  --question "What is located north of the lake?"
```

The script prints the answer and the retained token count. For multiple-choice questions, pass the question and choices as `--prompt` and the raw question as `--question`.

## Evaluation

Download the benchmarks separately and point `--data` to the local files.

| Benchmark | `--dataset` | Expected input |
| --- | --- | --- |
| [XLRS-Bench](https://xlrs-bench.github.io/home_page.html) | `xlrs` | Local Hugging Face dataset directory or compatible annotations for the 13 evaluated tasks. |
| [LRS-VQA](https://huggingface.co/datasets/ll-13/LRS-VQA) | `lrs` | `LRS_VQA_merged.jsonl` or its dataset directory. Preserve the image paths or set `--image-root`. |
| [MME-RealWorld](https://github.com/MME-Benchmarks/MME-RealWorld) | `mme-rs` | Local dataset release. The adapter evaluates the remote sensing Position, Color, and Count tasks. |

For LRS-VQA, install English WordNet with `python -m nltk.downloader wordnet` before running evaluation. You can set `NLTK_DATA` to use an existing installation.

```bash
python evaluate.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --data /path/to/XLRS-Bench --dataset xlrs \
  --limit 1 --output-dir outputs/xlrs_l17_p80
```

Remove `--limit 1` for a full run. Use `--method base` for the unpruned baseline and `--offline` for downloaded checkpoints. By default, RSPrune scores visual groups at block 17, prunes 80% after block 18, uses BF16, and generates up to 32 tokens. See [configs/](configs/) for benchmark settings and [scripts/evaluate_benchmarks.sh](scripts/evaluate_benchmarks.sh) for sequential evaluation. Each run writes `config.json`, `results.jsonl`, and `summary.json` under its output directory.

Run `python -m rsprune.reporting --help` for options to aggregate completed benchmark runs. For LRS-VQA, choose `--lrs-metric oa` for overall accuracy or `--lrs-metric aa` for the category-averaged score. Run the evaluation and reporting unit tests with `python -m unittest discover -s tests`.

## Citation

```bibtex
@misc{zhao2026rspruneremovalsensitivityguidedvisualtoken,
  title = {{RSPrune}: Removal-Sensitivity-Guided Visual Token Pruning for
           Ultra-High-Resolution Remote Sensing {MLLMs}},
  author = {Sihang Zhao and Chengjie Jiang and Jing Li and Yunqi Zhou
            and Jiafeng Yan and Jonathan Li},
  year = {2026},
  eprint = {2612.06109},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.06109}
}
```
