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
  <sub>
    Sihang Zhao<sup>1,*</sup> · Chengjie Jiang<sup>2,*</sup> · Jing Li<sup>1,*</sup> ·
    Yunqi Zhou<sup>3</sup> · Jiafeng Yan<sup>4</sup> · Jonathan Li<sup>1,5,†</sup>
  </sub>
</p>

<p align="center">
  <sub>
    <img src="docs/assets/affiliations/east-china-normal.png" height="26" align="absmiddle" alt="">&nbsp;<sup>1</sup>&nbsp;East China Normal University ·
    <img src="docs/assets/affiliations/tsinghua.png" height="26" align="absmiddle" alt="">&nbsp;<sup>2</sup>&nbsp;Tsinghua&nbsp;University
  </sub>
</p>

<p align="center">
  <sub>
    <img src="docs/assets/affiliations/zhejiang.png" height="26" align="absmiddle" alt="">&nbsp;<sup>3</sup>&nbsp;Zhejiang&nbsp;University ·
    <img src="docs/assets/affiliations/central-university-of-finance-and-economics.png" height="26" align="absmiddle" alt="">&nbsp;<sup>4</sup>&nbsp;Central University of Finance and Economics
  </sub>
</p>

<p align="center">
  <sub>
    <img src="docs/assets/affiliations/waterloo.png" height="26" align="absmiddle" alt="">&nbsp;<sup>5</sup>&nbsp;University of Waterloo
  </sub>
</p>

<p align="center">
  <sub>
    <sup><em>* Equal contribution · † Corresponding author</em></sup>
  </sub>
</p>

<p align="center">
  <sub>
    <a href="https://sihang-ok.github.io/RSPrune/"><img src="docs/assets/mark.svg" width="16" height="16" align="absmiddle" alt="">&nbsp;Project Page</a>
    &emsp;&emsp;&ensp;
    <a href="https://github.com/sihang-ok/RSPrune"><img src="docs/assets/readme/github.png" width="16" height="16" align="absmiddle" alt="">&nbsp;GitHub</a>
    &emsp;&emsp;&ensp;
    <img src="docs/assets/readme/arxiv.png" width="16" height="16" align="absmiddle" alt="">&nbsp;arXiv
  </sub>
</p>

## Abstract

Processing ultra-high-resolution remote sensing images with multimodal large language models incurs substantial computational overhead due to long visual token sequences. To mitigate this overhead, recent methods employ visual token pruning to discard less relevant tokens before multimodal reasoning. However, existing pruning methods typically operate after visual encoding, leaving the encoder overhead largely unchanged. Pruning at intermediate layers offers a way to reduce this cost, but requires carefully selecting visual groups to avoid disrupting subsequent feature interactions. To investigate this challenge, we conduct a layer-wise group-removal analysis and uncover three key observations: (1) text–vision relevance alone can overlook visual groups whose removal substantially affects subsequent feature encoding; (2) these removal-sensitive groups often correspond to important task-relevant visual regions; and (3) their relative removal sensitivity exhibits strong consistency across layers. Motivated by these observations, we propose **RSPrune**, a training-free, **R**emoval-**S**ensitivity-guided visual token pruning method that performs a single pruning operation at an intermediate ViT layer. Specifically, it simulates group removal to estimate query-conditioned removal sensitivity, which then guides token selection. We further formulate fixed-budget selection as a spatially constrained evidence coverage problem, jointly preserving semantic relevance and removal-sensitive contextual information. Experiments on three datasets demonstrate that RSPrune reduces visual tokens by 80% while improving average accuracy from 41.6% to 47.1%, achieving a 6.43× inference speedup and reducing FLOPs by 55.8% relative to the Qwen3-VL-8B baseline.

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
@misc{rsprune,
  title = {{RSPrune}: Removal-Sensitivity-Guided Visual Token Pruning for
           Ultra-High-Resolution Remote Sensing {MLLMs}},
  author = {Zhao, Sihang and Jiang, Chengjie and Li, Jing and Zhou, Yunqi
            and Yan, Jiafeng and Li, Jonathan},
  howpublished = {\url{https://github.com/sihang-ok/RSPrune}}
}
```
