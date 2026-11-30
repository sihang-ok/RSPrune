<h1 align="center">RSPrune</h1>
<p align="center"><strong>Removal-Sensitivity-Guided Visual Token Pruning for Ultra-High-Resolution Remote Sensing MLLMs</strong></p>

<p align="center">
  Sihang Zhao<sup>1,*</sup> · Chengjie Jiang<sup>2,*</sup> · Jing Li<sup>1,*</sup> ·
  Yunqi Zhou<sup>3</sup> · Jiafeng Yan<sup>3</sup> · Jonathan Li<sup>4,†</sup><br>
  <sup>1</sup> East China Normal University · <sup>2</sup> Tsinghua University<br>
  <sup>3</sup> Central University of Finance and Economics · <sup>4</sup> University of Waterloo<br>
  <em>* Equal contribution · † Corresponding author</em>
</p>

[Project page](https://sihang-ok.github.io/RSPrune/) · [Abstract](#abstract) · [Installation](#installation) · [Demo](#demo) · [Evaluation](#evaluation) · [Citation](#citation)

## Abstract

Processing ultra-high-resolution remote sensing images with multimodal large language models is expensive because these images produce long visual token sequences. Pruning at an intermediate vision block can save encoder computation if the retained groups preserve the evidence needed by later blocks. A layer-wise group-removal study shows that text–vision relevance can overlook groups that influence question-relevant readouts, and that the relative removal sensitivity of visual groups remains consistent across intermediate layers.

**RSPrune** is a training-free method that simulates group removal to estimate query-conditioned removal sensitivity. It combines semantic relevance, removal sensitivity, and spatial coverage to select a fixed budget of groups in a single pruning step. Across XLRS-Bench, LRS-VQA, and MME-RealWorld-RS, RSPrune raises the three-dataset average from **41.6% to 47.1%** in the paper's benchmark comparison. On XLRS-Bench at **80% visual token pruning**, it improves accuracy from **50.38% to 50.79%**, speeds up inference by **6.43×**, and reduces FLOPs by **55.8%** relative to Qwen3-VL-8B.

## Overview

<p align="center">
  <a href="docs/assets/motivation.webp"><img src="docs/assets/motivation.webp" width="920" alt="Motivation for pruning inside the vision encoder. Existing pipelines prune after encoding, while RSPrune retains selected groups within the encoder."></a><br>
  <em>Figure 1. Motivation for pruning visual tokens within the vision encoder.</em>
</p>

RSPrune is a training-free method for visual question answering on ultra-high-resolution remote sensing images. It uses text–vision similarity to select question-relevant queries, scores visual groups by how their simulated removal changes attention readouts, and retains a fixed budget of groups with Spatial Evidence Coverage (SEC). In the default setup, block 18 runs on the full visual sequence and the later blocks process the groups retained after block 18.

This repository includes CUDA inference and evaluation for RSPrune and the unpruned dense Qwen3-VL baseline.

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
