# ProteinSage

<p align="center">
  <strong><a href="https://www.nature.com/articles/s42256-026-01344-3">From implicit learning to explicit structural constraints for efficient protein language modeling</a></strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1038/s42256-026-01344-3"><img alt="Paper in Nature Machine Intelligence" src="https://img.shields.io/badge/Paper-Nature%20Machine%20Intelligence-blue"></a>
  <a href="https://huggingface.co/biomap-research/ProteinSage"><img alt="Weights" src="https://img.shields.io/badge/Weights-Hugging%20Face-orange"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C">
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-green">
</p>

ProteinSage is a protein language model that learns from predicted protein structures during pretraining. At inference, it needs only the amino acid sequence.

<p align="center">
  <img src="./fig/overview.png" width="820" alt="ProteinSage overview">
</p>

## 🧬 Why ProteinSage?

Residues far apart in a protein sequence can be close together in the folded protein. ProteinSage uses structures from the AlphaFold Protein Structure Database to identify these pairs during pretraining. **Structure-guided masking** uses their proximity to select residues to mask. **Structural causal learning** trains the model to predict one residue from its partner.

## ⚙️ Installation

Create the Conda environment:

```bash
conda env create -f environment.yml
conda activate proteinsage
```

You can also use our Docker image:

```bash
docker pull whwendell/pfmbench:latest
docker run --gpus all --rm -it \
  -v "$PWD":/workspace/ProteinSage \
  -w /workspace/ProteinSage \
  whwendell/pfmbench:latest bash
```

## 🚀 Quick Start

The following commands verify that the main repository entry points run correctly without requiring downstream benchmark datasets:

```bash
python tasks/inference.py \
  --model_path ./model_zoom/ProteinSage650 \
  --seq MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM \
  --device cpu \
  --dtype fp32

python tasks/main.py --help
```


## 🧰 Common Scripts

Common launch scripts are provided under `scripts/` for routine training, inference, tensor export, and verification workflows.

```bash
# Verify installation, dependency versions, inference startup, and CLI startup.
bash scripts/smoke_test.sh

# Run single-sequence inference and write logs/infer_single_sequence.log.
bash scripts/infer_single_sequence.sh

# Export hidden states and attentions to outputs/proteinsage_single_sequence_outputs.pt.
bash scripts/export_single_sequence_tensors.sh

# Launch 8-GPU PEFT training on contact-map prediction.
bash scripts/train_contact_map_8gpu_peft.sh

# Launch 8-GPU DeepSpeed training on contact-map prediction.
bash scripts/train_contact_map_8gpu_deepspeed.sh
```

All scripts can be configured through environment variables. For example:

```bash
GPUS=0,1,2,3 \
BATCH_SIZE=1 \
EPOCHS=10 \
LR=1e-4 \
LOG_FILE=logs/contact_map_4gpu_debug.log \
bash scripts/train_contact_map_8gpu_peft.sh
```

For inference:

```bash
SEQ=MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM \
DEVICE=cuda \
DTYPE=bf16 \
SAVE_PT=outputs/example_outputs.pt \
bash scripts/infer_single_sequence.sh
```

## 📄 Checkpoints

The pretrained checkpoint weights are available on [Hugging Face](https://huggingface.co/biomap-research/ProteinSage). Pull the model weights before running local inference, and place downloaded checkpoints under `model_zoom/`.

Expected checkpoint layout:

```text
model_zoom/
+-- ProteinSage650/
    +-- config.json
    +-- pytorch_model.bin
    +-- tokenizer.json
    +-- ...
```

## 🔍 Inference

Extract hidden states and attention maps for a single protein sequence:

```bash
python tasks/inference.py \
  --model_path ./model_zoom/ProteinSage650 \
  --seq MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM \
  --device auto \
  --dtype bf16
```

Optionally remove special tokens and save the output tensors:

```bash
python tasks/inference.py \
  --model_path ./model_zoom/ProteinSage650 \
  --seq MILMCQHFSGQFSKYFLAVSSDFCHFVFPIILVSHVNFKQMKRKGFALWNDRAVPFTQGIFTTVMILLQYLHGTGM \
  --device cuda \
  --dtype bf16 \
  --drop_special_tokens \
  --save_pt outputs/proteinsage_outputs.pt
```

The script prints sequence length, tokenized length, hidden-state tensor shapes, and attention tensor shapes.

## 🛠️ Fine-Tuning

ProteinSage supports downstream adaptation through the task interface in `tasks/main.py`.

Run PEFT fine-tuning on contact-map prediction:

```bash
env CUDA_VISIBLE_DEVICES=0 \
python tasks/main.py \
  --config_name contact_map_peft \
  --pretrain_model_name ProteinSage650 \
  --finetune_type peft \
  --strategy auto \
> ./logs/contact_map_peft.log 2>&1
```

Common arguments:

| Argument | Description |
| --- | --- |
| `--config_name` | Hydra config name from `tasks/configs/`, for example `contact_map_peft`. |
| `--pretrain_model_name` | Pretrained model identifier: `ProteinSage650`. |
| `--finetune_type` | Fine-tuning strategy: `peft` or `adapter`. |
| `--peft_type` | PEFT method: `lora`, `adalora`, `ia3`, `dora`, or `freeze`. |
| `--strategy` | PyTorch Lightning strategy. Use `auto` by default; use `deepspeed_stage_2` only when DeepSpeed is installed and configured. |

Downstream training requires task CSV files, labels, and optional PDB files. Dataset paths are configured in `tasks/configs/*.yaml`.


## 🗂️ Data

ProteinSage pretraining uses structure-aware protein data derived from structure resources such as the AlphaFold Protein Structure Database and Foldseek clusters.

The [published article](https://www.nature.com/articles/s42256-026-01344-3) includes source data for the figures and supplementary files. The [ProteinSage archive on Zenodo](https://doi.org/10.5281/zenodo.24887167) contains the source data, supplementary data and curated microbial rhodopsin resources.

For contact map prediction, we used 12,009 training samples, 1,497 validation samples, and 1,500 test samples, matching the split sizes used to evaluate other models in PFMbench v1.

For downstream tasks, configs point to task-specific CSV files. The contact-map example expects:

```text
datasets/
+-- contact_prediction_binary/
    +-- contact_prediction_binary_train.csv
    +-- contact_prediction_binary_valid.csv
    +-- contact_prediction_binary_test.csv
```

To run a new task, add a YAML config under `tasks/configs/` and set `Data.train_data_path`, `Data.val_data_path`, and `Data.test_data_path`.

## 📋 Logs

The files in [`logs/`](./logs/) record experiment configurations, training and evaluation progress, and final results.

## 📁 Repository Layout

```text
ProteinSage/
+-- datasets/              # Downstream datasets and local data files
+-- fig/                   # Figures and documentation assets
|   +-- overview.png
|   +-- overview.pdf
+-- logs/                  # Downstream, benchmark, ablation and smoke-test logs
+-- model_zoom/            # Local pretrained checkpoint folders and model code
+-- scripts/               # Evaluation and rerun utilities
|   +-- smoke_test.sh
|   +-- infer_single_sequence.sh
|   +-- export_single_sequence_tensors.sh
|   +-- train_contact_map_8gpu_peft.sh
|   +-- train_contact_map_8gpu_deepspeed.sh
+-- src/
|   +-- data/              # Dataset loaders and structural featurization utilities
|   +-- interface/         # Generic model and data interfaces
|   +-- model/             # ProteinSage model definitions and adaptation modules
|   +-- utils/             # Metrics, logging, and helper utilities
+-- tasks/
|   +-- configs/           # Hydra configs for downstream tasks
|   +-- inference.py       # Single-sequence inference script
|   +-- main.py            # Training and evaluation entry point
|   +-- model_interface.py # Task-level model wrapper
|   +-- data_interface.py  # Task-level data module
+-- environment.yml
+-- README.md
```


## 📝 Citation

If you use ProteinSage in your research, please cite [our paper](https://doi.org/10.1038/s42256-026-01344-3), published in *Nature Machine Intelligence* on 16 December 2026.

```bibtex
@article{shen2026proteinsage,
  title={From implicit learning to explicit structural constraints for efficient protein language modeling},
  author={Shen, Lingdong and Chao, Linlin and Liu, Tang and Liu, Qi and Zhou, Guowei and Wang, Hao and Dong, Xinyue and Li, Tianhong and Zhang, Xiaoming and Ni, Jinren},
  journal={Nature Machine Intelligence},
  volume={8},
  number={12},
  pages={1979--1994},
  year={2026},
  doi={10.1038/s42256-026-01344-3},
  url={https://doi.org/10.1038/s42256-026-01344-3}
}
```

## ⚖️ License

The source code in this repository is released under the Apache License 2.0.

Files under `model_zoom/ProteinSage650` are provided under their own license. See `model_zoom/ProteinSage650/LICENSE` for details.
