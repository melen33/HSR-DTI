# HSR-DTI

Official PyTorch implementation of **HSR-DTI: Hierarchical Structure-Supervised Residue Response Modeling for Generalizable Drug–Target Interaction Prediction**.

HSR-DTI incorporates experimental apo–holo structural supervision during training only; inference requires solely drug SMILES, protein sequences, and sequence-derived features.

## Installation

Create a Python environment (Python 3.9–3.11) with a CUDA-compatible PyTorch installation, then install dependencies:

```bash
pip install -r requirements.txt
```

## Download Data

Download the datasets, fixed splits, precomputed ESM-2 features, DynaMine flexibility priors, and processed apo–holo structural supervision files from Baidu Netdisk:

- **Baidu Netdisk**: https://pan.baidu.com/s/1UEkztZTD23Mw8dndnGOigQ?pwd=kei5 (extraction code: `kei5`)

Extract the downloaded archives into the repository root under `datasets/` so the paths match `configs/*.yaml`. Pretrained ESM-2 weights are not required when using the cached features; MoLFormer tokenizer files are already included under `models/drug/molformer/`.

## Training

Run any main benchmark setting from the repository root:

```bash
# BindingDB temporal
python train.py --config configs/bindingdb_temporal.yaml

# BioSNAP cross-domain
python train.py --config configs/biosnap_cross_domain.yaml

# BioSNAP warm-start and cold-start splits
python train.py --config configs/biosnap_warm.yaml
python train.py --config configs/biosnap_drug_cold.yaml
python train.py --config configs/biosnap_protein_cold.yaml
python train.py --config configs/biosnap_blind_cold.yaml

# Apo-holo DTI splits
python train.py --config configs/apo_holo_warm.yaml
python train.py --config configs/apo_holo_drug_cold.yaml
python train.py --config configs/apo_holo_protein_cold.yaml
python train.py --config configs/apo_holo_double_cold.yaml
```

To run additional seeds (`6`–`10`) or BioSNAP folds (`1`–`5`), copy the corresponding YAML file and update `training.TRAIN.SEED` (or `run.fold` and `structure.structure-supervision-root`), `training.TRAIN.OUTPUT_DIR`, and `run.cv-results-file`. Note that `main.py` sets the effective RNG seed to `training.TRAIN.SEED + run.fold` (e.g., `TRAIN.SEED` `6`–`10` with `fold=1` corresponds to effective seeds `7`–`11`). Checkpoints are selected by the sum of validation AUROC and AUPRC.

## Evaluation

Evaluate a trained checkpoint on the test set and compute AUROC, AUPRC, F1, ACC, and MCC at the fixed classification threshold of `0.5`:

```bash
python train.py --config configs/bindingdb_temporal.yaml \
  --evaluate-checkpoint path/to/best_checkpoint.pt \
  --prediction-export-path results/bindingdb_seed6/predictions.csv

python scripts/eval_dti_threshold05.py results/bindingdb_seed6/predictions.csv
```

Multiple prediction files can be passed to `scripts/eval_dti_threshold05.py` to summarize mean ± SD across folds or random seeds. For structural evaluation via `scripts/eval_structural.py`, pass `--use-magnitude-for-disp` when evaluating ablation checkpoints trained without within-pocket displacement supervision (so displacement ranking uses response magnitudes rather than an untrained reference direction $\mathbf{w}$).

## Contact

For questions, please contact Jianxin Wang (`jxwang@mail.csu.edu.cn`).
