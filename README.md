# ILA-NXG

**Integrated Learning Analytics Framework with Novel XGBoost (ILA-NXG)** — a temporal-cascaded XGBoost framework with multi-module feature engineering for explainable student performance prediction.

This repository contains the official implementation accompanying:

> Tiwari S., Gupta R., Sharma D. *ILA-NXG: A Temporal-Cascaded XGBoost Framework with Multi-Module Feature Engineering for Explainable Student Performance Prediction.* International Journal of Intelligent Engineering and Systems, 2025.

## Headline numbers (OULAD, 70/15/15 enrolment-level split, seed 42, 10-fold CV)

| Metric | Value |
|---|---|
| Accuracy | **0.9406** (0.9400 ± 0.0027 across 10 folds) |
| Precision | 0.9425 |
| Recall (successful class) | 0.9451 |
| F1-score | **0.9438** (0.9435 ± 0.0027) |
| AUC-ROC | **0.9623** (0.9629 ± 0.0014) |
| At-risk identification @ week 5 | 84.7% of eventually at-risk students |

The framework beats the strongest pre-2024 baseline (XGBoost) by **6.83 pp** and the strongest post-2024 baseline (T-HGAT) by **2.32 pp**.

## Repository structure

```
ILA-NXG/
├── configs/                  # YAML configs for main model, ablations, baselines
├── data/                     # OULAD download instructions + preprocessing notes
├── src/
│   ├── data/                 # Loader, preprocessor, chronological splits
│   ├── modules/              # 7 feature-engineering modules
│   ├── classifier/           # TEC-XGBoost
│   ├── explain/              # SHAP temporal attribution
│   ├── eval/                 # Metrics, leakage check
│   └── utils/                # Seed handling
├── baselines/                # 12 baseline implementations
├── scripts/                  # Train, evaluate, ablate, cross-validate, per-group
└── tests/                    # Leakage tests
```

## Reproducing every number in the paper

### 1. Setup

```bash
git clone https://github.com/<author>/ILA-NXG.git
cd ILA-NXG
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.1, XGBoost ≥ 2.0, scikit-learn ≥ 1.4, an NVIDIA GPU with ≥ 16 GB VRAM is recommended (results in the paper used an RTX 3090).

### 2. Download OULAD

```bash
bash scripts/download_oulad.sh
```

This downloads the public Open University Learning Analytics Dataset (Kuzilek et al., Sci. Data 2017) into `data/oulad/`. The dataset is provided under CC-BY 4.0.

### 3. Preprocess

```bash
python scripts/preprocess.py --config configs/default.yaml
```

Produces `data/processed/{train,val,test}.parquet` using an enrolment-level 70/15/15 split (seed 42) stratified by outcome. Chronological feature-availability is enforced for every prediction week.

### 4. Train ILA-NXG

```bash
python scripts/train.py --config configs/default.yaml
```

End-to-end training runs the seven feature-engineering modules, then trains the 12-stage TEC-XGBoost cascade. Total runtime on a single RTX 3090: ≈ 45 minutes per fold.

### 5. Evaluate

```bash
# Single-run evaluation on test set
python scripts/evaluate.py --config configs/default.yaml --ckpt runs/default/best/

# Full 10-fold stratified cross-validation (Table 4 + Section 4.8)
python scripts/cross_validation.py --config configs/default.yaml --folds 10

# Per-week / per-module / per-group breakdown (Table 7)
python scripts/per_group_eval.py --config configs/default.yaml --ckpt runs/default/best/
```

### 6. Ablation study (Table 5)

Each ablation removes one module while keeping the rest of the pipeline unchanged:

```bash
for cfg in configs/ablation/*.yaml; do
  python scripts/train.py --config $cfg
done
python scripts/ablation.py --report
```

### 7. Baselines (Table 4)

All twelve baselines use the same 70/15/15 enrolment-level split, the same chronological feature-availability constraint, identical raw OULAD inputs, and seed 42:

```bash
python scripts/run_baselines.py --all
```

Search ranges and selected values for each baseline are documented in `configs/baselines/*.yaml` (matches Table 3 of the paper).

### 8. Leakage verification

Reproduces the leakage-prevention check described in Section 4.3:

```bash
pytest tests/test_leakage.py -v
```

Verifies that for every prediction week *w*: (i) no feature uses information with timestamp > *t_w*, (ii) no test enrolment leaks into train/val, (iii) cohort statistics are computed on training data only.

## Configuration

The single source of truth for hyperparameters is `configs/default.yaml`. The configuration matches Table 2 of the paper exactly: trees-per-stage capped at 50 with early stopping (patience 10) on validation log-loss, η = 0.01 fixed per stage, depth 8, 12 weekly cascade stages, 10-fold stratified CV, seed 42, hardware NVIDIA RTX 3090.

## Citation

If you use this code please cite:

```bibtex
@article{tiwari2025ilanxg,
  title={{ILA-NXG}: A Temporal-Cascaded {XGBoost} Framework with Multi-Module Feature Engineering for Explainable Student Performance Prediction},
  author={Tiwari, Shweta and Gupta, Ruchika and Sharma, Deepika},
  journal={International Journal of Intelligent Engineering and Systems},
  year={2025}
}
```

## License

Code released under the MIT License (see `LICENSE`). OULAD itself is released under CC-BY 4.0 by The Open University.

## Contact

Shweta Tiwari, Department of Computer Science and Engineering, Chandigarh University, Mohali, India. `shweta.tiwari2006@gmail.com`
