# QuantumFeatureOrbit (QFO)

Code and results for the paper **"QuantumFeatureOrbit: Orbit-Wise Aggregation of Data Re-uploading Quantum Kernels Benchmarked Against Classical Learners"** (submitted to *Quantum Machine Intelligence*).

QFO represents each observation by an *orbit*: a sequence of quantum states produced by successive trainable data re-uploading layers. A fidelity kernel is computed at each orbit stage, the stage-wise kernels are combined with trainable softmax weights, and the aggregated kernel is passed to a support vector machine. Circuits are simulated exactly (statevector) in PyTorch, so no quantum hardware or GPU is needed.

## Repository contents

```
QuantumFeatureOrbit/
├── qfo_experiments.py      # main pipeline: data, QFO, baselines, ablation A1–A6, robustness, statistics
├── qfo_extra.py            # additional experiments: five partitions, A4b, A7/A8, tree-ensemble robustness, kernel similarity
├── make_paper_figures.py   # redraws Figures 1–6 of the paper from results/ and results_extra/
├── requirements.txt        # Python dependencies
├── results/                # outputs of the runs reported in the paper
│   ├── magic/
│   └── banknote/
├── results_extra/          # outputs of qfo_extra.py reported in the paper
│   ├── magic/
│   └── banknote/
├── paper_figures/          # Figures 1–6 as submitted (PNG 300 dpi, TIFF 600 dpi)
├── LICENSE
└── README.md
```

## Datasets

Both datasets come from the UCI Machine Learning Repository. `qfo_experiments.py` downloads them automatically through the `ucimlrepo` package.

| Dataset | Source | File |
|---|---|---|
| MAGIC Gamma Telescope (19,020 × 10) | https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope | `magic04.data` |
| Banknote Authentication (1,372 × 4) | https://archive.ics.uci.edu/dataset/267/banknote+authentication | `data_banknote_authentication.txt` |

If the automatic download fails, download the zip from the page above, unzip it and pass the file with `--csv`.

## Installation

Requires Python 3.10–3.12.

```bash
git clone https://github.com/selva1893/QuantumFeatureOrbit.git
cd QuantumFeatureOrbit
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the paper

```bash
# Quick check (a few minutes)
python qfo_experiments.py --dataset magic --quick

# Full experiments
python qfo_experiments.py --dataset banknote      # ~5 min
python qfo_experiments.py --dataset magic         # ~1–2 h on a CPU

# Additional experiments (Sections 5.2, 5.4, 5.5, 5.7)
python qfo_extra.py --dataset banknote            # ~5–10 min
python qfo_extra.py --dataset magic               # ~1.5–2 h on a CPU

# Paper figures from the results
python make_paper_figures.py
```

Options: `--runs` (default 5), `--T` orbit depth (4), `--epochs` (50), `--alpha` angle scale (`auto` = chosen on validation), `--skip-ablation`, `--skip-robustness`, `--csv <file>`, `--out <folder>`.

## Additional experiments (revision)

`qfo_extra.py` runs five further experiments and writes them to `results_extra/<dataset>/`:

| Part | What it tests | Output |
|---|---|---|
| `reg` | QFO with an entropy penalty on the aggregation weights (β = 0.05, 0.2), so the weights cannot collapse onto one stage | `entropy_reg_per_run.csv` |
| `noent` | No entanglement but one feature per qubit (n = d), separating entanglement from the feature-sum effect in ablation A4 | `ablation_noent_onefeature.csv` |
| `robust` | Gaussian-noise robustness of XGBoost, random forest and the RBF SVM, with the same noise draws as the main experiment | `robustness_classical_per_run.csv`, `table_robustness_classical.csv` |
| `kalign` | Centred kernel alignment between each quantum kernel and RBF kernels over a range of bandwidths (tests the bandwidth explanation in Section 5.7) | `kernel_similarity.csv` |
| `splits` | Five different stratified splits (seeds 0–4) for QFO, the trainable and standard quantum kernels, RBF SVM, random forest and XGBoost | `splits_per_split.csv`, `table_splits.csv` |

```bash
python qfo_extra.py --dataset banknote                  # ~5-10 min
python qfo_extra.py --dataset magic                     # ~1.5 h on a CPU
python qfo_extra.py --dataset magic --parts reg noent   # or run parts separately
```

## Output files → paper

| File in `results/<dataset>/` | Paper |
|---|---|
| `config.json` | Table 5, partition sizes (Table 3) |
| `table_comparison.csv`, `per_run_metrics.csv` | Tables 7 and 9, paired tests in Table 8, Figure 2 |
| `table_confusion_qfo.csv` | Figure 3 |
| `table_ablation.csv`, `ablation_per_run.csv` | Table 11, Figure 4 |
| `qfo_training_history.json` | Figure 5 (learned aggregation weights) |
| `table_robustness.csv`, `robustness_per_run.csv` | Table 12, Figure 6 |
| `stats_mcnemar.csv`, `stats_paired.json` | Significance tests, Section 5.2 |
| `timing.csv` | Table 13, computational cost (Section 5.6) |

| File in `results_extra/<dataset>/` | Paper |
|---|---|
| `splits_per_split.csv`, `table_splits.csv` | Table 10 (five partitions) |
| `ablation_noent_onefeature.csv` | A4b in Tables 6 and 11, Figure 4 |
| `entropy_reg_per_run.csv` | A7 and A8 in Tables 6 and 11, Figure 4 |
| `robustness_classical_per_run.csv`, `table_robustness_classical.csv` | Table 12, Figure 6 |
| `kernel_similarity.csv` | Table 14 (Section 5.7) |

## Main results (test set, mean ± SD over five runs)

| Model | MAGIC accuracy (%) | Banknote accuracy (%) |
|---|---|---|
| XGBoost | 88.71 ± 0.00 | 99.51 ± 0.00 |
| Random forest | 87.60 ± 0.05 | 99.51 ± 0.00 |
| SVM (RBF) | 86.54 ± 0.00 | 100.00 ± 0.00 |
| Fixed multi-stage quantum kernel | 86.55 ± 0.23 | 100.00 ± 0.00 |
| **QFO (proposed)** | **86.30 ± 0.23** | **100.00 ± 0.00** |

- On MAGIC, QFO is significantly below XGBoost (McNemar p < 10⁻⁴ in every run) and random forest; across five partitions the RBF-kernel SVM is also ahead by 0.50 points (p = 0.0017).
- Alignment training puts at least 99.7% of the aggregation weight on the final orbit stage; an entropy penalty (β = 0.2) keeps the weights spread and gives 86.73 ± 0.14%.
- Removing the CNOT gates lowers MAGIC accuracy to 80.00 ± 0.19% only because features are merged; with no entanglement and one feature per qubit, accuracy is 86.83 ± 0.26%.
- The untrained quantum kernel is almost identical to an RBF kernel (centred kernel alignment 0.985 on MAGIC, 1.000 on Banknote).
- Under Gaussian noise (σ = 0.20), QFO keeps 83.20% on MAGIC, against 78.71% (RBF-kernel SVM), 77.39% (random forest) and 73.85% (XGBoost).

## Experimental settings

| Setting | Value |
|---|---|
| Split | Stratified 70/15/15, random state 42 |
| Encoding | RY angle encoding; MAGIC 5 qubits, 2 rounds with a CNOT ring between them; Banknote 4 qubits, 1 round |
| Angle scale α | Chosen on validation from {0.05, 0.1, 0.2, 0.35, 0.5, 1.0} (MAGIC 0.1, Banknote 0.05) |
| Orbit layer | Re-upload encoding → RY·RZ·RX (trainable) on each qubit → CNOT ring |
| Orbit depth T | 4 (60 / 48 circuit parameters + 5 aggregation weights) |
| Training | Negative kernel–target alignment + 10⁻⁴‖Θ‖², Adam (lr 0.05), 50 epochs, class-balanced batches of 200 |
| SVM C | {0.1, 1, 10, 100}, chosen on validation |
| Seeds | 0–4 |

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## License

MIT; see [LICENSE](LICENSE).
