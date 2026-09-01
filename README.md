# Multi-Modal AIOps: Intelligent Fusion for Early Server Failure Prediction

> Predicts server failures **5–10 minutes before they occur** by fusing system logs, performance metrics, and distributed traces — no GPU required.

**SDP ID:** 20251449 · **VIT-AP University, SCOPE** · May 2026

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## Results

| Dataset | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
|---------|----------|-----------|--------|----------|---------|
| **HDFS_v1** | 0.9999 | 0.9959 | 0.9990 | **0.9975 ±0.0003** | **1.0000** |
| **SMD** | 0.9799 | 0.8908 | 0.6152 | 0.7273 ±0.0267 | **0.9766** |

### Comparison vs published papers (same benchmark datasets)

| Paper | Dataset | Modality | F1 | AUC | Our advantage |
|-------|---------|----------|----|-----|---------------|
| DeepLog (2017) | HDFS | Logs only | 0.9480 | — | F1 **+0.0495** |
| LogAnomaly (2019) | HDFS | Logs only | 0.9570 | — | F1 **+0.0405** |
| LogRobust (2019) | HDFS | Logs only | 0.9380 | — | F1 **+0.0595** |
| OmniAnomaly (2019) | SMD | Metrics only | 0.7300 | 0.8700 | AUC **+0.1066** |

All results from 5-fold stratified cross-validation. Every fold: TF-IDF, RobustScaler, TruncatedSVD, and both models fitted on training data only (anti-leakage).

---

## What this project does

Modern cloud servers send warning signs minutes before they crash — rising CPU trends in metrics, error events accumulating in logs, slow spans appearing in distributed traces. Existing AIOps tools (DeepLog, OmniAnomaly) analyse only one data source and miss the composite signal.

This system:
- **Fuses** logs + metrics + traces through temporal alignment and dimensionality reduction
- **Detects** rising trends 5–10 minutes before failure using OLS slope and per-server z-score baselines
- **Predicts** failures with a weighted GBM + Random Forest ensemble
- **Alerts** with severity escalation (LOW → MEDIUM → HIGH → CRITICAL) and cross-host correlation
- **Runs entirely on CPU** — no GPU required

---

## Architecture

```
Raw Data (HDFS.log · SMD CSVs · Trace JSON)
        │
        ▼
┌─────────────────────────────────────────┐
│  Layer 1 — Data Collection              │
│  LogParser · MetricIngester · TraceIngester │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Layer 2 — Preprocessing                │
│  Drain templates · RobustScaler (per-machine) · forward-fill │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Layer 3 — Feature Extraction           │
│  TF-IDF (max_features=40, ngram=(1,2))  │  ← 75 log features
│  Rolling window (size=100, step=50)     │  ← 307 metric features
│  OLS slope · z-score · spike indicator │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Layer 4 — Multi-Modal Fusion           │
│  merge_asof (2-min tolerance)           │
│  RobustScaler per modality (metrics 1.2×) │
│  TruncatedSVD → 48 dimensions (95% var) │
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│  Layer 5 — Prediction + Alerting        │
│  GradientBoosting (60%) + RandomForest (40%) │
│  Weighted soft voting · threshold=0.50  │
│  AlertEngine · 5-min cooldown · IncidentReport │
└─────────────────────────────────────────┘
        │
        ▼
  Alert: LOW / MEDIUM / HIGH / CRITICAL
  5–10 minutes before server failure
```

---

## Repository structure

```
aiops-failure-prediction/
├── aiops/
│   ├── data/
│   │   ├── log_analyzer.py        # LogParser — Drain template matching
│   │   ├── metrics_processor.py   # MetricIngester — rolling window features
│   │   └── trace_correlator.py    # TraceIngester — span DAG reconstruction
│   ├── models/
│   │   ├── fusion_layer.py        # Temporal alignment + TruncatedSVD
│   │   ├── failure_predictor.py   # GBM + RF ensemble
│   │   └── alert_engine.py        # Severity escalation + IncidentReport
│   └── utils/
│       └── evaluation.py          # 5-fold stratified CV + metrics
├── step1_parse_hdfs.py            # Run first — parses HDFS.log → event_matrix.csv
├── step2_hdfs_evaluate.py         # Run second — trains and evaluates on HDFS_v1
├── step3_smd_evaluate.py          # Run third — trains and evaluates on SMD
├── requirements.txt
└── README.md
```

---

## Datasets

### HDFS_v1 (log modality)
- **Source:** [logpai/loghub](https://github.com/logpai/loghub) — `preprocessed/` directory
- **Files:** `HDFS.log` (1.47 GB), `anomaly_label.csv`, `HDFS_log_templates.csv`
- **Size:** 575,061 blocks · 11 million raw log lines · 2.93% anomaly rate
- **Citation:** Zhu et al., ICSE-SEIP 2019

```bash
# Download
git clone https://github.com/logpai/loghub
# Place HDFS.log and anomaly_label.csv in ./data/hdfs/
```

### SMD — Server Machine Dataset (metric modality)
- **Source:** [NetManAIOps/OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly) — `ServerMachineDataset/`
- **Files:** `train/`, `test/`, `test_label/` directories (38 machines × 28 metrics)
- **Size:** 38 servers · 28,479 timesteps each · 4.36% anomaly rate
- **Citation:** Su et al., KDD 2019

```bash
# Download
git clone https://github.com/NetManAIOps/OmniAnomaly
# Place ServerMachineDataset/ in ./data/smd/
```

---

## Installation

```bash
# Clone this repository
git clone https://github.com/SivaBalaji45/aiops-failure-prediction.git
cd aiops-failure-prediction

# Install dependencies (Anaconda recommended)
pip install -r requirements.txt
```

**requirements.txt**
```
scikit-learn>=1.4.0
pandas>=2.1.0
numpy>=1.26.0
matplotlib>=3.8.0
```

---

## Running the pipeline

```bash
# Step 1 — Parse HDFS.log into event_matrix.csv (3–5 min)
python step1_parse_hdfs.py

# Step 2 — Train and evaluate on HDFS_v1 (5–10 min)
python step2_hdfs_evaluate.py

# Step 3 — Train and evaluate on SMD (3–5 min)
python step3_smd_evaluate.py
```

All three steps run on CPU. Tested on a standard laptop (Intel i5, 8 GB RAM) in under 15 minutes total.

---

## Key parameters

| Parameter | Value | Reason |
|-----------|-------|--------|
| `GBM n_estimators` | 200 | Stable convergence without overfitting |
| `GBM max_depth` | 4 | Shallow trees — boosting corrects iteratively |
| `GBM learning_rate` | 0.08 | Slow correction prevents overshooting |
| `GBM subsample` | 0.85 | Stochastic boosting reduces tree correlation |
| `RF n_estimators` | 200 | Law of large numbers stabilises predictions |
| `RF max_depth` | 10 | Individual trees need depth (no sequential correction) |
| `RF class_weight` | balanced | Anomaly weight = 34.1× for HDFS (2.93% rate) |
| `Ensemble weights` | 60:40 | GBM higher precision · RF handles class imbalance |
| `TF-IDF max_features` | 40 | Top discriminative terms from 29 templates |
| `TF-IDF ngram_range` | (1,2) | Bigrams distinguish E4/E7/E10 exception types |
| `SVD n_components` | 48 | 95% variance threshold (382 → 48 dims) |
| `merge_asof tolerance` | 2 min | HDFS block operation completion window |
| `WINDOW` | 100 steps | 5 min at 3-sec sampling — sufficient for OLS slope |
| `STEP` | 50 steps | 50% overlap — doubles training samples |
| `spike_threshold` | \|z\| > 2.5 | 98.8th percentile — 1.2% false positive rate |
| `decision_threshold` | 0.50 | Standard midpoint · tunable in production |
| `cooldown` | 5 min | Matches operator response time |
| `random_state` | 42 | Full reproducibility |

---

## How early warning works

Traditional monitoring fires when CPU crosses 90% — by then the failure is already happening.

This system detects failure **before** any threshold is crossed:

1. **OLS slope** — fits a line to 100 timesteps of each metric and returns the gradient. A CPU rising from 40% to 65% over 5 minutes has slope +0.42. Alert fires while CPU is still at 65%, not after it hits 90%.

2. **Per-server z-score** — each server learns its own normal baseline. A web proxy that normally runs at 20% CPU showing 45% has z-score = 5.0 (clear anomaly). A global threshold would never flag 45%.

3. **Log error events E4/E7/E10** — the earliest HDFS error templates appear 2–5 minutes before block failure. TF-IDF gives "exception" weight 0.71 — the highest in the vocabulary.

Combined through multi-modal fusion, these three signals produce a composite anomaly score 5–10 minutes before crash.

---

## Evaluation methodology

- **5-fold stratified cross-validation** — every block tested exactly once
- **Stratified** — 2.93% anomaly rate preserved in every fold
- **Anti-leakage** — TF-IDF, RobustScaler, TruncatedSVD all fitted on training fold only
- **Variance** — F1 ±0.0003 on HDFS confirms stability across all splits

---

## Team

| Name | Roll Number |
|------|-------------|
| Adigopula Siva Balaji (Author) | 22BCE8667 |
| N. Krishna Chaithanya | 22BCE20418 |
| M. Bala Chandra | 22BCE7214 |

**Guide:** Prof. Dr. Srinivas Rao Pokuri, SCOPE, VIT-AP University, Amaravati

---

## References

1. Du, M. et al. (2017). DeepLog. *ACM CCS*, pp. 1285–1298.
2. Meng, W. et al. (2019). LogAnomaly. *IJCAI*, pp. 4739–4745.
3. Zhang, X. et al. (2019). LogRobust. *ESEC/FSE*, pp. 807–817.
4. Lee, Y. et al. (2017). DC-Prophet. *ECML PKDD*, pp. 516–532.
5. Su, Y. et al. (2019). OmniAnomaly. *KDD*, pp. 2828–2837.
6. Zhu, J. et al. (2019). Tools and benchmarks for automated log parsing. *ICSE-SEIP*.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
