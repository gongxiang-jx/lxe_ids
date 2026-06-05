# LXE-IDS

Lightweight and Explainable Intrusion Detection Framework (LXE-IDS) for IoT/IIoT edge networks, evaluated on TON-IoT (primary), Edge-IIoTset (secondary IoT/IIoT validation), and UNSW-NB15 (auxiliary general NIDS benchmark).

Current project baseline:

- Primary experimental IoT dataset: TON-IoT Network Traffic (`dataset_key=main`).
- Secondary IoT/IIoT validation dataset: Edge-IIoTset (`dataset_key=edge`).
- Auxiliary general NIDS benchmark: UNSW-NB15 official Training and Testing Sets (`dataset_key=aux`).
- Binary label mapping: `label=0` is Normal, `label=1` is Attack.
- TON-IoT uses the v2.11-final four-way split: `train`, `val_select`, `val_calib`, and `test`.
- UNSW-NB15 has already been downloaded and validated against the official row counts; it is retained as an auxiliary general NIDS benchmark.
- For UNSW-NB15, the official training set can be split internally into `train`, `val_select`, and `val_calib`, while the official testing set is preserved as the final held-out test set.
- TON-IoT `src_ip` and `dst_ip` are excluded from model inputs to avoid IP-role leakage.
- TON-IoT `label` and `type` are excluded from model inputs; `type` is retained only for EDA and stratification reference.
- UNSW-NB15 `id`, `attack_cat`, and `label` are excluded from model inputs.
- For TON-IoT, candidate features after excluding IPs and labels: 40.
- For TON-IoT, model input features after excluding high-cardinality text columns: 35.
- For UNSW-NB15, after excluding id, attack_cat, and label, the current model input feature count is 42.

### Dataset Roles

| Dataset | Role | dataset_key |
|---|---|---|
| TON-IoT | Primary experimental IoT dataset | `main` |
| Edge-IIoTset | Secondary IoT/IIoT validation dataset | `edge` |
| UNSW-NB15 | Auxiliary general NIDS benchmark (not an IoT dataset) | `aux` |

## Data preparation

Raw dataset locations:

- Main TON-IoT Network Traffic CSV:
  - `data/raw/ton_iot/train_test_network.csv`
- Auxiliary UNSW-NB15 official CSV files:
  - `data/raw/UNSW_NB15_training-set.csv`
  - `data/raw/UNSW_NB15_testing-set.csv`
- Edge-IIoTset secondary IoT/IIoT validation dataset:
  - `data/raw/edge/` — place downloaded CSV files here.
  - Official citation source: https://ieee-dataport.org/documents/edge-iiotset
  - Kaggle mirror (optional): https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot
  - Note: only CSV/tabular files are supported. PCAP files are not processed by this pipeline.

Run the data preparation steps from the project root:

```bash
python src/download_data.py
python src/eda.py --dataset main
python src/eda.py --dataset aux
python src/eda.py --dataset edge
python src/preprocess.py --dataset main
python src/preprocess.py --dataset aux
python src/preprocess.py --dataset edge
```

Current TON-IoT preprocessing notes:

- Duplicate rows are removed before any split.
- High-cardinality text columns are excluded from model inputs: `dns_query`, `ssl_subject`, `ssl_issuer`, `http_uri`, and `http_user_agent`.
- Categorical encoder is fitted on the training split only.
- Numeric missing-value imputation uses training-split medians only, then applies those medians to `val_select`, `val_calib`, and `test`.
- The test set is never used for preprocessing parameter fitting.
- Model-ready splits contain only selected input features plus `label`; forbidden identifiers and category-reference columns are not saved in model-ready split files.

### Edge-IIoTset preprocessing notes

Edge-IIoTset is used as the secondary IoT/IIoT validation dataset with `dataset_key=edge`.

- The Edge pipeline uses the same four-way split protocol as the main and auxiliary pipelines: train / val_select / val_calib / test = 60 / 15 / 10 / 15.
- Column names are normalized by trimming whitespace, lowercasing, and replacing spaces or hyphens with underscores.
- The label column is automatically detected from candidates: `Attack_label` / `label` / `class` / `attack`.
- The attack_type column is automatically detected from candidates: `Attack_type` / `attack_type` / `category` / `attack_cat`.
- If no attack_type column is detected, the EDA step degrades gracefully by producing an empty attack category distribution table and recording a warning instead of failing.
- Forbidden column detection is segment-based and includes IP, MAC, timestamp, flow ID, and protocol-address identifier fields. `eth.src` and `eth.dst` are treated as MAC-address fields and excluded.
- Numeric type inference uses `pd.to_numeric(errors="coerce")`; columns with at least 90% conversion success are treated as numeric.
- Missing-like tokens such as `"-"`, `""`, `"NaN"`, `"null"`, `"None"`, and `"?"` are converted to NaN before type inference.
- Composite stratification maps normal samples to `"normal"` and attack samples to their attack_type string; if any stratum has fewer than 10 samples, the split falls back to binary-label stratification.
- Numeric median imputation is fitted on the training split only.
- Categorical OrdinalEncoder is fitted on the training split only.
- Unseen categorical values in validation or test splits are encoded as -1.

Preprocessing outputs:

- `data/splits/edge_train.csv`
- `data/splits/edge_val_select.csv`
- `data/splits/edge_val_calib.csv`
- `data/splits/edge_test.csv`
- `data/splits/edge_preprocess_metadata.json`

EDA outputs:

- `outputs/tables/edge_iiot_*.csv`
- `outputs/figures/edge_iiot_*.png`

For the auxiliary UNSW-NB15 benchmark, if both official CSV files already exist in `data/raw/`, `download_data.py` acts as a validator and will not download them again.

If automatic download fails, manually visit the UNSW official dataset page:

https://research.unsw.edu.au/projects/unsw-nb15-dataset

Download:

- UNSW_NB15_training-set.csv
- UNSW_NB15_testing-set.csv

Place both files in:

```text
data/raw/
```

Then rerun:

```bash
python src/download_data.py
python src/eda.py --dataset aux
```

EDA outputs are written to:

```text
outputs/tables/
outputs/figures/
```

Model-ready preprocessing outputs are written to:

```text
data/splits/main_train.csv
data/splits/main_val_select.csv
data/splits/main_val_calib.csv
data/splits/main_test.csv
data/splits/main_preprocess_metadata.json
data/splits/aux_train.csv
data/splits/aux_val_select.csv
data/splits/aux_val_calib.csv
data/splits/aux_test.csv
data/splits/aux_preprocess_metadata.json
data/splits/edge_train.csv
data/splits/edge_val_select.csv
data/splits/edge_val_calib.csv
data/splits/edge_test.csv
data/splits/edge_preprocess_metadata.json
```

`python src/preprocess.py --dataset main` generates:

- `data/splits/main_train.csv`
- `data/splits/main_val_select.csv`
- `data/splits/main_val_calib.csv`
- `data/splits/main_test.csv`
- `data/splits/main_preprocess_metadata.json`

`python src/preprocess.py --dataset aux` generates:

- `data/splits/aux_train.csv`
- `data/splits/aux_val_select.csv`
- `data/splits/aux_val_calib.csv`
- `data/splits/aux_test.csv`
- `data/splits/aux_preprocess_metadata.json`

`python src/preprocess.py --dataset edge` generates:

- `data/splits/edge_train.csv`
- `data/splits/edge_val_select.csv`
- `data/splits/edge_val_calib.csv`
- `data/splits/edge_test.csv`
- `data/splits/edge_preprocess_metadata.json`

Notebook status:

- `notebooks/01_eda.ipynb` contains the Day 1 EDA record.
- `notebooks/02_preprocess.ipynb` contains the Day 2 preprocessing record.
- `notebooks/03_feature_selection.ipynb` through `notebooks/08_cross_dataset.ipynb` are reserved for later pipeline stages.

## Code availability

Anonymous review copy: https://anonymous.4open.science/r/lxe-ids-ANON

## Environment

Install Python dependencies with:

```bash
python -m pip install -r requirements.txt
```
