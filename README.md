# Auditing Decision Authority in IoT/IIoT Intrusion-Detection Evaluation

This repository is the reviewer-facing code and result package for the
manuscript submitted to *Mobile Networks and Applications*. It contains the
code, frozen result exports, and manuscript figures used to document the
operation-level decision-authority audit.

This release does not redistribute the raw benchmark datasets, processed
split files, serialized models, or binary score archives. Dataset locations
and the hashes of the experimental inputs are provided in the public records.

## Installation

Python 3.12 is recommended. Create and activate a virtual environment, then
install the reviewer-package dependencies:

```text
python -m pip install -r requirements.txt
```

`requirements.txt` is an installation convenience. The versions actually
captured from the recorded runs are listed in `results/environment.json`.
The optional XGBoost baseline is not required for the paper-facing checks and
is not installed by the requirements file.

## What can be checked immediately

Run these commands from the repository root.

```text
python scripts/verify_release.py
python scripts/audit/run_contract_cases.py
python scripts/figures/draw_paper_figures.py
```

The expected results are:

- `verify_release.py` checks the required public entry points and file types,
  recomputes the reported confusion-matrix metrics, checks the threshold and
  budget exports, checks the source-to-figure bindings, and validates the
  public data-source index.
- `run_contract_cases.py` passes the declared example record and rejects four
  synthetic faults: test-label threshold selection, forbidden upstream
  ancestry, frozen-model replacement, and an undeclared contract version.
- `draw_paper_figures.py` regenerates `Fig2`, `Fig3`, and `Fig4` in
  `build/figures/` as PDF, EPS, and PNG files. `Fig1` is a conceptual
  manuscript schematic and is supplied in rendered form under `figures/`.

The release verifier works on the public JSON exports. Its check count is not
an experiment count: the 5,994 threshold rows each receive several arithmetic
checks. These checks establish release and result consistency; they do not
replace a fresh training run on the original data.

## Reproducibility boundary

The package exposes three distinct levels of evidence:

1. **Public release consistency.** The commands above run without the raw
   datasets or fitted models and check the supplied result records.
2. **Static decision-authority demonstration.** The checker in
   `scripts/audit/record_contract.py` evaluates a declared artifact graph.
   The example in `results/audit_cases.json` is an explanatory record
   assembled from saved artifact bindings; it is not a recovered runtime
   trace. The checker is a static consistency check and is not runtime
   information-flow monitoring.
3. **Research-runner source.** The scripts under `scripts/research/`
   preserve the experimental entry points corresponding to the manuscript.
   They are not a self-contained, one-command reconstruction of the archived
   experimental workspace. Fresh execution requires the public datasets,
   processed splits, and protocol/freeze artifacts referenced by the relevant
   runners. Replay of downstream archived paths additionally requires
   generated selector, model, and score artifacts. The public release
   therefore distinguishes executable release verification from
   reconstruction of the original experimental workspace. The archived
   selector verifier is included for source-lineage completeness, but it
   requires its archived selector result, CSV, score arrays, and split files
   before it can be run.

`results/verification_results.json` records the original full-workspace
verification metadata. The executable no-data release check is
`scripts/verify_release.py`; the two records should not be interpreted as
the same verification level.

## Experimental protocol

Internal dataset keys used by the recorded artifacts are:

| Internal key | Benchmark |
| --- | --- |
| `main` | TON-IoT |
| `aux` | UNSW-NB15 |
| `edge` | Edge-IIoTset |

The canonical workflow distinguishes four data roles:

- `train`: construction, fitting, and training-owned feature evidence;
- `val_select`: interface admission, route/budget selection, and the
  validation-owned threshold;
- `val_calib`: selection and fitting of the post-freeze probability
  calibrator;
- `test`: terminal measurement after the relevant upstream decision
  artifacts have been frozen.

The final canonical interfaces are:

| Benchmark | Route | Fields |
| --- | --- | ---: |
| TON-IoT | typed | 15 |
| UNSW-NB15 | MI | 18 |
| Edge-IIoTset | MI | 5 |

The public split identities and all five split/metadata hashes for each
benchmark are recorded in `results/data_sources.json`. The hashes are useful
for checking locally generated splits after the corresponding source data and
preprocessing steps have been provisioned.

## Reported results represented here

- On UNSW-NB15, the validation-owned threshold is `0.337` and the
  test-owned diagnostic threshold is `0.697`. On the fixed score vector, the
  corresponding test Macro-F1 values are `0.8633` and `0.9224`, giving an
  oracle-minus-validation contrast of `0.0591`.
- On the frozen UNSW-NB15 MI path, the best observed held-out prefix is
  `k=10` with Macro-F1 `0.9008`, while the validation-owned MI budget
  remains `k=18` with Macro-F1 `0.8958`. The held-out value does not
  reopen the upstream budget decision.
- On TON-IoT, the admitted 15-field typed interface has test Macro-F1
  `0.9974`; the separately fitted 35-field reference has Macro-F1 `0.9980`.
- The post-freeze calibration replay improves ECE and Brier score on TON-IoT
  but worsens both metrics on UNSW-NB15. The recorded selection and terminal
  values are provided in `results/calibration.json`.
- On the evaluated Edge-IIoTset partition, a separately refitted diagnostic
  model using only `mqtt.protoname` achieves Macro-F1 `1.0000`. This is a
  fixed-partition diagnostic and does not establish generalization to new
  devices or traffic sources.

There are two different TON-IoT budget labels in the records. The `k=18`
value in the budget-response figure is the validation-selected **MI-path
diagnostic** budget. The admitted canonical interface is the separately
admitted typed route at `k=15`. These are intentionally not the same
decision.

## Paper-to-artifact map

| Analysis | Public result record | Relevant code |
| --- | --- | --- |
| Threshold decision authority | `results/threshold_authority.json` | `scripts/research/run_threshold_authority_from_scores.py` |
| Route admission and frozen-budget analysis | `results/selector_decisions.json`, `results/budget_and_construction.json` | `scripts/research/run_selector_paper_algorithm_v1.py`, `scripts/research/run_phase4b_e2_e3.py` |
| Final model evaluation | `results/final_evaluation.json` | `scripts/research/run_selector_paper_algorithm_final_v1.py` |
| Calibration audit | `results/calibration.json` | `scripts/research/run_selector_paper_algorithm_calibration_v1.py` |
| Classifier-call latency | `results/latency.json` | `scripts/research/run_selector_paper_algorithm_latency_profile_v1.py` |
| Field interventions | `results/field_interventions.json` | `scripts/research/run_selector_paper_algorithm_field_interventions_v1.py` |
| Representation recurrence | `results/representation_recurrence.json` | `scripts/model_input_recurrence_sensitivity_20260825.py` |
| Static checker cases | `results/audit_cases.json` | `scripts/audit/run_contract_cases.py` |
| Fig. 2-4 source data | `results/figure_data.json` | `scripts/figures/draw_paper_figures.py` |

`results/paper_results.json` provides a compact index of the principal
manuscript results. `results/verification_results.json` preserves the
recorded verification summaries and source bindings.

## Data access

The source records point to the following public dataset pages:

- [TON-IoT](https://research.unsw.edu.au/projects/toniot-datasets),
  distributed by UNSW Canberra;
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset),
  distributed by UNSW Canberra;
- [Edge-IIoTset](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot),
  the creator dataset record referenced by the study.

`src/download_data.py` can validate or attempt the official UNSW-NB15
download and prints manual instructions for sources that require a browser,
Kaggle access, or local placement. It is not a universal one-command
downloader for all three datasets. The preprocessing code expects, among
others, the following layouts:

```text
data/raw/ton_iot/train_test_network.csv
data/raw/UNSW_NB15_training-set.csv
data/raw/UNSW_NB15_testing-set.csv
data/raw/edge/
```

Do not treat a downloaded file as the study split until its generated split
hashes agree with `results/data_sources.json`.

## Repository layout

```text
src/                         preprocessing, selection, fitting, evaluation
scripts/research/            experiment runners and the selector verifier
scripts/audit/               static declared-record checker and test cases
scripts/figures/             JSON-to-figure regeneration
results/                     reviewer-facing JSON exports and bindings
figures/                     rendered manuscript figures
requirements.txt             installation convenience
.gitignore                    generated/data artifact exclusions
.gitattributes                byte-preserving checkout rules
```

The `LXE-IDS` identifier that appears in some code and recorded artifact names
is retained solely to preserve the executed implementation and artifact
lineage. It is a legacy implementation label; it does not change the title,
scope, or decision-authority claims of the present manuscript.

## Recorded environment

The environment record reports Python `3.12.2`, NumPy `2.1.2`, pandas
`2.2.3`, scikit-learn `1.5.2`, LightGBM `4.6.0`, and threadpoolctl `3.6.0`
for the recorded runs. SciPy, Matplotlib, and joblib are required by
particular statistical, figure, and model-loading paths, but their exact
historical versions were not recorded and are therefore not guessed here.
`requirements.txt` pins the versions that were recorded and leaves the
unrecorded package versions unpinned.

## Package scope

The public package excludes raw datasets, processed splits, serialized models,
and binary score archives. These omissions limit archived-workspace replay as
described above; they do not affect the executable consistency checks over the
public result records.
