"""Markdown + LaTeX draft bundle for JISA major revision (Task 10).

Called from generate_revision_artifacts.py after experiments.
"""

from __future__ import annotations

from pathlib import Path


def write_paper_bundle(revision_reports: Path) -> None:
    revision_reports.mkdir(parents=True, exist_ok=True)

    (revision_reports / "paper_insertion_plan.md").write_text(
        r"""# Paper insertion plan (revision)

## Main text (high-signal, reviewer-driven)

1. **Section 3.4.3 — Score($k$)**  
   - Insert 1 short paragraph: $K_{\mathrm{eff}}$ is small in reported runs; Score($k$) is a **compact validation rule**, not a general optimizer.  
   - Reference diagnostic CSV/figures: `outputs/revision/tables/score_original_keff.csv`, `outputs/revision/tables/score_expanded_candidates.csv`, `outputs/revision/figures/score_expanded_*.pdf`.

2. **Section 3.7 — Lightweight**  
   - Add Table R1 style summary from `outputs/revision/tables/lightgbm_structure_diagnostics.csv` + Figure `lightgbm_latency_vs_structure`.  
   - Reframe: **C1--C3** as constraints; latency/size as **proxies**; no universal speedup claim vs full LightGBM.

3. **Section 4.7 / ablations**  
   - Add SHAP two-role isolation as **protocol safeguard** with `outputs/revision/tables/shap_role_isolation_ablation.csv` and figure `shap_role_isolation_similarity`.

4. **Section 4.11 / UNSW discussion**  
   - Threshold / alert-fatigue diagnostic: `unsw_threshold_sweep.csv` (includes raw + calibrated_isotonic rows when calibrator present), `unsw_operating_points.csv`, figures `unsw_fpr_tpr_threshold_curve`, `unsw_alert_precision_prior_curve`.  
   - Explicit caveat: **test-set post hoc** operating-point analysis, not deployed threshold selection.

5. **Section 4.13 — SHAP**  
   - Local limitation note + TON-IoT cosine diagnostic (`local_shap_error_case_diagnostics.csv`).

6. **Section 5 — Limitations**  
   - $\tau$ sweep incompleteness for aux/edge test metrics in stored multibench JSON (`tau_sensitivity_interpretation.md`).  
   - Optional deep baseline: CNN not run if PyTorch absent (`lightweight_cnn_interpretation.md`).

## Appendix / supplementary

- Full threshold sweeps per dataset: `threshold_sweep_{main,edge,aux}.csv`.  
- Extended mRMR inventory: `ton_iot_method_feature_inventory.csv`, `ton_iot_selected_feature_redundancy_proxy.csv`.  
- $\tau$ merged table + plots: `tau_sensitivity_all_datasets.csv`, `tau_sensitivity_*.pdf`.

## Rebuttal-only (do not overload main PDF)

- Line-by-line `response_to_reviewer_draft.md` (this folder).  
- Raw multibench JSON limitations prose.

---

## Paste-ready LaTeX snippets (English)

### Score($k$) compact rule (replace / extend Sec. 3.4.3)

```latex
In our reported instantiations, the feasible budget set $K_{\mathrm{eff}}$ is small because Stage~3 evaluates only $k\le r^{*}$ after Stage~2 redundancy control.
Consequently, the Score$(k)$ objective should be interpreted as a \emph{compact validation rule} for transparently trading off validation Macro-F1 and a latency proxy on a \emph{deployment-feasible} candidate set, rather than as a general-purpose discrete optimizer over a rich search space.
We additionally provide a diagnostic evaluation on an expanded grid of budgets (without changing the reported $k^{*}$) to illustrate non-degenerate Score$(k)$ curves when more budgets are hypothetically available.
```

### Lightweight claim tightening (Sec. 3.7)

```latex
We use absolute lightweight constraints (C1--C3) as reporting targets.
Feature reduction primarily improves input dimensionality and explanation compactness.
Inference latency and on-disk model size are measured as \emph{proxy} evidence; they are not guaranteed to improve relative to a full-feature LightGBM baseline because ensemble complexity (trees, leaves, splits) can increase under independent re-tuning even when fewer input features are used.
```

### SHAP two-role isolation (Sec. 4.13 / contributions)

```latex
We isolate a preliminary LightGBM used for ranking from an independently re-tuned final LightGBM used for explanation.
This separation is a \emph{procedural safeguard} against conflating selection evidence with the final explanatory estimator; it is not claimed to systematically change benchmark metrics.
Empirically, global SHAP importance vectors can still be similar when both models operate on the same top-$k$ geometry, which we report quantitatively in the revision diagnostics.
```

### UNSW alert fatigue / thresholds (Sec. 4.11 + limitations)

```latex
At a fixed 0.5 decision threshold, high false-positive rates can induce severe alert fatigue under operational priors.
We therefore provide a post-hoc threshold diagnostic (including deployment-precision under hypothetical priors) using held-out test labels \emph{for analysis only}.
These curves must not be interpreted as within-protocol test tuning of the reported detector; threshold/policy optimization is left to future work.
```

### $\tau$ sensitivity caveat (Sec. 4.x / limitations)

```latex
We consolidate $\tau$ sensitivity using the stored revision artifacts.
For TON-IoT, the stored run includes test-set metrics across $\tau\in\{0.70,0.80,0.90,0.95\}$.
For UNSW-NB15 and Edge-IIoTset, the stored multibench artifact documents Stage~2/3 geometry for a subset of $\tau$ values without persisting full final test metrics in JSON; completing symmetric test reporting requires re-executing the full pipeline per $\tau$.
```

""",
        encoding="utf-8",
    )

    (revision_reports / "response_to_reviewer_draft.md").write_text(
        r"""# Response to reviewers (draft skeleton)

Below: **Reviewer concern** / **Response** / **Action taken** / **New evidence** / **Manuscript location**.

---

## M1 — Score($k$) looks like a binary rule

- **Reviewer concern:** $K_{\mathrm{eff}}$ has only two points on some datasets; Score($k$) is not a general optimizer.  
- **Response:** We agree and reframe Score($k$) as a compact validation rule on a small feasible budget set induced by $k\le r^{*}$.  
- **Action taken:** Reproduced per-$k$ normalization terms; added expanded-$k$ diagnostic on MI-ranked survivors (val_select only).  
- **New evidence:** `outputs/revision/tables/score_original_keff.csv`, `score_expanded_candidates.csv`, `outputs/revision/figures/score_expanded_*.pdf`, `score_degeneracy_analysis.md`, `score_expanded_interpretation.md`.  
- **Manuscript location:** Sec. 3.4.3 + Appendix note.

## M2 — Lightweight vs latency/size contradictions

- **Reviewer concern:** TON-IoT compressed model can be slower/larger than full LightGBM; Edge $k=7$ faster than $k=5$.  
- **Response:** Fewer input features do not imply fewer splits/leaves; independent tuning can increase tree complexity.  
- **Action taken:** Structural diagnostics (leaves, splits, latency proxy) on saved models.  
- **New evidence:** `lightgbm_structure_diagnostics.csv`, `lightgbm_latency_vs_structure.pdf`, `lightweight_interpretation.md`.  
- **Manuscript location:** Sec. 3.7 + results discussion.

## M3 — SHAP two-role isolation lacks ablation

- **Reviewer concern:** Need evidence if isolation matters.  
- **Response:** Isolation is methodological hygiene; empirical deltas can be small when geometry aligns.  
- **Action taken:** Compared global mean(|SHAP|) and local cosine on top-$k$ between preliminary vs final.  
- **New evidence:** `shap_role_isolation_ablation.csv`, `shap_local_similarity_ablation.csv`, `shap_role_isolation_similarity.pdf`, `shap_role_isolation_interpretation.md`.  
- **Manuscript location:** Sec. 4.13 + contributions wording.

## M4 — (placeholder; map to your M4 text)

- **Reviewer concern:** *[paste]*  
- **Response:** *[tie to existing leakage-aware + shortcut policy]*  
- **Action taken:** Port/protocol audit protocol markdown.  
- **New evidence:** `port_protocol_shortcut_decision_protocol.md`, `protocol_field_shortcut_audit.csv`.  
- **Manuscript location:** Preprocessing / ethics / limitations.

## M5 — UNSW FPR / alert fatigue

- **Reviewer concern:** FPR too high for SOC deployment.  
- **Response:** Acknowledge; provide threshold/prior diagnostic without claiming test-time tuning.  
- **Action taken:** Threshold sweeps (raw + calibrated where calibrator exists).  
- **New evidence:** `unsw_threshold_sweep.csv`, `unsw_operating_points.csv`, `threshold_operating_points_all_datasets.csv`, figures `unsw_*`.  
- **Manuscript location:** Sec. 4.11 + limitations.

## M6 — Need a lightweight deep baseline

- **Reviewer concern:** Traditional ML baselines only.  
- **Response:** Add representative CPU small 1D-CNN when PyTorch is available; otherwise document blocker.  
- **Action taken:** Environment check + placeholder CSV if blocked.  
- **New evidence:** `lightweight_cnn_baseline.csv` (may contain not-run row), `lightweight_cnn_interpretation.md`.  
- **Manuscript location:** Baselines / appendix.

## m1 — $\tau$ sensitivity on all datasets

- **Reviewer concern:** Only TON-IoT shown.  
- **Response:** Consolidate available artifacts; full symmetric test metrics require reruns.  
- **Action taken:** Merged CSV + plots from `tau_sensitivity_main.json` + `tau_sensitivity_multibench.json`.  
- **New evidence:** `tau_sensitivity_all_datasets.csv`, `tau_sensitivity_macro_f1.pdf`, `tau_sensitivity_feature_count.pdf`, `tau_sensitivity_interpretation.md`.  
- **Manuscript location:** Appendix / limitations.

## m2–m7 / Q1–Q4

- Map each minor comment to: (i) **protocol_field_shortcut_decision_protocol.md** (Q4), (ii) **mrmr_diagnostics.md** + overlap CSVs (Q2), (iii) **local_shap_limitations.md** (Q3), (iv) remaining items: mark *not attempted in this batch* if not covered.

---

If any experiment **failed** (missing model, missing torch, timeout), state explicitly in `final_revision_experiment_report.md` with **attempted / reason / partial outputs / next step**.
""",
        encoding="utf-8",
    )

    (revision_reports / "final_revision_experiment_report.md").write_text(
        """# Final revision experiment report

## Run

Execute from repository root:

`python scripts/revision_experiments/generate_revision_artifacts.py`

## Integrity constraints

- No overwrite of canonical `outputs/tables/*` main-result files.  
- New artifacts only under `outputs/revision/`.  
- Numbers are recomputed from splits/models/JSON already in the repo (no fabricated metrics).

## Completion checklist (verify after run)

| Task | Artifact stem | Status |
|------|----------------|--------|
| 1A | `score_original_keff.csv` | run generator |
| 1B | `score_expanded_candidates.csv`, `score_expanded_*` | run generator |
| 2 | `lightgbm_structure_diagnostics.csv` | run generator; UNSW full baseline row may be **missing** if `baseline_aux_lightgbm_full.joblib` absent |
| 3 | `shap_role_isolation_ablation.csv` | run generator |
| 4 | `threshold_sweep_*.csv`, `unsw_*`, `threshold_operating_points_all_datasets.csv` | run generator |
| 5 | `tau_sensitivity_all_datasets.csv`, tau figures | run generator |
| 6 | `lightweight_cnn_baseline.csv` | **optional** if torch missing |
| 7 | `ton_iot_*` CSVs + overlap figure | run generator |
| 8 | `local_shap_error_case_diagnostics.csv` | run generator |
| 9 | `port_protocol_shortcut_decision_protocol.md` | run generator |
| 10 | `paper_insertion_plan.md`, `response_to_reviewer_draft.md`, this file | written by `revision_paper_bundle.py` |

## LaTeX / PDF

This batch **does not** modify `paper/lxe_ids.tex` by default. Compile separately if integrating snippets.

## Next engineering steps

1. If UNSW LightGBM-full structure row is required: train/save `baseline_aux_lightgbm_full.joblib` using the project baseline script.  
2. If reviewers insist on symmetric $\tau$ test metrics for aux/edge: extend `day16_tau_sensitivity` pipeline and persist per-$\tau$ `*_final_evaluation.json`.  
3. For CNN baseline: optional `pip install torch` (CPU) + wire training in `generate_revision_artifacts.py` task6.

""",
        encoding="utf-8",
    )
