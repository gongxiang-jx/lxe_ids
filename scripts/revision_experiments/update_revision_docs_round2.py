#!/usr/bin/env python3
"""Refresh revision markdown bundle after Round-2 experiments (tasks 1–3).

Reads artifacts from outputs/revision/ if present and overwrites:
  - outputs/revision/reports/paper_insertion_plan.md
  - outputs/revision/reports/response_to_reviewer_draft.md
  - outputs/revision/reports/final_revision_experiment_report.md

Run from repo root:
  python scripts/revision_experiments/update_revision_docs_round2.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REV = ROOT / "outputs" / "revision"
T = REV / "tables"
R = REV / "reports"


def _exists(p: Path) -> bool:
    return p.is_file()


def main() -> int:
    R.mkdir(parents=True, exist_ok=True)

    tau_rerun = T / "tau_sensitivity_full_rerun_unsw_edge.csv"
    tau_done = T / "tau_sensitivity_all_datasets_completed.csv"
    unsw_met = T / "unsw_lightgbm_full_baseline_metrics.csv"
    struct_done = T / "lightgbm_structure_diagnostics_completed.csv"
    cnn_real = T / "lightweight_cnn_baseline_real.csv"
    cnn_un = R / "lightweight_cnn_unavailable_report.md"

    tau_note = ""
    if _exists(tau_done):
        df = pd.read_csv(tau_done)
        tau_note = (
            f"Rows in completed tau table: **{len(df)}** (datasets × tau). "
            "To rebuild revision-only tau tables/figures after cleaning stale CSV rows: "
            "`python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py --finalize-edge-tau-round` "
            "(merges UNSW/aux + Edge τ=0.7–0.9 from `outputs/revision/json/*.json`, recomputes Edge τ=0.95, refreshes `tau_sensitivity_full_rerun_report.md`)."
        )
    elif _exists(tau_rerun):
        tau_note = "Partial: `tau_sensitivity_full_rerun_unsw_edge.csv` exists; merge file not found."

    struct_note = (
        "`lightgbm_structure_diagnostics_completed.csv` is present (UNSW full baseline + peer models)."
        if _exists(struct_done)
        else "`lightgbm_structure_diagnostics_completed.csv` **missing** — run `run_unsw_lightgbm_full_baseline_revision.py`."
    )

    cnn_note = ""
    if _exists(cnn_real):
        cr = pd.read_csv(cnn_real)
        if "status" in cr.columns and (cr["status"] == "not_run").any():
            cnn_note = "CNN: CSV marks **not_run** (PyTorch missing or error)."
        elif "macro_f1" in cr.columns and cr["macro_f1"].astype(str).str.len().gt(0).any():
            cnn_note = "CNN: real metrics in `lightweight_cnn_baseline_real.csv` + `lightweight_cnn_comparison_real.pdf`."
        else:
            cnn_note = "CNN: CSV present; inspect `lightweight_cnn_baseline_real.csv`."
    elif _exists(cnn_un):
        cnn_note = "CNN: unavailable — see `lightweight_cnn_unavailable_report.md`."
    else:
        cnn_note = "CNN: not executed yet (`run_lightweight_cnn_baseline.py`)."

    cnn_summary_lines: list[str] = []
    if _exists(cnn_real):
        cr = pd.read_csv(cnn_real)
        if "status" in cr.columns and cr["status"].eq("ok").any():
            ok = cr[cr["status"] == "ok"]
            for _, r in ok.iterrows():
                cnn_summary_lines.append(
                    f"  - {r['dataset']} / {r['feature_space']} "
                    f"(n_feat={r['num_features']}): Macro-F1={r['macro_f1']}, "
                    f"FPR={r['fpr']}, MCC={r['mcc']}, PR-AUC={r['pr_auc']}, "
                    f"latency={r['latency_ms_mean']}ms, size={r['model_size_mb']}MB, "
                    f"train={r['training_time_sec']}s"
                )
    cnn_summary = "\n".join(cnn_summary_lines) if cnn_summary_lines else "  - (no ok rows)"
    cnn_datasets = ""
    if _exists(cnn_real):
        cr2 = pd.read_csv(cnn_real)
        if "dataset" in cr2.columns and "status" in cr2.columns:
            cnn_datasets = ", ".join(
                sorted(set(cr2[cr2["status"] == "ok"]["dataset"].astype(str)))
            )

    (R / "paper_insertion_plan.md").write_text(
        f"""# Paper insertion plan (Round 2 — tau + UNSW full baseline + CNN)

## Main text
1. **Section 4.9 / limitations (m1)**: Full tau sensitivity on UNSW-NB15 and Edge-IIoTset with held-out test metrics — cite `tau_sensitivity_all_datasets_completed.csv` and `tau_sensitivity_full_macro_f1.pdf` / `tau_sensitivity_full_fpr.pdf`. Edge τ∈{{0.70,0.80,0.90,0.95}} were **all retrained from scratch this round** (`--force-rerun-edge-all-taus`; provenance fields in each snapshot). TON-IoT partial columns are inherited from `tau_sensitivity_main.json` (ECE/FPR not stored there); state explicitly or move TON-only rows to Appendix.
2. **Section 3.7 (M2)**: Completed structure table `lightgbm_structure_diagnostics_completed.pdf/png` — supports “fewer features ≠ faster/smaller trees”.
3. **Section 4.8 (M4) — synthetic study scope**: Explicitly frame the synthetic experiment as a **controlled stress test** (isolating a mechanism under known generative assumptions), **not** a real-benchmark performance forecast. Add one guarded sentence + a limitation note; no extrapolation of synthetic numbers to TON/UNSW/Edge.
4. **Section 4.12 / Appendix (M6)**: Lightweight 1D-CNN baseline from `lightweight_cnn_baseline_real.csv` (real runs, datasets: {cnn_datasets}) with `lightweight_cnn_comparison_real.pdf`; compare to LXE-IDS-Final without replacing canonical numbers.

## Appendix
- Per-tau JSON snapshots (with `run_random_state`/`run_timestamp_utc`/`run_git_commit`): `outputs/revision/json/tausens_rerun_*.json`
- Revision-only final models: `outputs/revision/models/tausens_*_final.joblib`; CNN models `outputs/revision/models/cnn/`

## Response letter only
- Anchor comparison notes if tau=0.90 deviates slightly from canonical `*_final_evaluation.json` (re-tuning variance).
- M4 controlled-stress-test wording (see `response_to_reviewer_draft.md`).

## Paste-ready LaTeX (English)

```latex
We additionally report a full held-out evaluation tau sweep on UNSW-NB15 and Edge-IIoTset for $\\tau\\in\\{{0.70,0.80,0.90,0.95\\}}$ under the same leakage-aware protocol, persisting results only in supplementary revision artifacts (CSV/JSON under `outputs/revision/`). This addresses reviewer concerns that earlier multibench JSON recorded stage geometry without persisting final test metrics. We treat $\\tau=0.90$ as a fixed conservative default and provide post-hoc sensitivity diagnostics rather than claiming a universally optimal redundancy threshold across benchmarks.
```

```latex
To support the lightweight discussion, we train a revision-only UNSW-NB15 full-feature LightGBM baseline under the same RandomizedSearchCV protocol and report tree-structure statistics alongside LXE-IDS Final. This makes explicit that inference latency and on-disk size are dominated by ensemble complexity (trees/leaves/splits), so input-dimensionality reduction does not guarantee faster or smaller models after independent re-tuning.
```

```latex
The synthetic experiment in Section 4.8 is a \\emph{{controlled stress test}}: it isolates a single mechanism under explicitly specified generative assumptions, and is intended to probe behavior in a setting where the ground-truth structure is known. It is \\emph{{not}} a forecast of real-benchmark performance; we therefore do not extrapolate its numerical outcomes to the TON-IoT, UNSW-NB15, or Edge-IIoTset results, which remain our empirical evidence base.
```

## Artifact status (auto)
- Tau: {tau_note}
- Structure: {struct_note}
- CNN: {cnn_note}
- CNN per-dataset (real, ok rows):
{cnn_summary}

""",
        encoding="utf-8",
    )

    (R / "response_to_reviewer_draft.md").write_text(
        r"""# Response to reviewers (Round 2 update — m1 / M1 / M2 / M3 / M4 / M5 / M6 / Q2–Q4)

## m1 — Full tau sensitivity on UNSW/Edge

- **Reviewer concern:** Earlier evidence mixed stage-only JSON with incomplete test reporting for auxiliary benchmarks.
- **Response:** We reran the full LXE-IDS pipeline per $\tau\in\{0.70,0.80,0.90,0.95\}$ for UNSW-NB15 and Edge-IIoTset, including final re-tuning, calibration selection on `val_calib`, and held-out test evaluation. **Edge-IIoTset was retrained from scratch for all four $\tau$ this round** (deterministic seed 42; each snapshot stores `run_random_state`/`run_timestamp_utc`/`run_git_commit`). Outputs are revision-only and do not overwrite canonical tables.
- **Action taken:** `scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py --force-rerun-edge-all-taus`
- **New evidence / artifact:** `outputs/revision/tables/tau_sensitivity_full_rerun_unsw_edge.csv`, `tau_sensitivity_all_datasets_completed.csv`, figures `tau_sensitivity_full_*.pdf`, report `tau_sensitivity_full_rerun_report.md`.
- **Honest note (Edge extremes):** Edge attains Macro-F1$\approx$1.0 / FPR$\approx$0.0 across all $\tau$. We attribute this to an easy/separable split with protocol-field dominance, **not** universal perfection; this is stated explicitly in the report (§7) and limitations.
- **Manuscript location:** Section 4.9 / Appendix + limitations on fixed $\tau$.

## M1 — Score(k) degeneration

- **Reviewer concern:** Score(k) may be a degenerate / trivial selector at small effective k.
- **Response:** We provide the original effective-k table and an expanded-candidate diagnostic. Score(k) is positioned as a **compact validation rule at small $K_\mathrm{eff}$**, not a general-purpose optimizer.
- **New evidence / artifact:** `score_original_keff.csv`, `score_expanded_candidates.csv`, `score_degeneracy_analysis.md`, `score_expanded_interpretation.md`, figures `score_expanded_*`.
- **Manuscript location:** Method (feature selection) + limitation.

## M2 — UNSW full-feature baseline for structure argument

- **Reviewer concern:** Missing full-model file weakened latency/size comparisons.
- **Response:** We trained a revision-only UNSW-NB15 LightGBM-full baseline (same CV protocol) and merged a completed structure diagnostics table.
- **Action taken:** `scripts/revision_experiments/run_unsw_lightgbm_full_baseline_revision.py`
- **New evidence / artifact:** `outputs/revision/models/baseline_aux_lightgbm_full.joblib`, `unsw_lightgbm_full_baseline_metrics.csv`, `lightgbm_structure_diagnostics_completed.csv`, `lightgbm_latency_vs_structure_completed.pdf`, reports `unsw_full_baseline_training_report.md`, `lightweight_structure_completed_interpretation.md`.
- **Key point:** Latency/size are governed by **ensemble structure** (trees/leaves/splits); fewer input features does not guarantee a faster/smaller model after independent re-tuning.
- **Manuscript location:** Section 3.7 + M2 discussion.

## M3 — SHAP two-role isolation (downgraded to protocol safeguard)

- **Reviewer concern:** Is the global/local SHAP role isolation actually doing work?
- **Response (honest):** Ablation shows global SHAP rankings are **highly consistent** with vs. without isolation (Spearman 0.90–1.0, top-5 overlap = 1.0). We therefore **downgrade** the role isolation from a performance driver to a **protocol safeguard** (prevents misuse/leakage between explanation roles), and say so explicitly.
- **New evidence / artifact:** `shap_role_isolation_ablation.csv`, `shap_role_isolation_interpretation.md`, figure `shap_role_isolation_similarity.png`.
- **Manuscript location:** Method note / Appendix (no over-claim).

## M4 — Synthetic study is a controlled stress test (scope correction)

- **Reviewer concern:** The synthetic experiment may be read as biased evidence / a real-benchmark forecast.
- **Response:** We reframe the synthetic study explicitly as a **controlled stress test**: it isolates a single mechanism under **known generative assumptions** to probe behavior where ground truth is controlled. It is **not** a forecast of real-benchmark performance, and we **do not extrapolate** its numbers to TON-IoT / UNSW-NB15 / Edge-IIoTset, which remain the empirical evidence base. We add one guarded sentence in-text and a limitation note.
- **Action taken:** Wording change only (no data fabrication); paste-ready LaTeX in `paper_insertion_plan.md`.
- **Manuscript location:** Section 4.8 + limitations.

## M5 — UNSW FPR / alert fatigue (post-hoc diagnostic)

- **Reviewer concern:** A default 0.5 threshold on UNSW may cause alert fatigue.
- **Response:** We provide a threshold sweep, operating points, and deployment-prior precision. At the default 0.5 threshold, UNSW shows FPR$\approx$0.155 and **alert precision $\approx$0.058 at a 1% attack prior** (i.e. heavy alert fatigue); higher thresholds (e.g. $\approx$0.94) lift 1%-prior alert precision to $\approx$0.51. We state clearly that this sweep **uses held-out test labels only as a post-hoc diagnostic** and is **not** used to tune the deployed pipeline.
- **New evidence / artifact:** `threshold_operating_points_all_datasets.csv`, `unsw_operating_points.csv`, `unsw_threshold_sweep.csv`, `unsw_alert_fatigue_analysis.md`, figures `fpr_tpr_threshold_*`, `alert_precision_prior_*`, `unsw_alert_precision_prior_curve.*`.
- **Manuscript location:** Section 4 (deployment/operating points) + limitation.

## M6 — Lightweight deep baseline (real 1D-CNN)

- **Reviewer concern:** Need at least one lightweight deep baseline.
- **Response:** We train a small CPU 1D-CNN (`Conv1d→ReLU→BatchNorm→Conv1d→ReLU→GAP→Dense`, BCEWithLogits, seed 42) on the **same leakage-aware splits** for **TON-IoT, UNSW-NB15, and Edge-IIoTset**, in both the `full` and `topk_lxe` feature spaces. The CNN is **weaker than LXE-IDS-Final** on TON-IoT (e.g. full Macro-F1$\approx$0.775 vs 0.997) and UNSW-NB15 (full $\approx$0.822 vs 0.900), supporting boosted trees as strong tabular IDS learners; on Edge it also saturates on the `full` space. We do not claim CNNs are inherently inferior—only that they are not free wins at this budget on these tabular flow features.
- **Action taken:** `scripts/revision_experiments/run_lightweight_cnn_baseline.py --datasets main aux edge`
- **New evidence / artifact:** `lightweight_cnn_baseline_real.csv`, `lightweight_cnn_comparison_real.pdf`, `lightweight_cnn_real_interpretation.md`, models under `outputs/revision/models/cnn/`.
- **Manuscript location:** Baselines / Appendix.

## Q2 — mRMR comparison (TON-IoT)

- **Response (measured):** mRMR (single MI-based redundancy term, no type registry, no SHAP stage) is **slightly below** MI-only and LXE-IDS on TON-IoT (Macro-F1 0.9955 vs 0.9968 vs 0.9972). Differences are small; we frame mRMR as "slightly weaker", not "substantially worse".
- **New evidence / artifact:** `ton_iot_mrmr_diagnostics.csv`, `ton_iot_feature_selection_comparison.csv`, `mrmr_diagnostics.md`.

## Q3 — Local SHAP FP/TP (illustration, not validation)

- **Response (honest):** We provide a local-SHAP similarity diagnostic across TP/TN/FP/FN and a single FP–TP pair illustration. We **explicitly acknowledge** that SHAP explains **model evidence**, not ground-truth correctness; the FP/TP analysis is a qualitative illustration, not an exhaustive case study or a correctness proof.
- **New evidence / artifact:** `shap_local_similarity_ablation.csv`, `local_shap_error_case_diagnostics.csv`, `local_shap_limitations.md`, figure `local_shap_similarity_fp_tp.png`.

## Q4 — Port/protocol field decision (method audit)

- **Response:** We document a semi-automated decision protocol for protocol/port fields (TON-IoT keeps ports; Edge removes tcp/udp ports). We list the TON-IoT port retention as a **limitation** (kept without a dedicated port-ablation), to be written into the method audit.
- **New evidence / artifact:** `protocol_field_shortcut_audit.csv`, `port_protocol_shortcut_decision_protocol.md`.

""",
        encoding="utf-8",
    )

    files_round2 = [
        "scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py",
        "scripts/revision_experiments/run_unsw_lightgbm_full_baseline_revision.py",
        "scripts/revision_experiments/run_lightweight_cnn_baseline.py",
        "scripts/revision_experiments/revision_lgbm_structure.py",
        "scripts/revision_experiments/update_revision_docs_round2.py",
        "scripts/revision_experiments/revision_paths.py",
    ]

    done = []
    pending = []
    if _exists(tau_rerun):
        done.append("Task1 tau full rerun (aux/edge) CSV generated")
    else:
        pending.append("Task1: run `python scripts/revision_experiments/run_tau_sensitivity_full_rerun_aux_edge.py` (long runtime)")
    if _exists(unsw_met):
        done.append("Task2 UNSW full baseline + structure table")
    else:
        pending.append("Task2: run `python scripts/revision_experiments/run_unsw_lightgbm_full_baseline_revision.py`")
    if _exists(cnn_real):
        cr = pd.read_csv(cnn_real)
        if "status" in cr.columns and cr["status"].eq("ok").any():
            done.append("Task3 CNN real run")
        elif "status" in cr.columns and cr["status"].eq("not_run").all():
            pending.append("Task3: PyTorch missing — see lightweight_cnn_unavailable_report.md")
        else:
            pending.append("Task3: CNN CSV present; verify status column")
    elif _exists(cnn_un):
        pending.append("Task3: PyTorch unavailable")
    else:
        pending.append("Task3: CNN script not executed")

    (R / "final_revision_experiment_report.md").write_text(
        f"""# Final revision experiment report (Round 2)

## New / modified files (engineering)
{chr(10).join('- ' + f for f in files_round2)}

## Completed vs pending
### Likely completed (if you ran the runners)
{chr(10).join('- ' + x for x in done) or '- (none detected yet)'}

### Pending / manual
{chr(10).join('- ' + x for x in pending)}

## Round-2 execution summary (this run)
- **Tau (m1)**: Edge-IIoTset τ∈{{0.70,0.80,0.90,0.95}} **all retrained from scratch** via `--force-rerun-edge-all-taus`; UNSW(aux) merged from JSON snapshots. Completed table has TON+UNSW+Edge rows; each fresh snapshot carries `run_random_state`/`run_timestamp_utc`/`run_git_commit`.
- **CNN (M6)**: real 1D-CNN executed on **{cnn_datasets}** (full + topk_lxe). Per-dataset summary:
{cnn_summary}
- **M4**: synthetic study reframed as a **controlled stress test** (response letter + paper plan), no extrapolation to real benchmarks.

## Impact on claims
- **Score(k)**: unchanged positioning (compact validation rule).
- **Lightweight**: strengthen with **completed** structure evidence; avoid “always faster” language.
- **Tau**: position $\\tau=0.90$ as a **fixed conservative default + sensitivity appendix**; Edge saturation flagged honestly.
- **CNN**: weaker than LXE-IDS-Final on TON/UNSW → reinforces boosted-tree strength; frame contributions as interpretability/calibration/compression-first, not raw-accuracy supremacy.

## LaTeX / PDF
- Not modified in this round (`paper/lxe_ids_body.tex` untouched). M4/M5/M6 paste-ready wording is staged in `paper_insertion_plan.md` and `response_to_reviewer_draft.md`.

## Honesty
- Any metric that harms relative standing is still written to CSVs; do not cherry-pick in prose.
- Edge Macro-F1=1/FPR=0 (both LightGBM and CNN) is reported with an explicit easy-split caveat.

""",
        encoding="utf-8",
    )

    print("Updated:", R / "paper_insertion_plan.md")
    print("Updated:", R / "response_to_reviewer_draft.md")
    print("Updated:", R / "final_revision_experiment_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
