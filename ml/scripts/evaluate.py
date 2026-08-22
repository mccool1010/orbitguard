"""
Evaluation pipeline for the OrbitGuard anomaly detector.

Builds a labelled test set from synthetic telemetry, trains the Isolation
Forest on a held-out training split, runs predictions on the unseen test
split, and reports precision, recall, F1 score, and a confusion matrix.

Run from the project root:
    python -m ml.scripts.evaluate

What each metric means in this context
---------------------------------------
True Positive  (TP) – anomaly correctly flagged   → operator investigates a real fault
False Positive (FP) – normal reading flagged       → unnecessary alert (alert fatigue)
False Negative (FN) – anomaly missed               → silent failure (dangerous)
True Negative  (TN) – normal reading, no flag      → correct, quiet operation

Precision  = TP / (TP + FP)
  "Of all the readings we flagged, what fraction were genuinely anomalous?"
  Low precision → many false alarms; operators stop trusting the system.

Recall     = TP / (TP + FN)
  "Of all the genuine anomalies, what fraction did we catch?"
  Low recall → silent failures; missed faults can be catastrophic in space.

F1 Score   = 2 × (Precision × Recall) / (Precision + Recall)
  Harmonic mean; useful when you care about both metrics equally.
  For spacecraft safety, recall usually matters more than precision.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root (two levels above this file) is on sys.path so that
# both `python -m ml.scripts.evaluate` and `python ml/scripts/evaluate.py`
# resolve the `ml` and `backend` packages correctly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from ml.data.synthetic import FEATURE_COLUMNS, SCENARIOS, generate_anomalies, generate_normal, generate_scenario
from ml.detector.isolation_forest import IsolationForestDetector

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_NORMAL      = 800   # normal samples used to fit the model
TEST_NORMAL       = 200   # held-out normal samples  (label = 0)
TEST_PER_SCENARIO =  25   # anomalous samples per scenario key (8 keys total)

# Seeds chosen so training and test draws never overlap
SEED_TRAIN               = 0
SEED_TEST_NORMAL         = 42
SEED_TEST_SCENARIO_BASE  = 200  # scenario i gets seed 200+i


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[int, int, int, int]:
    """Return (TP, FP, FN, TN) from boolean arrays."""
    tp = int(np.sum( y_true &  y_pred))
    fp = int(np.sum(~y_true &  y_pred))
    fn = int(np.sum( y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    return tp, fp, fn, tn


def _precision(tp: int, fp: int) -> float:
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def _recall(tp: int, fn: int) -> float:
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def _f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return 2 * precision * recall / denom if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    # ------------------------------------------------------------------
    # 1. Build datasets
    # ------------------------------------------------------------------
    df_train = generate_normal(n_samples=TRAIN_NORMAL, seed=SEED_TRAIN)
    X_train  = df_train[FEATURE_COLUMNS].to_numpy()

    df_test_normal = generate_normal(n_samples=TEST_NORMAL, seed=SEED_TEST_NORMAL)
    df_test_normal["scenario"] = "normal"
    df_test_normal["severity"] = "normal"

    scenario_frames: list[pd.DataFrame] = []
    for i, key in enumerate(SCENARIOS):
        df_s = generate_scenario(key, n_samples=TEST_PER_SCENARIO, seed=SEED_TEST_SCENARIO_BASE + i)
        scenario_frames.append(df_s)
    df_test_anomaly = pd.concat(scenario_frames, ignore_index=True)

    df_test = pd.concat([df_test_normal, df_test_anomaly], ignore_index=True)

    X_test = df_test[FEATURE_COLUMNS].to_numpy()
    y_true = (df_test["severity"] != "normal").to_numpy()

    # ------------------------------------------------------------------
    # 2. Train
    # ------------------------------------------------------------------
    detector = IsolationForestDetector(feature_names=FEATURE_COLUMNS)
    detector.fit(X_train)

    # ------------------------------------------------------------------
    # 3. Predict on the held-out test set
    # ------------------------------------------------------------------
    y_pred = detector.predict_batch(X_test)
    df_test = df_test.assign(predicted_anomaly=y_pred)

    # ------------------------------------------------------------------
    # 4. Compute overall metrics
    # ------------------------------------------------------------------
    tp, fp, fn, tn = _confusion_matrix(y_true, y_pred)
    precision = _precision(tp, fp)
    recall    = _recall(tp, fn)
    f1        = _f1(precision, recall)

    # ------------------------------------------------------------------
    # 5. Report — overall
    # ------------------------------------------------------------------
    fault_types     = dict.fromkeys(spec.name for spec in SCENARIOS.values())  # stable order
    n_anomaly_total = TEST_PER_SCENARIO * len(SCENARIOS)
    total           = TEST_NORMAL + n_anomaly_total
    sep             = "-" * 58

    print()
    print("  OrbitGuard - Anomaly Detector Evaluation")
    print(sep)
    print(f"  Training samples  : {TRAIN_NORMAL} normal")
    print(f"  Test samples      : {TEST_NORMAL} normal + {n_anomaly_total} anomalous ({total} total)")
    print(f"  Fault types       : {', '.join(fault_types)}")
    print(f"  Severity tiers    : severe (extreme), moderate (subtle/overlapping)")
    print(sep)

    print()
    print("  Overall Confusion Matrix")
    print()
    print("                   Predicted")
    print("                 Normal  Anomaly")
    print(f"  Actual Normal    {tn:4d}     {fp:4d}    <- False Positives (unnecessary alerts)")
    print(f"  Actual Anomaly   {fn:4d}     {tp:4d}    <- True Positives  (caught faults)")
    print()
    print(f"    TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print()
    print(sep)
    print(f"  Precision : {precision:.3f}  (of all flags raised, {precision*100:.1f}% were real)")
    print(f"  Recall    : {recall:.3f}  (of all anomalies, {recall*100:.1f}% were caught)")
    print(f"  F1 Score  : {f1:.3f}  (harmonic mean of precision & recall)")
    print(sep)

    # ------------------------------------------------------------------
    # 6. Report — fault x severity breakdown
    # ------------------------------------------------------------------
    print()
    print("  Detection Rate by Fault Type and Severity")
    print()
    print(f"  {'Fault':<20}  {'Severity':<10}  {'Samples':>7}  {'Detected':>8}  {'Missed':>6}  {'Recall':>7}")
    print(f"  {'-'*20}  {'-'*10}  {'-'*7}  {'-'*8}  {'-'*6}  {'-'*7}")

    for fault in fault_types:
        for severity in ("severe", "moderate"):
            mask  = (df_test["scenario"] == fault) & (df_test["severity"] == severity)
            n     = int(mask.sum())
            if n == 0:
                continue
            caught    = int((mask & df_test["predicted_anomaly"]).sum())
            missed    = n - caught
            sc_recall = caught / n
            flag = "  [!]" if sc_recall < 0.80 else ""
            print(f"  {fault:<20}  {severity:<10}  {n:>7}  {caught:>8}  {missed:>6}  {sc_recall:>6.1%}{flag}")
        print()  # blank line between fault types

    # Guidance blurbs
    if recall < 0.80:
        print("  [!] Overall recall is below 80% -- consider lowering the anomaly")
        print("      threshold or increasing contamination in the detector.")
        print()
    if precision < 0.50:
        print("  [!] Precision is below 50% -- more than half of alerts are")
        print("      false alarms; consider tightening the threshold.")
        print()


if __name__ == "__main__":
    main()
