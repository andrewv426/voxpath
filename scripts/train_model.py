#!/usr/bin/env python3
"""Train and export the VoxPath Parkinson's voice classifier.

Data: UCI "Parkinsons" (Little et al. 2007/2008), 195 sustained-vowel recordings
from 32 subject IDs. Run scripts/fetch_dataset.py first.

Only the 10 features the C++/Wasm extractor computes live are used (the list is
read from src/ModelFeatures.h, so the two cannot drift apart). Recordings from
the same person are never split across train and test: every number reported
here comes from subject-grouped cross-validation.

Outputs
  web/public/voxpath_model.onnx   model used by the native engine and the web app
  results/metrics.json            grouped-CV metrics, baseline, model comparison

    python scripts/train_model.py
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import sklearn
from onnx import TensorProto, helper, numpy_helper
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "parkinsons" / "parkinsons.data"
MODEL_OUT = ROOT / "web" / "public" / "voxpath_model.onnx"
METRICS_OUT = ROOT / "results" / "metrics.json"
FEATURE_HEADER = ROOT / "src" / "ModelFeatures.h"

# Ratio-type measures are right-skewed: model them in log space. HNR is already in dB.
LINEAR_FEATURES = {"HNR"}
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
OUTER_FOLDS = 5
REPEATS = 20
INNER_FOLDS = 4
THRESHOLD = 0.5
EPS = 1e-6

warnings.filterwarnings("ignore", category=UserWarning)


def model_features() -> list:
    """The extractor's feature order, parsed from src/ModelFeatures.h."""
    text = FEATURE_HEADER.read_text()
    block = re.search(r"kModelFeatureNames\s*=\s*\{(.*?)\};", text, re.S).group(1)
    names = re.findall(r'"([^"]+)"', block)
    count = int(re.search(r"kNumModelFeatures\s*=\s*(\d+)", text).group(1))
    assert len(names) == count, "kModelFeatureNames does not match kNumModelFeatures"
    return names


def load_dataset(features: list):
    if not DATA.exists():
        sys.exit(f"{DATA} not found: run `python scripts/fetch_dataset.py` first")
    df = pd.read_csv(DATA)
    df["subject"] = df["name"].str.extract(r"phon_R01_(S\d+)_\d+", expand=False)
    assert df["subject"].notna().all(), "unexpected recording name format"
    assert (df.groupby("subject")["status"].nunique() == 1).all(), "a subject has mixed labels"
    missing = [f for f in features if f not in df.columns]
    assert not missing, f"features not in dataset: {missing}"
    return df


def log_mask(columns: list) -> np.ndarray:
    return np.array([c not in LINEAR_FEATURES for c in columns])


class ClipLog(BaseEstimator, TransformerMixin):
    """Clamp each feature to the range seen in training, then log the ratio features.

    Clamping keeps live measurements from a different microphone or room (for
    example a near-perfect synthetic vowel with almost zero jitter) from being
    extrapolated far outside the data the model was fitted on.
    """

    def __init__(self, mask=None):
        self.mask = mask

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.lo_, self.hi_ = X.min(axis=0), X.max(axis=0)
        return self

    def transform(self, X):
        x = np.clip(np.asarray(X, dtype=np.float64), self.lo_, self.hi_)
        x[:, self.mask] = np.log(np.maximum(x[:, self.mask], EPS))
        return x


def logistic_pipeline(columns: list, C: float) -> Pipeline:
    return Pipeline([
        ("log", ClipLog(log_mask(columns))),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=10000)),
    ])


def choose_C(X, y, groups, columns, seed) -> float:
    """Pick C by subject-grouped inner CV on the training subjects only.

    The criterion is class-balanced log-loss rather than AUC: AUC ignores the
    probability scale, so it cannot tell strong regularisation (every output
    near 0.5) from a model whose displayed probabilities mean something.
    """
    inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    splits = [(tr, te) for tr, te in inner.split(X, y, groups) if len(np.unique(y[te])) == 2]
    best_c, best_loss = C_GRID[0], np.inf
    for C in C_GRID:
        losses = []
        for tr, te in splits:
            model = logistic_pipeline(columns, C).fit(X[tr], y[tr])
            weights = compute_sample_weight("balanced", y[te])
            losses.append(log_loss(y[te], model.predict_proba(X[te])[:, 1], sample_weight=weights, labels=[0, 1]))
        if losses and np.mean(losses) < best_loss:
            best_c, best_loss = C, float(np.mean(losses))
    return best_c


class NestedLogistic:
    """Logistic regression whose C is tuned by inner grouped CV inside each training fold."""

    def __init__(self, columns, seed=0):
        self.columns, self.seed = columns, seed

    def fit(self, X, y, groups):
        self.C_ = choose_C(X, y, groups, self.columns, self.seed)
        self.model_ = logistic_pipeline(self.columns, self.C_).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def fixed(estimator):
    class Fixed:
        def fit(self, X, y, groups):
            self.model_ = clone(estimator).fit(X, y)
            return self

        def predict_proba(self, X):
            return self.model_.predict_proba(X)
    return Fixed()


def binary_metrics(y, p):
    assert np.all(np.isfinite(p)), "non-finite probability"
    pred = (p >= THRESHOLD).astype(int)
    pos, neg = y == 1, y == 0
    both = pos.any() and neg.any()  # some test folds contain no healthy subject
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if both else np.nan,
        "roc_auc": roc_auc_score(y, p) if both else np.nan,
        "sensitivity": pred[pos].mean() if pos.any() else np.nan,
        "specificity": (1 - pred[neg]).mean() if neg.any() else np.nan,
    }


def summarize(rows):
    out = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows], dtype=float)
        vals = vals[~np.isnan(vals)]
        out[key] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)), 4), "n": int(len(vals))}
    return out


def grouped_cv(make_model, X, y, groups, subjects, repeats=REPEATS, grouped=True):
    """Repeated (stratified) subject-grouped K-fold.

    Returns per-fold recording-level metrics, plus per-repeat pooled
    out-of-fold metrics at recording and subject level (subject score =
    mean probability over that subject's recordings).
    """
    fold_rows, pooled_rows, subject_rows, chosen_c = [], [], [], []
    for seed in range(repeats):
        if grouped:
            splits = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y, groups)
        else:
            splits = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y)
        oof = np.zeros(len(y))
        for tr, te in splits:
            model = make_model(seed).fit(X[tr], y[tr], groups[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
            fold_rows.append(binary_metrics(y[te], oof[te]))
            if hasattr(model, "C_"):
                chosen_c.append(model.C_)
        pooled_rows.append(binary_metrics(y, oof))
        subj = pd.DataFrame({"s": subjects, "y": y, "p": oof}).groupby("s").agg(y=("y", "first"), p=("p", "mean"))
        subject_rows.append(binary_metrics(subj["y"].to_numpy(), subj["p"].to_numpy()))
    result = {
        "per_fold": summarize(fold_rows),
        "pooled_out_of_fold": summarize(pooled_rows),
        "subject_level": summarize(subject_rows),
    }
    if chosen_c:
        values, counts = np.unique(chosen_c, return_counts=True)
        result["chosen_C_counts"] = {str(v): int(c) for v, c in zip(values, counts)}
    return result


def leave_one_subject_out(X, y, groups, columns):
    oof = np.zeros(len(y))
    for subject in np.unique(groups):
        te = groups == subject
        model = NestedLogistic(columns).fit(X[~te], y[~te], groups[~te])
        oof[te] = model.predict_proba(X[te])[:, 1]
    subj = pd.DataFrame({"s": groups, "y": y, "p": oof}).groupby("s").agg(y=("y", "first"), p=("p", "mean"))
    round4 = lambda d: {k: round(float(v), 4) for k, v in d.items()}
    return {"recording_level": round4(binary_metrics(y, oof)),
            "subject_level": round4(binary_metrics(subj["y"].to_numpy(), subj["p"].to_numpy()))}


def majority_baseline(y, groups):
    rows = []
    for seed in range(REPEATS):
        for tr, te in StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed).split(y, y, groups):
            majority = int(np.mean(y[tr]) >= 0.5)
            rows.append(binary_metrics(y[te], np.full(len(te), float(majority))))
    out = summarize(rows)
    out["roc_auc"] = {"mean": 0.5, "std": 0.0, "n": out["roc_auc"]["n"], "note": "constant score"}
    return out


# ---------------------------------------------------------------------------
# ONNX export: log transform, standardisation and the linear model in one graph
# built from standard ops only (portable to onnxruntime-web).
# ---------------------------------------------------------------------------
def export_onnx(pipeline: Pipeline, columns: list, path: Path, metadata: dict) -> onnx.ModelProto:
    mask = log_mask(columns)
    cliplog, scaler, clf = pipeline.named_steps["log"], pipeline.named_steps["scale"], pipeline.named_steps["clf"]
    n = len(columns)
    weights = np.zeros((n, 2), dtype=np.float32)
    weights[:, 1] = clf.coef_[0]
    bias = np.array([0.0, clf.intercept_[0]], dtype=np.float32)  # softmax([0, z]) = [1 - sigmoid(z), sigmoid(z)]

    inits = [
        numpy_helper.from_array(cliplog.lo_.astype(np.float32), "train_min"),
        numpy_helper.from_array(cliplog.hi_.astype(np.float32), "train_max"),
        numpy_helper.from_array(mask, "log_mask"),
        numpy_helper.from_array(np.full(n, EPS, dtype=np.float32), "eps"),
        numpy_helper.from_array(scaler.mean_.astype(np.float32), "mean"),
        numpy_helper.from_array(scaler.scale_.astype(np.float32), "scale"),
        numpy_helper.from_array(weights, "weights"),
        numpy_helper.from_array(bias, "bias"),
    ]
    nodes = [
        helper.make_node("Max", ["features", "train_min"], ["above_min"]),
        helper.make_node("Min", ["above_min", "train_max"], ["clamped"]),
        helper.make_node("Max", ["clamped", "eps"], ["positive"]),
        helper.make_node("Log", ["positive"], ["logged"]),
        helper.make_node("Where", ["log_mask", "logged", "clamped"], ["transformed"]),
        helper.make_node("Sub", ["transformed", "mean"], ["centered"]),
        helper.make_node("Div", ["centered", "scale"], ["standardized"]),
        helper.make_node("MatMul", ["standardized", "weights"], ["linear"]),
        helper.make_node("Add", ["linear", "bias"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "voxpath_parkinsons_voice",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", n])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch", 2])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="voxpath")
    model.ir_version = 8  # readable by older onnxruntime / onnxruntime-web builds
    model.doc_string = ("Parkinson's voice screening research demo (not a diagnostic device). Input: raw voice "
                        "measures in feature_names order. Output: [P(healthy), P(Parkinson's)].")
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(model, full_check=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return model


def onnx_parity(path: Path, pipeline: Pipeline, X: np.ndarray) -> float:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(["probabilities"], {"features": X.astype(np.float32)})[0]
    want = pipeline.predict_proba(X)
    return float(np.max(np.abs(got - want)))


def main() -> int:
    features = model_features()
    df = load_dataset(features)
    X = df[features].to_numpy(dtype=np.float64)
    y = df["status"].to_numpy()
    groups = df["subject"].to_numpy()
    n_subjects = df.groupby("subject")["status"].first()
    print(f"{len(df)} recordings, {len(n_subjects)} subjects "
          f"({int(n_subjects.sum())} PD, {int((n_subjects == 0).sum())} healthy)")
    print("features:", ", ".join(features))

    # 1. Headline: nested, subject-grouped CV of the deployed model
    print("\nnested grouped CV (logistic regression) ...")
    headline = grouped_cv(lambda seed: NestedLogistic(features, seed), X, y, groups, groups)
    loso = leave_one_subject_out(X, y, groups, features)
    baseline = majority_baseline(y, groups)

    # 2. Comparison on the same folds (fixed hyperparameters; secondary)
    log_scale = lambda est: Pipeline([("log", ClipLog(log_mask(features))),
                                      ("scale", StandardScaler()), ("clf", est)])
    candidates = {
        "random_forest": fixed(RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                      class_weight="balanced", random_state=0)),
        "gradient_boosting": fixed(GradientBoostingClassifier(random_state=0)),
        "mlp_8_hidden": fixed(log_scale(MLPClassifier(hidden_layer_sizes=(8,), alpha=1.0, max_iter=5000,
                                                      random_state=0))),
    }
    comparison = {"logistic_regression (deployed)": headline["per_fold"]}
    for name, model in candidates.items():
        print(f"comparison: {name} ...")
        comparison[name] = grouped_cv(lambda seed, m=model: m, X, y, groups, groups)["per_fold"]

    all_cols = [c for c in df.columns if c not in ("name", "status", "subject")]
    X_all = df[all_cols].to_numpy(dtype=np.float64)
    print("reference: all 22 dataset features ...")
    nonlinear = {"RPDE", "DFA", "spread1", "spread2", "D2", "PPE"}
    all_mask_cols = [c if c not in nonlinear else "HNR" for c in all_cols]  # leave signed/bounded measures linear
    all_features_ref = grouped_cv(lambda seed: NestedLogistic(all_mask_cols, seed), X_all, y, groups, groups)
    print("contrast: row-level (subject-leaking) CV ...")
    leaky = grouped_cv(lambda seed: NestedLogistic(features, seed), X, y, groups, groups, grouped=False)

    # 3. Final model on all recordings; C by grouped CV over all subjects
    final_c = choose_C(X, y, groups, features, seed=0)
    final = logistic_pipeline(features, final_c).fit(X, y)

    # 4. Export + validation (checker, and onnxruntime vs scikit-learn)
    metadata = {
        "feature_names": ",".join(features),
        "log_transformed": ",".join(f for f in features if f not in LINEAR_FEATURES),
        "output": "probabilities[:, 0] = P(healthy), probabilities[:, 1] = P(Parkinson's)",
        "model": f"logistic regression (L2, C={final_c}, class_weight=balanced) on log/standardised features",
        "dataset": "UCI Parkinsons (Little et al. 2007/2008), 195 recordings, 32 subject IDs",
        "grouped_cv_roc_auc": f"{headline['per_fold']['roc_auc']['mean']:.3f} +- {headline['per_fold']['roc_auc']['std']:.3f}",
        "disclaimer": "Research demo. Not a diagnostic or medical device.",
    }
    model = export_onnx(final, features, MODEL_OUT, metadata)

    # Parity on held-out subjects: train on 80 % of subjects, export, compare on the rest
    tr, te = next(StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=123).split(X, y, groups))
    holdout = logistic_pipeline(features, final_c).fit(X[tr], y[tr])
    tmp_path = ROOT / "results" / ".parity_tmp.onnx"
    export_onnx(holdout, features, tmp_path, metadata)
    holdout_diff = onnx_parity(tmp_path, holdout, X[te])
    tmp_path.unlink()
    final_diff = onnx_parity(MODEL_OUT, final, X)
    assert holdout_diff < 1e-5 and final_diff < 1e-5, (holdout_diff, final_diff)

    coefs = dict(zip(features, np.round(final.named_steps["clf"].coef_[0], 4).tolist()))
    metrics = {
        "dataset": {
            "name": "UCI Parkinsons (Oxford Parkinson's Disease Detection Dataset)",
            "url": "https://archive.ics.uci.edu/dataset/174/parkinsons",
            "recordings": int(len(df)), "subjects": int(len(n_subjects)),
            "subjects_pd": int(n_subjects.sum()), "subjects_healthy": int((n_subjects == 0).sum()),
            "recordings_pd": int(y.sum()), "recordings_healthy": int((y == 0).sum()),
        },
        "features": features,
        "model": {
            "type": "logistic regression, L2, class_weight=balanced",
            "preprocessing": ("clamp each feature to its training range, log() of ratio features (all except HNR), "
                              "then standardisation; all inside the ONNX graph"),
            "final_C": final_c,
            "standardised_coefficients": coefs,
            "decision_threshold": THRESHOLD,
        },
        "evaluation": {
            "protocol": (f"{REPEATS} x repeated stratified subject-grouped {OUTER_FOLDS}-fold CV; C tuned by an inner "
                         f"grouped {INNER_FOLDS}-fold CV (class-balanced log-loss) inside each training fold "
                         "(nested). No subject appears in "
                         "both train and test. per_fold = mean +- std over all test folds; pooled_out_of_fold and "
                         "subject_level = mean +- std over repeats."),
            "logistic_regression": headline,
            "leave_one_subject_out": loso,
            "majority_class_baseline_per_fold": baseline,
        },
        "comparison_per_fold": comparison,
        "reference_not_deployable": {
            "all_22_dataset_features_logistic_regression": all_features_ref["per_fold"],
            "row_level_cv_LEAKS_SUBJECTS_do_not_cite": leaky["per_fold"],
        },
        "onnx": {
            "path": str(MODEL_OUT.relative_to(ROOT)),
            "opset": 13, "ir_version": model.ir_version,
            "input": "features float32 [batch, 10]", "output": "probabilities float32 [batch, 2]",
            "checker": "passed (full_check)",
            "max_abs_diff_vs_sklearn_heldout_subjects": holdout_diff,
            "max_abs_diff_vs_sklearn_all_rows": final_diff,
        },
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "onnx": onnx.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__},
    }
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(metrics, indent=2) + "\n")

    def line(label, m):
        def f(k):
            return f"{m[k]['mean']:.3f} ± {m[k]['std']:.3f}"
        return (f"{label:34s} acc {f('accuracy')}  bal-acc {f('balanced_accuracy')}  AUC {f('roc_auc')}  "
                f"sens {f('sensitivity')}  spec {f('specificity')}")

    print("\n=== subject-grouped CV (recording level, per fold) ===")
    print(line("logistic regression (nested)", headline["per_fold"]))
    print(line("majority-class baseline", baseline))
    for name, m in comparison.items():
        if name.startswith("logistic"):
            continue
        print(line(name, m))
    print(line("ref: all 22 features (not live)", all_features_ref["per_fold"]))
    print(line("contrast: row-level CV (LEAKY)", leaky["per_fold"]))
    print(line("subject-level (pooled per repeat)", headline["subject_level"]))
    print("LOSO pooled:", loso)
    print(f"\nfinal C={final_c}; exported {MODEL_OUT.relative_to(ROOT)}; "
          f"onnxruntime vs sklearn max |diff| held-out {holdout_diff:.2e}, all rows {final_diff:.2e}")
    print(f"wrote {METRICS_OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    # numpy 2.x wheels linked against Apple Accelerate raise spurious divide/overflow
    # warnings inside matmul on recent macOS; results are checked for finiteness instead.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sys.exit(main())
