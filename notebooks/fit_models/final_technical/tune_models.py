"""Select settings and binary cutoffs on training data, then evaluate once."""
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_HOME", "/private/tmp/swytch-keras")

from pathlib import Path
import argparse
import hashlib
import json
import platform
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, log_loss, precision_recall_fscore_support,
    precision_score, recall_score, accuracy_score)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

from run_analysis import ROOT, NUMERIC, CATEGORICAL, PAIRS, fit_features

HERE = Path(__file__).resolve().parent
BASE = HERE / "outputs"
OUT = HERE / "tuning_outputs"
SEED = 42


def save(rows, filename):
    pd.DataFrame(rows).to_csv(OUT / filename, index=False)


def load_data():
    contract = json.loads((BASE / "evaluation_setup.json").read_text())
    path = ROOT / "data/constructed_datasets/issp.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == contract["source_sha256"][str(path.relative_to(ROOT))]
    df = pd.read_csv(path, low_memory=False)
    df = df.loc[df.country.eq(840) & df.job_satisfaction.isin(range(1, 8))].reset_index(drop=True)
    split = pd.read_csv(BASE / "respondent_split.csv")
    assert np.array_equal(split.cumu_id, df.cumu_id)
    train = np.flatnonzero(split.split.eq("train"))
    test = np.flatnonzero(split.split.eq("test"))
    assert len(train) == 2742 and len(test) == 914 and not set(train) & set(test)
    priorities, offers, flags, _, _ = fit_features(df)
    background = df[NUMERIC + CATEGORICAL].apply(pd.to_numeric, errors="coerce")
    background = background.mask(background < 0)
    for col in CATEGORICAL:
        background[col] = background[col].map(lambda v: str(int(v)) if pd.notna(v) else np.nan)
    context = pd.read_csv(ROOT / "data/onet_work_context/freedom_to_make_decisions.csv")
    context = context.loc[context["Scale ID"].eq("CX") & context["Element Name"].eq("Freedom to Make Decisions") &
                          context["Recommend Suppress"].fillna("").str.upper().ne("Y")]
    assert context["O*NET-SOC Code"].is_unique
    code = df.ONET_SOC_CODE.astype("string").mask(df.isco08.isin(contract["occupation_check"]["ambiguous_isco_codes"]))
    autonomy = code.map(context.set_index("O*NET-SOC Code")["Data Value"])
    onet = pd.DataFrame({"onet_autonomy": autonomy,
        "onet_autonomy_shortfall": (priorities.imp_independence.le(2) & autonomy.lt(4)).astype(float).where(
            priorities.imp_independence.notna() & autonomy.notna())})
    X = pd.concat([background, priorities, offers, flags, onet], axis=1)
    assert X.columns.is_unique and set(X).isdisjoint({"job_satisfaction", "ONET_SOC_CODE", "cumu_id", "isco08"})
    variants = {"Baseline": [], "ISSP fit + O*NET": list(flags) + list(onet),
                "Job conditions": list(offers),
                "All features": list(offers) + list(priorities) + list(flags) + list(onet)}
    targets = {"Binary": df.job_satisfaction.eq(1).astype(int).to_numpy(),
               "Four-class": df.job_satisfaction.clip(upper=4).astype(int).to_numpy()}
    return df, X, variants, targets, train, test


def preprocessing(extra):
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC + extra),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ], sparse_threshold=0)


def primary(task, truth, probabilities, labels):
    if task == "Binary":
        return average_precision_score(truth == 1, probabilities[:, list(labels).index(1)])
    return f1_score(truth, np.asarray(labels)[probabilities.argmax(axis=1)], labels=labels,
                    average="macro", zero_division=0)


def choose_threshold(truth, probability):
    rows = []
    for t in np.round(np.arange(.05, .951, .01), 2):
        pred = probability >= t
        rows.append({"threshold": float(t), "positive_f1": f1_score(truth, pred, zero_division=0),
                     "precision": precision_score(truth, pred, zero_division=0),
                     "recall": recall_score(truth, pred, zero_division=0)})
    best = max(rows, key=lambda row: (row["positive_f1"], -abs(row["threshold"] - .5)))
    return best["threshold"], rows


def estimator(family, params):
    if family == "Random forest":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4, **params)
    if family == "Logistic regression":
        return LogisticRegression(max_iter=3000, random_state=SEED, **params)
    return DecisionTreeClassifier(random_state=SEED, class_weight="balanced", **params)


def keras_network(dim, classes, params, seed):
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    layers = [keras.layers.Input(shape=(dim,))]
    for width in params["units"]:
        layers.extend([keras.layers.Dense(width, activation="relu", kernel_regularizer=keras.regularizers.l2(.001)),
                       keras.layers.Dropout(params["dropout"])])
    layers.append(keras.layers.Dense(classes, activation="softmax"))
    model = keras.Sequential(layers)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001), loss="sparse_categorical_crossentropy")
    return model


def class_weights(y, balanced):
    if not balanced:
        return None
    labels = np.unique(y)
    return dict(zip(labels.tolist(), compute_class_weight("balanced", classes=labels, y=y).tolist()))


def fit_keras_fold(data, y, labels, fit, validation, extra, params, fold, epochs):
    import keras
    fit_part, stop_part = train_test_split(fit, test_size=.2, random_state=SEED + fold, stratify=y[fit])
    pre = preprocessing(extra)
    xfit = pre.fit_transform(data.iloc[fit_part]).astype("float32")
    xstop = pre.transform(data.iloc[stop_part]).astype("float32")
    xval = pre.transform(data.iloc[validation]).astype("float32")
    offset = int(min(labels))
    model = keras_network(xfit.shape[1], len(labels), params, SEED + fold)
    history = model.fit(xfit, y[fit_part] - offset, validation_data=(xstop, y[stop_part] - offset),
        epochs=epochs, batch_size=64, verbose=0, shuffle=True,
        class_weight=class_weights(y[fit_part] - offset, params["balanced"]),
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, min_delta=.001,
                                                restore_best_weights=True)])
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return model.predict(xval, verbose=0), model.predict(xfit, verbose=0), y[fit_part], best_epoch, history.history


def evaluate(truth, probabilities, labels, cutoff):
    pred = ((probabilities[:, 1] >= cutoff).astype(int) if len(labels) == 2
            else np.asarray(labels)[probabilities.argmax(axis=1)])
    pos = probabilities[:, list(labels).index(1)]
    top = truth == 1
    return {"accuracy": accuracy_score(truth, pred), "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "macro_f1": f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
            "average_precision": average_precision_score(top, pos),
            "top_f1": f1_score(top, pred == 1, zero_division=0),
            "top_precision": precision_score(top, pred == 1, zero_division=0),
            "top_recall": recall_score(top, pred == 1, zero_division=0),
            "log_loss": log_loss(truth, probabilities, labels=labels)}, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import keras
    import torch
    torch.set_num_threads(2)
    start = time.monotonic()
    df, X, variants, targets, train, test = load_data()
    grids = {
        "Random forest": list(ParameterGrid({"max_depth": [4, 8, None], "min_samples_leaf": [5, 25], "class_weight": [None, "balanced"]})),
        "Logistic regression": list(ParameterGrid({"C": [.1, 1., 10.], "class_weight": [None, "balanced"]})),
        "Decision tree": list(ParameterGrid({"max_depth": [3, 5, 8, None], "min_samples_leaf": [10, 25]})),
        "Keras": [{"units": [32], "dropout": .2, "balanced": True},
                  {"units": [64, 32], "dropout": .3, "balanced": True},
                  {"units": [32], "dropout": .2, "balanced": False}],
    }
    contract = {"seed": SEED, "train_n": len(train), "test_n": len(test), "variants": variants, "search_grids": grids,
        "selection_metrics": {"Binary": "mean training-fold average precision", "Four-class": "mean training-fold macro F1"},
        "folds": "Three shuffled stratified training folds per task, identical across candidates and feature sets.",
        "keras": {"backend": keras.backend.backend(), "max_epochs": args.epochs, "early_stopping_patience": 8,
                  "learning_rate": .001, "l2": .001, "batch_size": 64,
                  "early_stopping": "Within each outer training fold, a stratified 20% subset is used only for stopping. Preprocessing fits only the other 80%.",
                  "final_refit": "All 2742 training records; epoch count is the median best stopping epoch across the three folds."},
        "binary_threshold": "Choose satisfied-class F1 maximum over 0.05–0.95 in steps of 0.01 using selected model's out-of-fold training predictions; ties closest to 0.5. AP is unchanged by cutoff.",
        "multiclass_decision": "Default largest probability; no binary cutoff applied to four-class predictions.",
        "limitations": "Existing test sample is reused and results remain exploratory. Threshold and model selection share training folds; training-validation estimates may be optimistic. Test results are never used for settings or cutoff selection.",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "keras": keras.__version__, "torch": torch.__version__},
        "documentation": ["https://keras.io/getting_started/", "https://keras.io/api/callbacks/early_stopping/"],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT / "tuning_setup.json").write_text(json.dumps(contract, indent=2) + "\n")
    candidate_rows, fold_rows, histories, chosen, threshold_rows, fold_manifest = [], [], [], [], [], []
    oof_rows = []
    chosen_oof = {}
    for task, target in targets.items():
        data = X.iloc[train].reset_index(drop=True)
        truth = target[train]
        labels = np.unique(truth)
        folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(data, truth))
        for fold, (_, val) in enumerate(folds, 1):
            fold_manifest.extend({"task": task, "cumu_id": int(df.cumu_id.iloc[train[i]]), "validation_fold": fold} for i in val)
        for variant, extra in variants.items():
            columns = NUMERIC + CATEGORICAL + extra
            for family, candidates in grids.items():
                best = None
                for candidate, params in enumerate(candidates):
                    probability = np.zeros((len(train), len(labels)))
                    scores, train_scores, best_epochs = [], [], []
                    for fold, (fit, val) in enumerate(folds, 1):
                        if family == "Keras":
                            pv, pt, yt, epoch, history = fit_keras_fold(data[columns], truth, labels, fit, val, extra, params, fold, args.epochs)
                            best_epochs.append(epoch)
                            histories.extend({"task": task, "variant": variant, "candidate": candidate, "fold": fold,
                                              "epoch": i + 1, "validation_loss": loss}
                                             for i, loss in enumerate(history["val_loss"]))
                        else:
                            model = Pipeline([("preprocessing", preprocessing(extra)), ("model", estimator(family, params))])
                            model.fit(data.iloc[fit][columns], truth[fit])
                            pv = model.predict_proba(data.iloc[val][columns])
                            pt = model.predict_proba(data.iloc[fit][columns])
                            yt = truth[fit]
                        probability[val] = pv
                        score = primary(task, truth[val], pv, labels)
                        training_score = primary(task, yt, pt, labels)
                        scores.append(score)
                        train_scores.append(training_score)
                        fold_rows.append({"task": task, "variant": variant, "family": family, "candidate": candidate,
                                          "fold": fold, "validation_score": score, "training_score": training_score})
                    row = {"task": task, "variant": variant, "family": family, "candidate": candidate,
                           "parameters": json.dumps(params), "cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores, ddof=1)),
                           "train_mean": float(np.mean(train_scores)), "final_epochs": int(np.median(best_epochs)) if best_epochs else None}
                    candidate_rows.append(row)
                    if best is None or row["cv_mean"] > best[0]["cv_mean"]:
                        best = (row, probability.copy(), params)
                row, probability, params = best
                cutoff = .5
                if task == "Binary":
                    cutoff, sweep = choose_threshold(truth, probability[:, 1])
                    threshold_rows.extend({"task": task, "variant": variant, "family": family, **r} for r in sweep)
                chosen.append({**row, "parameters": params, "threshold": cutoff})
                chosen_oof[task, variant, family] = probability
                oof_rows.extend({"task": task, "variant": variant, "family": family, "cumu_id": int(df.cumu_id.iloc[rowid]),
                                 "truth": int(y), **{f"probability_{int(label)}": float(p) for label, p in zip(labels, prob)}}
                                for rowid, y, prob in zip(train, truth, probability))
                print(f"Selected {task} / {variant} / {family}: validation={row['cv_mean']:.3f}; cutoff={cutoff:.2f}", flush=True)
                save(candidate_rows, "candidate_results.csv")
                save(fold_rows, "fold_results.csv")
                save(histories, "keras_learning_history.csv")
    # All choices are written BEFORE reading test outcomes for evaluation.
    (OUT / "selected_models.json").write_text(json.dumps(chosen, indent=2) + "\n")
    save(threshold_rows, "threshold_sweeps.csv")
    save(fold_manifest, "training_folds.csv")
    save(oof_rows, "training_oof_predictions.csv")
    print("All model and cutoff choices locked. Starting final training and test evaluation.", flush=True)

    results, predictions, class_rows, confusion_rows, diagnostics = [], [], [], [], []
    test_cache = {}
    for selected in chosen:
        task, variant, family = selected["task"], selected["variant"], selected["family"]
        extra = variants[variant]
        columns = NUMERIC + CATEGORICAL + extra
        labels = np.unique(targets[task][train])
        train_data, test_data = X.iloc[train][columns], X.iloc[test][columns]
        ytrain, ytest = targets[task][train], targets[task][test]
        slug = f"{task}_{variant}_{family}".lower().replace(" ", "_").replace("*", "").replace("+", "plus")
        if family == "Keras":
            pre = preprocessing(extra)
            xt = pre.fit_transform(train_data).astype("float32")
            xv = pre.transform(test_data).astype("float32")
            model = keras_network(xt.shape[1], len(labels), selected["parameters"], SEED)
            model.fit(xt, ytrain - int(min(labels)), epochs=selected["final_epochs"], batch_size=64,
                      verbose=0, shuffle=True,
                      class_weight=class_weights(ytrain - int(min(labels)), selected["parameters"]["balanced"]))
            prob = model.predict(xv, verbose=0)
            train_prob = model.predict(xt, verbose=0)
            model.save(OUT / f"{slug}.keras")
            joblib.dump(pre, OUT / f"{slug}_preprocessing.joblib")
        else:
            model = Pipeline([("preprocessing", preprocessing(extra)), ("model", estimator(family, selected["parameters"]))])
            model.fit(train_data, ytrain)
            prob, train_prob = model.predict_proba(test_data), model.predict_proba(train_data)
            # Only the selected Keras models are persisted; every classical fit
            # is reproducible from the recorded settings and training manifest.
        assert np.isfinite(prob).all() and np.allclose(prob.sum(axis=1), 1, atol=1e-5)
        rules = [("Default", .5)]
        if task == "Binary":
            rules.append(("Training-tuned threshold", selected["threshold"]))
        for rule, cutoff in rules:
            row, pred = evaluate(ytest, prob, labels, cutoff)
            results.append({"task": task, "variant": variant, "family": family, "decision": rule,
                            "threshold": cutoff, "cv_mean": selected["cv_mean"], **row})
            precision, recall, f1, support = precision_recall_fscore_support(ytest, pred, labels=labels, zero_division=0)
            class_rows.extend({"task": task, "variant": variant, "family": family, "decision": rule,
                               "label": int(label), "precision": p, "recall": r, "f1": f, "support": int(s)}
                              for label, p, r, f, s in zip(labels, precision, recall, f1, support))
            matrix = confusion_matrix(ytest, pred, labels=labels)
            confusion_rows.extend({"task": task, "variant": variant, "family": family, "decision": rule,
                                   "truth": int(a), "prediction": int(b), "n": int(matrix[i, j])}
                                  for i, a in enumerate(labels) for j, b in enumerate(labels))
        test_cache[task, variant, family] = prob
        predictions.extend({"task": task, "variant": variant, "family": family,
                            "cumu_id": int(df.cumu_id.iloc[rowid]), "truth": int(y),
                            **{f"probability_{int(label)}": float(p) for label, p in zip(labels, probabilities)}}
                           for rowid, y, probabilities in zip(test, ytest, prob))
        diagnostics.append({"task": task, "variant": variant, "family": family,
            "training_primary": primary(task, ytrain, train_prob, labels),
            "oof_primary": primary(task, ytrain, chosen_oof[task, variant, family], labels),
            "test_primary": primary(task, ytest, prob, labels),
            "final_epochs": selected["final_epochs"]})
        print(f"Test {task} / {variant} / {family}: primary={diagnostics[-1]['test_primary']:.3f}", flush=True)
    save(results, "model_results.csv")
    save(predictions, "test_predictions.csv")
    save(class_rows, "class_results.csv")
    save(confusion_rows, "confusion_matrices.csv")
    save(diagnostics, "generalization_checks.csv")
    winners = {}
    for task in targets:
        winner = max([r for r in chosen if r["task"] == task], key=lambda r: r["cv_mean"])
        winners[task] = {"family": winner["family"], "variant": winner["variant"],
                         "cv_mean": winner["cv_mean"], "threshold": winner["threshold"]}
    (OUT / "training_selected_winners.json").write_text(json.dumps(winners, indent=2) + "\n")
    make_charts(pd.DataFrame(results), pd.DataFrame(threshold_rows), pd.DataFrame(histories), chosen, winners, test_cache, targets, test)
    duration = time.monotonic() - start
    print(f"Complete in {duration/60:.1f} minutes. Outputs: {OUT}", flush=True)


def make_charts(results, thresholds, histories, chosen, winners, cache, targets, test):
    families = ["Decision tree", "Logistic regression", "Random forest", "Keras"]
    variants = ["Baseline", "ISSP fit + O*NET", "Job conditions", "All features"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#8C9A91", "#1A4BB1", "#3A8A6D", "#B18515"]
    for ax, task, metric in zip(axes, ["Binary", "Four-class"], ["average_precision", "macro_f1"]):
        part = results.loc[results.task.eq(task) & results.decision.eq("Default")].pivot(index="variant", columns="family", values=metric).reindex(variants)
        part[families].plot.barh(ax=ax, color=colors, width=.8)
        ax.invert_yaxis()
        ax.set(xlim=(0, .65), ylabel="", title=f"{task}: {'average precision' if task == 'Binary' else 'macro F1'}", xlabel="Test score (higher is better)")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Models tuned using training folds; same 914 test respondents")
    fig.tight_layout()
    fig.savefig(OUT / "tuned_model_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    w = winners["Binary"]
    sweep = thresholds.loc[thresholds.family.eq(w["family"]) & thresholds.variant.eq(w["variant"])]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for metric, color in [("precision", "#1A4BB1"), ("recall", "#B18515"), ("positive_f1", "#3A8A6D")]:
        ax.plot(sweep.threshold, sweep[metric], label=metric.replace("_", " "), color=color)
    ax.axvline(w["threshold"], linestyle="--", color="#17302b", label=f"Chosen: {w['threshold']:.2f}")
    ax.set(xlabel="Binary probability cutoff", ylabel="Training out-of-fold score", ylim=(0, 1),
           title=f"Training-only cutoff: {w['family']} / {w['variant']}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_tradeoff.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, task in zip(axes, ["Binary", "Four-class"]):
        choice = max([r for r in chosen if r["task"] == task and r["family"] == "Keras"], key=lambda r: r["cv_mean"])
        history = histories.loc[histories.task.eq(task) & histories.variant.eq(choice["variant"]) & histories.candidate.eq(choice["candidate"])]
        for fold, group in history.groupby("fold"):
            ax.plot(group.epoch, group.validation_loss, label=f"Fold {fold}")
        ax.set(title=f"Keras {task}: {choice['variant']}", xlabel="Epoch", ylabel="Inner-validation loss (lower is better)")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "keras_validation_curves.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    winner = winners["Four-class"]
    probability = cache["Four-class", winner["variant"], winner["family"]]
    pred = probability.argmax(axis=1) + 1
    matrix = confusion_matrix(targets["Four-class"][test], pred, labels=[1, 2, 3, 4])
    ax.imshow(matrix, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="white" if matrix[i, j] > matrix.max()*.6 else "#17302b")
    names = ["Completely", "Very", "Fairly", "Neutral /\ndissatisfied"]
    ax.set_xticks(range(4), names)
    ax.set_yticks(range(4), names)
    ax.set(xlabel="Predicted group", ylabel="Actual group", title=f"Training-selected model: {winner['family']}")
    fig.tight_layout()
    fig.savefig(OUT / "four_class_errors.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
