"""Analyze US ISSP job fit, occupation linkage, and satisfaction."""

from pathlib import Path
import argparse
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "outputs"
SEED = 42
NUMERIC = ["age", "educ_years", "household_size", "hours_worked_weekly"]
CATEGORICAL = ["module_year", "sex", "marital_status", "child_in_household",
               "urban_rural", "employment_relationship", "supervises_others", "union_member"]
PAIRS = [
    ("Job security", "imp_job_security", "actual_job_secure"),
    ("High income", "imp_income", "actual_income_high"),
    ("Advancement", "imp_advancement", "actual_advancement_high"),
    ("Interesting work", "imp_interesting", "actual_job_interesting"),
    ("Independence", "imp_independence", "actual_work_independently"),
    ("Helping others", "imp_help_others", "actual_help_others"),
    ("Useful to society", "imp_useful_society", "actual_useful_society"),
    ("Control over work hours", "imp_decide_hours", "working_hours_conditions"),
]


def save(frame, name):
    frame.to_csv(OUT / name, index=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    p, z = k / n, 1.96
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def metrics(y, predicted, probability):
    top = np.asarray(y) == 1
    return {
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, average="macro", zero_division=0),
        "average_precision": average_precision_score(top, probability),
        "top_precision": precision_score(top, predicted == 1, zero_division=0),
        "top_recall": recall_score(top, predicted == 1, zero_division=0),
    }


def fit_features(df):
    """Encode survey categories; keep unknown pairs and incomplete scores missing."""
    priorities = df[[p for _, p, _ in PAIRS]].where(
        df[[p for _, p, _ in PAIRS]].isin(range(1, 6)))
    offers = df[[a for _, _, a in PAIRS]].copy()
    flags, severe, weights, valid = {}, {}, {}, {}
    for label, p, a in PAIRS:
        offers[a] = offers[a].where(offers[a].isin(
            [1, 2, 3] if a == "working_hours_conditions" else range(1, 6)))
        observed = priorities[p].notna() & offers[a].notna()
        provided = offers[a].ge(2) if a == "working_hours_conditions" else offers[a].le(2)
        col = "unmet_" + p.removeprefix("imp_")
        flags[col] = (priorities[p].le(2) & ~provided).astype(float).where(observed)
        valid[label] = observed
        if a != "working_hours_conditions":
            # Deliberate ordinal penalties, not equal-interval measurements.
            penalty = offers[a].map({1: 0., 2: 0., 3: 1., 4: 2., 5: 3.})
            severe[col] = (penalty * priorities[p].le(2)).where(observed)
            weights[col] = priorities[p].map({1: 2., 2: 1., 3: 0., 4: 0., 5: 0.}).where(observed)
    flags = pd.DataFrame(flags)
    severe, weights = pd.DataFrame(severe), pd.DataFrame(weights)
    complete = flags.iloc[:, :7].notna().all(axis=1)
    count = flags.iloc[:, :7].sum(axis=1, min_count=7)
    denominator = weights.sum(axis=1, min_count=7) * 3
    weighted = (severe * weights).sum(axis=1, min_count=7) / denominator.replace(0, np.nan)
    weighted = weighted.mask(complete & denominator.eq(0), 0)
    scores = pd.DataFrame({"unmet_share_7": count / 7,
                           "severity_score_7": severe.sum(axis=1, min_count=7) / 21,
                           "weighted_severity_score_7": weighted})
    assert flags.stack().isin([0, 1]).all()
    assert all(scores[c].isna().equals(~complete) for c in scores)
    assert scores.stack().between(0, 1).all()
    return priorities, offers, flags, scores, valid


def pipeline(extra, trees, jobs, dummy=False):
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC + extra),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    model = DummyClassifier(strategy="prior") if dummy else RandomForestClassifier(
        n_estimators=trees, max_depth=8, min_samples_leaf=25,
        class_weight="balanced", max_features="sqrt", random_state=SEED, n_jobs=jobs)
    return Pipeline([("preprocessing", preprocessing), ("model", model)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.trees < 1 or args.bootstrap < 100 or args.jobs < 1:
        parser.error("Use trees >= 1, bootstrap >= 100, and jobs >= 1.")
    OUT.mkdir(parents=True, exist_ok=True)

    data_path = ROOT / "data/constructed_datasets/issp.csv"
    crosswalk_path = ROOT / "data/crosswalks/isco2008_to_onet2019.csv"
    context_path = ROOT / "data/onet_work_context/freedom_to_make_decisions.csv"
    occupation_path = ROOT / "data/onet_misc/occupation_data.csv"
    split_path = ROOT / "notebooks/fit_models/random_forest/job_fit_random_forest_assets/respondent_split.csv"
    raw = pd.read_csv(data_path, low_memory=False)
    us = raw.loc[raw.country.eq(840)].copy()
    df = us.loc[us.job_satisfaction.isin(range(1, 8))].reset_index(drop=True)
    assert df.cumu_id.notna().all() and df.cumu_id.is_unique
    targets = {
        "Binary": df.job_satisfaction.eq(1).astype(int),
        "Four-class": df.job_satisfaction.clip(upper=4).astype(int),
    }
    train, test = train_test_split(np.arange(len(df)), test_size=.25,
                                  random_state=SEED, stratify=targets["Four-class"])
    membership = pd.DataFrame({"cumu_id": df.cumu_id,
                               "split": np.where(df.index.isin(train), "train", "test")})
    pd.testing.assert_frame_equal(membership, pd.read_csv(split_path), check_dtype=False)
    assert not set(train) & set(test)
    save(membership, "respondent_split.csv")
    train_mask = df.index.isin(train)
    count_rows = []
    for task, y in targets.items():
        for subset, idx in [("all", np.arange(len(df))), ("train", train), ("test", test)]:
            for label, count in y.iloc[idx].value_counts().sort_index().items():
                count_rows.append(dict(task=task, subset=subset, label=label,
                                       n=int(count), share=count / len(idx)))
    save(pd.DataFrame(count_rows), "target_counts.csv")

    # Verify the existing join without guessing missing or broad occupation codes.
    crosswalk = pd.read_csv(crosswalk_path)
    ambiguous_codes = crosswalk.loc[crosswalk["ISCO-08 Code"].duplicated(keep=False), "ISCO-08 Code"].unique()
    # Existing construction used a dictionary, silently keeping the last row.
    # Reproduce that only to check provenance, then withhold ambiguous matches.
    mapping = crosswalk.drop_duplicates("ISCO-08 Code", keep="last").set_index("ISCO-08 Code")["O*NET-SOC 2019 Code"]
    expected = df.isco08.map(mapping).astype("string")
    stored = df.ONET_SOC_CODE.astype("string").str.strip()
    consistent = expected.fillna("MISSING").eq(stored.fillna("MISSING"))
    assert consistent.all(), "Stored occupation codes disagree with the crosswalk."
    assert stored.dropna().str.fullmatch(r"\d{2}-\d{4}\.\d{2}").all()
    ambiguous = df.isco08.isin(ambiguous_codes)
    ambiguity_report = crosswalk.loc[crosswalk["ISCO-08 Code"].isin(ambiguous_codes)].copy()
    ambiguity_report["analysis_respondents"] = ambiguity_report["ISCO-08 Code"].map(df.isco08.value_counts()).fillna(0).astype(int)
    save(ambiguity_report, "ambiguous_crosswalk_candidates.csv")
    stored = stored.mask(ambiguous)
    occupations = pd.read_csv(occupation_path).set_index("O*NET-SOC Code")
    assert occupations.index.is_unique
    context_all = pd.read_csv(context_path)
    eligible_context = context_all.loc[
        context_all["Scale ID"].eq("CX") &
        context_all["Element Name"].eq("Freedom to Make Decisions")].copy()
    suppressed = eligible_context["Recommend Suppress"].fillna("").str.upper().eq("Y")
    context = eligible_context.loc[~suppressed].set_index("O*NET-SOC Code")
    assert context.index.is_unique and context["Data Value"].between(1, 5).all()
    autonomy = stored.map(context["Data Value"])
    match_status = pd.Series(np.select([
        df.isco08.isna(), expected.isna(), ambiguous, ~stored.isin(occupations.index),
        autonomy.isna(),
    ], ["missing_source_isco08", "isco08_not_in_crosswalk", "ambiguous_crosswalk", "code_not_in_occupation_catalog",
        "no_usable_autonomy_rating"], default="matched_autonomy"), index=df.index)
    audit = pd.DataFrame({"year": df.module_year.astype(int), "status": match_status})
    audit = audit.groupby(["year", "status"]).size().reset_index(name="n")
    audit["year_total"] = audit.groupby("year")["n"].transform("sum")
    audit["share"] = audit.n / audit.year_total
    save(audit, "occupation_match_audit.csv")
    unmatched = df.loc[match_status.eq("isco08_not_in_crosswalk")].groupby(
        ["module_year", "isco08"]).size().reset_index(name="n")
    save(unmatched, "unmatched_isco_codes.csv")

    # Research-only rules; these are not SWYTCH's proprietary scoring recipe.
    importance_cols = [p for _, p, _ in PAIRS]
    offer_cols = [a for _, _, a in PAIRS]
    priorities, offers, flags, scores, valid = fit_features(df)
    core = list(flags)[:7]
    complete = flags[core].notna().all(axis=1)
    onet = pd.DataFrame({"onet_autonomy": autonomy,
        "onet_autonomy_shortfall": (priorities.imp_independence.le(2) & autonomy.lt(4)).astype(float).where(
            priorities.imp_independence.notna() & autonomy.notna())})
    baseline = df[NUMERIC + CATEGORICAL].apply(pd.to_numeric, errors="coerce")
    baseline = baseline.mask(baseline < 0)
    for c in CATEGORICAL:
        baseline[c] = baseline[c].map(lambda v: str(int(v)) if pd.notna(v) else np.nan)
    X = pd.concat([baseline, priorities, offers, flags, scores, onet], axis=1)
    assert X.columns.is_unique
    assert set(X).isdisjoint({"job_satisfaction", "cumu_id", "case_id", "ONET_SOC_CODE", "isco08"})
    variants = {
        "Dummy prior": [], "Baseline": [],
        "Unmet flags (7)": core,
        "Unmet share (7)": ["unmet_share_7"],
        "Severity score (7)": ["severity_score_7"],
        "Weighted severity (7)": ["weighted_severity_score_7"],
        "Unmet flags (8)": list(flags),
        "ISSP fit + O*NET": list(flags) + list(onet),
        "O*NET autonomy": ["onet_autonomy"],
        "O*NET autonomy + shortfall": list(onet),
        "Job conditions": offer_cols,
        "Conditions + priorities": offer_cols + importance_cols,
        "Components + fit": offer_cols + importance_cols + list(flags),
        "Components + severity score": offer_cols + importance_cols + ["severity_score_7"],
        "Components + weighted score": offer_cols + importance_cols + ["weighted_severity_score_7"],
    }
    for extra in variants.values():
        assert X.iloc[train][NUMERIC + CATEGORICAL + extra].notna().any().all()
    score_counts = [{"score": c, "subset": subset, "n": len(idx),
                     "observed": int(scores[c].iloc[idx].notna().sum())}
                    for c in scores for subset, idx in [("all", np.arange(len(df))),
                                                         ("train", train), ("test", test)]]
    save(pd.DataFrame(score_counts), "score_coverage.csv")

    # Descriptive results use training respondents only. No occupation rankings
    # or feature definitions are chosen from the test outcomes.
    source_rows, relationship_rows = [], []
    for i, (label, p, a) in enumerate(PAIRS):
        source_rows.append({"attribute": label, "preference": p, "job_condition": a,
                            "valid_pairs_all": int(valid[label].sum()),
                            "valid_pairs_train": int(valid[label].iloc[train].sum()),
                            "job_condition_source": "ISSP",
                            "onet_proxy": "Freedom to Make Decisions" if i == 4 else "No validated equivalent used"})
        important = priorities[p].le(2)
        for group, condition in [("met", flags.iloc[:, i].eq(0)), ("unmet", flags.iloc[:, i].eq(1))]:
            mask = train_mask & important & valid[label] & condition
            n = int(mask.sum())
            k = int(targets["Binary"].loc[mask].sum())
            lo, hi = wilson(k, n)
            relationship_rows.append({"attribute": label, "group": group, "n": n,
                                      "completely_satisfied_n": k, "rate": k / n if n else np.nan,
                                      "lower": lo, "upper": hi})
    save(pd.DataFrame(source_rows), "attribute_sources.csv")
    relationships = pd.DataFrame(relationship_rows)
    save(relationships, "priority_satisfaction_train.csv")
    occupation_data = pd.DataFrame({"code": stored, "title": stored.map(occupations.Title),
        "year": df.module_year.astype(int), "autonomy": autonomy,
        "completely_satisfied": targets["Binary"], "satisfied_1_to_3": df.job_satisfaction.le(3),
        "unmet_share_7": scores.unmet_share_7}).loc[train_mask & stored.notna()]
    occupation_summary = occupation_data.groupby(["code", "title"], dropna=False).agg(
        n=("completely_satisfied", "size"), top_n=("completely_satisfied", "sum"),
        completely_satisfied_share=("completely_satisfied", "mean"),
        satisfied_1_to_3_share=("satisfied_1_to_3", "mean"),
        autonomy=("autonomy", "first"), mean_unmet_share=("unmet_share_7", "mean"),
        complete_fit_n=("unmet_share_7", "count"), waves=("year", "nunique")).reset_index()
    occupation_summary[["lower", "upper"]] = pd.DataFrame(
        [wilson(k, n) for k, n in zip(occupation_summary.top_n, occupation_summary.n)],
        index=occupation_summary.index)
    occupation_summary["n_at_least_20"] = occupation_summary.n.ge(20)
    save(occupation_summary.sort_values("n", ascending=False), "occupation_satisfaction_train.csv")
    occupation_attribute_rows = []
    for i, (label, p, _) in enumerate(PAIRS):
        eligible = train_mask & stored.notna() & valid[label] & priorities[p].le(2)
        by_occupation = pd.DataFrame({"code": stored, "unmet": flags.iloc[:, i],
                                     "top": targets["Binary"]}).loc[eligible]
        for code, group in by_occupation.groupby("code"):
            met, unmet = group.loc[group.unmet.eq(0)], group.loc[group.unmet.eq(1)]
            occupation_attribute_rows.append({
                "code": code, "title": occupations.Title.get(code), "attribute": label,
                "important_observed_n": len(group), "met_n": len(met), "unmet_n": len(unmet),
                "met_share": len(met) / len(group),
                "top_share_met": met.top.mean(), "top_share_unmet": unmet.top.mean(),
                "n_at_least_20": len(group) >= 20})
    save(pd.DataFrame(occupation_attribute_rows), "occupation_attributes_train.csv")
    autonomy_rows = []
    for group, condition in [("Below 4", autonomy.lt(4)), ("4 or above", autonomy.ge(4))]:
        mask = train_mask & priorities.imp_independence.le(2) & condition
        n, k = int(mask.sum()), int(targets["Binary"].loc[mask].sum())
        lo, hi = wilson(k, n)
        autonomy_rows.append({"autonomy": group, "n": n, "top_n": k,
                              "rate": k / n if n else np.nan, "lower": lo, "upper": hi})
    save(pd.DataFrame(autonomy_rows), "autonomy_satisfaction_train.csv")

    # Lock setup before fitting. No hyperparameter or classification-threshold search.
    contract = {
        "seed": SEED, "sample_n": len(df), "train_n": len(train), "test_n": len(test),
        "targets": {"Binary": "1 = completely satisfied; 0 = scores 2–7",
                    "Four-class": "1, 2, 3, 4; class 4 combines original scores 4–7"},
        "primary_metrics": {"Binary": "average_precision", "Four-class": "macro_f1"},
        "baseline_features": NUMERIC + CATEGORICAL,
        "variants": variants,
        "rf_settings": {"n_estimators": args.trees, "max_depth": 8,
                        "min_samples_leaf": 25, "class_weight": "balanced", "max_features": "sqrt"},
        "model_choice": "Fixed comparison settings; no new tuning or selection on test scores.",
        "threshold": "Default predict: binary 0.5; multiclass largest probability.",
        "cross_validation": "Three shuffled stratified folds on training records, seed 42, shared across variants within task.",
        "preprocessing": "Numeric median and categorical mode/one-hot fit separately inside each training fold; no global imputation.",
        "fit_rules": {
            "unmet_flags": "Importance 1–2 and condition 3–5; hours use provision codes 2–3. Unknown pairs remain missing.",
            "unmet_share_7": "Number of unmet core priorities / 7, all seven pairs required.",
            "severity_score_7": "Mean penalty / 3: affirmed conditions 1–2 -> 0; neutral 3 -> 1; disagree 4 -> 2; strongly disagree 5 -> 3. Only important attributes contribute.",
            "weighted_severity_score_7": "Weighted penalty sum / (3 * sum of importance weights). Importance code 1 -> weight 2, code 2 -> 1, codes 3–5 -> 0. All seven pairs required. Zero if none important.",
            "interpretation": "Research rules chosen without outcome fitting, not validated interval scales or SWYTCH proprietary scores. Neutral means not affirmed, not proven absence.",
            "missingness": "Seven-pair aggregate scores need complete responses; flags can retain partial responses. Compare on complete-pair test records as sensitivity analysis; all people remain in training.",
        },
        "bootstrap_draws": args.bootstrap,
        "interpretation": ["Exploratory: existing test respondents have been examined before.",
                           "Unweighted associations; not causal effects or population estimates.",
                           "Intervals condition on trained models and omit training, occupation-cluster and survey-design uncertainty.",
                           "ISSP conditions are self-reported current-job information; O*NET is an occupation average.",
                           "New fixed-setting results are internally comparable, not replacements for earlier tuned benchmarks."],
        "occupation_check": {"crosswalk_mismatches": int((~consistent).sum()),
                             "ambiguous_isco_codes": [int(c) for c in ambiguous_codes],
                             "ambiguous_respondents": int(ambiguous.sum()),
                             "ambiguity_handling": "Withhold O*NET attributes for conflicting one-to-many mappings; preserve source files and retain respondents.",
                             "usable_context_rows": len(context), "suppressed_context_rows": int(suppressed.sum()),
                             "occupation_descriptive_min_n": 20},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
        "source_sha256": {str(p.relative_to(ROOT)): digest(p)
                          for p in [data_path, crosswalk_path, context_path, occupation_path, split_path]},
        "analysis_sha256": digest(Path(__file__)),
    }
    (OUT / "evaluation_setup.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(f"Locked setup: {len(df)} respondents; {len(train)} train / {len(test)} test.", flush=True)
    print(audit.to_string(index=False), flush=True)

    cv_rows, result_rows, prediction_rows, fold_rows = [], [], [], []
    cache = {}
    for task, target in targets.items():
        y_train, y_test = target.iloc[train].to_numpy(), target.iloc[test].to_numpy()
        folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(train, y_train))
        for fold, (_, validation) in enumerate(folds, 1):
            for i in validation:
                fold_rows.append({"task": task, "cumu_id": df.cumu_id.iloc[train[i]], "validation_fold": fold})
        for name, extra in variants.items():
            cols = NUMERIC + CATEGORICAL + extra
            data_train, data_test = X.iloc[train][cols], X.iloc[test][cols]
            estimator = pipeline(extra, args.trees, args.jobs, name == "Dummy prior")
            for fold, (fit, validation) in enumerate(folds, 1):
                fitted = clone(estimator).fit(data_train.iloc[fit], y_train[fit])
                pred = fitted.predict(data_train.iloc[validation])
                pos = list(fitted.named_steps["model"].classes_).index(1)
                prob = fitted.predict_proba(data_train.iloc[validation])[:, pos]
                cv_rows.append({"task": task, "variant": name, "fold": fold,
                                **metrics(y_train[validation], pred, prob)})
            fitted = estimator.fit(data_train, y_train)
            pred = fitted.predict(data_test)
            pos = list(fitted.named_steps["model"].classes_).index(1)
            prob = fitted.predict_proba(data_test)[:, pos]
            cache[task, name] = (pred, prob)
            for subset, mask in [("all_test", np.ones(len(test), dtype=bool)),
                                 ("complete_pairs_test", complete.iloc[test].to_numpy()),
                                 ("matched_autonomy_test", autonomy.iloc[test].notna().to_numpy())]:
                assert np.unique(y_test[mask]).size == np.unique(y_test).size
                result_rows.append({"task": task, "variant": name, "subset": subset,
                                    "n": int(mask.sum()), **metrics(y_test[mask], pred[mask], prob[mask])})
            prediction_rows.extend({"task": task, "variant": name,
                                    "cumu_id": df.cumu_id.iloc[row], "truth": int(y),
                                    "prediction": int(p), "top_probability": float(pr)}
                                   for row, y, p, pr in zip(test, y_test, pred, prob))
            primary = "average_precision" if task == "Binary" else "macro_f1"
            print(f"{task} / {name}: {primary}={result_rows[-3][primary]:.3f}", flush=True)
        # Persist completed tasks so a later interruption does not lose results.
        save(pd.DataFrame(cv_rows), "cv_fold_results.csv")
        save(pd.DataFrame(result_rows), "model_results.csv")
        save(pd.DataFrame(prediction_rows), "test_predictions.csv")
    save(pd.DataFrame(fold_rows), "training_folds.csv")
    cv = pd.DataFrame(cv_rows)
    cv_summary = cv.groupby(["task", "variant"])[["average_precision", "macro_f1"]].agg(["mean", "std"])
    cv_summary.columns = ["_".join(c) for c in cv_summary.columns]
    save(cv_summary.reset_index(), "cv_summary.csv")

    comparisons = [
        ("Unmet flags (7)", "Baseline"), ("Unmet share (7)", "Baseline"),
        ("Severity score (7)", "Unmet share (7)"),
        ("Weighted severity (7)", "Unmet share (7)"),
        ("Weighted severity (7)", "Severity score (7)"),
        ("Weighted severity (7)", "Unmet flags (7)"),
        ("Unmet share (7)", "Unmet flags (7)"),
        ("Unmet flags (8)", "Unmet flags (7)"),
        ("ISSP fit + O*NET", "Unmet flags (8)"),
        ("O*NET autonomy + shortfall", "O*NET autonomy"),
        ("Job conditions", "Unmet flags (8)"),
        ("Conditions + priorities", "Job conditions"),
        ("Components + fit", "Conditions + priorities"),
        ("Components + severity score", "Conditions + priorities"),
        ("Components + weighted score", "Conditions + priorities"),
    ]
    intervals = []
    for task, target in targets.items():
        truth = target.iloc[test].to_numpy()
        # Stratified resampling keeps all outcome classes represented. Identical
        # draws are used for both models and every comparison within a subset.
        for subset, mask in [("all_test", np.ones(len(test), dtype=bool)),
                             ("complete_pairs_test", complete.iloc[test].to_numpy()),
                             ("matched_autonomy_test", autonomy.iloc[test].notna().to_numpy())]:
            rng = np.random.default_rng(SEED)
            pools = [np.flatnonzero(mask & (truth == label)) for label in np.unique(truth)]
            draws = [np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in pools])
                     for _ in range(args.bootstrap)]
            metric = "average_precision" if task == "Binary" else "macro_f1"
            def score(name, idx):
                pred, prob = cache[task, name]
                return (average_precision_score(truth[idx] == 1, prob[idx]) if task == "Binary"
                        else f1_score(truth[idx], pred[idx], labels=[1, 2, 3, 4], average="macro", zero_division=0))
            draw_scores = {name: np.array([score(name, idx) for idx in draws]) for name in variants}
            observed = {name: score(name, np.flatnonzero(mask)) for name in variants}
            for added, reference in comparisons:
                lo, hi = np.quantile(draw_scores[added] - draw_scores[reference], [.025, .975])
                intervals.append({"task": task, "subset": subset, "added": added, "reference": reference,
                                  "metric": metric, "change": observed[added] - observed[reference],
                                  "lower": lo, "upper": hi})
    save(pd.DataFrame(intervals), "comparison_intervals.csv")
    results = pd.DataFrame(result_rows)
    for task, metric in [("Binary", "average_precision"), ("Four-class", "macro_f1")]:
        values = results.loc[results.task.eq(task) & results.subset.eq("all_test")].set_index("variant")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(values.index, values[metric], color="#3A8A6D")
        ax.invert_yaxis()
        ax.set(xlabel=metric.replace("_", " "), title=f"{task}: fixed-setting comparison on {len(test)} test respondents")
        ax.bar_label(ax.containers[0], fmt="%.3f", padding=3)
        ax.set_xlim(0, values[metric].max() + .09)
        fig.text(.01, .01, "Exploratory reused test split. Fixed settings; no tuning. Source: US ISSP + O*NET autonomy.", fontsize=9)
        fig.tight_layout(rect=(0, .035, 1, 1))
        fig.savefig(OUT / f"{task.lower()}_comparison.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = relationships.pivot(index="attribute", columns="group", values="rate").reindex([p[0] for p in PAIRS])
    pivot.rename(columns={"met": "Priority met", "unmet": "Priority unmet"}).plot.barh(
        ax=ax, color=["#3A8A6D", "#C8A027"])
    ax.invert_yaxis()
    ax.set(xlabel="Share completely satisfied", title="Satisfaction among people who value each attribute")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.text(.01, .01, "Training respondents only. Unadjusted, unweighted associations. Pair-specific counts are in the CSV.", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    fig.savefig(OUT / "priority_satisfaction_train.png", dpi=160)
    plt.close(fig)
    print(f"Complete. Results saved to {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
