"""Summarize completed tuning results without selecting models on test scores."""
from pathlib import Path
import base64
import html
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score


HERE = Path(__file__).resolve().parent
OUT = HERE / "tuning_outputs"


def build_tuning_report():
    if not (OUT / "training_selected_winners.json").exists():
        return ""
    results = pd.read_csv(OUT / "model_results.csv")
    winners = json.loads((OUT / "training_selected_winners.json").read_text())
    selected = json.loads((OUT / "selected_models.json").read_text())
    diagnostics = pd.read_csv(OUT / "generalization_checks.csv")
    confusion = pd.read_csv(OUT / "confusion_matrices.csv")
    # Exact float parsing preserves tied scores when recomputing AP from trees.
    probabilities = pd.read_csv(OUT / "test_predictions.csv", float_precision="round_trip")
    previous = pd.read_csv(HERE / "outputs/test_predictions.csv", float_precision="round_trip")
    default = results.loc[results.decision.eq("Default")]

    def get(task, family, variant, decision="Default"):
        return results.loc[results.task.eq(task) & results.family.eq(family) &
                           results.variant.eq(variant) & results.decision.eq(decision)].iloc[0]

    def chosen(task, decision="Default"):
        w = winners[task]
        return get(task, w["family"], w["variant"], decision)

    rows = []
    for task in ["Binary", "Four-class"]:
        w = winners[task]
        row = chosen(task)
        rows.append(f"<tr><th scope='row'>{task}</th><td>{html.escape(w['family'])}</td><td>{html.escape(w['variant'])}</td>"
                    f"<td>{w['cv_mean']:.3f}</td><td>{row.average_precision if task == 'Binary' else row.macro_f1:.3f}</td></tr>")
    all_rows = []
    for variant in ["Baseline", "ISSP fit + O*NET", "Job conditions", "All features"]:
        for family in ["Decision tree", "Logistic regression", "Random forest", "Keras"]:
            binary, four = get("Binary", family, variant), get("Four-class", family, variant)
            all_rows.append(f"<tr><th scope='row'>{html.escape(variant)}</th><td>{family}</td><td>{binary.average_precision:.3f}</td><td>{four.macro_f1:.3f}</td></tr>")

    interval_rows = []
    comparison_specs = [(task, winners[task]["family"], winners[task]["variant"],
                         "Training-selected model minus earlier fixed-setting job-conditions forest")
                        for task in ["Binary", "Four-class"]]
    comparison_specs.append(("Four-class", "Random forest", "Job conditions",
                             "Tuned job-conditions forest minus earlier fixed-setting job-conditions forest"))
    for task, family, variant, description in comparison_specs:
        new = probabilities.loc[probabilities.task.eq(task) & probabilities.family.eq(family) &
                                probabilities.variant.eq(variant)].set_index("cumu_id")
        old = previous.loc[previous.Task.eq(task) & previous.Version.eq("Job conditions")] if "Task" in previous else previous.loc[previous.task.eq(task) & previous.variant.eq("Job conditions")]
        old = old.set_index("cumu_id").loc[new.index]
        assert np.array_equal(old.truth.to_numpy(), new.truth.to_numpy())
        truth = new.truth.to_numpy()
        labels = [0, 1] if task == "Binary" else [1, 2, 3, 4]
        columns = [f"probability_{i}" for i in labels]
        prob = new[columns].to_numpy()
        pred = np.asarray(labels)[prob.argmax(axis=1)]
        def difference(idx):
            if task == "Binary":
                return average_precision_score(truth[idx] == 1, prob[idx, 1]) - average_precision_score(truth[idx] == 1, old.top_probability.to_numpy()[idx])
            return f1_score(truth[idx], pred[idx], labels=labels, average="macro", zero_division=0) - f1_score(truth[idx], old.prediction.to_numpy()[idx], labels=labels, average="macro", zero_division=0)
        rng = np.random.default_rng(42)
        pools = [np.flatnonzero(truth == label) for label in labels]
        draws = [difference(np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in pools])) for _ in range(500)]
        lo, hi = np.quantile(draws, [.025, .975])
        interval_rows.append({"task": task, "comparison": description,
                              "change": difference(np.arange(len(truth))), "lower": lo, "upper": hi})
    intervals = pd.DataFrame(interval_rows)
    intervals.to_csv(OUT / "paired_improvement_intervals.csv", index=False)

    binary, cutoff = chosen("Binary"), chosen("Binary", "Training-tuned threshold")
    four = chosen("Four-class")
    forest_four = get("Four-class", "Random forest", "Job conditions")
    logistic_default = get("Binary", "Logistic regression", "Job conditions")
    logistic_tuned = get("Binary", "Logistic regression", "Job conditions", "Training-tuned threshold")
    keras_rows = {}
    keras_best = {}
    for task in ["Binary", "Four-class"]:
        choice = max([r for r in selected if r["task"] == task and r["family"] == "Keras"], key=lambda r: r["cv_mean"])
        keras_rows[task] = get(task, "Keras", choice["variant"])
        keras_best[task] = choice
    w = winners["Four-class"]
    errors = confusion.loc[confusion.task.eq("Four-class") & confusion.family.eq(w["family"]) &
                           confusion.variant.eq(w["variant"]) & confusion.decision.eq("Default")]
    wrong = errors.loc[errors.truth.ne(errors.prediction), "n"].sum()
    adjacent = errors.loc[(errors.truth - errors.prediction).abs().eq(1), "n"].sum()
    adjacent_share = adjacent / wrong if wrong else 0
    old_four = pd.read_csv(HERE / "outputs/model_results.csv")
    old_four = old_four.loc[old_four.Task.eq("Four-class")] if "Task" in old_four else old_four
    if "Task" in old_four:
        old_f1 = float(old_four.loc[old_four.Version.eq("Job conditions"), "Macro F1"].iloc[0])
    else:
        old_f1 = float(old_four.loc[old_four.task.eq("Four-class") & old_four.variant.eq("Job conditions") & old_four.subset.eq("all_test"), "macro_f1"].iloc[0])
    kb = keras_best["Four-class"]
    kd = diagnostics.loc[diagnostics.task.eq("Four-class") & diagnostics.family.eq("Keras") & diagnostics.variant.eq(kb["variant"])].iloc[0]
    summary = {
        "selection": "Model family and inputs selected by training CV, not the highest test score.",
        "training_selected_winners": winners,
        "four_class_test_macro_f1": float(four.macro_f1), "earlier_four_class_macro_f1": old_f1,
        "tuned_job_conditions_forest_macro_f1": float(forest_four.macro_f1),
        "four_class_accuracy": float(four.accuracy),
        "binary_test_ap": float(binary.average_precision), "binary_cutoff": float(cutoff.threshold),
        "binary_default_top_f1": float(binary.top_f1), "binary_tuned_top_f1": float(cutoff.top_f1),
        "binary_default_precision": float(binary.top_precision), "binary_tuned_precision": float(cutoff.top_precision),
        "binary_default_recall": float(binary.top_recall), "binary_tuned_recall": float(cutoff.top_recall),
        "keras_binary_ap": float(keras_rows["Binary"].average_precision),
        "keras_four_class_macro_f1": float(keras_rows["Four-class"].macro_f1),
        "four_class_errors_between_neighboring_groups_share": float(adjacent_share),
        "keras_four_class_train_macro_f1": float(kd.training_primary),
        "keras_four_class_oof_macro_f1": float(kd.oof_primary),
        "limitations": "One reused test sample; no independent external validation, calibration, or causal conclusions. Small score differences may be uncertain.",
    }
    (OUT / "presentation_findings.json").write_text(json.dumps(summary, indent=2) + "\n")

    def image(filename):
        return "data:image/png;base64," + base64.b64encode((OUT / filename).read_bytes()).decode()
    diagnostics_table = diagnostics.copy().round(3).to_html(index=False, border=0)
    return f'''
<section id="tuning"><div class="eyebrow">Tuning, cutoffs, and Keras</div>
<h2>Tuning results</h2>
<p>The comparison includes random forests, logistic regression, decision trees, and Keras networks using the same input groups and respondents. <strong>All model settings and cutoffs were chosen from training data before the test results were calculated.</strong></p>
<div class="table"><table><thead><tr><th>Task</th><th>Model chosen by training validation</th><th>Inputs</th><th>Training-validation score</th><th>Test score</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>The four-group model scores <strong>{four.macro_f1:.3f} macro F1</strong>, compared with <strong>{old_f1:.3f}</strong> for the earlier fixed-setting job-condition forest. Its accuracy is <strong>{four.accuracy:.1%}</strong>. These are different measures.</p>
<p><strong>The top training scores were almost tied.</strong> The tuned job-condition forest scores <strong>{forest_four.macro_f1:.3f}</strong> on the test set, but the decision tree narrowly led training validation. Model selection remains based on training validation. Small differences here do not establish a dependable winner.</p>
<figure class="chart"><img src="{image('tuned_model_comparison.png')}" alt="Test average precision and four-class macro F1 for tuned decision trees, logistic regression, random forests, and Keras across four input groups."><figcaption>Each family’s settings were chosen separately using three training folds. Test scores use the same 914 people. All input groups include background factors; “all features” adds priorities, job conditions, fit flags, and O*NET autonomy.</figcaption></figure>

<h3>A different cutoff changes who gets flagged.</h3>
<p>For the training-selected binary model, the chosen cutoff is <strong>{cutoff.threshold:.2f}</strong>. At the default 0.50 cutoff, completely satisfied workers have precision <strong>{binary.top_precision:.1%}</strong>, recall <strong>{binary.top_recall:.1%}</strong>, and F1 <strong>{binary.top_f1:.3f}</strong>. At the training-chosen cutoff, those become <strong>{cutoff.top_precision:.1%}</strong>, <strong>{cutoff.top_recall:.1%}</strong>, and <strong>{cutoff.top_f1:.3f}</strong>.</p>
<p>A cutoff changes the final yes/no decision, not the model’s ranking: <strong>average precision stays {binary.average_precision:.3f}</strong>. The cutoff was selected to balance positive-class precision and recall. The four-group models still choose the group with the highest probability.</p>
<p><strong>A clearer example: logistic regression with job conditions.</strong> Its training-chosen cutoff of <strong>{logistic_tuned.threshold:.2f}</strong> raises test recall from <strong>{logistic_default.top_recall:.1%} to {logistic_tuned.top_recall:.1%}</strong> and positive-class F1 from <strong>{logistic_default.top_f1:.3f} to {logistic_tuned.top_f1:.3f}</strong>. Precision falls from <strong>{logistic_default.top_precision:.1%} to {logistic_tuned.top_precision:.1%}</strong>. The lower cutoff identifies more satisfied people and also produces more false positives. AP remains <strong>{logistic_tuned.average_precision:.3f}</strong>.</p>
<details><summary>See the training-only precision/recall tradeoff</summary><figure class="chart"><img src="{image('threshold_tradeoff.png')}" alt="Out-of-fold training precision, recall, and positive F1 across binary decision cutoffs."><figcaption>The cutoff was selected using training predictions only. Test results were not used to move it.</figcaption></figure></details>

<h3>Keras performance</h3>
<p>The Keras versions selected by training validation score <strong>{keras_rows['Binary'].average_precision:.3f} AP</strong> for the binary task and <strong>{keras_rows['Four-class'].macro_f1:.3f} macro F1</strong> for the four-group task. The search covered a 32-unit network and a 64/32-unit network, dropout, L2 regularization, balanced and unweighted training, and early stopping.</p>
<p class="small">These are actual <a href="https://keras.io/getting_started/">Keras models using the PyTorch backend</a>. Each training fold has a separate stopping subset. The final networks use all 2,742 training records for the epoch count chosen from those folds.</p>

<h3>Why is prediction still difficult?</h3>
<p><strong>The satisfaction groups are hard to separate.</strong> For the training-selected four-group model, <strong>{adjacent_share:.1%}</strong> of errors are between neighboring groups, such as “very satisfied” and “fairly satisfied.” That is an observed error pattern, not proof that a different grouping would solve the problem.</p>
<p><strong>Training performance does not fully carry over.</strong> The selected four-group Keras configuration scores <strong>{kd.training_primary:.3f}</strong> on its final training data versus <strong>{kd.oof_primary:.3f}</strong> on out-of-fold training predictions. A training gap can indicate overfitting. Limited data, missing inputs, and simplified survey ratings may also contribute; these experiments do not isolate one cause.</p>
<details><summary>Error chart, learning curves, and full results</summary>
<figure class="chart"><img src="{image('four_class_errors.png')}" alt="Confusion matrix for the four-class model chosen using training validation."><figcaption>Rows are actual groups; columns are predictions. Larger off-diagonal counts show common mistakes.</figcaption></figure>
<figure class="chart"><img src="{image('keras_validation_curves.png')}" alt="Keras inner-validation loss across epochs in three training folds."><figcaption>Early stopping uses these training-only validation losses. Lower is better.</figcaption></figure>
<div class="table"><table><thead><tr><th>Inputs</th><th>Model</th><th>Binary AP</th><th>Four-group macro F1</th></tr></thead><tbody>{''.join(all_rows)}</tbody></table></div>
<div class="table">{diagnostics_table}</div>
<p>For the training-selected models versus the earlier fixed forest, paired 95% intervals for the change are:</p>
<div class="table">{intervals.round(3).to_html(index=False, border=0)}</div>
<p class="small">500 paired stratified resamples of test respondents; conditional on the trained models. Intervals exclude retraining, survey design, and shared-occupation uncertainty.</p></details>
<div class="note"><strong>Interpretation:</strong> training-selected models provide the primary comparison. Threshold tradeoffs and ranking quality measure different aspects of performance. These remain research results from a reused test sample, not validated individual job recommendations.</div>
<div class="tags"><a class="tag" href="tuning_outputs/model_results.csv">Tuned results</a><a class="tag" href="tuning_outputs/candidate_results.csv">Search results</a><a class="tag" href="tuning_outputs/selected_models.json">Selected settings</a><a class="tag" href="tuning_outputs/tuning_setup.json">Run setup</a><a class="tag" href="tuning_outputs/presentation_findings.json">Presentation findings</a></div>
</section>'''
