"""Build a standalone HTML findings report from the completed technical run."""
from pathlib import Path
import base64
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from field_connections import build_connections
from tuning_report import build_tuning_report


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def read(name):
    return pd.read_csv(OUT / name)


def pie(values, labels, colors, filename):
    total = sum(values)
    fig, ax = plt.subplots(figsize=(8.5, max(4.4, .56 * len(labels))), facecolor="white")
    wedges, _, _ = ax.pie(
        values, colors=colors, startangle=90, counterclock=False,
        autopct=lambda pct: f"{pct:.1f}%" if pct > (8 if len(labels) > 6 else 5) else "",
        pctdistance=.7, textprops={"fontsize": 14, "color": "white", "weight": "bold"},
        wedgeprops={"edgecolor": "white", "linewidth": 2})
    ax.legend(wedges, [f"{label}\n{n:,} ({n / total:.1%})" for label, n in zip(labels, values)],
              loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=11,
              labelspacing=1.05)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def main():
    setup = json.loads((OUT / "evaluation_setup.json").read_text())
    results = read("model_results.csv")
    main_results = results.loc[results.subset.eq("all_test")].set_index(["task", "variant"])
    audit = read("occupation_match_audit.csv")
    counts = audit.groupby("status").n.sum()
    total = setup["sample_n"]
    assert int(counts.sum()) == total
    attributes = read("attribute_sources.csv")
    # Reporting groups follow the first two digits of the mapped SOC code.
    # Keep all training respondents in the denominator, including unknown fields.
    field_names = {
        "11": "Management (including legislators)", "13": "Business and finance",
        "15": "Computing and mathematics", "17": "Architecture and engineering",
        "19": "Life, physical, and social sciences", "21": "Community and social services",
        "23": "Legal", "25": "Education and libraries", "27": "Arts, design, media, and sports",
        "29": "Healthcare practitioners", "31": "Healthcare support", "33": "Protective services",
        "35": "Food preparation and service", "37": "Building and grounds maintenance",
        "39": "Personal care and service", "41": "Sales", "43": "Office and administrative support",
        "45": "Farming, fishing, and forestry", "47": "Construction and extraction",
        "49": "Installation, maintenance, and repair", "51": "Production",
        "53": "Transportation and material moving", "55": "Military-specific occupations",
    }
    occupations = read("occupation_satisfaction_train.csv")
    occupations["soc_prefix"] = occupations.code.str[:2]
    assert occupations.soc_prefix.isin(field_names).all()
    fields = occupations.groupby("soc_prefix").n.sum().sort_values(ascending=False).reset_index()
    fields["field"] = fields.soc_prefix.map(field_names)
    mapped_train = int(fields.n.sum())
    unknown_train = setup["train_n"] - mapped_train
    assert mapped_train == 1606 and unknown_train == 1136
    fields["share_all_training"] = fields.n / setup["train_n"]
    fields["share_mapped_training"] = fields.n / mapped_train
    unknown = {"soc_prefix": "", "n": unknown_train,
        "field": "Occupation unavailable or unresolved", "share_all_training": unknown_train / setup["train_n"],
        "share_mapped_training": None}
    pd.DataFrame(fields.to_dict("records") + [unknown]).to_csv(OUT / "training_occupation_fields.csv", index=False)
    selected = fields.head(6).soc_prefix.tolist()
    if "23" not in selected:
        selected.append("23")
    selected_fields = fields.set_index("soc_prefix").loc[selected]
    other_n = int(fields.loc[~fields.soc_prefix.isin(selected), "n"].sum())
    field_image = pie(
        selected_fields.n.astype(int).tolist() + [other_n, unknown_train],
        selected_fields.field.tolist() + ["Other mapped occupational fields", "Occupation unavailable or unresolved"],
        ["#3A8A6D", "#1A4BB1", "#B18515", "#8265A8", "#277F8B", "#A14A63", "#6659A8", "#8EA897", "#B9BFBA"],
        "training_occupation_fields_pie.png")
    field_rows = "".join(
        f"<tr><th scope='row'>{html.escape(row.field)}</th><td>{row.n:,}</td>"
        f"<td>{row.share_all_training:.1%}</td><td>{row.share_mapped_training:.1%}</td></tr>"
        for row in fields.itertuples())
    field_rows += f"<tr><th scope='row'>Occupation unavailable or unresolved</th><td>{unknown_train:,}</td><td>{unknown_train/setup['train_n']:.1%}</td><td>—</td></tr>"
    categories = [
        ("matched_autonomy", "Usable O*NET autonomy", "#3A8A6D"),
        ("missing_source_isco08", "No source occupation code", "#1A4BB1"),
        ("isco08_not_in_crosswalk", "Code absent from crosswalk", "#B18515"),
        ("no_usable_autonomy_rating", "Matched code; no autonomy rating", "#8265A8"),
        ("ambiguous_crosswalk", "Conflicting matches withheld", "#C13420"),
    ]
    matching_image = pie([int(counts[key]) for key, _, _ in categories],
                         [label for _, label, _ in categories],
                         [color for _, _, color in categories], "occupation_matching_pie.png")
    linked = int(counts.matched_autonomy + counts.no_usable_autonomy_rating)
    year_rows = []
    for year, group in audit.groupby("year"):
        n = int(group.n.sum())
        matched = int(group.loc[group.status.eq("matched_autonomy"), "n"].sum())
        year_rows.append(f"<tr><th scope='row'>{year}</th><td>{n:,}</td><td>{matched:,}</td><td>{matched/n:.1%}</td></tr>")
    variants = ["Dummy prior", "Baseline", "Unmet flags (7)", "Unmet share (7)",
                "Severity score (7)", "Weighted severity (7)", "Unmet flags (8)",
                "ISSP fit + O*NET", "Job conditions", "Conditions + priorities",
                "Components + fit", "Components + severity score", "Components + weighted score"]
    friendly = {"Dummy prior": "No-information reference", "Baseline": "Background only",
                "Unmet flags (7)": "Seven separate unmet flags", "Unmet share (7)": "Simple unmet share",
                "Severity score (7)": "Severity score", "Weighted severity (7)": "Weighted severity",
                "Unmet flags (8)": "Eight separate unmet flags", "ISSP fit + O*NET": "Eight unmet flags + O*NET",
                "Job conditions": "Original job-condition answers", "Conditions + priorities": "Conditions + priorities",
                "Components + fit": "Conditions + priorities + flags",
                "Components + severity score": "Conditions + priorities + severity",
                "Components + weighted score": "Conditions + priorities + weighted score"}
    result_rows = []
    for name in variants:
        binary = main_results.loc[("Binary", name)]
        four = main_results.loc[("Four-class", name)]
        cls = " class='best'" if name == "Job conditions" else ""
        result_rows.append(f"<tr{cls}><th scope='row'>{html.escape(friendly[name])}</th>"
                           f"<td>{binary.average_precision:.3f}</td><td>{four.macro_f1:.3f}</td></tr>")
    raw_binary = main_results.loc[("Binary", "Job conditions")]
    raw_four = main_results.loc[("Four-class", "Job conditions")]
    current_four = raw_four
    current_model = "random forest with background factors and job-condition answers"
    tuned_winners = HERE / "tuning_outputs/training_selected_winners.json"
    if tuned_winners.exists():
        winner = json.loads(tuned_winners.read_text())["Four-class"]
        tuned_results = pd.read_csv(HERE / "tuning_outputs/model_results.csv")
        current_four = tuned_results.loc[tuned_results.task.eq("Four-class") & tuned_results.family.eq(winner["family"]) &
                                          tuned_results.variant.eq(winner["variant"]) & tuned_results.decision.eq("Default")].iloc[0]
        current_model = f"{winner['family']} with {winner['variant'].lower()} inputs"
    binary_counts = read("target_counts.csv")
    four_test_counts = binary_counts.loc[binary_counts.task.eq("Four-class") & binary_counts.subset.eq("test")]
    majority_accuracy = four_test_counts.n.max() / four_test_counts.n.sum()
    top_n = int(binary_counts.loc[binary_counts.task.eq("Binary") & binary_counts.subset.eq("test") &
                                binary_counts.label.eq(1), "n"].iloc[0])
    evidence = read("comparison_intervals.csv")
    wanted = evidence.loc[evidence.subset.eq("all_test") & (
        ((evidence.added.eq("Severity score (7)")) & evidence.reference.eq("Unmet share (7)")) |
        ((evidence.added.eq("Weighted severity (7)")) & evidence.reference.eq("Severity score (7)")) |
        evidence.added.eq("Components + weighted score") |
        evidence.added.eq("ISSP fit + O*NET"))].copy()
    wanted = wanted[["task", "added", "reference", "change", "lower", "upper"]]
    wanted.columns = ["Task", "Added", "Reference", "Change", "95% lower", "95% upper"]
    evidence_table = wanted.to_html(index=False, float_format=lambda x: f"{x:+.3f}", classes="evidence", border=0)
    source_rows = []
    for row in attributes.itertuples():
        source_rows.append(f"<tr><th scope='row'>{html.escape(row.attribute)}</th><td>ISSP</td><td>ISSP</td>"
                           f"<td>{'Separate O*NET autonomy proxy' if row.attribute == 'Independence' else 'No O*NET equivalent used'}</td></tr>")
    page = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>swytch · Technical findings</title>
<style>
:root{--ink:#17302b;--muted:#52665f;--green:#3a8a6d;--blue:#1a4bb1;--line:#dce5e0;--pale:#f3f7f5}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#fff;color:var(--ink);font:17px/1.65 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
a{color:var(--blue);text-underline-offset:3px}a:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b18515;outline-offset:4px}
header,main,footer{max-width:1160px;margin:auto;padding:0 32px}header{padding-top:45px;padding-bottom:34px;border-bottom:1px solid var(--line)}
.brand{font-size:20px;font-weight:750;color:var(--green)}.eyebrow{font-size:14px;letter-spacing:.1em;text-transform:uppercase;font-weight:650;color:var(--muted)}
h1{font-size:clamp(34px,5vw,57px);line-height:1.12;letter-spacing:-.035em;max-width:900px;margin:19px 0}h2{font-size:30px;line-height:1.25;letter-spacing:-.02em;margin:0 0 17px}h3{font-size:21px;line-height:1.35;margin:10px 0}
p{margin:12px 0}.intro{font-size:21px;max-width:850px;color:var(--muted)}nav{display:flex;gap:22px;flex-wrap:wrap;margin-top:24px;font-size:16px}
section{padding:40px 0;border-bottom:1px solid var(--line);scroll-margin-top:15px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:30px}.metric{border-top:4px solid var(--green);padding-top:15px}.metric:nth-child(2){border-color:var(--blue)}
.large{font-size:42px;font-weight:750;letter-spacing:-.035em;line-height:1.25}.small{font-size:14px;color:var(--muted)}.note{background:var(--pale);border-left:4px solid var(--green);padding:16px 20px;margin:22px 0}.blue{border-color:var(--blue)}
.setup{display:flex;gap:35px;flex-wrap:wrap;padding-top:10px}.setup strong{font-size:24px;display:block}.chart img{width:100%;height:auto;display:block}.chart{margin:0}.chart figcaption{font-size:15px;color:var(--muted)}
.table{overflow-x:auto;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:16px}th,td{text-align:left;padding:12px 14px;border-bottom:1px solid var(--line);vertical-align:top}thead th{background:var(--pale);font-size:14px}tbody th{font-weight:550}.best th,.best td{background:#e8f3ed;font-weight:700}
.steps{padding-left:23px}.steps li{margin:12px 0}code{font-size:14px;overflow-wrap:anywhere;background:var(--pale);padding:2px 5px;border-radius:3px}.scores{display:flex;gap:20px;flex-wrap:wrap;padding:18px 0}.scores>div{flex:1;min-width:190px}.scores strong{display:block;font-size:31px;line-height:1.25}.scores span{font-size:15px;color:var(--muted)}
select{font:inherit;font-size:15px;color:var(--ink);padding:8px 25px 8px 10px;border:1px solid #b8c7be;border-radius:5px;background:#fff;max-width:100%;appearance:none;background-image:linear-gradient(45deg,transparent 50%,#52665f 50%),linear-gradient(135deg,#52665f 50%,transparent 50%);background-position:calc(100% - 14px) 50%,calc(100% - 9px) 50%;background-size:5px 5px;background-repeat:no-repeat}
.example{background:var(--pale);padding:24px;border-radius:8px}.example td,.example th{padding:10px 8px}.example select{width:100%}.example table{background:white}.example td:first-child{min-width:145px}.example td:not(:first-child){min-width:195px}
summary{cursor:pointer;font-weight:650;padding:12px 0}.callout{font-size:22px;max-width:850px}.tags{display:flex;gap:8px;flex-wrap:wrap}.tag{background:var(--pale);padding:5px 10px;font-size:14px;border-radius:4px}footer{padding-top:25px;padding-bottom:40px;font-size:14px;color:var(--muted)}
@media(max-width:780px){header,main,footer{padding-left:20px;padding-right:20px}.grid{grid-template-columns:1fr;gap:25px}section{padding:30px 0}.example{padding:15px}.large{font-size:36px}}
@media print{nav,.interactive-note{display:none}header,main,footer{max-width:none;padding-left:0;padding-right:0}body{font-size:11pt}.grid{grid-template-columns:1fr 1fr}section{padding:20px 0}.chart img{max-height:320px;object-fit:contain}a{color:inherit}.example{break-inside:avoid}thead{display:table-header-group}}
</style></head><body>
<header><div class="brand">swytch <span class="small">/ project findings</span></div>
<div class="eyebrow">US ISSP + O*NET · December 2026</div>
<h1>Does job fit help predict satisfaction?</h1>
<p class="intro">Fit information improves on background factors alone. The analysis compares original job answers, fit scores, tuned models, and Keras networks.</p>
<div class="setup"><div><strong>3,656</strong>US respondents</div><div><strong>2,742</strong>used for training</div><div><strong>914</strong>used for testing</div></div>
<nav aria-label="Report sections"><a href="#metrics">Evaluation metrics</a><a href="#matching">O*NET matching</a><a href="#fields">Occupational fields</a><a href="#fit">Fit calculator</a><a href="#results">First comparison</a>@@TUNING_NAV@@<a href="#business-use">What the results mean</a><a href="#connections">Patterns in the data</a></nav>
</header><main>
<section id="metrics"><h2>Evaluation metrics</h2>
<div class="grid"><article class="metric"><h3>Finding completely satisfied workers</h3>
<p>The binary model predicts whether someone chose <strong>“completely satisfied” (score 1)</strong> or any other answer (scores 2–7).</p>
<p><strong>Average precision (AP)</strong> measures how well the model puts completely satisfied people near the top of its predictions. Higher is better; 1 is perfect.</p>
<p class="small">There are @@TOP_N@@ completely satisfied people in the 914-person test sample. A model giving everyone the same probability scores @@DUMMY_AP@@.</p></article>
<article class="metric"><h3>Predicting four satisfaction groups</h3>
<p>The groups are <strong>completely satisfied</strong>, <strong>very satisfied</strong>, <strong>fairly satisfied</strong>, and <strong>neutral or dissatisfied</strong>.</p>
<p><strong>Macro F1</strong> balances wrong predictions and missed cases for each group, then gives all four groups equal weight. Higher is better; 1 is perfect.</p>
<p class="small">The groups correspond to survey scores 1, 2, 3, and 4–7. A model ignoring all inputs scores @@DUMMY_F1@@.</p></article></div>
<p><strong>Neither score is accuracy.</strong> For example, a macro F1 of 0.448 does not mean 44.8% of people were classified correctly.</p>
</section>

<section id="matching"><h2>O*NET coverage</h2>
<p><strong>ISSP provides people’s priorities, reported job conditions, and satisfaction.</strong> O*NET adds one occupation-level measure: freedom to make decisions. It describes a typical occupation, rather than a specific workplace.</p>
<p>The crosswalk links <strong>@@LINKED@@ people</strong> to an occupation. Of those, <strong>@@USABLE@@</strong> have a usable autonomy rating—<strong>@@USABLE_PCT@@ of the full sample</strong>.</p>
<figure class="chart"><img src="@@MATCH_IMAGE@@" alt="O*NET matching: 2,022 usable autonomy ratings; 904 missing source codes; 566 codes absent from the crosswalk; 137 matched codes without autonomy ratings; 27 conflicting matches."><figcaption>All 3,656 respondents are included. People without a rating remain in the models; missing inputs are filled using training data.</figcaption></figure>
<p><strong>Matching issue:</strong> three occupation codes have conflicting matches, affecting 27 people. Their O*NET inputs remain missing because the crosswalk does not identify a unique match.</p>
<p><strong>Prediction benefit was mixed.</strong> Adding O*NET to eight fit flags raises binary test AP from 0.314 to 0.333, but four-group macro F1 falls from 0.385 to 0.378. The binary gain does not repeat in training-fold results.</p>
<details><summary>Matching by year and data sources</summary><div class="table"><table><thead><tr><th>Year</th><th>People</th><th>Usable autonomy</th><th>Coverage</th></tr></thead><tbody>@@YEAR_ROWS@@</tbody></table></div>
<p>All 873 respondents from 1989 lack the source occupation code. The O*NET ratings are also newer than these survey responses.</p>
<p>ISSP supplies 12 background factors, eight personal priorities, and eight job-condition answers. All eight unmet-priority flags compare ISSP answers. O*NET supplies a separate autonomy rating and helps calculate an autonomy-shortfall flag.</p>
<div class="table"><table><thead><tr><th>Attribute</th><th>Importance</th><th>Job conditions</th><th>O*NET input</th></tr></thead><tbody>@@SOURCE_ROWS@@</tbody></table></div></details></section>

<section id="fields"><h2>Which occupational fields are represented?</h2>
<p>We know the occupational field for <strong>1,606 of the 2,742 training respondents</strong>. The other <strong>1,136</strong> appear as unavailable or unresolved.</p>
<figure class="chart"><img src="@@FIELD_IMAGE@@" alt="Training occupations: office support 182, transportation 166, sales 152, education 120, business and finance 108, management 104, legal 23, other mapped fields 751, and unavailable or unresolved 1,136."><figcaption>Training sample only. The six largest known fields and legal are shown separately; the remaining known fields are combined. These groups describe occupations, not employer industries.</figcaption></figure>
<details><summary>See all occupational fields</summary><div class="table"><table><thead><tr><th>Field</th><th>People</th><th>Share of all 2,742</th><th>Share of known 1,606</th></tr></thead><tbody>@@FIELD_ROWS@@</tbody></table></div>
<p>The known occupations include 23 people in legal work, including 15 lawyers, and one legislator, grouped under management. Groups are based on the first two digits of the mapped occupation code.</p></details></section>

<section id="fit"><h2>Fit scores as model inputs</h2>
<p>It summarizes whether a job provides what someone values. For example, if security matters to a person but their job does not seem secure, we mark an <strong>unmet priority</strong>.</p>
<p>The earlier notebooks gave the models eight separate unmet-priority flags. This analysis also tests a simple count and two severity scores. Model settings and respondents stay the same across the input comparisons.</p>
<div class="example"><h3>Fit-gap calculator</h3>
<p>Change the answers below. The scores show <strong>how large the fit gap is</strong>; they are inputs a model can use, not predictions of satisfaction.</p>
<p class="small">Example: security is very important but the job does not provide it; income is important and the job does provide it.</p>
<div class="table"><table id="example-table"><thead><tr><th>Attribute</th><th>How important is it?</th><th>“My job provides this”</th><th>Unmet?</th></tr></thead><tbody>@@EXAMPLE_ROWS@@</tbody></table></div>
<div class="scores" aria-live="polite"><div><strong id="count-score">14.3%</strong><span>Share of unmet priorities</span></div><div><strong id="severity-score">14.3%</strong><span>Gap severity</span></div><div><strong id="weighted-score">66.7%</strong><span>Severity weighted by importance</span></div></div>
<p id="formula">1 unmet / 7; severity 3 / 21; weighted severity 6 / 9.</p>
<p class="small">Higher means a larger gap. Each score uses a different scale, so the percentages are not directly interchangeable. This example does not run a trained model.</p></div>
<details><summary>How the scores are calculated</summary><div class="table"><table><thead><tr><th>Score</th><th>Rule</th></tr></thead><tbody>
<tr><th>Unmet share</th><td>Number of unmet priorities divided by seven. A priority is unmet when it matters to the person and they do not agree that the job provides it.</td></tr>
<tr><th>Severity</th><td>For important attributes, neutral answers receive 1 point, disagreement 2, and strong disagreement 3. Add the points and divide by 21.</td></tr>
<tr><th>Weighted severity</th><td>Give “very important” twice the weight of “important,” then divide the weighted points by the maximum possible weighted total.</td></tr></tbody></table></div>
<p>All seven answers are needed for these scores. Work-hours control is a separate eighth flag. A neutral answer means the condition was not confirmed, rather than proof it is absent.</p><p class="small">These are research rules chosen before evaluation, not swytch’s proprietary scoring recipe.</p></details></section>

<section id="results"><h2>First comparison: which inputs helped most?</h2>
<p>In the original fixed-setting forest comparison, <strong>people’s job-condition answers performed best.</strong> Fit scores beat the background-only model, but did not beat those original answers. The tuning results below are a separate comparison.</p>
<div class="table"><table><thead><tr><th>Inputs added to background factors</th><th>Binary AP</th><th>Four-group macro F1</th></tr></thead><tbody>@@MAIN_RESULT_ROWS@@</tbody></table></div>
<p>Severity improves on a simple count for the four-group task. Giving extra weight to stronger priorities adds no clear benefit over unweighted severity. Adding fit scores to the original conditions and priorities also shows no clear improvement.</p>
<details><summary>Full results and uncertainty</summary><div class="table"><table><thead><tr><th>Inputs</th><th>Binary AP</th><th>Four-group macro F1</th></tr></thead><tbody>@@RESULT_ROWS@@</tbody></table></div>
<p>Every model includes the same background factors except the no-information reference, which ignores inputs. Job-condition accuracy is @@BINARY_ACC@@ for the binary task and @@FOUR_ACC@@ for the four-group task.</p>
<div class="table">@@EVIDENCE_TABLE@@</div><p class="small">Intervals use 500 paired resamples of test respondents. A range crossing zero does not establish an improvement. The intervals do not capture variation from retraining, survey design, or shared occupations.</p></details>
<details><summary>How the comparison was run</summary><p>All versions use random forests with 200 trees, maximum depth 8, at least 25 people per leaf, and balanced class weights. We used the same 2,742/914 split and three training folds. Missing values and categories were handled inside each fold. There was no tuning or threshold search.</p>
<p>The saved results also check the same models on people with complete fit answers and usable O*NET ratings. This test sample has been examined before, so these results remain exploratory.</p></details></section>

@@TUNING@@
<section id="business-use"><h2>Interpreting a macro F1 score of @@CURRENT_F1@@</h2>
<p>The current model selected by training validation is <strong>@@CURRENT_MODEL@@</strong>.</p>
<p>This is the <strong>macro F1 score for our four-group model</strong>. It balances two questions for each group: when the model picks that group, how often is it right (<strong>precision</strong>), and how many people in that group does it find (<strong>recall</strong>)? It then averages the four group scores equally.</p>
<p><strong>A score of 1 is perfect. @@CURRENT_F1@@ leaves substantial room for improvement.</strong> It does not mean the model is correct @@F1_AS_PERCENT@@ of the time. Its actual accuracy is <strong>@@CURRENT_ACC@@</strong> on 914 test respondents, compared with <strong>@@MAJORITY_ACC@@</strong> if we always picked the largest group. It still chooses the wrong group for <strong>@@CURRENT_ERROR@@</strong> of respondents.</p>

<h3>Model outputs</h3>
<p>It predicts <strong>how satisfied someone is with their current job</strong>. Two model versions are evaluated:</p>
<div class="table"><table><thead><tr><th>Version</th><th>Predicted output</th></tr></thead><tbody>
<tr><th scope="row">Four-group model</th><td>Completely satisfied, very satisfied, fairly satisfied, or neutral/dissatisfied.</td></tr>
<tr><th scope="row">Binary model</th><td>Completely satisfied, or any other response. The second group includes people who are still satisfied.</td></tr></tbody></table></div>
<p>Each version can return estimated probabilities and a final category. For example, the four-group model might choose “very satisfied” because that group has the highest estimated probability. The probabilities have not been calibrated against observed frequencies and should not be treated as reliable personal odds.</p>
<p class="small">A fit-gap score goes into the model; a predicted satisfaction category comes out. The model does not recommend an occupation or estimate how much someone’s satisfaction would change after switching jobs.</p>

<h3>Business readiness</h3>
<div class="note"><strong>Useful for research; not yet dependable for individual job recommendations.</strong> The findings can help a business choose topics for employee interviews or a workplace study. They are not strong enough to drive individual career or employment decisions.</div>
<p>The experiments use answers about a job the person already holds. Prediction for a job someone has never held has not been validated.</p>
<p>Practical use requires fresh validation data, checks on predicted probabilities, and a defined business decision against which to judge errors. <strong>No single F1 cutoff makes a model ready for business use.</strong></p>
</section>

@@CONNECTIONS@@
</main><footer><details><summary>Data and supporting files</summary><div class="tags"><a class="tag" href="technical_review.ipynb">Review notebook</a><a class="tag" href="outputs/model_results.csv">Model results</a><a class="tag" href="outputs/cv_summary.csv">Training-fold results</a><a class="tag" href="outputs/occupation_match_audit.csv">Matching audit</a><a class="tag" href="outputs/attribute_sources.csv">Attribute sources</a><a class="tag" href="outputs/evaluation_setup.json">Evaluation setup</a></div>
<p>Sources: ISSP Work Orientations I–IV (ZA8797), US respondents with valid satisfaction scores; O*NET 30.3 Freedom to Make Decisions.</p></details>
<p>These findings describe associations, not causes or population estimates. The models use people’s current-job answers, which would not be available before taking a job.</p></footer>
<script>
const exampleRows = Array.from(document.querySelectorAll('#example-table tbody tr'));
function updateExample() {
  let count=0, penaltyTotal=0, weightedPenalty=0, weightTotal=0;
  for (const row of exampleRows) {
    const importance=Number(row.querySelector('.importance').value);
    const provision=Number(row.querySelector('.provision').value);
    const important=importance<=2;
    const penalty=important ? Math.max(0,provision-2) : 0;
    const weight=importance===1 ? 2 : importance===2 ? 1 : 0;
    const unmet=important && provision>=3;
    count+=Number(unmet); penaltyTotal+=penalty;
    weightedPenalty+=weight*penalty; weightTotal+=weight;
    row.querySelector('.unmet').textContent=unmet ? 'Yes' : 'No';
  }
  document.querySelector('#count-score').textContent=(100*count/7).toFixed(1)+'%';
  document.querySelector('#severity-score').textContent=(100*penaltyTotal/21).toFixed(1)+'%';
  document.querySelector('#weighted-score').textContent=(weightTotal ? 100*weightedPenalty/(3*weightTotal) : 0).toFixed(1)+'%';
  document.querySelector('#formula').textContent=`${count} unmet / 7; severity ${penaltyTotal} / 21; weighted severity ${weightedPenalty} / ${3*weightTotal}.`+(weightTotal ? '' : ' No important attributes: score is defined as zero.');
}
for (const row of exampleRows) row.addEventListener('change',updateExample);
updateExample();
</script></body></html>'''
    example_rows = []
    for i, attribute in enumerate(attributes.attribute.iloc[:7]):
        default_importance = 1 if i == 0 else 2 if i == 1 else 5
        default_provision = 5 if i == 0 else 2 if i == 1 else 1
        def options(values, default):
            return "".join(f'<option value="{v}"{" selected" if v == default else ""}>{label}</option>' for v, label in values)
        importance = options([(1, "Very important"), (2, "Important"), (5, "Less important")], default_importance)
        provision = options([(1, "Strongly agree"), (2, "Agree"), (3, "Neither agree nor disagree"), (4, "Disagree"), (5, "Strongly disagree")], default_provision)
        label = html.escape(attribute)
        example_rows.append(f'<tr><th scope="row">{label}</th><td><select class="importance" aria-label="{label}: importance">{importance}</select></td><td><select class="provision" aria-label="{label}: provision">{provision}</select></td><td class="unmet">{"Yes" if i == 0 else "No"}</td></tr>')
    replacements = {
        "TUNING": build_tuning_report(), "TUNING_NAV": '<a href="#tuning">Tuning and Keras</a>' if tuned_winners.exists() else "",
        "CONNECTIONS": build_connections(),
        "FIELD_IMAGE": field_image, "MATCH_IMAGE": matching_image,
        "SOURCE_ROWS": "".join(source_rows), "YEAR_ROWS": "".join(year_rows), "FIELD_ROWS": field_rows,
        "RESULT_ROWS": "".join(result_rows), "MAIN_RESULT_ROWS": "".join(result_rows[i] for i in [1, 2, 3, 4, 5, 7, 8]), "EVIDENCE_TABLE": evidence_table,
        "EXAMPLE_ROWS": "".join(example_rows), "LINKED": f"{linked:,}",
        "USABLE": f"{int(counts.matched_autonomy):,}", "USABLE_PCT": f"{counts.matched_autonomy/total:.1%}",
        "TOP_N": str(top_n), "DUMMY_AP": f'{main_results.loc[("Binary", "Dummy prior"), "average_precision"]:.3f}',
        "DUMMY_F1": f'{main_results.loc[("Four-class", "Dummy prior"), "macro_f1"]:.3f}',
        "BINARY_ACC": f"{raw_binary.accuracy:.1%}", "FOUR_ACC": f"{raw_four.accuracy:.1%}",
        "MAJORITY_ACC": f"{majority_accuracy:.1%}", "F1_AS_PERCENT": f"{current_four.macro_f1:.1%}",
        "CURRENT_F1": f"{current_four.macro_f1:.3f}", "CURRENT_ACC": f"{current_four.accuracy:.1%}",
        "CURRENT_ERROR": f"{1-current_four.accuracy:.1%}", "CURRENT_MODEL": html.escape(current_model),
        "RAW_AP": f"{raw_binary.average_precision:.3f}", "RAW_F1": f"{raw_four.macro_f1:.3f}",
    }
    for key, value in replacements.items():
        page = page.replace(f"@@{key}@@", value)
    assert "@@" not in page
    path = HERE / "findings.html"
    path.write_text(page)
    print(f"Created {path}")
    print("Created occupation_matching_pie.png, training_occupation_fields_pie.png, and training_occupation_fields.csv in outputs/.")


if __name__ == "__main__":
    main()
