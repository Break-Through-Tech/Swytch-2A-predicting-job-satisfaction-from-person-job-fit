"""Explore occupational fields and satisfaction using training respondents only."""
from pathlib import Path
import base64
import hashlib
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr

from run_analysis import PAIRS, ROOT, fit_features, wilson


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"


def save_figure(fig, filename):
    fig.savefig(OUT / filename, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode((OUT / filename).read_bytes()).decode()


def rate_record(group):
    n, top_n = len(group), int(group.top.sum())
    lo, hi = wilson(top_n, n)
    return {"n": n, "top_n": top_n, "top_rate": top_n / n,
            "lower": lo, "upper": hi}


def build_connections():
    setup = json.loads((OUT / "evaluation_setup.json").read_text())
    data_path = ROOT / "data/constructed_datasets/issp.csv"
    assert hashlib.sha256(data_path.read_bytes()).hexdigest() == setup["source_sha256"][str(data_path.relative_to(ROOT))]
    split = pd.read_csv(OUT / "respondent_split.csv")
    training_ids = split.loc[split.split.eq("train"), "cumu_id"]
    df = pd.read_csv(data_path, low_memory=False)
    df = df.loc[df.cumu_id.isin(training_ids)].reset_index(drop=True)
    assert len(df) == setup["train_n"] and df.cumu_id.is_unique
    assert set(df.cumu_id).isdisjoint(split.loc[split.split.eq("test"), "cumu_id"])
    assert df.country.eq(840).all() and df.job_satisfaction.between(1, 7).all()
    priorities, _, flags, _, valid = fit_features(df)
    df["unmet_count"] = flags.iloc[:, :7].sum(axis=1, min_count=7)
    df["top"] = df.job_satisfaction.eq(1)
    df["gap_group"] = df.unmet_count.clip(upper=3)
    ambiguous = df.isco08.isin(setup["occupation_check"]["ambiguous_isco_codes"])
    df["field"] = df.ONET_SOC_CODE.astype("string").str[:2].mask(ambiguous)
    names = pd.read_csv(OUT / "training_occupation_fields.csv", dtype={"soc_prefix": "string"})
    field_names = names.dropna(subset=["soc_prefix"]).set_index("soc_prefix").field.to_dict()
    assert df.field.dropna().isin(field_names).all()
    assert df.field.notna().sum() == 1606

    gap_rows = [{"unmet_group": "3+" if k == 3 else str(int(k)), **rate_record(g)}
                for k, g in df.dropna(subset=["unmet_count"]).groupby("gap_group")]
    gaps = pd.DataFrame(gap_rows)
    gaps.to_csv(OUT / "gap_satisfaction_training.csv", index=False)
    wave_rows = []
    for (year, group), subset in df.dropna(subset=["unmet_count"]).groupby(["module_year", "gap_group"]):
        wave_rows.append({"year": int(year), "unmet_group": "3+" if group == 3 else str(int(group)), **rate_record(subset)})
    waves = pd.DataFrame(wave_rows)
    waves.to_csv(OUT / "gap_satisfaction_by_wave.csv", index=False)

    field_rows = []
    for code, group in df.loc[df.field.notna()].groupby("field"):
        field_rows.append({"soc_prefix": code, "field": field_names[code], **rate_record(group),
            "complete_fit_n": int(group.unmet_count.notna().sum()),
            "mean_unmet_count": group.unmet_count.mean(), "n_at_least_50": len(group) >= 50})
    fields = pd.DataFrame(field_rows).sort_values("n", ascending=False)
    fields.to_csv(OUT / "field_satisfaction_training.csv", index=False)
    eligible = fields.loc[fields.n_at_least_50].copy()
    assert eligible.n.sum() == 1266
    pair_rows = []
    for code, group in df.loc[df.field.notna()].groupby("field"):
        idx = group.index
        for i, (label, p, _) in enumerate(PAIRS):
            mask = priorities.loc[idx, p].le(2) & valid[label].loc[idx]
            values = flags.iloc[idx, i].loc[mask]
            n, unmet_n = len(values), int(values.sum())
            lo, hi = wilson(unmet_n, n)
            pair_rows.append({"soc_prefix": code, "field": field_names[code], "field_n": len(group),
                              "attribute": label, "important_observed_n": n, "unmet_n": unmet_n,
                              "unmet_share": unmet_n / n if n else np.nan, "lower": lo, "upper": hi})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(OUT / "field_priority_gaps_training.csv", index=False)

    complete = df.dropna(subset=["unmet_count"])
    # Higher original satisfaction code means WORSE satisfaction, so positive
    # rho here means more unmet priorities accompany worse satisfaction.
    rho, _ = spearmanr(complete.unmet_count, complete.job_satisfaction)
    wave_correlations = []
    for year, group in complete.groupby("module_year"):
        r, _ = spearmanr(group.unmet_count, group.job_satisfaction)
        wave_correlations.append({"year": int(year), "n": len(group), "spearman_rho": float(r)})
    within_fields = []
    for code in eligible.soc_prefix:
        group = complete.loc[complete.field.eq(code)]
        r, _ = spearmanr(group.unmet_count, group.job_satisfaction)
        within_fields.append({"soc_prefix": code, "field": field_names[code], "n": len(group), "spearman_rho": float(r)})
    pd.DataFrame(within_fields).to_csv(OUT / "within_field_correlations_training.csv", index=False)
    contingency = pd.crosstab(df.loc[df.field.isin(eligible.soc_prefix), "field"],
                              df.loc[df.field.isin(eligible.soc_prefix), "top"])
    chi2, p, dof, expected = chi2_contingency(contingency)
    ecological_rho, _ = spearmanr(eligible.mean_unmet_count, eligible.top_rate)
    summary = {
        "sample": "Training only; no test outcomes used for this exploration.",
        "training_n": len(df), "complete_core_pairs_n": len(complete),
        "mapped_training_n": int(df.field.notna().sum()), "minimum_field_n_for_charts": 50,
        "gap_vs_original_satisfaction_spearman_rho": float(rho),
        "direction": "Original satisfaction codes run from 1 best to 7 worst; positive rho means more gaps accompany worse satisfaction.",
        "wave_correlations": wave_correlations,
        "field_group_count": len(eligible), "eligible_field_respondents": int(eligible.n.sum()),
        "field_vs_top_class_chi_square": {"chi2": float(chi2), "df": int(dof), "p": float(p),
                                         "cramers_v": float(np.sqrt(chi2 / contingency.to_numpy().sum())),
                                         "min_expected_count": float(expected.min())},
        "field_means_ecological_spearman_rho": float(ecological_rho),
        "interpretation": "Exploratory and unweighted. Raw associations do not control for other differences or establish causes. Conventional chi-square and Wilson intervals assume independent respondents; occupation clustering and survey design are not modeled. No multiple-comparison adjustment; field patterns are examples for future study, not established rankings.",
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (OUT / "field_connections_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(gaps.unmet_group, gaps.top_rate, color="#3A8A6D")
    axes[0].errorbar(np.arange(len(gaps)), gaps.top_rate,
                    yerr=[gaps.top_rate - gaps.lower, gaps.upper - gaps.top_rate],
                    fmt="none", color="#17302b", capsize=4)
    for i, row in enumerate(gaps.itertuples()):
        axes[0].text(i, row.upper + .015, f"{row.top_rate:.1%}\nn={row.n:,}", ha="center", fontsize=11)
    axes[0].set(title="Fewer unmet priorities, more complete satisfaction", xlabel="Unmet priorities out of seven", ylabel="Completely satisfied", ylim=(0, .43))
    for year, group in waves.groupby("year"):
        axes[1].plot(group.unmet_group, group.top_rate, marker="o", label=str(year))
    axes[1].set(title="The direction repeats across survey years", xlabel="Unmet priorities out of seven", ylabel="Completely satisfied", ylim=(0, .43))
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(title="Survey year", frameon=False)
    fig.tight_layout()
    gap_image = save_figure(fig, "gap_satisfaction_training.png")

    data = pairs.loc[pairs.soc_prefix.isin(eligible.soc_prefix)].pivot(index="soc_prefix", columns="attribute", values="unmet_share")
    data = data.reindex(index=eligible.soc_prefix, columns=[x[0] for x in PAIRS])
    fig, ax = plt.subplots(figsize=(13, 8))
    cmap = LinearSegmentedColormap.from_list("shortfall", ["#f0f6f2", "#edc482", "#a84d25"])
    im = ax.imshow(data.to_numpy() * 100, vmin=0, vmax=100, cmap=cmap, aspect="auto")
    ax.set_xticks(range(8), ["Security", "Income", "Advancement", "Interesting\nwork", "Independence", "Helping\nothers", "Useful to\nsociety", "Hours\ncontrol*"])
    ax.set_yticks(range(len(data)), [f"{field_names[code]} (n={int(eligible.set_index('soc_prefix').loc[code, 'n'])})" for code in data.index])
    ax.tick_params(axis="both", labelsize=10, length=0)
    for y in range(len(data)):
        for x in range(8):
            value = data.iloc[y, x] * 100
            ax.text(x, y, f"{value:.0f}%", ha="center", va="center", fontsize=11,
                    color="white" if value >= 70 else "#17302b")
    fig.colorbar(im, ax=ax, label="Unmet among people who value the attribute (%)", fraction=.03, pad=.025)
    ax.set_title("Different occupational fields have different unmet priorities", pad=16)
    fig.tight_layout()
    heatmap_image = save_figure(fig, "field_priority_gaps_training.png")

    fig, ax = plt.subplots(figsize=(11, 7))
    y = np.arange(len(eligible))
    ax.errorbar(eligible.top_rate, y,
                xerr=[eligible.top_rate - eligible.lower, eligible.upper - eligible.top_rate],
                fmt="o", color="#1A4BB1", capsize=4)
    ax.set_yticks(y, [f"{row.field} (n={row.n})" for row in eligible.itertuples()])
    ax.invert_yaxis()
    ax.set(xlim=(0, .42), xlabel="Share completely satisfied (approximate 95% intervals)",
           title="Field-level satisfaction estimates overlap substantially")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    field_image = save_figure(fig, "field_satisfaction_training.png")

    g0 = gaps.set_index("unmet_group").loc["0"]
    g3 = gaps.set_index("unmet_group").loc["3+"]
    pair = pairs.set_index(["soc_prefix", "attribute"])
    ed_income, ed_interest = pair.loc[("25", "High income")], pair.loc[("25", "Interesting work")]
    tr_income, tr_interest = pair.loc[("53", "High income")], pair.loc[("53", "Interesting work")]
    eligible_indexed = eligible.set_index("soc_prefix")
    field_table_rows = "".join(
        f"<tr><th scope='row'>{html.escape(row.field)}</th><td>{row.n}</td><td>{row.complete_fit_n}</td>"
        f"<td>{row.mean_unmet_count:.2f}</td><td>{row.top_rate:.1%} ({row.lower:.1%}–{row.upper:.1%})</td></tr>"
        for row in eligible.itertuples())
    all_pairs_table = pairs.loc[pairs.soc_prefix.isin(eligible.soc_prefix),
        ["field", "attribute", "important_observed_n", "unmet_n", "unmet_share"]].copy()
    all_pairs_table["unmet_share"] = all_pairs_table.unmet_share.map(lambda x: f"{x:.1%}")
    all_pairs_table.columns = ["Field", "Attribute", "Values it + observed", "Unmet n", "Unmet share"]
    wave_rhos = ", ".join(f"{row['year']}: {row['spearman_rho']:.2f}" for row in wave_correlations)
    result = f'''
<section id="connections"><div class="eyebrow">Training data only</div><h2>Relationships between fit gaps, fields, and satisfaction</h2>
<h3>People with more unmet priorities tend to be less satisfied.</h3>
<p><strong>{g0.top_rate:.1%}</strong> of people with no unmet priorities are completely satisfied ({int(g0.top_n)}/{int(g0.n)}). With three or more unmet priorities, that falls to <strong>{g3.top_rate:.1%}</strong> ({int(g3.top_n)}/{int(g3.n)}). The same direction appears in all four survey years.</p>
<figure class="chart"><img src="{gap_image}" alt="Complete satisfaction falls from 29.4 percent with zero unmet priorities to 7.6 percent with three or more, with the same direction in each survey year."><figcaption>Based on {len(complete):,} training respondents with all seven fit pairs answered. Left: overall rates with approximate 95% intervals. Right: rates by survey year.</figcaption></figure>
<details><summary>Correlation and sample details</summary><p>Spearman’s correlation is <strong>ρ = {rho:.2f}</strong> between unmet count and the original satisfaction score. Higher survey scores mean worse satisfaction, so the positive value means more gaps accompany worse satisfaction.</p><p>By year: {wave_rhos}. These are different samples of people, not the same people followed over time.</p></details>

<h3>Different fields meet different needs.</h3>
<p>Income shortfalls are common in both education and transportation. Their interesting-work shortfalls look very different.</p>
<div class="table"><table><thead><tr><th>Occupational field</th><th>Income priority unmet</th><th>Interesting-work priority unmet</th></tr></thead><tbody>
<tr><th scope="row">Education and libraries</th><td>{ed_income.unmet_share:.1%} ({int(ed_income.unmet_n)}/{int(ed_income.important_observed_n)})</td><td>{ed_interest.unmet_share:.1%} ({int(ed_interest.unmet_n)}/{int(ed_interest.important_observed_n)})</td></tr>
<tr><th scope="row">Transportation and material moving</th><td>{tr_income.unmet_share:.1%} ({int(tr_income.unmet_n)}/{int(tr_income.important_observed_n)})</td><td>{tr_interest.unmet_share:.1%} ({int(tr_interest.unmet_n)}/{int(tr_interest.important_observed_n)})</td></tr></tbody></table></div>
<figure class="chart"><img src="{heatmap_image}" alt="Unmet priorities across twelve occupational fields. Income is commonly unmet, while education has relatively few interesting-work shortfalls."><figcaption>Each percentage counts people who value that attribute and answered both questions. Row n is the total field sample; each cell has its own denominator. *Hours control uses a different question and was unavailable in 1989.</figcaption></figure>
<details><summary>Exact counts and field averages</summary><p>These charts show the {len(eligible)} fields with at least 50 training respondents each ({int(eligible.n.sum()):,} people). Smaller groups remain in the downloadable results.</p>
<p>Education averages {eligible_indexed.loc['25', 'mean_unmet_count']:.2f} unmet priorities out of seven (n={int(eligible_indexed.loc['25', 'complete_fit_n'])}); transportation averages {eligible_indexed.loc['53', 'mean_unmet_count']:.2f} (n={int(eligible_indexed.loc['53', 'complete_fit_n'])}).</p>
<div class="table">{all_pairs_table.to_html(index=False, border=0)}</div></details>

<h3>Field satisfaction rankings remain uncertain.</h3>
<p>The field estimates overlap too much to name a clearly most-satisfying field. The stronger finding is that <strong>people’s unmet priorities relate to their satisfaction</strong>, while the types of unmet priorities vary by field.</p>
<details><summary>Field satisfaction chart and statistical details</summary>
<figure class="chart"><img src="{field_image}" alt="Complete-satisfaction estimates for twelve occupational fields have substantially overlapping uncertainty intervals."><figcaption>Fields are ordered by sample size. Lines show approximate 95% Wilson intervals.</figcaption></figure>
<p>The overall chi-square test gives p = {p:.3f}, which does not establish a difference at the usual 0.05 cutoff. This does not prove all fields are alike. The test and intervals assume independent respondents and do not account for survey design or shared occupations.</p>
<div class="table"><table><thead><tr><th>Field</th><th>All n</th><th>Complete fit n</th><th>Mean unmet priorities (0–7)</th><th>Completely satisfied (95% interval)</th></tr></thead><tbody>{field_table_rows}</tbody></table></div>
<p class="small">Average gaps use complete seven-pair answers; satisfaction rates use everyone in that field with a valid target.</p></details>
<p class="small">These are exploratory patterns from training data. They do not account for all differences between people or show that changing fields would improve satisfaction. Occupational fields are unknown for 1,136 training respondents.</p>
<div class="tags"><a class="tag" href="outputs/field_satisfaction_training.csv">Field summaries</a><a class="tag" href="outputs/field_priority_gaps_training.csv">Field-specific gaps</a><a class="tag" href="outputs/gap_satisfaction_by_wave.csv">Counts by year</a><a class="tag" href="outputs/field_connections_summary.json">Correlation details</a></div>
</section>'''
    print(f"Field exploration: {len(df):,} training records; {len(complete):,} complete pairs; {len(eligible)} fields with n >= 50.")
    print(f"Gap/satisfaction Spearman rho={rho:.3f}; field association chi-square p={p:.3f}.")
    return result


if __name__ == "__main__":
    build_connections()
