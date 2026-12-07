# Predicting Job Satisfaction from Person–Job Fit | swytch

A Break Through Tech AI Studio project for **swytch**, Fall 2026.

People can have the same job title but want different things from work. This project asks whether comparing personal priorities with what a job provides helps predict job satisfaction beyond background factors such as age, education, and working hours.

The final analysis uses US respondents from the International Social Survey Programme (ISSP), with occupation information from O\*NET. The findings can help swytch decide which questions to test in a career-matching questionnaire. The models estimate satisfaction with a person's **current job**; recommendations for future jobs have not been validated.

## Project highlights

- Built a final sample of **3,656 US respondents**, with 2,742 used for training and 914 for testing.
- Compared unmet-priority flags, gap counts, and severity scores with the original survey answers. Fit information improved prediction over background factors alone, but the original job-condition ratings performed better.
- Compared logistic regression, decision trees, random forests, and Keras networks. The tuned job-condition forest reached **0.462 macro F1**, a small and uncertain increase over the earlier 0.448.
- Used occupation matches and retained people with missing predictors. **2,022 respondents** have a usable O\*NET decision-making freedom rating.
- Found that complete satisfaction fell from **29.4% with no unmet priorities to 7.6% with three or more**, among training respondents with complete fit answers.

## Team

| Name | GitHub | Contributions |
|---|---|---|
| AKM Hossain | [@akmhossain](https://github.com/akmhossain) | GSS exploration, O\*NET formatting, baseline and fit models, target corrections, model tuning, Keras comparison, and results reports. |
| Maya Nagi | [@mayanagi5178-coder](https://github.com/mayanagi5178-coder) | Data preparation, GSS and ISSP exploration, and satisfaction-model experiments. |
| Nusrat Raida | [@Nusratr245](https://github.com/Nusratr245) | Dataset selection, O\*NET transferable-skills formatting, and model evaluation. |
| Frederica Aboagye | [@FredericaAboagye](https://github.com/FredericaAboagye) | Data preparation, O\*NET work-style formatting, GSS visualizations, and class-imbalance analysis. |

## Data and preparation

| Dataset | Repository file | Size and role |
|---|---|---|
| [ISSP Work Orientations I–IV, ZA8797](https://doi.org/10.4232/1.14391) | `data/constructed_datasets/issp.csv` | 122,003 responses and 114 columns across countries and the 1989, 1997, 2005, and 2015 waves. Supplies priorities, reported job conditions, satisfaction, and background factors. |
| [General Social Survey](https://gss.norc.org/get-the-data.html) | `data/constructed_datasets/gss.csv` | 75,699 responses and 61 columns. Explored first, but the personal work-value questions were available for only a small share of respondents. |
| [O\*NET Work Context](data/onet_work_context/README.md) | `data/onet_work_context/freedom_to_make_decisions.csv` | 894 occupation ratings for **Freedom to Make Decisions**, CX scale, from O\*NET 30.3. Describes typical decision-making freedom in an occupation. |

The raw SPSS files, constructed CSVs, and occupation crosswalks are tracked in `data/`. The final scripts run from the checked-in CSVs.

Preparation for the final analysis:

1. Keep US respondents (`country == 840`) with satisfaction scores from 1 to 7. This retains 3,656 of 5,676 US records; 2,020 have missing or invalid targets.
2. Compare occupation codes with the ISCO-to-O\*NET crosswalk. Three codes have conflicting candidates, affecting 27 respondents; their O\*NET inputs stay missing. All 873 respondents from 1989 lack the source occupation code.
3. Keep all eligible respondents, even without an occupation rating. Fill missing numeric and categorical predictors using training-fold medians and modes. Encode categories inside the same folds.
4. Build eight unmet-priority flags from ISSP importance and job-provision answers. A missing answer stays missing. The seven-pair summary scores require all seven core pairs; work-hours control uses a different scale and is tested separately.

**ISSP supplies both sides of the eight main fit comparisons.** O\*NET supplies a separate decision-making freedom rating and helps calculate an independence-shortfall flag. The research scoring rules in this repository are not swytch's proprietary scoring recipe.

### Patterns in the training data

![Complete satisfaction by unmet-priority count, overall and by survey year](notebooks/fit_models/final_technical/outputs/gap_satisfaction_training.png)

**More unmet priorities accompany less complete satisfaction.** Among 2,609 training respondents with all seven core pairs observed, 123 of 418 people with zero gaps were completely satisfied, compared with 62 of 813 with three or more. The direction repeats across all four survey years. Lines on the left show approximate 95% intervals; these are associations, not causal effects.

![Unmet priorities across occupational fields](notebooks/fit_models/final_technical/outputs/field_priority_gaps_training.png)

**Different fields leave different priorities unmet.** In education, unmet income was common (58/72), while unmet interesting work was uncommon (3/112). In transportation, the corresponding counts were 117/140 and 45/140. Each cell counts people who value that attribute and answered both questions; the row sample size is not every cell's denominator. Only fields with at least 50 training respondents are plotted. The full training sample has 1,136 unavailable or unresolved occupational fields.

## Models and evaluation

The four-group model predicts **completely satisfied (1), very satisfied (2), fairly satisfied (3), or neutral/dissatisfied (4–7)**. A separate binary model predicts completely satisfied (1) versus any other response (2–7). It does not label everyone in the second group dissatisfied.

Logistic regression provides a simple comparison. Decision trees capture interactions, and random forests combine trees to reduce reliance on any single tree. Keras tests whether a small neural network can learn useful combinations of the same inputs.

The final pipeline holds the 2,742/914 split fixed and uses three stratified folds within training data to choose settings. All versions share 12 background inputs: age, education years, household size, work hours, survey year, sex, marital status, children in the household, urban/rural location, employment relationship, supervisory status, and union membership. Identifiers, raw occupation codes, and satisfaction itself are excluded from predictors.

For Keras, the search covers 32-unit and 64/32-unit networks, dropout, L2 regularization, and balanced or unweighted training. Each training fold has a separate early-stopping subset. The final networks use the epoch count chosen from those folds. Across model families and input groups, the search evaluates **232 candidates and 696 fold fits** before fitting 32 final model/input combinations.

**Macro F1 is the main four-group metric:** it balances precision and recall within each group, then gives the four groups equal weight. This keeps the larger groups from dominating the comparison. Binary models use average precision to measure how well they rank completely satisfied workers. Accuracy, balanced accuracy, and per-group precision, recall, and F1 provide supporting detail.

Binary cutoffs are chosen from out-of-fold training predictions to maximize completely-satisfied-class F1. Four-group predictions choose the largest class probability. Model settings and cutoffs are locked before final test evaluation.

## Results

The first comparison uses the same fixed-setting random forest throughout:

| Inputs | Four-group macro F1 |
|---|---:|
| Background only | 0.271 |
| Background + eight fit flags + O\*NET | 0.378 |
| Background + original job-condition ratings | **0.448** |

Fit helps compared with background factors alone. However, reducing the survey answers to fit flags loses useful detail. Adding engineered fit scores to their source ratings showed no clear further benefit.

After tuning, using background factors and original job-condition ratings:

| Model | Test macro F1 | Test accuracy |
|---|---:|---:|
| Random forest | 0.462 | 45.2% |
| Logistic regression | 0.460 | 49.1% |
| Keras | 0.445 | 43.4% |
| Decision tree | 0.440 | 44.0% |

The forest has the highest observed test macro F1. Training validation narrowly preferred the tree (0.46847 versus 0.46825 for the forest), so the recorded selection remains the tree. The forest's improvement over the earlier model has a paired 95% interval of **−0.003 to +0.031**; this does not establish a clear gain.

Full results, per-class scores, confusion matrices, and saved predictions are linked from the [findings report](notebooks/fit_models/final_technical/findings.html) and [tuning summary](notebooks/fit_models/final_technical/tuning_summary.html). Download or open the HTML files locally to view them; GitHub's file view shows their source.

## Setup and running the project

The final runs used **Python 3.14.0**. Core versions are pinned in [requirements/base.txt](requirements/base.txt), notebook tools are listed in [requirements/notebooks.txt](requirements/notebooks.txt), and Keras/PyTorch versions are pinned in the [tuning requirements](notebooks/fit_models/final_technical/requirements-tuning.txt).

### 1. Create an environment

From a terminal on macOS or Linux:

```sh
git clone https://github.com/Break-Through-Tech/Swytch-2A-predicting-job-satisfaction-from-person-job-fit.git
cd Swytch-2A-predicting-job-satisfaction-from-person-job-fit
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/base.txt
```

On Windows, create the environment with `py -3.14 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Saved HTML reports and CSV results can be read without installing Python.

### 2. Run the fixed-setting analysis and tests

Run these commands from the repository root:

```sh
python notebooks/fit_models/final_technical/run_analysis.py --trees 200 --bootstrap 500 --jobs 4
python -m unittest discover -s notebooks/fit_models/final_technical -p 'test_*.py' -v
```

The analysis writes matching audits, model results, paired comparison intervals, and charts to `notebooks/fit_models/final_technical/outputs/`. It preserves the original respondent split. The tests check fit-score meaning, missing answers, class labels, split membership, and cutoff selection.

### 3. Run model tuning and Keras

```sh
python -m pip install -r notebooks/fit_models/final_technical/requirements-tuning.txt
KERAS_BACKEND=torch KERAS_HOME=.cache/keras python notebooks/fit_models/final_technical/tune_models.py --epochs 80
python notebooks/fit_models/final_technical/build_report.py
```

On PowerShell, set `$env:KERAS_BACKEND="torch"` and `$env:KERAS_HOME=".cache/keras"`, then run the Python command without the environment-variable prefix.

Keras uses the PyTorch backend; TensorFlow is not required for the final pipeline. Tuning writes selected settings, training predictions, test metrics, and saved `.keras` models with their preprocessing objects to `tuning_outputs/`. The report command refreshes `findings.html` from the saved results. The shorter `tuning_summary.html` is a static summary of the recorded run. Training commands replace their output files; package versions, random seeds, and split records are saved alongside the results.

### 4. Open notebooks or rebuild survey data

```sh
python -m pip install -r requirements/notebooks.txt
python -m jupyterlab
```

Start with `technical_review.ipynb` and `tuning_review.ipynb` in `notebooks/fit_models/final_technical/`. They inspect saved results without retraining. The `construct_gss.ipynb` and `construct_issp.ipynb` notebooks show the SPSS-to-CSV preparation; run them from their notebook folders if rebuilding those datasets. Rebuilding is unnecessary for the final scripts because their CSV inputs are already included.

Older notebooks record earlier experiments, including different targets and a 2,040-person cleaned sample. The original `akm_issp_baseline_model.ipynb` reverses the satisfaction labels; `updated_issp_basline_model.ipynb` corrects them. Those earlier scores should not be compared directly with the final four-group results. Colab/TensorFlow notebooks and Gallup text-matching experiments need their own notebook-specific setup and are not part of the final reproduction path.

## Repository guide

| Location | Contents |
|---|---|
| `data/` | Raw surveys, constructed CSVs, O\*NET extracts, and occupation crosswalks. |
| `requirements/` | Core analysis and notebook dependency files. |
| `archive/` | Unused legacy package metadata; not part of the Python analysis. |
| `notebooks/constructing_datasets/` | Survey construction and earlier cleaning notebooks. |
| `notebooks/exploring_datasets/` | GSS and ISSP exploration. |
| `notebooks/map_occupation_codes/` | Crosswalk construction and Gallup matching experiments. |
| `notebooks/formatting_onet/` | Occupation-profile formatting, including `format_transferable_skills.py`. |
| `notebooks/baseline_models/` | Historical baseline and target-label experiments. |
| `notebooks/fit_models/decision_tree/` and `random_forest/` | Earlier fit experiments and presentation reports. |
| `notebooks/fit_models/final_technical/` | Final scripts, review notebooks, tests, HTML reports, and saved results. |
| `analysis_outputs/` and `notebooks/visualizations/` | Additional team analysis and visualizations. |

The transferable-skills formatter can be run from the repository root with `python notebooks/formatting_onet/format_transferable_skills.py`. It reads `data/onet_skills/transferable_skills.csv` and writes `data/formatted_onet/formatted_transferable_skills.csv`.


## Results and next steps

Original job-condition ratings were more useful than the simplified fit representations. Keras did not outperform the tuned forest, and its training–validation gap suggests some overfitting. About 78% of the training-selected four-group model's test errors were between neighboring satisfaction groups.

Prediction remains limited. The surveys cannot capture every manager or workplace difference; O\*NET averages across occupations; and the survey waves are older than today's workplaces. Results are unweighted, the test sample has been reused, and the intervals do not account for survey design, shared occupations, or retraining variability. Demographic fairness and probability calibration have not been established. The models are useful for research, not dependable individual job recommendations.

Next steps are to validate on a fresh sample or survey wave, test generalization to unseen occupations, and collect more detailed workplace information. A prospective study would be needed before using predicted satisfaction to recommend a future role.

## Sources, use, and acknowledgments

Sources: [ISSP variable report](https://access.gesis.org/dbk/77968), [GSS](https://gss.norc.org/get-the-data.html), [O\*NET crosswalks](https://www.onetcenter.org/crosswalks.html), [O\*NET extract attribution](data/onet_work_context/README.md), [scikit-learn metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), and [Keras installation](https://keras.io/getting_started/).

No software license has been selected.

Thank you to swytch, our Challenge Advisors Jim and Tim from swytch, out AI Studio Coach Rajshri Jain, Break Through Tech Staff.
