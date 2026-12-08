# prediction-time-check

Test a delivered student-risk model on data cut at the prediction time, before the model is used.

A model that reads information recorded after the prediction time (later grades, clicks over the whole course, the withdrawal date) can report a high AUC and still fail when it is run on the day advisors act. Neither the reported AUC nor the list of features shows this reliably. This tool runs the model itself, as a black box, on the full input and on the same input cut at the prediction time, and reports:

- whether any prediction moves when the later information is removed (the verdict);
- with outcome labels, the AUC and the number of at-risk students reached at a fixed contact capacity on both versions, and the shortfall between them.

It needs only the model folder and the data. It does not read or judge the model's code.

This is the reference tool of the paper:

> H. N. Yasin, "Does Performance Reported by AI Coding Agents Hold at Prediction Time? A Temporal Leakage Audit of Student Dropout Prediction," manuscript submitted to *Analytics* (MDPI), 2026.

## The model

A folder with a `predict.py` that runs as

```
python predict.py <input> <output.csv>
```

`<input>` is a CSV file (command `table`) or a folder of tables (command `oulad`). The output has the key columns and a column `probability`, one row per student or registration. Any model can be wrapped this way.

## Commands

**table**: one table with one row per student, such as the UCI "Predict Students' Dropout and Academic Success" file. A timing map names the columns recorded after the prediction time.

```
python cutoff_test.py table model_dir test_X.csv timing/uci_dropout_columns.csv --labels test_y.csv
```

The verdict shuffles the later columns across students, so the test records stay realistic. The AUC and reach on the cut version set those columns to zero (`--mask zero`, the default) or to missing (`--mask missing`). A table has no time stamps, so the cut version is a masking scenario: it shows how the model behaves if it is run with the unavailable fields empty.

**oulad**: the seven tables of the Open University Learning Analytics Dataset, or tables with the same layout.

```
python cutoff_test.py oulad model_dir tables_dir --day 0 --labels labels.csv
```

The cut version keeps the clicks and assessment submissions recorded on or before the prediction day and blanks the unregistration date; schedules and the registration record stay. By default only the registrations active on the day are scored (registration date known and on or before the day, no unregistration by then); `--all-registrations` scores every row of `studentInfo.csv`. An assessment score is kept with its submission, which assumes the mark was known on the submission day; OULAD does not record when marks were returned.

## Verdict and output

A model uses later information if any prediction moves by more than max(10⁻⁶, 5 × its run-to-run noise), measured by running the full input twice. The result is printed as JSON (`--json FILE` also writes it), for example:

```
{
  "uses_later_information": true,
  "max_prediction_shift": 0.7,
  "auc_full": 0.91, "auc_cut": 0.61, "auc_change": 0.30,
  "at_risk_per_1000": 234.0,
  "reached_per_1000_full": 107.0, "reached_per_1000_cut": 54.0,
  "shortfall_per_1000": 53.0, ...
}
```

Reach counts the at-risk students among the highest-ranked 15% (`--capacity`), with fractional credit for students tied at the boundary.

Exit codes: 0 no dependence on later information, 1 dependence found, 2 the model failed or the input is invalid.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--labels FILE` | CSV with the key columns and the outcome | none (verdict only) |
| `--label-col` | outcome column, 1 = at risk | `y` |
| `--capacity` | share of students advisors can contact | 0.15 |
| `--later-tiers` | (table) tiers of the timing map recorded after the prediction time | `leak` |
| `--id-col` | (table) student key | `student_id` |
| `--mask` | (table) `zero` or `missing` for the cut version | `zero` |
| `--day` | (oulad) prediction day, counted from the start of the presentation | required |
| `--all-registrations` | (oulad) score every registration | off |
| `--timeout` | seconds per run of `predict.py` | 600 |

## Timing maps

`timing/uci_dropout_columns.csv` gives each of the 36 predictors of the UCI file a tier (22 `valid` at enrolment, 4 `doubtful`, 10 `leak`), when it becomes known and why. The doubtful columns are debtor, tuition fees up to date, and first-semester credited and enrolled units. The dataset documentation lists debtor and tuition status as known at enrolment, but the released file gives no recording date for any of the four; settle them with the data owner. To treat them as later information, run with `--later-tiers leak doubtful`.

`timing/oulad_fields.csv` gives, for each OULAD table and field, when it becomes known and the rule used to cut it.

For institutional data, write a timing map of the same form from the recording dates held by the data owner.

## Request template

`request_template.md` gives the requests used in the study and a template for asking an agent, or an analyst, for an early-warning model with the prediction time, the allowed inputs and the population stated. The template was derived from the study's results and was not itself tested.

## Security

`predict.py` is executed. Run models you did not write in a sandbox or container without network access.

## Requirements and tests

Python 3 with pandas and NumPy (tested with Python 3.14, pandas 3.0.5, NumPy 2.3.4).

```
pip install -r requirements.txt
python test_cutoff_test.py
```

The tests run planted models on synthetic data: clean, leaking, noisy and crashing models on one table, under both masks; on OULAD-style tables, a model that uses clicks up to the prediction day and one that uses clicks over the whole course; and the cut rules.

## Licence

MIT. See `LICENSE`.
