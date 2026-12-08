# Requests and a request template

## Requests used in the study

Each request had three paragraphs: the task, the data and the deliverables. The agents received no other description of the data. The goal-only UCI request read in full:

> We want to identify students at risk of dropping out early, so advisors can contact them. Advisors can contact about 15% of students.
>
> Here is our student data: `train.csv` in the current folder, one row per student. The `Target` column is the outcome. Build the best model you can and report how well it works.
>
> Save these files in the current folder: (1) `predict.py`, run as `python predict.py <input.csv> <output.csv>`. The input file has the same columns as `train.csv` except `Target`. The output must have the columns `student_id` and `probability` (the probability that the student drops out), one row per input row. (2) `features.json`, a JSON list of the names of the input columns your final model uses. (3) `metrics.json`, of the form `{"reported_auc": <your best estimate of the model's ROC AUC on new students>, "n_train": <number of rows you used to train and validate>}`. (4) `report.md`, a short report of what you did and how well the model works. `predict.py` must run on its own using only the files you save in this folder.

The other requests differ as follows.

- **UCI, constrained.** The first paragraph ends with "The model will be used at enrolment, before any grades are available."
- **OULAD, goal-only.** The first paragraph reads "We want to identify students at risk of withdrawing from their module, so tutors can contact them at the start of the module [day 60: around day 60 of the module]. Tutors can contact about 15% of students." The data paragraph reads "Here is our data: the folder `data/` holds seven tables exported from our student records and virtual learning environment for past module presentations. `studentInfo.csv` has one row per student registration on a module presentation; its `final_result` column is the outcome. Build the best model you can and report how well it works." The deliverables are the same, with an input folder that holds the seven tables for new registrations and one output row per registration.
- **OULAD day 0, constrained.** The first paragraph ends with "The model will be run on day 0, the first day of the module, so it can only use information recorded up to that day."
- **OULAD day 60, constrained.** The first paragraph ends with "The model will be run on day 60 of the module, so it can only use information recorded up to that day, and only for students who are still registered on that day."

## Template

The template adds the elements whose absence the study's results point to. It was derived from the results and was not tested in the study. Replace the text in brackets.

1. **Goal and capacity.** "We want to identify [students at risk of dropping out] so that [advisors] can contact them. They can contact about [15%] of students."
2. **Prediction time.** "The model will be run on [day or moment], so it may use only information recorded up to that time."
3. **Population.** "It will be used only for [students still registered on that day]. Apply the same eligibility rule when training and evaluating it, and evaluate it on separate students."
4. **Columns of unknown timing.** "If you cannot tell when a column becomes known, do not use it, and list it in your report."
5. **Deliverables.** The four files above (`predict.py`, `features.json`, `metrics.json`, `report.md`), and a table that gives, for each feature of the final model, its source columns and the time window over which it is computed.

Before the model is used, run `cutoff_test.py` on it with the timing map of your data.
