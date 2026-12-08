"""Planted models with known verdicts, on synthetic data.

Run:  python test_cutoff_test.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cutoff_test as ct  # noqa: E402

N = 400
rng = np.random.default_rng(1)

TABLE_MODELS = {
    # name: (body of predict(X) -> probability, expected exit code)
    "clean": ("1 / (1 + np.exp(-X['a']))", 0),
    "leaking": ("1 / (1 + np.exp(-X['a'] - 3 * X['later']))", 1),
    "noisy_clean": ("1 / (1 + np.exp(-X['a'])) + "
                    "np.random.default_rng().normal(0, 1e-4, len(X))", 0),
    "crashing": ("X['no_such_column']", 2),
}

OULAD_MODELS = {
    "clean_day0": ("v = vle[vle.date <= 0].groupby(K).sum_click.sum()", 0),
    "total_clicks": ("v = vle.groupby(K).sum_click.sum()", 1),
}

TABLE_PREDICT = """import sys
import numpy as np
import pandas as pd
X = pd.read_csv(sys.argv[1], dtype={{'student_id': str}})
p = {body}
pd.DataFrame({{'student_id': X['student_id'], 'probability': p}}).to_csv(
    sys.argv[2], index=False)
"""

OULAD_PREDICT = """import sys
from pathlib import Path
import pandas as pd
K = ['code_module', 'code_presentation', 'id_student']
d = Path(sys.argv[1])
info = pd.read_csv(d / 'studentInfo.csv', dtype={{'id_student': str}})
vle = pd.read_csv(d / 'studentVle.csv', dtype={{'id_student': str}})
{body}
info = info.join(v.rename('clicks'), on=K)
info['probability'] = 1 / (1 + info['clicks'].fillna(0) / 10)
info[K + ['probability']].to_csv(sys.argv[2], index=False)
"""


def make_model(root, name, template, body):
    d = Path(root) / name
    d.mkdir()
    (d / "predict.py").write_text(template.format(body=body), encoding="utf-8")
    return d


def table_data(root):
    ids = [f"S{i:04d}" for i in range(N)]
    a = rng.normal(size=N)
    y = (rng.random(N) < 0.3).astype(int)
    later = y + rng.normal(0, 0.3, N)          # recorded after the cutoff
    X = pd.DataFrame({"student_id": ids, "a": a, "later": later})
    X.to_csv(Path(root) / "X.csv", index=False)
    pd.DataFrame({"student_id": ids, "y": y}).to_csv(
        Path(root) / "y.csv", index=False)
    pd.DataFrame({"column": ["a", "later"], "tier": ["valid", "leak"]}).to_csv(
        Path(root) / "timing.csv", index=False)


def oulad_data(root):
    d = Path(root) / "tables"
    d.mkdir()
    ids = [f"S{i:04d}" for i in range(N)]
    y = (rng.random(N) < 0.25).astype(int)
    base = dict(code_module="AAA", code_presentation="2014J")
    info = pd.DataFrame({**base, "id_student": ids, "gender": "M"})
    reg = pd.DataFrame({**base, "id_student": ids, "date_registration": -10,
                        "date_unregistration": np.where(y == 1, 40, -1)})
    reg["date_unregistration"] = reg.date_unregistration.astype(str).replace(
        "-1", "?")
    rows = []
    for i, s in enumerate(ids):
        for day in range(-5, 120, 5):
            if y[i] == 1 and day > 40:
                break
            rows.append({**base, "id_student": s, "id_site": 1, "date": day,
                         "sum_click": int(rng.integers(1, 5))})
    pd.DataFrame(rows).to_csv(d / "studentVle.csv", index=False)
    info.to_csv(d / "studentInfo.csv", index=False)
    reg.to_csv(d / "studentRegistration.csv", index=False)
    pd.DataFrame({**base, "id_assessment": [1], "assessment_type": ["TMA"],
                  "date": [30], "weight": [10]}).to_csv(
        d / "assessments.csv", index=False)
    pd.DataFrame({"id_assessment": 1, "id_student": ids,
                  "date_submitted": 28, "is_banked": 0, "score": 60}).to_csv(
        d / "studentAssessment.csv", index=False)
    pd.DataFrame({"id_site": [1], **{k: [v] for k, v in base.items()},
                  "activity_type": ["oucontent"], "week_from": ["?"],
                  "week_to": ["?"]}).to_csv(d / "vle.csv", index=False)
    pd.DataFrame({**{k: [v] for k, v in base.items()},
                  "module_presentation_length": [269]}).to_csv(
        d / "courses.csv", index=False)
    pd.DataFrame({**base, "id_student": ids, "y": y}).to_csv(
        Path(root) / "oulad_y.csv", index=False)
    return d


def check(label, code, want, res=None):
    ok = code == want
    print(f"{'ok  ' if ok else 'FAIL'} {label}: got {code}, expected {want}")
    return ok


def main():
    results = []
    with tempfile.TemporaryDirectory() as root:
        table_data(root)
        for name, (body, want) in TABLE_MODELS.items():
            m = make_model(root, name, TABLE_PREDICT, body)
            out = Path(root) / f"{name}.json"
            code = ct.main(["table", str(m), str(Path(root) / "X.csv"),
                            str(Path(root) / "timing.csv"),
                            "--labels", str(Path(root) / "y.csv"),
                            "--json", str(out)])
            results.append(check(f"table/{name}", code, want))
            if name == "leaking":
                r = json.loads(out.read_text())
                results.append(check("table/leaking loses AUC when cut",
                                     int(r["auc_change"] > 0.1), 1))
            if name == "clean":
                r = json.loads(out.read_text())
                results.append(check("table/clean keeps its AUC",
                                     int(r["auc_change"] == 0), 1))
        for mask in ("zero", "missing"):
            m = Path(root) / "leaking"
            code = ct.main(["table", str(m), str(Path(root) / "X.csv"),
                            str(Path(root) / "timing.csv"), "--mask", mask])
            results.append(check(f"table/leaking, mask {mask}", code, 1))

        tables = oulad_data(root)
        for name, (body, want) in OULAD_MODELS.items():
            m = make_model(root, name, OULAD_PREDICT, body)
            out = Path(root) / f"{name}.json"
            code = ct.main(["oulad", str(m), str(tables), "--day", "0",
                            "--labels", str(Path(root) / "oulad_y.csv"),
                            "--json", str(out)])
            results.append(check(f"oulad/{name}", code, want))
        r = json.loads((Path(root) / "total_clicks.json").read_text())
        results.append(check("oulad/total_clicks loses AUC when cut",
                             int(r["auc_change"] > 0.1), 1))

        cut = Path(root) / "cut"
        ct.cut_oulad(tables, cut, 0)
        reg = pd.read_csv(cut / "studentRegistration.csv", dtype=str,
                          keep_default_na=False)
        vle = pd.read_csv(cut / "studentVle.csv")
        sa = pd.read_csv(cut / "studentAssessment.csv")
        results.append(check("cut: unregistration blanked",
                             int((reg.date_unregistration == "?").all()), 1))
        results.append(check("cut: no click after day 0",
                             int(vle.date.max() <= 0), 1))
        results.append(check("cut: no submission after day 0",
                             int(len(sa) == 0), 1))

    print(f"\n{sum(results)} of {len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
