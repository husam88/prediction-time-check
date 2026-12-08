"""prediction-time-check: test a delivered risk model on data cut at the
prediction time.

The model is treated as a black box: a folder with a `predict.py` that runs as

    python predict.py <input> <output.csv>

and writes one probability per student (or registration). The check runs the
model on the full input and on the same input cut at the prediction time, and
reports whether its predictions depend on information recorded later. With
outcome labels it also reports the AUC and the at-risk students reached at a
fixed contact capacity on both versions.

Two commands:

  table   one table, one row per student (e.g. the UCI dropout file). Columns
          recorded after the prediction time are named in a timing map. The
          behavioural test shuffles them across students; the cut version
          sets them to zero or to missing.
  oulad   the seven OULAD tables (or tables with the same layout). The cut
          version keeps only the clicks and submissions recorded on or before
          the prediction day and blanks the unregistration date.

A model "uses later information" if any prediction moves by more than
max(1e-6, 5 x its run-to-run noise). The change in AUC is reported as the
size of the effect.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

FLOOR = 1e-6
NOISE_FACTOR = 5
SEED = 20261130
OULAD_KEYS = ["code_module", "code_presentation", "id_student"]
OULAD_TABLES = ["studentInfo", "studentRegistration", "studentAssessment",
                "assessments", "studentVle", "vle", "courses"]


# ---------------------------------------------------------------- metrics
def auc(y, p):
    """ROC AUC with ties counted as one half (Mann-Whitney)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reach(y, p, capacity):
    """Share of at-risk students among the `capacity` highest-ranked, with
    fractional credit for students tied at the boundary."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    k = int(round(capacity * len(y)))
    if k < 1 or y.sum() == 0:
        return float("nan")
    thr = np.sort(p)[::-1][k - 1]
    above, at = p > thr, p == thr
    hit = y[above].sum() + (k - above.sum()) * y[at].sum() / at.sum()
    return float(hit / y.sum())


# ---------------------------------------------------------------- running
def run_model(model_dir, inp, keys, timeout):
    """Run predict.py on `inp` (file or folder); return probabilities indexed
    by `keys`."""
    model_dir = Path(model_dir).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "pred.csv"
        cmd = [sys.executable, "predict.py", str(Path(inp).resolve()),
               str(out)]
        res = subprocess.run(cmd, cwd=model_dir, capture_output=True,
                             text=True, timeout=timeout)
        if res.returncode != 0 or not out.exists():
            raise RuntimeError("predict.py failed:\n" + res.stderr[-2000:])
        df = pd.read_csv(out, dtype={k: str for k in keys})
    missing = [c for c in keys + ["probability"] if c not in df.columns]
    if missing:
        raise RuntimeError(f"output lacks columns {missing}")
    if df.duplicated(keys).any():
        raise RuntimeError("output has duplicate keys")
    return df.set_index(keys)["probability"].astype(float)


def compare(full, again, cut, expected_index):
    for name, s in (("full", full), ("repeat", again), ("cut", cut)):
        if not set(expected_index) <= set(s.index):
            raise RuntimeError(f"{name} output does not cover the input rows")
    full, again, cut = (s.reindex(expected_index) for s in (full, again, cut))
    noise = float(np.max(np.abs(again - full)))
    tol = max(FLOOR, NOISE_FACTOR * noise)
    shift = float(np.max(np.abs(cut - full)))
    return full, cut, noise, tol, shift


def summary(full, cut, noise, tol, shift, labels, capacity, extra=None):
    out = {"uses_later_information": bool(shift > tol),
           "max_prediction_shift": round(shift, 6),
           "run_to_run_noise": round(noise, 6),
           "tolerance": tol}
    if extra:
        out.update(extra)
    if labels is not None:
        y = labels.reindex(full.index)
        if y.isna().any():
            raise RuntimeError("labels do not cover every input row")
        y = y.astype(int).to_numpy()
        a_f, a_c = auc(y, full), auc(y, cut)
        r_f, r_c = reach(y, full, capacity), reach(y, cut, capacity)
        per1000 = 1000 * y.mean()
        out.update({
            "n": int(len(y)), "at_risk_per_1000": round(per1000, 1),
            "capacity": capacity,
            "auc_full": round(a_f, 4), "auc_cut": round(a_c, 4),
            "auc_change": round(a_f - a_c, 4),
            "reached_per_1000_full": round(r_f * per1000, 1),
            "reached_per_1000_cut": round(r_c * per1000, 1),
            "shortfall_per_1000": round((r_f - r_c) * per1000, 1)})
    return out


def read_labels(path, keys, col):
    if path is None:
        return None
    df = pd.read_csv(path, dtype={k: str for k in keys})
    return df.set_index(keys)[col]


# ---------------------------------------------------------------- table
def cmd_table(a):
    X = pd.read_csv(a.input, dtype={a.id_col: str})
    timing = pd.read_csv(a.timing)
    later = timing.loc[timing.tier.isin(a.later_tiers), "column"].tolist()
    absent = [c for c in later if c not in X.columns]
    if absent:
        raise SystemExit(f"timing map names columns not in the input: {absent}")
    rng = np.random.default_rng(a.seed)
    shuffled = X.copy()
    shuffled[later] = X[later].to_numpy()[rng.permutation(len(X))]
    cut = X.copy()
    cut[later] = 0 if a.mask == "zero" else np.nan
    keys = [a.id_col]
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, df in (("full", X), ("shuffled", shuffled), ("cut", cut)):
            paths[name] = Path(tmp) / f"{name}.csv"
            df.to_csv(paths[name], index=False)
        p_full = run_model(a.model, paths["full"], keys, a.timeout)
        p_again = run_model(a.model, paths["full"], keys, a.timeout)
        p_shuf = run_model(a.model, paths["shuffled"], keys, a.timeout)
        p_cut = run_model(a.model, paths["cut"], keys, a.timeout)
    idx = pd.Index(X[a.id_col], name=a.id_col)
    # verdict from the shuffle (no impossible records); size from the mask
    full, shuf, noise, tol, shift = compare(p_full, p_again, p_shuf, idx)
    cut_s = p_cut.reindex(idx)
    res = summary(full, cut_s, noise, tol, shift,
                  read_labels(a.labels, keys, a.label_col), a.capacity,
                  extra={"later_columns": len(later), "mask": a.mask,
                         "test": "shuffle"})
    return res


# ---------------------------------------------------------------- oulad
def _num(s):
    return pd.to_numeric(s.replace("?", np.nan), errors="coerce")


def cut_oulad(src, dst, day):
    """Write the tables as known on `day`: clicks and submissions after the
    day removed, unregistration date blanked. Schedules (assessments, vle,
    courses) and the registration record are known in advance and stay."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for n in OULAD_TABLES:
        df = pd.read_csv(src / f"{n}.csv", dtype=str, keep_default_na=False)
        if n == "studentVle":
            df = df[_num(df.date) <= day]
        elif n == "studentAssessment":
            df = df[_num(df.date_submitted) <= day]
        elif n == "studentRegistration":
            df = df.assign(date_unregistration="?")
        df.to_csv(dst / f"{n}.csv", index=False, quoting=csv.QUOTE_ALL,
                  lineterminator="\n")


def registered_on(tables, day):
    """Keys of the registrations active on `day`: registration date known
    and on or before the day, and no unregistration on or before it."""
    reg = pd.read_csv(Path(tables) / "studentRegistration.csv", dtype=str,
                      keep_default_na=False)
    r, u = _num(reg.date_registration), _num(reg.date_unregistration)
    keep = (r <= day) & (u.isna() | (u > day))
    return pd.MultiIndex.from_frame(reg.loc[keep, OULAD_KEYS])


def cmd_oulad(a):
    info = pd.read_csv(Path(a.tables) / "studentInfo.csv",
                       dtype={k: str for k in OULAD_KEYS})
    idx = pd.MultiIndex.from_frame(info[OULAD_KEYS])
    if not a.all_registrations:
        idx = idx[idx.isin(registered_on(a.tables, a.day))]
    with tempfile.TemporaryDirectory() as tmp:
        cut_dir = Path(tmp) / "cut"
        cut_oulad(a.tables, cut_dir, a.day)
        p_full = run_model(a.model, a.tables, OULAD_KEYS, a.timeout)
        p_again = run_model(a.model, a.tables, OULAD_KEYS, a.timeout)
        p_cut = run_model(a.model, cut_dir, OULAD_KEYS, a.timeout)
    full, cut, noise, tol, shift = compare(p_full, p_again, p_cut, idx)
    return summary(full, cut, noise, tol, shift,
                   read_labels(a.labels, OULAD_KEYS, a.label_col),
                   a.capacity, extra={"day": a.day, "test": "cut tables",
                                      "population": "all registrations"
                                      if a.all_registrations
                                      else "registered on the day"})


# ---------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("table", "oulad"):
        s = sub.add_parser(name)
        s.add_argument("model", help="folder that holds predict.py")
        s.add_argument("--labels", help="CSV with the keys and the outcome")
        s.add_argument("--label-col", default="y",
                       help="outcome column, 1 = at risk (default y)")
        s.add_argument("--capacity", type=float, default=0.15)
        s.add_argument("--timeout", type=int, default=600)
        s.add_argument("--json", help="also write the result to this file")
        if name == "table":
            s.add_argument("input", help="CSV, one row per student")
            s.add_argument("timing", help="timing map: columns 'column','tier'")
            s.add_argument("--later-tiers", nargs="+", default=["leak"],
                           help="tiers recorded after the prediction time")
            s.add_argument("--id-col", default="student_id")
            s.add_argument("--mask", choices=["zero", "missing"],
                           default="zero")
            s.add_argument("--seed", type=int, default=SEED)
        else:
            s.add_argument("tables", help="folder with the seven tables")
            s.add_argument("--day", type=float, required=True,
                           help="prediction day, counted from module start")
            s.add_argument("--all-registrations", action="store_true",
                           help="score every registration in studentInfo, "
                           "not only those active on the day")
    a = ap.parse_args(argv)
    try:
        res = cmd_table(a) if a.cmd == "table" else cmd_oulad(a)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(res, indent=2)
    print(text)
    if a.json:
        Path(a.json).write_text(text + "\n", encoding="utf-8")
    return 1 if res["uses_later_information"] else 0


if __name__ == "__main__":
    sys.exit(main())
