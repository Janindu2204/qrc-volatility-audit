"""Score Test 12 (addendum_A4_fair_controls_2026-12-07.json). Usage: python t12_report.py > report_T12.txt"""
import sys, json, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L
from stats_lib import compare, holm, verdict

REG = "addendum_A4_fair_controls_2026-12-07"
assert hashlib.sha256((HERE / f"{REG}.json").read_bytes()).hexdigest() == (HERE / f"{REG}.sha256").read_text().split()[0]
sel = json.loads((HERE / "out" / "T12_selection.json").read_text())
P9 = np.load(HERE / "out" / "preds_T9.npz"); P2 = np.load(HERE / "out" / "preds_T2T3.npz"); P = np.load(HERE / "out" / "preds_T12.npz")
y = L.load_data().RV.values; YT = y[L.WI:]
mse = lambda p: (p - YT) ** 2 * L.DIF ** 2
ql = lambda p, s=1.0: (lambda hf, ha: ha / hf - np.log(ha / hf) - 1)(np.exp(2 * L.to_logrv(p)) * s, np.exp(2 * L.to_logrv(YT)))
OLD = ["ESNtuned", "RandTrig", "RFF", "Trig2", "J0", "AR3", "HAR"]


def ctrls(d):
    c = {k: (P2[f"{k}_te"] if k in ("AR3", "HAR") else P9[f"{d}_{k}_te"]) for k in OLD}
    c.update({"HARX_own": P["HARX_own_te"], "ESN_own": P[f"{d}_ESNown_te"], "ESN_equal": P[f"{d}_ESNeq_te"]})
    return c


def family(title, lq_fn, q, cs):
    rows = [(k, *compare(lq_fn(q), lq_fn(p)), lq_fn(p).mean()) for k, p in cs.items()]
    ph = holm([r[4] for r in rows])
    print(f"\n  {title}: reservoir loss {lq_fn(q).mean():.4f}")
    print(f"  {'control':10s} {'loss':>8s} {'ratio':>7s} {'95% CI (pointwise)':>19s} {'p':>7s} {'p_holm':>7s}  verdict")
    for (k, r, lo, hi, p, lc), h in zip(rows, ph):
        print(f"  {k:10s} {lc:8.4f} {r:7.4f} [{lo:6.4f}, {hi:6.4f}] {p:7.4f} {h:7.4f}  {verdict(r, lo, hi, h)}")
    met = all(r[1] < 1 for r in rows) and all(h < 0.05 for h in ph)
    print(f"  Test 9 decision rule over the extended family of {len(rows)}: {'MET' if met else 'NOT MET'}")


print("Test 12 (retrospective, addendum A4): consolidated comparison on the 1997-08..2017-12 test months")
print("selection frozen at", sel["frozen_at"])
h = sel["HARX_own"]
print(f"HARX_own: HAR components + {h['k']} exogenous inputs {h['inputs']}, lambda {h['lam']:g}, intercept (unpenalized)")
for d in ("QR1", "QR2"):
    chk = np.abs(P[f"{d}_sel_check_te"] - P9[f"{d}_sel_te"]).max()
    e, q = sel[f"{d}_ESN_own"], sel[f"{d}_ESN_equal"]
    print("\n" + "=" * 100)
    print(f"{d} (Test 9 selection reused; recomputed forecasts differ from stored by {chk:.1e})")
    print(f"  ESN_own: inputs {e['inputs']}, seed {e['seed']}, config {tuple(e['config'])}")
    print(f"  ESN_equal: inputs {q['inputs']}, seed {q['seed']}, lambda {q['lam']:g}, {q['evaluations']} validation evaluations (QR search in Test 9: same count)")
    cs = ctrls(d)
    family("primary loss (MSE log RV), registered no-intercept reservoir", mse, P9[f"{d}_sel_te"], cs)
    family("secondary loss (QLIKE, plug-in variance exp(2 yhat))", ql, P9[f"{d}_sel_te"], cs)
    family("primary loss, reservoir refitted with unpenalized intercept", mse, P[f"{d}_sel_icpt_te"], cs)
    print("\n  QLIKE with training-only smearing (variance x mean exp(2e) over the window's in-sample residuals), ratio reservoir/control:")
    sq = ql(P9[f"{d}_sel_te"], P[f"{d}_sel_smear"])
    for k, key in (("HAR", "HAR"), ("AR3", "AR3"), ("HARX_own", "HARX_own"), ("ESN_own", f"{d}_ESNown"), ("ESN_equal", f"{d}_ESNeq")):
        pk = P[f"{key}_te"]; sc = ql(pk, P[f"{key}_smear"])
        r, lo, hi, p = compare(sq, sc)
        print(f"    {k:10s} plug-in {ql(P9[f'{d}_sel_te']).mean() / ql(pk).mean():.4f}  smeared {r:.4f} [{lo:.4f}, {hi:.4f}] p {p:.4f}")
    print(f"    mean smearing factor: reservoir {P[f'{d}_sel_smear'].mean():.3f}, HAR {P['HAR_smear'].mean():.3f}")
