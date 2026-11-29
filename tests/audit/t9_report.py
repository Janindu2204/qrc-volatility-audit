"""Score Test 9 as registered in prereg_li_audit_T9T11_2026-11-28.json. Usage: python t9_report.py > report_T9.txt"""
import sys, json, hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L
from stats_lib import compare, holm, verdict

h = hashlib.sha256((HERE / "prereg_li_audit_T9T11_2026-11-28.json").read_bytes()).hexdigest()
assert h == (HERE / "prereg_li_audit_T9T11_2026-11-28.sha256").read_text().split()[0], "registration changed after freezing"
sel = json.loads((HERE / "out" / "T9_selection.json").read_text())
search = json.loads((HERE / "out" / "T9_search.json").read_text())
P = np.load(HERE / "out" / "preds_T9.npz"); P2 = np.load(HERE / "out" / "preds_T2T3.npz")
y = L.load_data().RV.values; YT, YV = y[L.WI:], y[451:L.WI]
LOSS = {"primary (MSE log RV)": lambda p: (p - YT) ** 2 * L.DIF ** 2, "secondary (QLIKE variance)": lambda p: L.qlike_var_loss(p, YT)}
CTRL = ["ESNtuned", "RandTrig", "RFF", "Trig2", "J0", "AR3", "HAR"]
print("Test 9: joint validation-only selection (retrospective robustness analysis on the already examined 1997-2017 test period)")
print("selection frozen at", sel["frozen_at"])
for d in ("QR1", "QR2"):
    s = sel[d]
    vals = sorted(p[-1]["val_mse"] for p in search[d].values())
    q = P[f"{d}_sel_te"]
    print("\n" + "=" * 100)
    print(f"{d}: instance index {s['instance']}, inputs {', '.join(s['inputs'])}, lambda {s['lam']:g}")
    print(f"  validation MSE (log RV) {s['val_mse_scaled'] * L.DIF ** 2:.4f}; runner-up instance {vals[1] * L.DIF ** 2:.4f}; median over 100 {np.median(vals) * L.DIF ** 2:.4f}")
    print(f"  test MSE {np.mean((q - YT) ** 2) * L.DIF ** 2:.4f}  test QLIKE {L.qlike_var_loss(q, YT).mean():.4f}")
    print(f"  control instances chosen on validation: ESNtuned {int(P[f'{d}_ESNtuned_inst'])}, RandTrig {int(P[f'{d}_RandTrig_inst'])}, RFF {int(P[f'{d}_RFF_inst'])}")
    for ln, lf in LOSS.items():
        rows = []
        for c in CTRL:
            pc = P2[f"{c}_te"] if c in ("AR3", "HAR") else P[f"{d}_{c}_te"]
            rows.append((c, *compare(lf(q), lf(pc)), lf(pc).mean()))
        ph = holm([r[4] for r in rows])
        print(f"\n  {ln}: selected reservoir {lf(q).mean():.4f}")
        print(f"  {'control':10s} {'loss':>8s} {'ratio':>7s} {'95% CI':>17s} {'p':>7s} {'p_holm':>7s}  verdict")
        for (c, r, lo, hi, p, lc), hp in zip(rows, ph):
            print(f"  {c:10s} {lc:8.4f} {r:7.4f} [{lo:6.4f}, {hi:6.4f}] {p:7.4f} {hp:7.4f}  {verdict(r, lo, hi, hp)}")
        if ln.startswith("primary"):
            ok = all(r[1] < 1 for r in rows) and all(hp < 0.05 for hp in ph)
            print(f"  registered decision (beats all 7 controls, Holm p<0.05): {'MET' if ok else 'NOT MET'}")
    ql = P[f"{d}_sel_lag_te"]
    lf = LOSS["primary (MSE log RV)"]; r, lo, hi, p = compare(lf(ql), lf(P2["HAR_te"]))
    lagged = [c for c in ("IP", "INF") if c in s["inputs"]]
    print(f"\n  release-lag sensitivity (IP/INF lagged one extra month; lagged here: {lagged or 'none selected'}): test MSE {lf(ql).mean():.4f}, ratio to HAR {r:.4f} [{lo:.4f}, {hi:.4f}]")
