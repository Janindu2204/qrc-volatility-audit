"""Test 10 (prereg_li_audit_T9T11_2026-11-28.json): sensitivity of the comparisons to bootstrap block length and Newey-West lag,
and of the power analysis to the assumed error correlation.
Usage: python t10_run.py [a|b|power] > report_T10_<part>.txt  (a: Test 3 family, b: Test 9 family, needs out/preds_T9.npz)."""
import os, sys, json, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
from arch.bootstrap import StationaryBootstrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L
from stats_lib import SEED, dm_p, holm

h = hashlib.sha256((HERE / "prereg_li_audit_T9T11_2026-11-28.json").read_bytes()).hexdigest()
assert h == (HERE / "prereg_li_audit_T9T11_2026-11-28.sha256").read_text().split()[0], "registration changed after freezing"
BLOCKS, LAGS = (3, 6, 12), (2, 4, 8)
y = L.load_data().RV.values; YT, YV = y[L.WI:], y[451:L.WI]
LOSS = {"MSE": lambda p: (p - YT) ** 2 * L.DIF ** 2, "QLIKE": lambda p: L.qlike_var_loss(p, YT)}
CTRL = ["ESNtuned", "RandTrig", "RFF", "Trig2", "J0", "AR3", "HAR"]


def ci(la, lb, block):
    bs = StationaryBootstrap(block, la, lb, seed=SEED)
    return bs.conf_int(lambda a, b: np.array([a.mean() / b.mean()]), reps=5000, method="percentile").ravel()


def family(name, q, ctrls):
    for ln, lf in LOSS.items():
        lq = lf(q); lc = {c: lf(p) for c, p in ctrls.items()}
        print(f"\n{name}, {ln}")
        print(f"  {'setting':14s} " + " ".join(f"{c:>28s}" for c in lc) + "   n_sig")
        for b in BLOCKS:
            cis = {c: ci(lq, l, b) for c, l in lc.items()}
            for g in LAGS:
                ph = holm([dm_p(lq, l, g) for l in lc.values()])
                cells = [f"{lq.mean() / l.mean():.3f}[{cis[c][0]:.3f},{cis[c][1]:.3f}] p{ph[k]:.3f}".rjust(28) for k, (c, l) in enumerate(lc.items())]
                print(f"  block{b:>3d} lag{g:>2d} " + " ".join(cells) + f"   {int((ph < 0.05).sum())}")
        print("  cell = ratio[95% CI]Holm p; n_sig = Holm-significant comparisons (either direction)")


def part_a():
    P = dict(np.load(HERE / "out" / "preds_T2T3.npz")); P.update(np.load(HERE / "out" / "preds_ctrlfix.npz"))
    pick = lambda d, k: (lambda V, T: T[int(np.argmin(((V - YV) ** 2).mean(1)))])(np.atleast_2d(P[f"{d}_{k}_va"]), np.atleast_2d(P[f"{d}_{k}_te"]))
    print("Part (a): Test 3 family, validation-selected reservoir with published inputs vs the 7 controls (addendum A1 form)")
    for d in ("QR1", "QR2"):
        QV = np.array([P[f"{d}_{i:03d}_va"] for i in range(100)]); QT = np.array([P[f"{d}_{i:03d}_te"] for i in range(100)])
        q = QT[int(np.argmin(((QV - YV) ** 2).mean(1)))]
        ctrls = {c: (P[f"{c}_te"] if c in ("AR3", "HAR") else P[f"{d}_J0_te"] if c == "J0" else pick(d, c)) for c in CTRL}
        family(d, q, ctrls)


def part_b():
    P = dict(np.load(HERE / "out" / "preds_T9.npz")); P2 = np.load(HERE / "out" / "preds_T2T3.npz")
    print("Part (b): Test 9 family, jointly validation-selected reservoir vs the 7 controls")
    for d in ("QR1", "QR2"):
        ctrls = {c: (P2[f"{c}_te"] if c in ("AR3", "HAR") else P[f"{d}_{c}_te"]) for c in CTRL}
        family(d, P[f"{d}_sel_te"], ctrls)


class T6:
    """Copies of errors_li and power from t6_run.py (importing t6_run would run Test 6 again)."""
    @staticmethod
    def errors_li(design):
        P = np.load(HERE / "out" / "preds_T2T3.npz")
        QV = np.array([P[f"{design}_{i:03d}_va"] for i in range(100)]); QT = np.array([P[f"{design}_{i:03d}_te"] for i in range(100)])
        q = QT[int(np.argmin(((QV - YV) ** 2).mean(1)))]
        return P["HAR_te"] - YT, q - YT

    @staticmethod
    def power(eb, rho, delta, alpha, seed, reps=2000):
        sd = eb.std(); k = rho * np.sqrt(1 - delta); s = sd * np.sqrt((1 - delta) * (1 - rho ** 2))
        bs = StationaryBootstrap(6, eb, seed=seed); hits = 0
        for data, _ in bs.bootstrap(reps):
            u = data[0]; u = (u - u.mean()) / u.std()
            ec = k * eb + s * u
            lb, lc = eb ** 2, ec ** 2
            if lc.mean() < lb.mean() and dm_p(lc, lb) < alpha:
                hits += 1
        return hits / reps


def part_power():
    print("Part (power): Test 6 simulation (competitor error = k*e_HAR + s*u, k = rho*sqrt(1-delta), s = sd*sqrt((1-delta)(1-rho^2)),")
    print("u = standardized stationary-bootstrap resample of HAR errors, block 6, DM lag 4, 2000 replications), rho fixed instead of empirical")
    deltas = [round(0.01 * k, 2) for k in range(5, 31)]
    for d in ("QR1", "QR2"):
        eb, _ = T6.errors_li(d)
        for rho in (0.85, 0.90, 0.95):
            out = []
            for alpha, nm in ((0.05, "single"), (0.05 / 7, "Holm 1 of 7")):
                pw = [T6.power(eb, rho, dl, alpha, 100 + j) for j, dl in enumerate(deltas)]
                mde = next((dl for dl, p in zip(deltas, pw) if p >= 0.8), None)
                out.append(f"{nm}: {('%d%%' % round(100 * mde)) if mde else '>30%'}")
            print(f"  {d} rho={rho:.2f}  80%-power MDE  " + "   ".join(out), flush=True)


if __name__ == "__main__":
    {"a": part_a, "b": part_b, "power": part_power}[sys.argv[1]]()
