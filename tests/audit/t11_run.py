"""Test 11 (prereg_li_audit_T9T11_2026-11-28.json): a train-only Trig2 surrogate of the reservoir features used as a forecasting pipeline.
Usage: python t11_run.py > report_T11.txt (needs out/preds_T2T3.npz)."""
import os, sys, time, hashlib
os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L, t2t3_run as R
from stats_lib import compare

h = hashlib.sha256((HERE / "prereg_li_audit_T9T11_2026-11-28.json").read_bytes()).hexdigest()
assert h == (HERE / "prereg_li_audit_T9T11_2026-11-28.sha256").read_text().split()[0], "registration changed after freezing"
P = np.load(HERE / "out" / "preds_T2T3.npz")
D = L.load_data(); y = D.RV.values; YT, YV = y[L.WI:], y[451:L.WI]
TR = np.arange(3, 568); HO = np.arange(L.WI, 816)
print("Test 11: train-only Trig2 surrogate as a forecasting pipeline (retrospective, descriptive)")
for design, fname, v in (("QR1", "F_QR1", 1), ("QR2", "F_QR2", 2)):
    QV = np.array([P[f"{design}_{i:03d}_va"] for i in range(100)])
    inst = int(np.argmin(((QV - YV) ** 2).mean(1)))
    X = D[getattr(L, fname)].values
    F = L.reservoir_features(X, L.load_couplings()[inst], vnode=v)
    Z = L.lagged_window(D, getattr(L, fname)); B = R.trig2_feats(Z)
    t0 = time.time()
    W = np.linalg.solve(B[TR].T @ B[TR] + 1e-10 * np.eye(B.shape[1]), B[TR].T @ F[TR])
    tfit = time.time() - t0
    S = B @ W; S[:3] = 0.0
    err = np.abs(S[HO] - F[HO])
    r2 = 1 - ((S[HO] - F[HO]) ** 2).sum(0) / ((F[HO] - F[HO].mean(0)) ** 2).sum(0)
    lo, hi = Z[TR].min(0), Z[TR].max(0)
    outside = float(((Z[HO] < lo) | (Z[HO] > hi)).mean())
    pe = L.rolling_ridge(F, y); ps = L.rolling_ridge(S, y)
    assert np.allclose(pe, P[f"{design}_{inst:03d}_te"], atol=1e-9)
    print(f"\n{design}: validation-selected instance index {inst}; basis {B.shape[1]} columns; training rows {TR[0]}..{TR[-1]} ({len(TR)}); fit {tfit:.2f}s")
    print(f"  holdout feature error: max {err.max():.6e}, RMS {np.sqrt((err ** 2).mean()):.6e}, mean {err.mean():.6e}")
    print(f"  holdout R^2 per feature: min {r2.min():.6f}, median {np.median(r2):.6f}, max {r2.max():.6f}")
    print(f"  share of holdout input values outside the training range: {outside:.4f}")
    for nm, lf in (("MSE", lambda p: (p - YT) ** 2 * L.DIF ** 2), ("QLIKE", lambda p: L.qlike_var_loss(p, YT))):
        r, a, b, pv = compare(lf(ps), lf(pe))
        print(f"  {nm}: exact {lf(pe).mean():.6f}  surrogate {lf(ps).mean():.6f}  ratio surrogate/exact {r:.4f} [{a:.4f}, {b:.4f}]  DM p {pv:.4f}"
              f"  -> {'practically equivalent' if a >= 0.97 and b <= 1.03 else 'not shown equivalent'}")
    print(f"  max |surrogate forecast - exact forecast| (log RV): {np.abs(ps - pe).max() * L.DIF:.6e}")

if sys.argv[1:] == ["A2"]:
    h = hashlib.sha256((HERE / "addendum_A2_surrogate_2026-11-28.json").read_bytes()).hexdigest()
    assert h == (HERE / "addendum_A2_surrogate_2026-11-28.sha256").read_text().split()[0]
    print("\nADDENDUM A2 (post hoc): surrogate fitted on 12,000 synthetic windows of independently drawn training months (rows 0..567)")
    rng = np.random.default_rng(20261128); N = 12000
    for design, fname, v in (("QR1", "F_QR1", 1), ("QR2", "F_QR2", 2)):
        QV = np.array([P[f"{design}_{i:03d}_va"] for i in range(100)])
        inst = int(np.argmin(((QV - YV) ** 2).mean(1)))
        cols = getattr(L, fname); X = D[cols].values; J = L.load_couplings()[inst]
        F = L.reservoir_features(X, J, vnode=v)
        idx = rng.integers(0, 568, (N, 3))
        Xs = np.zeros((4 * N, X.shape[1])); Xs[0::4], Xs[1::4], Xs[2::4] = X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]
        t0 = time.time(); C = 1000
        Fs = np.vstack([L.reservoir_features(Xs[4 * a:4 * (a + C)], J, vnode=v, rows=np.arange(3, 4 * C, 4))[3::4] for a in range(0, N, C)])
        tsim = time.time() - t0
        Zs = np.hstack([X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]]); Bs = R.trig2_feats(Zs)
        Z = L.lagged_window(D, cols); B = R.trig2_feats(Z)
        t0 = time.time(); W = np.linalg.lstsq(Bs, Fs, rcond=None)[0]; tfit = time.time() - t0
        S = B @ W; S[:3] = 0.0
        err = np.abs(S[HO] - F[HO])
        r2 = 1 - ((S[HO] - F[HO]) ** 2).sum(0) / ((F[HO] - F[HO].mean(0)) ** 2).sum(0)
        pe = L.rolling_ridge(F, y); ps = L.rolling_ridge(S, y)
        print(f"\n{design}: instance index {inst}; {N} synthetic windows; reservoir simulation {tsim:.1f}s, least-squares fit {tfit:.2f}s")
        print(f"  holdout feature error: max {err.max():.6e}, RMS {np.sqrt((err ** 2).mean()):.6e}, mean {err.mean():.6e}")
        print(f"  holdout R^2 per feature: min {r2.min():.6f}, median {np.median(r2):.6f}, max {r2.max():.6f}")
        for nm, lf in (("MSE", lambda p: (p - YT) ** 2 * L.DIF ** 2), ("QLIKE", lambda p: L.qlike_var_loss(p, YT))):
            r, a, b, pv = compare(lf(ps), lf(pe))
            print(f"  {nm}: exact {lf(pe).mean():.6f}  surrogate {lf(ps).mean():.6f}  ratio surrogate/exact {r:.4f} [{a:.4f}, {b:.4f}]  DM p {pv:.4f}"
                  f"  -> {'practically equivalent' if a >= 0.97 and b <= 1.03 else 'not shown equivalent'}")
        print(f"  max |surrogate forecast - exact forecast| (log RV): {np.abs(ps - pe).max() * L.DIF:.6e}")
