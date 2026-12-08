"""Pipeline checks (plain asserts, no test framework needed). Usage: python check_pipeline.py   -> prints one line per check, exits 1 on failure.
Checks: target scale, chronology of features and readout, validation selection blind to test targets, train-only scaling,
factored simulator against a dense density-matrix simulation, window counts, inverse scaling and QLIKE, reproduction tolerance."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L
import t9_run as T9

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


D0 = L.load_data(); y = D0.RV.values; n = len(y)
check("data has 816 months 1950-01..2017-12", n == 816 and D0.Date.iloc[0] == "1950-01-31" and D0.Date.iloc[-1] == "2017-12-31")
check("window counts: 571 training rows, 245 test rows, first test month 1997-08",
      L.WI == 571 and L.L_OOS == 245 and D0.Date.iloc[L.WI] == "1997-08-31")

# target scale (the A3 error): every script must score against the published target, not the rescaled one
Ds = T9.scaled(L)
check("rescaled RV differs from published RV (so a target mix-up would be visible)", np.abs(Ds.RV.values - y).max() > 0.05)
src = {f: (HERE / f).read_text() for f in ("t9_run.py", "t12_run.py", "t9_report.py")}
check("t9_run/t12_run take the target from the published data",
      all("y = L.load_data().RV.values" in src[f] for f in ("t9_run.py", "t12_run.py")) and "D.RV.values\n" not in src["t9_run.py"])

# train-only scaling: changing months after row 450 leaves the scaled inputs of rows 0..450 unchanged
D1 = D0.copy(); D1.loc[451:, list(T9.RANGE)] *= 7.0
orig = L.load_data
L.load_data = lambda: D1.copy()
Dp = T9.scaled(L); L.load_data = orig
check("input scaling uses rows 0..450 only", np.allclose(Dp.iloc[:451][list(T9.RANGE)].values, Ds.iloc[:451][list(T9.RANGE)].values))

# chronology of reservoir features: row t uses inputs t-3..t-1 only
J = L.load_couplings()[0]
X = D0[L.F_QR1].values.copy(); rows = np.array([300, 301, 302])
F = L.reservoir_features(X, J, vnode=2, rows=rows)
X2 = X.copy(); X2[300:] = np.random.default_rng(1).uniform(-1, 1, X2[300:].shape)
F2 = L.reservoir_features(X2, J, vnode=2, rows=rows)
check("feature row t ignores inputs from month t onward", np.allclose(F[300], F2[300]) and not np.allclose(F[301], F2[301]))
check("rows 0..2 have zero features (816 rows, 813 usable windows)",
      np.all(L.reservoir_features(X[:6], J)[:3] == 0) and np.any(L.reservoir_features(X[:6], J)[3] != 0))

# readout chronology: forecast j uses targets before its own month only
Fz = np.random.default_rng(2).normal(size=(n, 10))
p = L.rolling_ridge(Fz, y)
y2 = y.copy(); y2[L.WI + 100:] += 5.0
p2 = L.rolling_ridge(Fz, y2)
check("test forecast j depends only on earlier targets", np.allclose(p[:101], p2[:101]) and not np.allclose(p[101:], p2[101:]))

# validation selection is blind to test targets
y3 = y.copy(); y3[L.WI:] = np.random.default_rng(3).normal(size=n - L.WI)
check("validation scores unchanged when all test targets are replaced", np.allclose(T9.val_scores(L, Fz, y), T9.val_scores(L, Fz, y3)))


# factored simulator against a dense density-matrix simulation
def dense(xrows, J, vnode):
    H = L.hamiltonian(J); U = expm(-1j * H); dU = expm(-1j / vnode * H)
    zs = 1 - 2 * ((np.arange(1024)[:, None] >> np.arange(10)) & 1)
    rho_h = np.zeros((8, 8), complex); rho_h[0, 0] = 1
    for k, x in enumerate(xrows):
        psi = L._input_states(x[None])[0].astype(complex)
        rho = np.kron(rho_h, np.outer(psi, psi.conj()))
        if k < len(xrows) - 1:
            rho = U @ rho @ U.conj().T
            rho_h = np.einsum("aibi->ab", rho.reshape(8, 128, 8, 128))
        else:
            out = []
            for _ in range(vnode):
                rho = dU @ rho @ dU.conj().T
                out.append(np.real(np.diag(rho)) @ zs)
            return np.concatenate(out)


for v in (1, 2):
    t = 200
    fd = dense(X[t - 3:t], J, v); ff = L.reservoir_features(X, J, vnode=v, rows=[t])[t]
    check(f"factored simulator equals dense density matrix (V={v})", np.abs(fd - ff).max() < 1e-10, f"max diff {np.abs(fd - ff).max():.1e}")

# inverse scaling and QLIKE
check("inverse scaling maps -1 and 0 to the authors' min and max log RV", np.isclose(L.to_logrv(-1.0), L.MIN_RV) and np.isclose(L.to_logrv(0.0), L.MAX_RV))
check("QLIKE is zero for a perfect forecast and positive otherwise",
      np.allclose(L.qlike_var_loss(y[L.WI:], y[L.WI:]), 0) and np.all(L.qlike_var_loss(y[L.WI:] + 0.01, y[L.WI:]) > 0))

# reproduction tolerance against the published forecasts
ref = L.load_ref(); P = np.load(HERE / "out" / "preds_T2T3.npz")
e1 = np.abs(L.to_logrv(P["QR1_000_te"]) - ref.QR1.values).max(); e2 = np.abs(L.to_logrv(P["QR2_001_te"]) - ref.QR2.values).max()
check("stored forecasts reproduce the published QR1/QR2 within 2e-6 log RV", max(e1, e2) < 2e-6, f"max {max(e1, e2):.1e}")
sys.exit(0 if ok else 1)
