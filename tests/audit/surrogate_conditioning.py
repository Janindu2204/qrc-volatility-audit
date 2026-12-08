"""Rank and conditioning of the Trig2 surrogate design matrices of Test 11 (registered) and addendum A2. Descriptive.
Usage: python surrogate_conditioning.py > report_surrogate_conditioning.txt"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L, t2t3_run as R
D = L.load_data(); TR = np.arange(3, 568)
rng = np.random.default_rng(20261128); N = 12000
for design, fname in (("QR1", "F_QR1"), ("QR2", "F_QR2")):
    cols = getattr(L, fname); X = D[cols].values
    B = R.trig2_feats(L.lagged_window(D, cols))[TR]
    idx = rng.integers(0, 568, (N, 3))                       # same draws as t11_run.py A2
    Bs = R.trig2_feats(np.hstack([X[idx[:, 0]], X[idx[:, 1]], X[idx[:, 2]]]))
    for nm, M, solver in (("registered", B, "ridge 1e-10 (normal equations)"), ("A2", Bs, "least squares (lstsq)")):
        s = np.linalg.svd(M, compute_uv=False)
        r = int((s > s[0] * 1e-10).sum())
        print(f"{design} {nm:10s}: {M.shape[0]} rows x {M.shape[1]} columns, numerical rank {r}, condition number (nonzero part) {s[0] / s[r - 1]:.2e}, solver {solver}")
print("In both cases the forecasting readout is the same rolling ridge (window 571, lambda 1e-8, no intercept) refitted on the surrogate features.")
