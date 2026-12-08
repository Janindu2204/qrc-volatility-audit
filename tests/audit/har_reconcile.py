"""Reconcile the published HAR MSE (0.1476, Li et al. Table) with the audit HAR (0.1156). Descriptive, not a registered test.
Li et al.'s HAR is cells 17-19 of Reservoir_Learning.ipynb at commit d2e9b0aa: OLS with constant on RV_{t-1} and the 3- and 12-month
means of past RV (NaN filled with 0), rolling window rows [start, end) with end = len(train) - 1, forecast made from row `end`
and scored against test row t = end + 1 + ... . This script re-implements that loop and changes one choice at a time.
Usage: python har_reconcile.py > report_har_reconcile.txt"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import li_lib as L

D = L.load_data()
rv = L.MIN_RV + (D.RV.values + 1) * L.DIF                  # undo the authors' [-1, 0] scaling: log RV as in their Data_raw.csv
n, LT = len(rv), L.L_OOS
dates = pd.to_datetime(D.Date)


def har_design(y, zero_fill=True):
    s = pd.Series(y)
    X = pd.DataFrame({"l1": s.shift(1), "q": s.rolling(3).mean().shift(1), "a": s.rolling(12).mean().shift(1)})
    return X.fillna(0).values if zero_fill else X.values


def run(y, X, win, offset, const=True, start=0):
    """Forecast for row r = n - LT + t - offset from a window of `win` rows ending at r - 1; returns forecasts indexed by t."""
    p = np.empty(LT)
    for t in range(LT):
        r = n - LT + t - offset
        lo = max(start + t, r - win) if start else r - win
        A, b = X[lo:r], y[lo:r]
        ok = ~np.isnan(A).any(1)
        A, b = A[ok], b[ok]
        if const:
            A = np.c_[np.ones(len(A)), A]
        beta = np.linalg.lstsq(A, b, rcond=None)[0]
        x = X[r]
        p[t] = (np.r_[1.0, x] if const else x) @ beta
    return p


YT = rv[n - LT:]
mse = lambda p: float(np.mean((p - YT) ** 2))
X0 = har_design(rv)
rows = []
p_li = run(rv, X0, win=570, offset=1)
rows.append(("A  Li et al. code as published (window 570 rows, forecast of month t-1 scored against month t)", mse(p_li)))
p_b = run(rv, X0, win=570, offset=0)
rows.append(("B  A, forecast aligned to the month it is scored against", mse(p_b)))
p_c = run(rv, X0, win=571, offset=0)
rows.append(("C  B, window 571 rows as for the reservoir (= audit HAR)", mse(p_c)))
p_d = run(rv, har_design(rv, zero_fill=False), win=571, offset=0)
rows.append(("D  C, early rows with missing lags dropped instead of zero-filled", mse(p_d)))
p_e = run(rv, X0, win=571, offset=0, const=False)
rows.append(("E  C, no intercept (the reservoir readout's policy)", mse(p_e)))

P2 = np.load(HERE / "out" / "preds_T2T3.npz")
audit = P2["HAR_te"]
print("HAR reconciliation (MSE on log RV, 245 test months 1997-08 .. 2017-12)")
print(f"published value (Li et al. Table; notebook output 0.14766711624089768): 0.1476")
for k, v in rows:
    print(f"  {v:.6f}  {k}")
print(f"\naudit HAR from preds_T2T3.npz: {np.mean((audit - D.RV.values[n - LT:]) ** 2) * L.DIF ** 2:.6f};"
      f" max |C - audit| in log RV = {np.max(np.abs(p_c - (L.MIN_RV + (audit + 1) * L.DIF))):.2e}")
print(f"\nA vs one-month-lagged naive check: corr(A_t, B_(t-1)) = {np.corrcoef(p_li[1:], p_b[:-1])[0, 1]:.6f};"
      f" max |A_t - B_(t-1)| = {np.max(np.abs(p_li[1:] - run(rv, X0, win=570, offset=0)[:-1])):.2e}")
print(f"first scored month {dates.iloc[n - LT].date()}; in A its forecast targets {dates.iloc[n - LT - 1].date()}")
