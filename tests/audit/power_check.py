"""Diagnostics for the Test 6/10 power simulation (descriptive, not a new test): size at delta = 0, achieved MSE ratio and error
correlation per replication, and Monte Carlo standard errors.
Usage: python power_check.py > report_power_check.txt"""
import sys
from pathlib import Path
import numpy as np
from arch.bootstrap import StationaryBootstrap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t10_run import T6
from stats_lib import dm_p, holm

REPS = 2000


def sim(eb, rho, delta, seed, n_comp=1):
    """As T6.power, but returns rejection rates (favorable, two-sided) and the achieved ratio and correlation per replication.
    n_comp > 1: seven competitors drawn with independent u; Holm over them; 'any' = at least one favorable Holm rejection."""
    sd = eb.std(); k = rho * np.sqrt(1 - delta); s = sd * np.sqrt((1 - delta) * (1 - rho ** 2))
    bs = StationaryBootstrap(6, eb, seed=seed)
    fav, two, ratio, corr = [], [], [], []
    us = []
    for data, _ in bs.bootstrap(REPS * n_comp):
        u = data[0]; us.append((u - u.mean()) / u.std())
        if len(us) < n_comp:
            continue
        lb = eb ** 2; ps, rs = [], []
        for u in us:
            ec = k * eb + s * u; lc = ec ** 2
            ps.append(dm_p(lc, lb)); rs.append(lc.mean() / lb.mean())
            corr.append(np.corrcoef(ec, eb)[0, 1])
        us = []
        ph = holm(ps) if n_comp > 1 else np.array(ps)
        fav.append(any(r < 1 and p < 0.05 for r, p in zip(rs, ph))); two.append(any(p < 0.05 for p in ph)); ratio += rs
    f, t = np.mean(fav), np.mean(two)
    se = lambda p: np.sqrt(p * (1 - p) / len(fav))
    return f, se(f), t, se(t), np.mean(ratio), np.mean(corr)


if __name__ == "__main__":
    print("Power simulation diagnostics: competitor error e_c = k e_H + s u (Test 6 design), 2000 replications, DM lag 4, block 6")
    for d in ("QR1", "QR2"):
        eb, eq = T6.errors_li(d)
        print(f"\n{d}: HAR error mean {eb.mean():+.4f}, sd {eb.std():.4f} (scaled units); mean^2/E[e^2] = {eb.mean() ** 2 / np.mean(eb ** 2):.4f};"
              f" empirical corr(e_QR, e_HAR) = {np.corrcoef(eq, eb)[0, 1]:.3f}")
        print(f"  {'rho':>4s} {'delta':>5s} {'achieved ratio':>14s} {'achieved corr':>13s} {'favorable rej.':>16s} {'two-sided rej.':>16s}")
        for rho in (0.85, 0.90, 0.95):
            for j, delta in enumerate((0.0, 0.05, 0.10, 0.15, 0.20)):
                f, fs, t, ts, r, c = sim(eb, rho, delta, 500 + j)
                print(f"  {rho:4.2f} {delta:5.2f} {r:14.4f} {c:13.3f} {f:9.3f} ({fs:.3f}) {t:9.3f} ({ts:.3f})")
