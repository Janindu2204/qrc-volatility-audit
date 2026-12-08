"""Test 12 (addendum_A4_fair_controls_2026-12-07.json): controls that choose their own inputs, an equal-budget ESN, the intercept
policy and a training-only QLIKE retransformation. Retrospective, same test period. Output: out/preds_T12.npz, out/T12_selection.json.
Usage: python t12_run.py [workers]"""
import os, sys, json, time, hashlib, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
REG = "addendum_A4_fair_controls_2026-12-07"
sys.path.insert(0, str(HERE))
from t9_run import CANDS, VNODE, NFEAT, VAL_WI, VAL_L, scaled

LAMS = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
LAMS_T9 = LAMS[:-1]
CONFIGS = list(itertools.product((0.3, 0.6, 1.0), (0.5, 0.9, 1.2), (0.1, 0.5, 1.0)))
EQ_CONFIG = (0.6, 0.9, 0.5)
SEED0 = {"QR1": 3000, "QR2": 4000}


def check_reg():
    h = hashlib.sha256((HERE / f"{REG}.json").read_bytes()).hexdigest()
    assert h == (HERE / f"{REG}.sha256").read_text().split()[0], "addendum changed after freezing"


def roll(F, y, lams, wi, L, intercept, smear_scale=None):
    """Rolling ridge for several lambdas at once. intercept=True adds an unpenalized intercept (centering inside the window).
    Returns preds (len(lams), L) and, if smear_scale is given, the training-only smearing factor mean(exp(2*scale*e)) per forecast."""
    P = np.zeros((len(lams), L)); S = np.zeros((len(lams), L))
    for j in range(L):
        X, t = F[j:j + wi], y[j:j + wi]
        if intercept:
            mx, my = X.mean(0), t.mean(); Xc, tc = X - mx, t - my
        else:
            mx, my, Xc, tc = 0.0, 0.0, X, t
        s, V = np.linalg.eigh(Xc.T @ Xc); s = np.maximum(s, 0.0); b = V.T @ (Xc.T @ tc)
        for k, lam in enumerate(lams):
            w = V @ (b / (s + lam))
            P[k, j] = (F[j + wi] - mx) @ w + my
            if smear_scale is not None:
                e = t - (X - mx) @ w - my
                S[k, j] = np.mean(np.exp(2 * smear_scale * e))
    return (P, S) if smear_scale is not None else P


def val_mse(F, y, lams, intercept):
    P = roll(F[:571], y[:571], lams, VAL_WI, VAL_L, intercept)
    return ((P - y[VAL_WI:571]) ** 2).mean(1)


def test_preds(F, y, lam, intercept):
    import li_lib as L
    va = roll(F[:571], y[:571], [lam], VAL_WI, VAL_L, intercept)[0]
    te, sm = roll(F, y, [lam], 571, 245, intercept, smear_scale=L.DIF)
    return va, te[0], sm[0]


def setup():
    import li_lib as L, pandas as pd
    D = scaled(L); y = L.load_data().RV.values
    s = pd.Series(D.RV.values)
    har = np.c_[s.shift(1), s.rolling(3).mean().shift(1), s.rolling(12).mean().shift(1)]
    return L, D, y, np.nan_to_num(har)


def esn(L, D, cols, p, seed, cfg):
    import t2t3_run as R
    Z = L.lagged_window(D, list(cols)); Xw = Z.reshape(len(Z), 3, len(cols))
    return R.esn_feats(Xw, p, np.random.default_rng(seed), *cfg)


# ---------- HARX_own ----------
def harx_eval(cols):
    L, D, y, har = setup()
    F = np.c_[har, L.lagged_window(D, list(cols))] if cols else har
    s = val_mse(F, y, LAMS, True)
    return tuple(cols), float(s.min()), LAMS[int(s.argmin())]


def harx_own(pool):
    path, chosen = [], []
    best0 = harx_eval(())
    path.append({"k": 0, "inputs": [], "val_mse": best0[1], "lam": best0[2]})
    exo = [c for c in CANDS if c != "RV"]
    for k in range(1, 7):
        res = pool.map(harx_eval, [tuple(chosen + [c]) for c in exo if c not in chosen])
        cols, v, lam = min(res, key=lambda r: (r[1], exo.index(r[0][-1])))
        chosen = list(cols); path.append({"k": k, "inputs": chosen, "val_mse": v, "lam": lam})
    pick = min(path, key=lambda r: (r["val_mse"], r["k"]))
    return pick, path


# ---------- ESN_own ----------
def esn_own_eval(args):
    design, cols = args
    L, D, y, _ = setup(); p = NFEAT[design]
    best = min(val_mse(esn(L, D, cols, p, SEED0[design] + i, cfg), y, [1e-8], False)[0] for i in range(10) for cfg in CONFIGS)
    return design, tuple(cols), float(best)


def esn_final_eval(args):
    design, cols, i = args
    L, D, y, _ = setup(); p = NFEAT[design]
    return [(float(val_mse(esn(L, D, cols, p, SEED0[design] + i, cfg), y, [1e-8], False)[0]), i, cfg) for cfg in CONFIGS]


def esn_own(pool, design):
    chosen = []
    for _ in range(7):
        res = pool.map(esn_own_eval, [(design, tuple(chosen + [c])) for c in CANDS if c not in chosen])
        _, cols, v = min(res, key=lambda r: (r[2], CANDS.index(r[1][-1])))
        chosen = list(cols)
    allc = [r for rs in pool.map(esn_final_eval, [(design, tuple(chosen), i) for i in range(100)]) for r in rs]
    v, i, cfg = min(allc, key=lambda r: (r[0], r[1], CONFIGS.index(r[2])))
    return {"inputs": chosen, "seed": SEED0[design] + i, "config": cfg, "val_mse": v}


# ---------- ESN_equal ----------
def esn_equal_job(args):
    design, i = args
    L, D, y, _ = setup(); p = NFEAT[design]; chosen = []; best = None
    for _ in range(7):
        best = None
        for c in CANDS:
            if c in chosen:
                continue
            s = val_mse(esn(L, D, chosen + [c], p, SEED0[design] + i, EQ_CONFIG), y, LAMS_T9, False); k = int(s.argmin())
            if best is None or s[k] < best[0]:
                best = (float(s[k]), c, LAMS_T9[k])
        chosen.append(best[1])
    return design, i, chosen, best[0], best[2]


def esn_equal(pool, design):
    res = pool.map(esn_equal_job, [(design, i) for i in range(100)])
    _, i, cols, v, lam = min(res, key=lambda r: (r[3], r[1]))
    return {"inputs": cols, "seed": SEED0[design] + i, "config": EQ_CONFIG, "lam": lam, "val_mse": v,
            "evaluations": 100 * sum(range(7, 14)) * len(LAMS_T9)}


# ---------- final forecasts ----------
def finals(sel):
    import li_lib as L
    from scipy.linalg import expm
    L_, D, y, har = setup()
    t9 = json.loads((OUT / "T9_selection.json").read_text())
    save = {}
    h = sel["HARX_own"]
    F = np.c_[har, L.lagged_window(D, h["inputs"])] if h["inputs"] else har
    save["HARX_own_va"], save["HARX_own_te"], save["HARX_own_smear"] = test_preds(F, y, h["lam"], True)
    for d in VNODE:
        e = sel[f"{d}_ESN_own"]
        save[f"{d}_ESNown_va"], save[f"{d}_ESNown_te"], save[f"{d}_ESNown_smear"] = test_preds(
            esn(L, D, e["inputs"], NFEAT[d], e["seed"], tuple(e["config"])), y, 1e-8, False)
        e = sel[f"{d}_ESN_equal"]
        save[f"{d}_ESNeq_va"], save[f"{d}_ESNeq_te"], save[f"{d}_ESNeq_smear"] = test_preds(
            esn(L, D, e["inputs"], NFEAT[d], e["seed"], tuple(e["config"])), y, e["lam"], False)
        s = t9[d]; J = L.load_couplings()[s["instance"]]
        Fq = L.reservoir_features(D[s["inputs"]].values, J, vnode=VNODE[d])
        va, te, sm = test_preds(Fq, y, s["lam"], False)
        save[f"{d}_sel_check_te"], save[f"{d}_sel_smear"] = te, sm
        save[f"{d}_sel_icpt_va"], save[f"{d}_sel_icpt_te"], save[f"{d}_sel_icpt_smear"] = test_preds(Fq, y, s["lam"], True)
    import pandas as pd
    s0 = pd.Series(y)
    lin = {"AR3": np.column_stack([s0.shift(k).fillna(0).values for k in (1, 2, 3)]),
           "HAR": np.c_[s0.shift(1).fillna(0), s0.rolling(3).mean().shift(1).fillna(0), s0.rolling(12).mean().shift(1).fillna(0)]}
    for nm, X in lin.items():
        _, te, sm = test_preds(X, y, 0.0, True)
        save[f"{nm}_te"], save[f"{nm}_smear"] = te, sm
    return save


if __name__ == "__main__":
    os.chdir(HERE); check_reg(); OUT.mkdir(exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    t0 = time.time(); sel = {}
    with Pool(w, maxtasksperchild=50) as pool:
        sel["HARX_own"], sel["HARX_own_path"] = harx_own(pool)
        print(f"HARX_own {sel['HARX_own']}  {time.time() - t0:.0f}s", flush=True)
        for d in VNODE:
            sel[f"{d}_ESN_own"] = esn_own(pool, d)
            print(f"{d} ESN_own {sel[f'{d}_ESN_own']}  {time.time() - t0:.0f}s", flush=True)
            sel[f"{d}_ESN_equal"] = esn_equal(pool, d)
            print(f"{d} ESN_equal {sel[f'{d}_ESN_equal']}  {time.time() - t0:.0f}s", flush=True)
    sel["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); sel["note"] = "Written before any Test 12 test-row forecast was computed."
    (OUT / "T12_selection.json").write_text(json.dumps(sel, indent=1))
    save = finals(sel)
    np.savez_compressed(OUT / "preds_T12.npz", **save)
    print("saved", sorted(save), f"{time.time() - t0:.0f}s")
