"""Test 9 (prereg_li_audit_T9T11_2026-11-28.json): joint validation-only selection of inputs, reservoir instance and ridge penalty.
Usage: python t9_run.py [workers]           search (validation rows only) -> out/T9_search.json, out/T9_selection.json
       python t9_run.py [workers] test      evaluate the frozen selection and its controls -> out/preds_T9.npz"""
import os, sys, json, time, hashlib, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
REG = "prereg_li_audit_T9T11_2026-11-28"
CANDS = ["DP", "EP", "MKT", "SMB", "HML", "TB", "DEF", "IP", "INF", "RV", "STR", "RV_q", "RV_a"]
RANGE = {"DP": (0, 1), "EP": (0, 1), "TB": (0, 1), "DEF": (0, 1), "MKT": (-1, 1), "SMB": (-1, 1), "HML": (-1, 1), "STR": (-1, 1),
         "RV": (-1, 0), "RV_q": (-1, 0), "RV_a": (-1, 0)}
LAMS = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
VNODE = {"QR1": 1, "QR2": 2}
NFEAT = {"QR1": 10, "QR2": 20}
SCALE_END = 451                                   # rows 0..450
VAL_WI, VAL_L = 451, 120


def check_reg():
    h = hashlib.sha256((HERE / f"{REG}.json").read_bytes()).hexdigest()
    assert h == (HERE / f"{REG}.sha256").read_text().split()[0], "registration changed after freezing"


def scaled(L, lag_release=False):
    D = L.load_data().copy()
    for c, (a, b) in RANGE.items():
        lo, hi = D[c].iloc[:SCALE_END].min(), D[c].iloc[:SCALE_END].max()
        D[c] = np.clip(a + (b - a) * (D[c] - lo) / (hi - lo), a, b)
    if lag_release:
        for c in ("IP", "INF"):
            D[c] = D[c].shift(1).fillna(0.0)
    return D


def val_scores(L, F, y):
    """Validation MSE (scaled units) of the no-intercept rolling ridge for every lambda in LAMS."""
    yv = y[VAL_WI:L.WI]
    return [float(np.mean((L.rolling_ridge(F[:L.WI], y[:L.WI], lam=lam, wi=VAL_WI, L=VAL_L) - yv) ** 2)) for lam in LAMS]


def search_job(args):
    design, inst = args
    sys.path.insert(0, str(HERE))
    import li_lib as L
    from scipy.linalg import expm
    D = scaled(L); y = L.load_data().RV.values          # target as published (registration); inputs rescaled
    J = L.load_couplings()[inst]; H = L.hamiltonian(J); v = VNODE[design]
    UdU = (expm(-1j * H), expm(-1j / v * H))
    rows = np.arange(3, L.WI)
    path, chosen = [], []
    for step in range(7):
        best = None
        for c in CANDS:
            if c in chosen:
                continue
            X = D[chosen + [c]].values; F = np.zeros((len(X), 10 * v))
            for a in range(0, len(rows), 16):              # row chunks: few inputs means a large hidden register
                r = rows[a:a + 16]; F[r] = L.reservoir_features(X, J, vnode=v, rows=r, UdU=UdU)[r]
            s = val_scores(L, F, y); k = int(np.argmin(s))
            if best is None or s[k] < best[0]:
                best = (s[k], c, LAMS[k])
        chosen.append(best[1]); path.append({"added": best[1], "val_mse": best[0], "lam": best[2]})
    return design, inst, path


def search(workers):
    t0 = time.time(); res = {d: {} for d in VNODE}
    jobs = [(d, i) for d in VNODE for i in range(100)]
    with Pool(workers, maxtasksperchild=10) as pool:
        for k, (d, i, path) in enumerate(pool.imap_unordered(search_job, jobs), 1):
            res[d][i] = path
            if k % 10 == 0:
                print(f"search {k}/{len(jobs)} instances done, {time.time() - t0:.0f}s", flush=True)
                (OUT / "T9_search.json").write_text(json.dumps(res, indent=1))
    (OUT / "T9_search.json").write_text(json.dumps(res, indent=1))
    sel = {}
    for d in VNODE:
        i = min(res[d], key=lambda j: (res[d][j][-1]["val_mse"], j))
        p = res[d][i]
        sel[d] = {"instance": int(i), "inputs": [x["added"] for x in p], "lam": p[-1]["lam"], "val_mse_scaled": p[-1]["val_mse"]}
    sel["frozen_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    sel["note"] = "Written before any test-row feature of Test 9 was computed."
    (OUT / "T9_selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps(sel, indent=1))


def readouts(L, F, y, lam):
    te = L.rolling_ridge(F, y, lam=lam)
    va = L.rolling_ridge(F[:L.WI], y[:L.WI], lam=lam, wi=VAL_WI, L=VAL_L)
    return va, te


def test_qr(args):
    design, inst, inputs, lam, lag_release, zeroJ = args
    sys.path.insert(0, str(HERE))
    import li_lib as L
    D = scaled(L, lag_release); y = L.load_data().RV.values
    J = np.zeros((10, 10)) if zeroJ else L.load_couplings()[inst]
    F = L.reservoir_features(D[inputs].values, J, vnode=VNODE[design])
    if zeroJ:                                      # QR-J0: lambda chosen on validation from the T9 grid
        lam = LAMS[int(np.argmin(val_scores(L, F, y)))]
    return args, readouts(L, F, y, lam)


def test_controls(args):
    design, inputs = args
    sys.path.insert(0, str(HERE))
    import li_lib as L, t2t3_run as R
    D = scaled(L); y = L.load_data().RV.values; yv = y[VAL_WI:L.WI]; p = NFEAT[design]
    Z = L.lagged_window(D, inputs); Xw = Z.reshape(len(Z), 3, len(inputs))
    const = lambda F: np.c_[F, np.ones(len(F))]
    ro = lambda F, lam=1e-8: readouts(L, F, y, lam)
    seed0 = {"QR1": 1000, "QR2": 2000}[design]
    vm = lambda va: float(np.mean((va - yv) ** 2))
    out = {}
    for kind in ("ESNtuned", "RandTrig", "RFF"):
        best = None
        for i in range(100):
            if kind == "ESNtuned":
                cands = [ro(R.esn_feats(Xw, p, np.random.default_rng(seed0 + i), lk, rh, sc))
                         for lk, rh, sc in itertools.product((0.3, 0.6, 1.0), (0.5, 0.9, 1.2), (0.1, 0.5, 1.0))]
            elif kind == "RandTrig":
                cands = [ro(const(R.randtrig_feats(Z, p - 1, np.random.default_rng(seed0 + i))))]
            else:
                cands = [ro(const(R.rff_feats(Z, p - 1, np.random.default_rng(seed0 + i), g))) for g in (0.3, 1.0, 3.0)]
            va, te = min(cands, key=lambda c: vm(c[0]))
            if best is None or vm(va) < best[0]:
                best = (vm(va), va, te, i)
        out[kind] = (best[1], best[2]); out[kind + "_inst"] = best[3]
    T2 = R.trig2_feats(Z)
    va, te = min((ro(T2, lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)), key=lambda c: vm(c[0]))
    out["Trig2"] = (va, te)
    return design, out


def test(workers):
    sel = json.loads((OUT / "T9_selection.json").read_text())
    jobs = []
    for d in VNODE:
        s = sel[d]
        jobs += [(d, s["instance"], s["inputs"], s["lam"], False, False), (d, s["instance"], s["inputs"], s["lam"], True, False),
                 (d, s["instance"], s["inputs"], s["lam"], False, True)]
    save = {}
    with Pool(workers) as pool:
        ctrl = pool.map_async(test_controls, [(d, sel[d]["inputs"]) for d in VNODE])
        for (d, inst, inputs, lam, lagr, z), (va, te) in pool.imap_unordered(test_qr, jobs):
            tag = f"{d}_J0" if z else (f"{d}_sel_lag" if lagr else f"{d}_sel")
            save[tag + "_va"], save[tag + "_te"] = va, te
        for d, out in ctrl.get():
            for k, v in out.items():
                if k.endswith("_inst"):
                    save[f"{d}_{k}"] = np.array(v)
                else:
                    save[f"{d}_{k}_va"], save[f"{d}_{k}_te"] = v
    np.savez_compressed(OUT / "preds_T9.npz", **save)
    print("saved", sorted(save))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); os.chdir(HERE); check_reg(); OUT.mkdir(exist_ok=True)
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if sys.argv[2:] == ["test"]:
        test(w)
    else:
        search(w)
