"""Step-by-step trace of the Test 4b forward selection (published instances, inputs as published, no intercept, lambda 1e-8):
for each step, every candidate's validation and test MSE (log RV) and its rank under each criterion. Descriptive, not a new test.
Stopping rule as in Test 4b and in the published input lists: exactly seven inputs (one per input qubit); input k goes to qubit k-1
in the order added; with fewer than seven inputs the remaining qubits are hidden (start in |0>, not reset); ties broken by CANDS order.
Usage: python feature_trace.py [workers] > report_feature_trace.txt   (writes out/feature_trace.json)"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path
from multiprocessing import Pool
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t4_run import CANDS, DES


def evaluate(args):
    design, cols = args
    import li_lib as L
    from scipy.linalg import expm
    D = L.load_data(); y = D.RV.values; inst, v, _ = DES[design]
    J = L.load_couplings()[inst]; H = L.hamiltonian(J); UdU = (expm(-1j * H), expm(-1j / v * H))
    X = D[list(cols)].values; F = np.zeros((len(X), 10 * v)); rows = np.arange(3, len(X))
    for a in range(0, len(rows), 16):
        r = rows[a:a + 16]; F[r] = L.reservoir_features(X, J, vnode=v, rows=r, UdU=UdU)[r]
    te = L.rolling_ridge(F, y); va = L.rolling_ridge(F[:L.WI], y[:L.WI], wi=451, L=120)
    k = L.DIF ** 2
    return design, cols, float(np.mean((va - y[451:L.WI]) ** 2) * k), float(np.mean((te - y[L.WI:]) ** 2) * k)


if __name__ == "__main__":
    import li_lib as L
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    paths = {(d, c): [] for d in DES for c in ("val", "test")}
    trace = {f"{d}_{c}": [] for d, c in paths}
    cache = {}
    with Pool(w, maxtasksperchild=10) as pool:
        for step in range(7):
            todo = sorted({(d, tuple(p) + (c,)) for (d, _), p in paths.items() for c in CANDS if c not in p} - set(cache))
            for d, cols, va, te in pool.imap_unordered(evaluate, todo):
                cache[(d, cols)] = (va, te)
            for (d, crit), p in paths.items():
                base = tuple(p)
                rows = [(c, *cache[(d, base + (c,))]) for c in CANDS if c not in base]
                rv = {c: i + 1 for i, (c, *_ ) in enumerate(sorted(rows, key=lambda r: r[1]))}
                rt = {c: i + 1 for i, (c, *_ ) in enumerate(sorted(rows, key=lambda r: r[2]))}
                pick = min(rows, key=lambda r: r[1] if crit == "val" else r[2])[0]
                trace[f"{d}_{crit}"].append({"step": step + 1, "added": pick,
                                             "candidates": [{"input": c, "val_mse": va, "test_mse": te, "val_rank": rv[c], "test_rank": rt[c]}
                                                            for c, va, te in rows]})
                p.append(pick)
            print(f"step {step + 1} done", file=sys.stderr, flush=True)
    (HERE / "out" / "feature_trace.json").write_text(json.dumps(trace, indent=1))
    pub = {"QR1": L.F_QR1, "QR2": L.F_QR2}
    for key, steps in trace.items():
        d, crit = key.split("_")
        print(f"\n{d}, selection scored on {'validation' if crit == 'val' else 'test'}; published list {', '.join(pub[d])}")
        print(f"  {'step':>4s} {'added':6s} {'val MSE':>8s} {'val rank':>8s} {'test MSE':>8s} {'test rank':>9s}   published input's val/test rank")
        for s in steps:
            c = next(x for x in s["candidates"] if x["input"] == s["added"])
            q = pub[d][s["step"] - 1]
            pq = next((x for x in s["candidates"] if x["input"] == q), None)
            pr = f"{q}: {pq['val_rank']}/{pq['test_rank']} of {len(s['candidates'])}" if pq else f"{q}: already chosen"
            print(f"  {s['step']:4d} {s['added']:6s} {c['val_mse']:8.4f} {c['val_rank']:8d} {c['test_mse']:8.4f} {c['test_rank']:9d}   {pr}")
