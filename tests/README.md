# Tests

All code is in `tests/audit/`. Each test was registered before it was run; the registration and its SHA-256 are next to the code. A hash shows that a file has not changed since it was hashed, not when it was written; the files were not deposited with an independent registry, so their dates rest on the authors' records (see the paper, Section IV-A).

| Test | Registration | Run | Report |
|---|---|---|---|
| T1-T3 reproduction, validation selection, controls | `prereg_li_audit_T2T3.json` (+ addendum `addendum_A1_controls_2026-11-13.json`) | `t2t3_run.py`, `ctrlfix_run.py` | `t2t3_report.py` |
| T4-T6 selection, trigonometric description, power | `prereg_li_audit_T4T6.json` | `t4_run.py`, `t5_run.py`, `t6_run.py` | `t4a_report.py` |
| T7 transfer to commodity futures | `prereg_li_audit_T7.json` | `t7_run.py` | `t7_report.py` |
| T8 IBM quantum hardware | `prereg_li_audit_T8.json` | `t8_plan.py`, `t8_submit.py`, `t8_t1sim.py` | `t8_score.py` |
| T9-T11 joint validation-only selection, inference sensitivity, surrogate pipeline (retrospective, 2026-11-28) | `prereg_li_audit_T9T11_2026-11-28.json` (+ addendum `addendum_A2_surrogate_2026-11-28.json`) | `t9_run.py` (search), `t9_run.py <workers> test`, `t10_run.py a\|b\|power`, `t11_run.py [A2]` | `t9_report.py` |
| T12 controls with their own inputs, equal-budget ESN, intercept, QLIKE retransformation (retrospective, 2026-12-07) | `addendum_A4_fair_controls_2026-12-07.json` | `t12_run.py` | `t12_report.py` |

Descriptive checks added in the second revision (not registered): `har_reconcile.py` (published HAR versus the authors' own code, one change at a time), `feature_trace.py` (every candidate's validation and test score at each forward-selection step), `power_check.py` (size and achieved effect of the power simulation), `surrogate_conditioning.py` (rank and conditioning of the surrogate fits), `check_pipeline.py` (14 checks of target scale, chronology, leakage, scaling, simulator and reproduction).

Shared code: `li_lib.py` (independent implementation of the audited reservoir), `stats_lib.py` (tests and intervals).
Figures: `python make_figures.py <output folder>`. Fig. 4 (gain concentration, post hoc and descriptive, added in v1.1): `python make_fig_cumloss.py <output folder>`; it also prints the numbers of the concentration table.
T8 needs an IBM Quantum account saved locally (`QiskitRuntimeService(channel="ibm_cloud")`); no credential is stored in this repository.

## Commands and expected checks

Run from `tests/audit/` with Python 3.12 and `requirements.txt` installed. Times are for a 22-thread laptop CPU.

| Step | Command | Expected check |
|---|---|---|
| Registrations | `for f in *.sha256; do sha256sum -c "$f"; done` | every line `OK` |
| T1-T3 | `python t2t3_run.py 5 && python ctrlfix_run.py 5 && python t2t3_report.py fix > out/report_T2T3_A1.txt` | published QR1/QR2 test MSE 0.1051/0.1038; max difference from published forecasts about 1.2e-6; matches `results/reports/report_T2T3_A1.txt` |
| T4 | `python t4_run.py 4` | test-scored selection lists equal the published lists |
| T5, T6 | `python t5_run.py`, `python t6_run.py` | order-2 median holdout R^2 1.000; 80%-power MDE 15-16% |
| T7 | `python t7_run.py 5 && python t7_report.py fix` | quantum edge in 0 of 8 assets |
| T9 | `python t9_run.py 8` (about 1 to 2 h, needs about 5 GB RAM) then `python t9_run.py 8 test && python t9_report.py` | `out/T9_selection.json` and the report match `results/` |
| T10 | `python t10_run.py a`, `python t10_run.py b`, `python t10_run.py power` | block 6 / lag 4 rows equal Tables III and IV of the paper |
| T11 | `python t11_run.py A2` | registered and A2 ratios as in the paper's surrogate table |
| T12 | `python t12_run.py 8` (about 4 min) then `python t12_report.py` | no comparison favors the reservoir; report matches `results/reports/report_T12.txt` |
| Descriptive | `python check_pipeline.py`, `python har_reconcile.py`, `python feature_trace.py 12` (about 2 h), `python power_check.py`, `python surrogate_conditioning.py` | 14 PASS lines; HAR row A 0.147667, row C 0.115662; reports match `results/reports/` |

## Clean re-run checklist (for a co-author or reviewer)

1. Clone the release and create a fresh environment: `uv venv -p 3.12 venv && VIRTUAL_ENV=venv uv pip install -r requirements.txt` (or `python3.12 -m venv venv && venv/bin/pip install -r requirements.txt`).
2. From `tests/audit/`: `python fetch_li.py`. The three SHA-256 values it prints must equal those in `data/li2026/SOURCE.json` of the release (Data.CSV `40982cc7...`, coeff_10.jld2 `c4b90e6f...`, predict_result.csv `58d9a227...`).
3. `for f in *.sha256; do sha256sum -c "$f"; done`: every line `OK`.
4. `python check_pipeline.py`: 14 PASS lines, exit code 0.
5. Saved-forecast route (minutes): `mkdir -p out && cp -r ../../results/outputs/* out/`, then run `python har_reconcile.py`, `python t2t3_report.py fix`, `python t9_report.py`, `python t12_report.py` and `python surrogate_conditioning.py`, and compare each with the file of the same name in `results/reports/` (`diff` should print nothing).
6. Full route (hours): run the commands in the table above from an empty `out/` and compare as in step 5. The searches are deterministic (fixed seeds, fixed candidate order); the stored outputs were produced on Linux with the pinned versions.
7. `sha256sum -c ../../results/MANIFEST.sha256` from `tests/audit/` checks every stored output and report against the release.

A clean re-run of steps 1 to 5 in a fresh environment on 7 December 2026, made by the analysis author and therefore not independent, reproduced all five reports byte for byte; the invalid first Test 9 run (addendum A3) is kept in `results/outputs/T9_invalid_target_run/`.
