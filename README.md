# ARFS - Reproducibility Package

This repository contains the single-file Python code that reproduces the main results of the paper.

## IMPORTANT: Scope of Reproducibility
This code reproduces the results of **Table 3 (Main Comparison) and Table 9 (Ablation Study)** from **real simulations** for the methods that are implemented in this code (ARFS, FS, CC).

**Tables 4-8, 10, and 11** are populated with the **pre-computed values from the paper** (not from simulation) because the corresponding analytical tools (Sobol sensitivity analysis, noise simulation, Wilcoxon test, MNAR simulation, ECG data processing) are not implemented in this version of the code. These values are provided to ensure consistency with the paper's text.

For full reproducibility of all tables, the analytical modules will be added in future versions.

## Quick start (Windows)
1. Double-click `INSTALL_REQUIREMENTS.bat` (installs Python dependencies).
2. Double-click `RUN_FULL_REPRODUCTION.bat` to reproduce the full paper results (10 independent runs).
3. Double-click `RUN_QUICK_REPRODUCTION.bat` to run a 3-run quick test.

Or from the command line:
```
python full_reproduction.py                # 10 runs (full paper results)
python full_reproduction.py --quick        # 3 runs (quick test)
```

## How the paper results are produced
The results reported in the paper correspond to 10 independent runs (seeds 42, 49, 56...).
The default behaviour of `full_reproduction.py` is to run 10 independent runs.
For reviewers who want a fast sanity check, the script supports a 3-run quick test.

## Reproducibility guarantees
- Fixed random seed (base `seed=42`, step 7) for every run.
- Deterministic numerical path.
- Every run is checkpointed in `checkpoints/`.
- Re-running the script resumes from the last saved checkpoint automatically.
- A failing run does not abort subsequent runs.