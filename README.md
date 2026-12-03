# ROCKET-X

**A Multiphysics Computational Framework for Liquid Rocket Propulsion**

---

## 1. Overview
ROCKET-X is an independent computational aerospace engineering and scientific computing framework that models liquid rocket propulsion across thermochemistry, quasi-1D compressible gas dynamics, 2D axisymmetric CFD, gas-side heat transfer, dual-wall thermo-elastic stress, surrogate modelling, and constrained design optimization.

$$\text{NASA CEA (0D)} \longrightarrow \text{Chamber (0D/1D)} \longrightarrow \text{Quasi-1D Nozzle / OpenFOAM CFD} \longrightarrow \text{Bartz Thermal / CHT} \longrightarrow \text{Thermo-Elastic Stress} \longrightarrow \text{Surrogate \& Design Opt}$$

> **Verification & Validation Standard:**  
> ROCKET-X distinguishes strictly between:
> - **Code Verification:** Exact analytical solutions (Vandenkerckhove $c^*$, isentropic $A/A^*$, Rankine–Hugoniot shocks, hollow-cylinder conduction, Lamé/Timoshenko elasticity, `check_grad` backprop).
> - **Solution Verification:** Mass/energy conservation checks (`< 0.06%` CFD mass imbalance, `4e-12 %` 2D CHT energy balance) and multi-grid convergence (`coarse` $\to$ `medium`).
> - **Physical Validation:** Direct comparison against NASA/JPL TR 32-654 (`45-15°` conical nozzle wall pressures), NASA/JPL TR 32-415 (heat transfer), NASA/TM-2005-213566 (GRCop-84 properties), and Cantera GRI-Mech 3.0.

See [`reports/FINAL_AUDIT_REPORT.md`](reports/FINAL_AUDIT_REPORT.md) for the complete 12-milestone audit matrix and measured results.

---

## 2. Directory Layout

- `thermochemistry/`: SI-unit NASA CEA wrapper (`cea_runner.py`), O/F sweeps, and tests.
- `reduced_order_models/`: 0D/quasi-1D combustion chamber model, $C^1$ Rao parabolic bell geometry, quasi-1D nozzle solver with internal normal-shock capturing, and unified pipeline (`integrated.py`).
- `cfd/`: OpenFOAM v2606 2D axisymmetric `rhoCentralFoam` cases (`jpl_45_15` Euler & $k\text{-}\omega$ SST RANS, `rao_bell` Euler) and `reacting_study/` (`cantera_kinetics.py` + 2D `reactingFoam` coaxial flame feasibility).
- `thermal/`: Bartz convective heat transfer + coupled GRCop-84 liner wall model (`heat_transfer.py`) and 2D FVM solid-wall CHT solver (`cht_wall_2d.py`).
- `structural/`: Axisymmetric Lamé + Timoshenko-Goodier thermo-elastic stress solver (`thermoelastic.py`).
- `scientific_ml/`: Latin Hypercube multiphysics dataset generator, degree-3 Ridge baseline, and pure-NumPy/SciPy L-BFGS-B MLP surrogate (`train_surrogate.py`).
- `optimization/`: Surrogate-screened + SLSQP physics-refined constrained engine optimizer (`design_study.py`).
- `scripts/`: End-to-end CLI runner (`run_engine_pipeline.py`).
- `reports/`: Milestone figures, JSON summaries, and `FINAL_AUDIT_REPORT.md`.

---

## 3. Quick Start

### Prerequisites
- Linux / WSL2 (Ubuntu 24.04 LTS)
- Conda environment: `rocketx` (Python 3.12 with `cantera`, `rocketcea`, `numpy`, `scipy`, `matplotlib`, `pandas`, `pytest`)
- OpenFOAM v2606 (for CFD cases in `cfd/`)

### Run End-to-End Engine Pipeline (CLI)
```bash
conda activate rocketx
PYTHONPATH=. python scripts/run_engine_pipeline.py --ox LOX --fuel CH4 --pc-bar 70 --mr 3.5 --eps 40
```

### Run Full Verification & Regression Suite (`43` Tests)
```bash
PYTHONPATH=. pytest -v
```

---

## 4. Research Identity & Attribution
- External solvers (`NASA CEA` via `rocketcea`, `Cantera`, `OpenFOAM v2606`) are integrated without modification and explicitly distinguished from project-developed solvers.
- Generated OpenFOAM time directories, `polyMesh/`, solver logs, and raw PDFs are excluded from version control via `.gitignore`.
