"""Extract OpenFOAM JPL 45-15 results, compute GCI, and compare against 1D & NASA data."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reduced_order_models.nozzle_1d.solver import solve_mach_from_area_ratio

INCH_TO_M = 0.0254
PSI_TO_PA = 6894.757293168
PT_PA = 250.2 * PSI_TO_PA
TT_K = 1500.0 / 1.8
GAMMA_CFD = 1.35
MW_AIR = 28.96
R_AIR = 8314.462618 / MW_AIR
R_TH_IN = 0.800
Z_TH_IN = 2.554
WEDGE_TO_FULL = 360.0 / 5.0  # 5-deg wedge -> 72x for full 360 deg

# Digitized NASA/JPL TR 32-654 Fig. 4 Test 351 (Pt=250.2 psia, Tt=1500 R)
JPL_FIG4_Z_IN = np.array([1.0, 1.5, 2.0, 2.55, 3.10, 3.60, 4.00, 4.60, 5.30, 6.00, 6.70])
JPL_FIG4_P_PT = np.array([1.00, 0.99, 0.96, 0.37, 0.19, 0.13, 0.095, 0.060, 0.038, 0.024, 0.017])

# Digitized NASA/JPL TR 32-654 Fig. 5 (45-15 deg nozzle, p / p_1D(gamma=1.40))
JPL_FIG5_CONV_AR = np.array([8.4, 7.0, 5.0, 3.0, 2.4, 1.8, 1.3, 1.01])
JPL_FIG5_CONV_RATIO = np.array([1.00, 1.00, 1.00, 1.01, 1.01, 1.02, 1.01, 0.83])
JPL_FIG5_DIV_AR = np.array([1.00, 1.02, 1.04, 1.15, 1.48, 1.80, 1.98, 2.15, 2.85, 3.60, 4.65, 5.60])
JPL_FIG5_DIV_RATIO = np.array([0.79, 0.56, 0.53, 0.64, 0.91, 1.09, 1.10, 1.11, 1.08, 1.04, 0.95, 0.96])


@dataclass
class CaseMetrics:
    name: str
    n_cells: int
    latest_time: str
    mdot_in_kg_s: float
    mdot_out_kg_s: float
    mass_imbalance_pct: float
    cd: float
    min_p_p1d: float
    max_p_p1d_div: float
    exit_p_pt: float


def _latest_time_dir(case_dir: Path) -> Path:
    times = []
    for p in case_dir.iterdir():
        if p.is_dir() and p.name not in ("0", "constant", "system", "postProcessing"):
            try:
                val = float(p.name)
                if val > 0.0 and (p / "p").exists():
                    times.append((val, p))
            except ValueError:
                pass
    if not times:
        raise FileNotFoundError(f"No solved time directory found in {case_dir}")
    times.sort(key=lambda item: item[0])
    return times[-1][1]


def _parse_scalar_field(text: str) -> np.ndarray:
    m = re.search(r"internalField\s+nonuniform List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", text, re.S)
    return np.fromstring(m.group(2), sep=" ")


def _parse_wall_vectors(text: str) -> np.ndarray:
    m = re.search(
        r"wall\s*\{\s*type\s+calculated;\s*value\s+nonuniform List<vector>\s+(\d+)\s*\((.*?)\)\s*;",
        text,
        re.S,
    )
    vecs = re.findall(r"\(([^)]+)\)", m.group(2))
    return np.array([[float(v) for v in s.split()] for s in vecs])


def _read_last_mass_flow(dat_path: Path) -> float:
    lines = [ln.strip() for ln in dat_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return float(lines[-1].split()[1])


def extract_wall_profile(case_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, CaseMetrics]:
    """Return sorted (z_in, ar, p_pt, metrics) along the nozzle wall."""
    tdir = _latest_time_dir(case_dir)
    btext = (case_dir / "constant" / "polyMesh" / "boundary").read_text(encoding="utf-8")
    m_wall = re.search(r"wall\s*\{[^}]*nFaces\s+(\d+);\s*startFace\s+(\d+);", btext, re.S)
    n_faces, start_face = int(m_wall.group(1)), int(m_wall.group(2))

    otext = (case_dir / "constant" / "polyMesh" / "owner").read_text(encoding="utf-8")
    m_own = re.search(r"\n(\d+)\s*\((.*?)\)", otext, re.S)
    owners = np.fromstring(m_own.group(2), dtype=int, sep=" ")[start_face : start_face + n_faces]

    p_cells = _parse_scalar_field((tdir / "p").read_text(encoding="utf-8"))
    c_wall = _parse_wall_vectors((tdir / "C").read_text(encoding="utf-8"))

    z_in = c_wall[:, 0] / INCH_TO_M
    r_in = np.hypot(c_wall[:, 1], c_wall[:, 2]) / INCH_TO_M
    p_pt = p_cells[owners] / PT_PA

    order = np.argsort(z_in)
    z_in, r_in, p_pt = z_in[order], r_in[order], p_pt[order]
    ar = np.maximum(1.0, (r_in / R_TH_IN) ** 2)

    p1_140 = np.array(
        [
            (1.0 + 0.2 * solve_mach_from_area_ratio(float(a), 1.40, supersonic=bool(z > Z_TH_IN)) ** 2) ** (-3.5)
            for z, a in zip(z_in, ar)
        ]
    )
    ratio_140 = p_pt / p1_140
    div_mask = z_in > Z_TH_IN

    mdot_in = abs(_read_last_mass_flow(case_dir / "postProcessing" / "massFlowInlet" / "0" / "surfaceFieldValue.dat")) * WEDGE_TO_FULL
    mdot_out = abs(_read_last_mass_flow(case_dir / "postProcessing" / "massFlowOutlet" / "0" / "surfaceFieldValue.dat")) * WEDGE_TO_FULL

    a_th = math.pi * (R_TH_IN * INCH_TO_M) ** 2
    gamma_func = math.sqrt(GAMMA_CFD) * (2.0 / (GAMMA_CFD + 1.0)) ** ((GAMMA_CFD + 1.0) / (2.0 * (GAMMA_CFD - 1.0)))
    mdot_1d = PT_PA * a_th * gamma_func / math.sqrt(R_AIR * TT_K)

    metrics = CaseMetrics(
        name=case_dir.name,
        n_cells=len(p_cells),
        latest_time=tdir.name,
        mdot_in_kg_s=mdot_in,
        mdot_out_kg_s=mdot_out,
        mass_imbalance_pct=100.0 * abs(mdot_out - mdot_in) / mdot_in,
        cd=mdot_out / mdot_1d,
        min_p_p1d=float(np.min(ratio_140[div_mask])),
        max_p_p1d_div=float(np.max(ratio_140[div_mask])),
        exit_p_pt=float(p_pt[-1]),
    )
    return z_in, ar, p_pt, metrics


def roache_gci(f1_fine: float, f2_med: float, f3_coarse: float, r: float = 2.0) -> dict[str, float]:
    """Compute observed order of accuracy and GCI_fine (ASME V&V 20 standard)."""
    e32 = f3_coarse - f2_med
    e21 = f2_med - f1_fine
    if abs(e21) < 1e-15 or (e32 / e21) <= 0.0:
        return {"p_obs": float("nan"), "gci_fine_pct": 100.0 * 1.25 * abs(e21 / f1_fine) / (r**2 - 1.0)}
    p_obs = abs(math.log(abs(e32 / e21))) / math.log(r)
    p_eff = min(max(p_obs, 0.5), 3.0)
    gci_fine_pct = 100.0 * 1.25 * abs((f1_fine - f2_med) / f1_fine) / (r**p_eff - 1.0)
    return {"p_obs": p_obs, "gci_fine_pct": gci_fine_pct}


def main() -> None:
    base = Path(__file__).resolve().parent
    profiles = []
    for d in (base / "coarse", base / "medium", base / "fine", base / "rans_medium"):
        if d.exists():
            try:
                profiles.append(extract_wall_profile(d))
            except FileNotFoundError:
                pass
    if not profiles:
        raise RuntimeError("No solved CFD cases found.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    # 1D theoretical curves using our Milestone 03 area-Mach solver
    z0, ar0, _, _ = profiles[0]
    p1d_135 = np.array(
        [
            (1.0 + 0.5 * (1.35 - 1.0) * solve_mach_from_area_ratio(float(a), 1.35, supersonic=bool(z > Z_TH_IN)) ** 2)
            ** (-1.35 / 0.35)
            for z, a in zip(z0, ar0)
        ]
    )

    ax1.plot(z0, p1d_135, "k--", lw=1.4, label="1D Isentropic (γ = 1.35)")
    ax1.scatter(JPL_FIG4_Z_IN, JPL_FIG4_P_PT, c="crimson", marker="D", s=34, zorder=5, label="JPL TR 32-654 Exp (Test 351)")

    style_map = {
        "coarse": ("#1f77b4", ":", "2D Euler (coarse: 2,900)"),
        "medium": ("#2ca02c", "-.", "2D Euler (medium: 11,600)"),
        "fine": ("#111111", "--", "2D Euler (fine)"),
        "rans_medium": ("#ff7f0e", "-", "2D k-ω SST RANS (medium: 11,600)"),
    }
    for z, ar, p_pt, m in profiles:
        col, ls, label = style_map.get(m.name, ("#333333", "-", m.name))
        ax1.plot(z, p_pt, color=col, ls=ls, lw=1.9, label=label)
        p1_ref = np.array(
            [
                (1.0 + 0.2 * solve_mach_from_area_ratio(float(a), 1.40, supersonic=bool(zi > Z_TH_IN)) ** 2) ** (-3.5)
                for zi, a in zip(z, ar)
            ]
        )
        # Plot convergent (-A/At <= -1) and divergent (+A/At >= +1) separately so no chord bridges [-1, 1]
        conv_m = z <= Z_TH_IN
        div_m = z >= Z_TH_IN
        ratio_140 = p_pt / p1_ref
        ax2.plot(-ar[conv_m], ratio_140[conv_m], color=col, ls=ls, lw=1.9, label=label)
        ax2.plot(ar[div_m], ratio_140[div_m], color=col, ls=ls, lw=1.9)

    ax2.axhline(1.0, color="k", ls="--", lw=1.0, label="1D Theory (γ = 1.40)")
    ax2.scatter(-JPL_FIG5_CONV_AR, JPL_FIG5_CONV_RATIO, c="crimson", marker="o", s=34, zorder=5, label="JPL TR 32-654 Fig. 5 (45-15°)")
    ax2.scatter(JPL_FIG5_DIV_AR, JPL_FIG5_DIV_RATIO, c="crimson", marker="o", s=34, zorder=5)

    ax1.axvline(Z_TH_IN, color="gray", ls=":", lw=1.0)
    ax1.set_xlabel("Axial Distance z (in)")
    ax1.set_ylabel("Wall Static / Stagnation Pressure (p / Pt)")
    ax1.set_title("JPL 45-15° Nozzle: Wall Static Pressure")
    ax1.set_xlim(0.0, 7.3)
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.axvline(1.0, color="gray", ls=":", lw=1.0)
    ax2.axvline(-1.0, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("Signed Area Ratio (-A/At Conv | +A/At Div)")
    ax2.set_ylabel("Normalized Pressure (p / p_1D)")
    ax2.set_title("2D Throat Curvature Deviation vs. 1D Theory")
    ax2.set_xlim(-9.5, 6.5)
    ax2.set_ylim(0.45, 1.25)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_dir = Path(__file__).resolve().parents[3] / "reports" / "milestone-04"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "jpl_45_15_validation.png"
    fig.savefig(fig_path)

    summary = {"cases": [asdict(m) for _, _, _, m in profiles]}
    euler_by_name = {m.name: m for _, _, _, m in profiles if m.name in ("coarse", "medium", "fine")}
    if len(euler_by_name) == 3:
        m_c, m_m, m_f = euler_by_name["coarse"], euler_by_name["medium"], euler_by_name["fine"]
        summary["gci_cd"] = roache_gci(m_f.cd, m_m.cd, m_c.cd)
        summary["gci_min_p_p1d"] = roache_gci(m_f.min_p_p1d, m_m.min_p_p1d, m_c.min_p_p1d)

    (out_dir / "jpl_45_15_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved validation plot: {fig_path}")


if __name__ == "__main__":
    main()
