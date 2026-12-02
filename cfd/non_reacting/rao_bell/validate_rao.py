"""Compare 2D axisymmetric Rao 80% bell OpenFOAM results against Milestone 03 1D solver."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reduced_order_models.nozzle_1d import build_rao_bell, solve_nozzle_1d
from thermochemistry.cea_runner import run_cea

BAR_TO_PA = 1.0e5
G0 = 9.80665
WEDGE_TO_FULL = 360.0 / 5.0


@dataclass
class RaoMetrics:
    name: str
    n_cells: int
    latest_time: str
    mdot_in_kg_s: float
    mdot_out_kg_s: float
    mass_imbalance_pct: float
    cd: float
    thrust_vac_kn: float
    isp_vac_s: float
    divergence_efficiency_lambda: float
    exit_mach_avg: float
    exit_p_avg_bar: float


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


def _parse_vector_field(text: str, marker: str = "internalField") -> np.ndarray:
    if marker == "internalField":
        pat = r"internalField\s+nonuniform List<vector>\s+(\d+)\s*\((.*?)\)\s*;"
    else:
        pat = rf"{marker}\s*\{{\s*type\s+calculated;\s*value\s+nonuniform List<vector>\s+(\d+)\s*\((.*?)\)\s*;"
    m = re.search(pat, text, re.S)
    vecs = re.findall(r"\(([^)]+)\)", m.group(2))
    return np.array([[float(v) for v in s.split()] for s in vecs])


def _read_patch_range(case_dir: Path, patch_name: str) -> tuple[int, int]:
    btext = (case_dir / "constant" / "polyMesh" / "boundary").read_text(encoding="utf-8")
    m = re.search(rf"{patch_name}\s*\{{[^}}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", btext, re.S)
    return int(m.group(1)), int(m.group(2))


def _read_owners(case_dir: Path) -> np.ndarray:
    otext = (case_dir / "constant" / "polyMesh" / "owner").read_text(encoding="utf-8")
    m = re.search(r"\n(\d+)\s*\((.*?)\)", otext, re.S)
    return np.fromstring(m.group(2), dtype=int, sep=" ")


def _read_points_and_faces(case_dir: Path) -> tuple[np.ndarray, list[list[int]]]:
    ptext = (case_dir / "constant" / "polyMesh" / "points").read_text(encoding="utf-8")
    mp = re.search(r"\n(\d+)\s*\((.*)\)", ptext, re.S)
    pts = np.array([[float(v) for v in s.split()] for s in re.findall(r"\(([^)]+)\)", mp.group(2))])

    ftext = (case_dir / "constant" / "polyMesh" / "faces").read_text(encoding="utf-8")
    mf = re.search(r"\n(\d+)\s*\((.*)\)", ftext, re.S)
    faces = [[int(idx) for idx in s.split()] for s in re.findall(r"\d+\(([^)]+)\)", mf.group(2))]
    return pts, faces


def _face_area_vectors(pts: np.ndarray, faces: list[list[int]]) -> np.ndarray:
    sf = np.zeros((len(faces), 3), dtype=float)
    for k, verts in enumerate(faces):
        p0 = pts[verts[0]]
        acc = np.zeros(3, dtype=float)
        for j in range(1, len(verts) - 1):
            acc += 0.5 * np.cross(pts[verts[j]] - p0, pts[verts[j + 1]] - p0)
        sf[k] = acc
    return sf


def _read_last_mass_flow(dat_path: Path) -> float:
    lines = [ln.strip() for ln in dat_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    return float(lines[-1].split()[1])


def extract_rao_case(case_dir: Path, sol_1d) -> tuple[dict[str, np.ndarray], RaoMetrics]:
    """Extract wall, centerline, and outlet thrust metrics from a solved Rao bell case."""
    tdir = _latest_time_dir(case_dir)
    owners = _read_owners(case_dir)

    p_cells = _parse_scalar_field((tdir / "p").read_text(encoding="utf-8"))
    t_cells = _parse_scalar_field((tdir / "T").read_text(encoding="utf-8"))
    rho_cells = _parse_scalar_field((tdir / "rho").read_text(encoding="utf-8"))
    u_cells = _parse_vector_field((tdir / "U").read_text(encoding="utf-8"))

    r_spec = 8314.462618 / sol_1d.mw_g_mol
    a_cells = np.sqrt(sol_1d.gamma * r_spec * t_cells)
    mach_cells = np.linalg.norm(u_cells, axis=1) / a_cells

    # Wall distribution
    n_wall, start_wall = _read_patch_range(case_dir, "wall")
    wall_owners = owners[start_wall : start_wall + n_wall]
    c_wall = _parse_vector_field((tdir / "C").read_text(encoding="utf-8"), marker="wall")
    x_wall = c_wall[:, 0]
    order_w = np.argsort(x_wall)
    x_wall = x_wall[order_w]
    p_wall = p_cells[wall_owners][order_w]
    mach_wall = mach_cells[wall_owners][order_w]

    # Axis cells (lowest radial row per axial station)
    c_all = _parse_vector_field((tdir / "C").read_text(encoding="utf-8"), marker="internalField")
    # Build face areas for outlet patch to integrate exact vacuum thrust
    n_out, start_out = _read_patch_range(case_dir, "outlet")
    out_owners = owners[start_out : start_out + n_out]
    pts, faces = _read_points_and_faces(case_dir)
    sf_out = _face_area_vectors(pts, faces[start_out : start_out + n_out])
    # Ensure outward-pointing normal (+x)
    if np.mean(sf_out[:, 0]) < 0.0:
        sf_out = -sf_out

    rho_out = rho_cells[out_owners]
    u_out = u_cells[out_owners]
    p_out = p_cells[out_owners]
    flux_out = rho_out * np.sum(u_out * sf_out, axis=1)
    thrust_wedge = float(np.sum(flux_out * u_out[:, 0] + p_out * sf_out[:, 0]))
    thrust_vac_n = thrust_wedge * WEDGE_TO_FULL

    mdot_in = abs(_read_last_mass_flow(case_dir / "postProcessing" / "massFlowInlet" / "0" / "surfaceFieldValue.dat")) * WEDGE_TO_FULL
    mdot_out = float(np.sum(flux_out) * WEDGE_TO_FULL)
    isp_vac = thrust_vac_n / (mdot_out * G0)

    area_out = np.linalg.norm(sf_out, axis=1)
    mach_out_avg = float(np.sum(mach_cells[out_owners] * area_out) / np.sum(area_out))
    p_out_avg = float(np.sum(p_out * area_out) / np.sum(area_out))

    # Extract centerline slice (first cell row near y = 0) by picking cells nearest axis in radial bins
    n_conv = int(round(len(x_wall)))  # total axial stations
    # Sort wall cells and sample axis cells matching each x_wall column
    r_all = np.hypot(c_all[:, 1], c_all[:, 2])
    axis_indices = []
    for xw in x_wall:
        # Closest axial cell column; pick minimum radius
        dx = np.abs(c_all[:, 0] - xw)
        col_mask = dx < np.partition(dx, min(10, len(dx) - 1))[min(10, len(dx) - 1)] * 2.5
        cand = np.where(col_mask)[0]
        axis_indices.append(int(cand[np.argmin(r_all[cand])]))
    axis_indices = np.array(axis_indices)

    metrics = RaoMetrics(
        name=case_dir.name,
        n_cells=len(p_cells),
        latest_time=tdir.name,
        mdot_in_kg_s=mdot_in,
        mdot_out_kg_s=mdot_out,
        mass_imbalance_pct=100.0 * abs(mdot_out - mdot_in) / mdot_in,
        cd=mdot_out / sol_1d.mdot_kg_s,
        thrust_vac_kn=thrust_vac_n / 1000.0,
        isp_vac_s=isp_vac,
        divergence_efficiency_lambda=thrust_vac_n / sol_1d.thrust_n,
        exit_mach_avg=mach_out_avg,
        exit_p_avg_bar=p_out_avg / BAR_TO_PA,
    )
    arrays = {
        "x_wall": x_wall,
        "p_wall": p_wall,
        "mach_wall": mach_wall,
        "x_axis": c_all[axis_indices, 0],
        "p_axis": p_cells[axis_indices],
        "mach_axis": mach_cells[axis_indices],
    }
    return arrays, metrics


def main() -> None:
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    nozzle = build_rao_bell(
        throat_diameter_m=0.150,
        contraction_ratio=3.5,
        expansion_ratio=40.0,
        bell_fraction=0.80,
        theta_n_deg=33.0,
        theta_e_deg=7.5,
    )
    sol_1d = solve_nozzle_1d(
        nozzle,
        p0_pa=cea.pc_bar * BAR_TO_PA,
        t0_k=cea.tc_k,
        gamma=cea.gamma_chamber,
        mw_g_mol=cea.mw_chamber_g_mol,
        p_ambient_pa=0.0,
    )

    base = Path(__file__).resolve().parent
    results = []
    for d in (base / "coarse", base / "medium"):
        if d.exists():
            try:
                results.append(extract_rao_case(d, sol_1d))
            except FileNotFoundError:
                pass
    if not results:
        raise RuntimeError("No solved Rao bell CFD cases found.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    ax1.plot(sol_1d.x_m, sol_1d.p_pa / (cea.pc_bar * BAR_TO_PA), "k--", lw=1.5, label="Milestone 03: 1D Solver")
    ax2.plot(sol_1d.x_m, sol_1d.mach, "k--", lw=1.5, label="Milestone 03: 1D Solver")

    colors = {"coarse": "#1f77b4", "medium": "#2ca02c"}
    for arr, m in results:
        col = colors.get(m.name, "#111111")
        ax1.plot(arr["x_wall"], arr["p_wall"] / (cea.pc_bar * BAR_TO_PA), color=col, lw=1.8, label=f"2D CFD Wall ({m.name}: {m.n_cells:,})")
        ax1.plot(arr["x_axis"], arr["p_axis"] / (cea.pc_bar * BAR_TO_PA), color=col, ls=":", lw=1.4, label=f"2D CFD Axis ({m.name})")
        ax2.plot(arr["x_wall"], arr["mach_wall"], color=col, lw=1.8, label=f"2D CFD Wall ({m.name})")
        ax2.plot(arr["x_axis"], arr["mach_axis"], color=col, ls=":", lw=1.4, label=f"2D CFD Axis ({m.name})")

    ax1.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax1.set_xlabel("Axial Position x (m) [Throat = 0]")
    ax1.set_ylabel("Static / Stagnation Pressure (p / P0)")
    ax1.set_title("Rao 80% Bell (LOX/CH4, ε=40): Pressure Profile")
    ax1.set_yscale("log")
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(fontsize=8)

    ax2.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("Axial Position x (m) [Throat = 0]")
    ax2.set_ylabel("Mach Number (M)")
    ax2.set_title("Rao 80% Bell: Wall vs. Centerline Mach (2D Effects)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out_dir = Path(__file__).resolve().parents[3] / "reports" / "milestone-06"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / "rao_bell_1d_vs_cfd.png"
    fig.savefig(fig_path)

    summary = {
        "model_1d": {
            "mdot_kg_s": sol_1d.mdot_kg_s,
            "thrust_vac_kn": sol_1d.thrust_n / 1000.0,
            "isp_vac_s": sol_1d.isp_s,
            "mach_exit": sol_1d.mach_exit,
            "p_exit_bar": sol_1d.p_exit_pa / BAR_TO_PA,
        },
        "cfd_cases": [asdict(m) for _, m in results],
    }
    (out_dir / "rao_bell_1d_vs_cfd.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved comparison plot: {fig_path}")


if __name__ == "__main__":
    main()
