import math

import numpy as np
import pytest

from reduced_order_models.chamber.chamber_model import solve_chamber
from reduced_order_models.nozzle_1d.geometry import build_rao_bell
from reduced_order_models.nozzle_1d.solver import (
    area_mach_ratio,
    normal_shock_ratios,
    solve_nozzle_1d,
)
from thermochemistry.cea_runner import run_cea


def test_rao_bell_geometry_smoothness_and_constraints():
    nozzle = build_rao_bell(
        throat_diameter_m=0.150,
        contraction_ratio=3.5,
        expansion_ratio=40.0,
        bell_fraction=0.80,
        theta_n_deg=33.0,
        theta_e_deg=7.5,
    )

    rt = 0.075
    re = rt * math.sqrt(40.0)
    expected_len = 0.80 * (re - rt) / math.tan(math.radians(15.0))

    assert math.isclose(nozzle.x_m[nozzle.throat_index], 0.0, abs_tol=1e-12)
    assert math.isclose(nozzle.r_m[nozzle.throat_index], rt, rel_tol=1e-12)
    assert math.isclose(nozzle.area_ratio[nozzle.throat_index], 1.0, rel_tol=1e-12)
    assert math.isclose(nozzle.area_ratio[-1], 40.0, rel_tol=1e-12)
    assert math.isclose(nozzle.diverging_length_m, expected_len, rel_tol=1e-12)

    # Strictly monotonic axial coordinates and radii on each side of the throat
    assert np.all(np.diff(nozzle.x_m) > 0.0)
    assert np.all(np.diff(nozzle.r_m[: nozzle.throat_index + 1]) < 0.0)
    assert np.all(np.diff(nozzle.r_m[nozzle.throat_index :]) > 0.0)

    # Exit slope matches theta_e_deg
    exit_slope = (nozzle.r_m[-1] - nozzle.r_m[-2]) / (nozzle.x_m[-1] - nozzle.x_m[-2])
    assert math.isclose(math.degrees(math.atan(exit_slope)), 7.5, abs_tol=0.15)


def test_1d_isentropic_conservation_and_analytical_accuracy():
    nozzle = build_rao_bell(expansion_ratio=40.0)
    sol = solve_nozzle_1d(
        nozzle,
        p0_pa=70.0e5,
        t0_k=3558.61,
        gamma=1.1298,
        mw_g_mol=21.938,
        p_ambient_pa=0.0,
    )

    assert sol.regime == "underexpanded"
    assert not sol.shock_present
    assert math.isclose(area_mach_ratio(sol.mach_exit, 1.1298), 40.0, rel_tol=1e-9)

    # Exact mass conservation rho * A * v = mdot at every axial grid point
    mdot_profile = sol.rho_kg_m3 * nozzle.area_m2 * sol.v_m_s
    assert np.allclose(mdot_profile, sol.mdot_kg_s, rtol=1e-10)

    # Exact stagnation enthalpy (T0 = const) at every axial grid point
    t0_profile = sol.t_k * (1.0 + 0.5 * (sol.gamma - 1.0) * sol.mach**2)
    assert np.allclose(t0_profile, sol.t0_k, rtol=1e-10)


def test_normal_shock_capturing_and_backpressure_regimes():
    nozzle = build_rao_bell(throat_diameter_m=0.150, expansion_ratio=40.0)
    p0_pa = 70.0e5
    gamma = 1.1298

    # 1. Design condition: Pa == Pe_design -> F = mdot * ve
    vac = solve_nozzle_1d(nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=0.0)
    design = solve_nozzle_1d(
        nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=vac.p_exit_pa
    )
    assert design.regime == "design"
    assert math.isclose(design.thrust_n, design.mdot_kg_s * design.v_exit_m_s, rel_tol=1e-9)

    # 2. Sea level (1.01325 bar): Pe/Pa < 0.4 triggers external overexpansion + separation warning
    sea = solve_nozzle_1d(nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=1.01325e5)
    assert sea.regime == "overexpanded_external"
    assert sea.separation_likely is True
    assert sea.thrust_n < design.thrust_n < vac.thrust_n

    # 3. High backpressure (15 bar): normal shock must stabilize inside nozzle and match Pa at exit
    shock = solve_nozzle_1d(nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=15.0e5)
    assert shock.regime == "overexpanded_internal_shock"
    assert shock.shock_present is True
    assert 1.0 < shock.shock_area_ratio < 40.0
    assert 0.0 < shock.shock_x_m < nozzle.diverging_length_m
    assert shock.mach_exit < 1.0
    assert math.isclose(shock.p_exit_pa, 15.0e5, rel_tol=1e-6)
    assert shock.p0_ratio_across_shock < 1.0
    # Mass and stagnation temperature are still conserved across the shock at every point
    assert np.allclose(shock.rho_kg_m3 * nozzle.area_m2 * shock.v_m_s, shock.mdot_kg_s, rtol=1e-10)
    assert math.isclose(shock.mdot_kg_s, vac.mdot_kg_s, rel_tol=1e-10)

    # 4. Very high backpressure (69.995 bar > P_e1=69.9912 bar): unchoked subsonic venturi
    sub = solve_nozzle_1d(nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=69.995e5)
    assert sub.regime == "unchoked_subsonic"
    assert np.all(sub.mach < 1.0)
    assert math.isclose(sub.p_exit_pa, 69.995e5, rel_tol=1e-8)

    # 5. Zero pressure differential limit: no flow
    noflow = solve_nozzle_1d(nozzle, p0_pa=p0_pa, t0_k=3558.61, gamma=gamma, mw_g_mol=21.938, p_ambient_pa=p0_pa)
    assert noflow.regime == "no_flow"
    assert noflow.mdot_kg_s == 0.0
    assert noflow.thrust_n == 0.0


def test_1d_nozzle_agrees_with_cea_and_chamber_model():
    """Cross-check independent 1D solver against Milestone 01 CEA & Milestone 02 Chamber."""
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    chamber = solve_chamber(cea, throat_diameter_m=0.150, contraction_ratio=3.5, l_star_m=1.0)
    nozzle = build_rao_bell(throat_diameter_m=0.150, contraction_ratio=3.5, expansion_ratio=40.0)

    sol = solve_nozzle_1d(
        nozzle,
        p0_pa=cea.pc_bar * 1.0e5,
        t0_k=cea.tc_k,
        gamma=cea.gamma_chamber,
        mw_g_mol=cea.mw_chamber_g_mol,
        p_ambient_pa=0.0,
    )

    assert math.isclose(sol.isp_s, cea.isp_vac_s, rel_tol=0.005)
    assert math.isclose(sol.mach_exit, cea.mach_exit, rel_tol=0.005)
    assert math.isclose(sol.mdot_kg_s, chamber.mdot_total_kg_s, rel_tol=0.002)


def test_normal_shock_sonic_limit():
    m2, p2_p1, p02_p01 = normal_shock_ratios(1.0, gamma=1.2)
    assert math.isclose(m2, 1.0, rel_tol=1e-12)
    assert math.isclose(p2_p1, 1.0, rel_tol=1e-12)
    assert math.isclose(p02_p01, 1.0, rel_tol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"p0_pa": 0.0},
        {"t0_k": -100.0},
        {"gamma": 1.0},
        {"p_ambient_pa": -1.0},
        {"p_ambient_pa": 80.0e5},
    ],
)
def test_invalid_solver_inputs_raise_value_error(kwargs):
    nozzle = build_rao_bell()
    defaults = dict(p0_pa=70.0e5, t0_k=3558.61, gamma=1.13, mw_g_mol=21.94, p_ambient_pa=0.0)
    defaults.update(kwargs)
    with pytest.raises(ValueError):
        solve_nozzle_1d(nozzle, **defaults)
