import math

import numpy as np
import pytest

from reduced_order_models.integrated import EngineConfig, run_engine_1d
from structural import analyze_nozzle_structure, solve_thick_cylinder_thermoelastic
from thermal import compute_bartz_wall_thermal


def test_lame_pressure_boundary_conditions_and_thin_wall_limit():
    # Pure mechanical pressure, zero thermal gradient -> exact Lame check
    ri, ro = 0.075, 0.077
    pi, po = 7.0e6, 0.0
    res = solve_thick_cylinder_thermoelastic(ri, ro, pi, po, t_inner_k=300.0, t_outer_k=300.0)

    # Radial stress must match -pi at inner wall and -po at outer wall
    assert math.isclose(res.sigma_r_pa[0], -pi, rel_tol=1e-12)
    assert math.isclose(res.sigma_r_pa[-1], -po, abs_tol=1e-6)

    # Thin-wall hoop approximation p*r/t = 7e6 * 0.076 / 0.002 = 266 MPa
    thin_wall_hoop = pi * 0.5 * (ri + ro) / (ro - ri)
    assert math.isclose(np.mean(res.sigma_theta_pa), thin_wall_hoop, rel_tol=0.02)


def test_thermal_stress_boundary_and_equilibrium_checks():
    # Pure thermal gradient, zero pressure -> zero radial traction on both boundaries, zero net axial force
    res = solve_thick_cylinder_thermoelastic(
        0.075, 0.0765, p_inner_pa=0.0, p_outer_pa=0.0, t_inner_k=900.0, t_outer_k=700.0, n_radial=101
    )
    assert math.isclose(res.sigma_r_pa[0], 0.0, abs_tol=1.0)
    assert math.isclose(res.sigma_r_pa[-1], 0.0, abs_tol=1.0)

    # Axial thermal force integral(sigma_z * 2*pi*r dr) must equal 0
    axial_force = np.trapezoid(res.sigma_z_pa * 2.0 * math.pi * res.r_m, res.r_m)
    assert abs(axial_force) < 10.0  # N (compared to > 10^5 N*m/m scale)

    # Hot inner wall must be in compression (sigma_theta < 0), cold outer wall in tension (sigma_theta > 0)
    assert res.sigma_theta_pa[0] < -100.0e6
    assert res.sigma_theta_pa[-1] > 100.0e6

    # Uniform temperature change produces zero thermal stress
    res_unif = solve_thick_cylinder_thermoelastic(
        0.075, 0.0765, p_inner_pa=0.0, p_outer_pa=0.0, t_inner_k=800.0, t_outer_k=800.0
    )
    assert res_unif.max_vm_mpa < 1e-10


def test_coupled_nozzle_structural_profile():
    eng = run_engine_1d(EngineConfig())
    th = compute_bartz_wall_thermal(eng)
    st = analyze_nozzle_structure(eng, th)

    # Peak liner thermal stress occurs near the throat (x = 0) where delta-T peaks
    assert abs(st.x_m[int(np.argmax(st.liner_thermal_vm_mpa))]) < 0.03
    # Peak jacket pressure stress occurs at chamber inlet where static pressure is highest
    assert st.x_m[int(np.argmax(st.jacket_pressure_vm_mpa))] < -0.05
    assert st.min_jacket_safety_factor > 2.0


def test_invalid_structural_inputs_raise():
    with pytest.raises(ValueError):
        solve_thick_cylinder_thermoelastic(0.08, 0.07, 1e6, 0.0, 500.0, 300.0)
