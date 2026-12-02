import math

import numpy as np
import pytest

from reduced_order_models.integrated import EngineConfig, run_engine_1d
from thermal import compute_bartz_wall_thermal, solve_solid_wall_2d
from thermal.heat_transfer import grcop84_conductivity


def test_2d_solid_wall_matches_analytical_hollow_cylinder():
    """Verify 2D finite-volume solid conduction against exact logarithmic cylinder profile."""
    length = 0.20
    ri, ro = 0.075, 0.080
    k = 315.0
    hg, tg = 20000.0, 3200.0
    hc, tc = 45000.0, 200.0

    sol = solve_solid_wall_2d(length, ri, ro, k, hg, tg, hc, tc, nx=30, nr=40)

    # Analytical 1D radial heat transfer per unit axial length: Q' = 2*pi*(Tg-Tc) / R_total
    r_tot = 1.0 / (ri * hg) + math.log(ro / ri) / k + 1.0 / (ro * hc)
    q_prime_exact = 2.0 * math.pi * (tg - tc) / r_tot
    q_total_exact = q_prime_exact * length

    t_wh_exact = tg - q_prime_exact / (2.0 * math.pi * ri * hg)
    t_analytical = t_wh_exact - (q_prime_exact / (2.0 * math.pi * k)) * np.log(sol.r_m / ri)

    assert sol.energy_imbalance_pct < 1.0e-7
    assert math.isclose(sol.q_gas_w, q_total_exact, rel_tol=1.0e-3)
    assert np.allclose(sol.t_field_k[15, :], t_analytical, rtol=1.0e-3)


def test_bartz_wall_thermal_physics_and_pressure_scaling():
    eng_70 = run_engine_1d(EngineConfig(pc_bar=70.0))
    eng_35 = run_engine_1d(EngineConfig(pc_bar=35.0))

    th_70 = compute_bartz_wall_thermal(eng_70)
    th_35 = compute_bartz_wall_thermal(eng_35)

    # Peak heat flux sits right near the throat (x = 0)
    i_peak = int(np.argmax(th_70.q_flux_w_m2))
    assert abs(th_70.x_m[i_peak]) < 0.03

    # Exact radial wall energy conservation: q_in * r_in == k * (Twh - Twc) / ln(ro/ri) == hc * r_out * (Twc - Tc)
    k_w = grcop84_conductivity(0.5 * (th_70.t_wall_hot_k + th_70.t_wall_cold_k))
    q_cond = k_w * (th_70.t_wall_hot_k - th_70.t_wall_cold_k) / (th_70.r_inner_m * np.log(th_70.r_outer_m / th_70.r_inner_m))
    q_cool = (th_70.r_outer_m / th_70.r_inner_m) * 90000.0 * (th_70.t_wall_cold_k - 150.0)
    assert np.allclose(th_70.q_flux_w_m2, q_cond, rtol=1e-9)
    assert np.allclose(th_70.q_flux_w_m2, q_cool, rtol=1e-9)
    assert th_70.peak_t_wall_hot_k < 973.0  # Safely below GRCop-84 700 C thermal limit

    # Doubling chamber pressure roughly scales heat flux by ~2^0.8 = 1.74 (slightly modified by sigma)
    ratio = th_70.peak_q_mw_m2 / th_35.peak_q_mw_m2
    assert 1.55 < ratio < 1.90
    assert th_70.peak_t_wall_hot_k > th_70.t_wall_hot_k[-1]


def test_invalid_thermal_inputs_raise():
    eng = run_engine_1d(EngineConfig())
    with pytest.raises(ValueError):
        compute_bartz_wall_thermal(eng, wall_thickness_m=0.0)
    with pytest.raises(ValueError):
        solve_solid_wall_2d(0.1, 0.08, 0.07, 300.0, 1000.0, 3000.0, 1000.0, 300.0)
