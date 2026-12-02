import csv
import json
import math

import pytest

from thermochemistry.cea_runner import run_cea, save_results, sweep_mixture_ratio

R_UNIVERSAL = 8314.462618  # J / (kmol * K)


def analytical_cstar(tc_k: float, mw_g_mol: float, gamma: float) -> float:
    """Ideal 1D calorically-perfect characteristic velocity c* = sqrt(R * Tc) / Gamma(gamma)."""
    r_specific = R_UNIVERSAL / mw_g_mol  # J / (kg * K), numerically identical for g/mol -> kg/kmol
    vandenkerckhove = math.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
    return math.sqrt(r_specific * tc_k) / vandenkerckhove


def test_lox_ch4_baseline_si_units():
    res = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)

    # Sanity bounds ensure SI units (K, m/s, bar) rather than Rankine / ft/s / psia
    assert 3300.0 < res.tc_k < 3800.0
    assert 1700.0 < res.cstar_m_s < 2000.0
    assert 340.0 < res.isp_vac_s < 400.0
    assert 1.10 < res.gamma_chamber < 1.30
    assert res.tc_k > res.t_throat_k > res.t_exit_k
    assert res.mach_exit > 3.0
    assert math.isclose(res.pe_bar, res.pc_bar / res.pc_over_pe, rel_tol=1e-12)


def test_cstar_matches_vandenkerckhove_theory():
    """Verify CEA c* agrees with analytical 1D gas dynamics.

    Note: CEA's chamber gamma is always the equilibrium isentropic exponent
    (includes dissociation energy), whereas throat gamma in 'chamber' frozen
    mode reflects the frozen Cp/Cv ratio.
    """
    res_shift = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0, frozen_mode="shifting")
    cstar_eq = analytical_cstar(res_shift.tc_k, res_shift.mw_chamber_g_mol, res_shift.gamma_chamber)
    assert math.isclose(res_shift.cstar_m_s, cstar_eq, rel_tol=0.005)

    res_frozen = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0, frozen_mode="chamber")
    cstar_fr = analytical_cstar(res_frozen.tc_k, res_frozen.mw_throat_g_mol, res_frozen.gamma_throat)
    assert math.isclose(res_frozen.cstar_m_s, cstar_fr, rel_tol=0.005)


def test_equilibrium_vs_frozen_physics_ordering():
    shifting = run_cea(frozen_mode="shifting")
    frozen_t = run_cea(frozen_mode="throat")
    frozen_c = run_cea(frozen_mode="chamber")

    # Recombination releases energy during expansion -> shifting Isp > throat-frozen > chamber-frozen
    assert shifting.isp_vac_s > frozen_t.isp_vac_s > frozen_c.isp_vac_s

    # Frozen composition preserves molecular weight downstream of the freeze point
    assert math.isclose(frozen_c.mw_throat_g_mol, frozen_c.mw_chamber_g_mol, rel_tol=1e-9)
    assert math.isclose(frozen_c.mw_exit_g_mol, frozen_c.mw_chamber_g_mol, rel_tol=1e-9)
    assert math.isclose(frozen_t.mw_exit_g_mol, frozen_t.mw_throat_g_mol, rel_tol=1e-9)

    # Shifting equilibrium recombines radicals into heavier molecules -> Mw increases down nozzle
    assert shifting.mw_exit_g_mol > shifting.mw_throat_g_mol > shifting.mw_chamber_g_mol


def test_propellant_ranking_lox_lh2_vs_ch4_vs_rp1():
    lh2 = run_cea(ox="LOX", fuel="LH2", pc_bar=70.0, mr=6.0, eps=40.0)
    ch4 = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    rp1 = run_cea(ox="LOX", fuel="RP-1", pc_bar=70.0, mr=2.7, eps=40.0)

    assert lh2.isp_vac_s > ch4.isp_vac_s > rp1.isp_vac_s
    assert lh2.mw_chamber_g_mol < ch4.mw_chamber_g_mol < rp1.mw_chamber_g_mol


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pc_bar": 0.0},
        {"pc_bar": -10.0},
        {"mr": 0.0},
        {"mr": -1.5},
        {"eps": 0.8},
        {"frozen_mode": "invalid"},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        run_cea(**kwargs)


def test_sweep_and_save_json_csv(tmp_path):
    results = sweep_mixture_ratio([2.5, 3.5, 4.5], ox="LOX", fuel="CH4", pc_bar=70.0, eps=40.0)
    assert len(results) == 3

    json_path = save_results(results, tmp_path / "sweep.json")
    csv_path = save_results(results, tmp_path / "sweep.csv")

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 3
    assert loaded_json[1]["mr"] == 3.5

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert float(rows[1]["tc_k"]) == pytest.approx(results[1].tc_k, rel=1e-9)
