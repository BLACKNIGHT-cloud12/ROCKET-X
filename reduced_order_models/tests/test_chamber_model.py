import math

import pytest
from rocketcea.cea_obj_w_units import CEA_Obj

from reduced_order_models.chamber.chamber_model import cross_check_cantera_gas, solve_chamber
from thermochemistry.cea_runner import run_cea


def test_full_scale_lox_ch4_chamber_conservation():
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    ch = solve_chamber(cea, throat_diameter_m=0.150, contraction_ratio=3.5, l_star_m=1.0)

    # Mass conservation & mixture ratio split
    assert math.isclose(ch.mdot_ox_kg_s + ch.mdot_fuel_kg_s, ch.mdot_total_kg_s, rel_tol=1e-12)
    assert math.isclose(ch.mdot_ox_kg_s / ch.mdot_fuel_kg_s, 3.5, rel_tol=1e-12)

    # Full-scale 150 mm throat at 70 bar should pass ~65-70 kg/s
    assert 60.0 < ch.mdot_total_kg_s < 75.0
    assert 0.15 < ch.mach_chamber < 0.20
    assert 1e-3 < ch.residence_time_s < 1e-2

    # 1D continuity (rho * Ac * uc) matches choked mdot within ~0.2% (equilibrium vs fixed gamma_c)
    mdot_continuity = ch.rho_chamber_kg_m3 * ch.chamber_area_m2 * ch.velocity_chamber_m_s
    assert math.isclose(mdot_continuity, ch.mdot_total_kg_s, rel_tol=0.005)


def test_chamber_matches_cea_finite_area_combustor():
    """Compare our 1D chamber momentum balance against NASA CEA fac_CR output."""
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    ch = solve_chamber(cea, throat_diameter_m=0.150, contraction_ratio=3.5, l_star_m=1.0)

    raw_cea = CEA_Obj(oxName="LOX", fuelName="CH4", pressure_units="bar")
    cea_mc = float(raw_cea.get_Chamber_MachNumber(Pc=70.0, MR=3.5, fac_CR=3.5))
    cea_pinj_over_pcomb = float(raw_cea.get_Pinj_over_Pcomb(Pc=70.0, MR=3.5, fac_CR=3.5))

    our_pinj_over_pstatic = ch.p_injector_bar / ch.p_static_chamber_bar
    assert math.isclose(ch.mach_chamber, cea_mc, rel_tol=0.005)
    assert math.isclose(our_pinj_over_pstatic, cea_pinj_over_pcomb, rel_tol=0.002)


def test_limiting_cases_and_cstar_efficiency():
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)

    # Infinite-contraction-ratio limit: Mc -> 0, P_static -> P0, P_inj -> P0
    ch_inf = solve_chamber(cea, contraction_ratio=1000.0)
    assert ch_inf.mach_chamber < 1e-3
    assert math.isclose(ch_inf.p_static_chamber_bar, ch_inf.p0_chamber_bar, rel_tol=1e-5)
    assert math.isclose(ch_inf.p_injector_bar, ch_inf.p0_chamber_bar, rel_tol=1e-5)

    # Lower c* efficiency requires higher propellant mass flow for the same Pc and At
    ch_ideal = solve_chamber(cea, eta_cstar=1.0)
    ch_real = solve_chamber(cea, eta_cstar=0.96)
    assert math.isclose(ch_real.mdot_total_kg_s * 0.96, ch_ideal.mdot_total_kg_s, rel_tol=1e-12)


def test_cantera_independent_equilibrium_cross_check():
    """Verify CEA gaseous GOX/GCH4 equilibrium against independent Cantera GRI-Mech 3.0."""
    cea_gas = run_cea(ox="GOX", fuel="GCH4", pc_bar=70.0, mr=3.5, eps=40.0)
    ct_res = cross_check_cantera_gas(pc_bar=70.0, mr=3.5, t_reactants_k=298.15)

    assert math.isclose(ct_res["tc_k"], cea_gas.tc_k, rel_tol=0.005)
    assert math.isclose(ct_res["mw_g_mol"], cea_gas.mw_chamber_g_mol, rel_tol=0.005)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"throat_diameter_m": 0.0},
        {"contraction_ratio": 0.9},
        {"l_star_m": -0.5},
        {"eta_cstar": 0.0},
        {"eta_cstar": 1.05},
    ],
)
def test_invalid_chamber_inputs_raise_value_error(kwargs):
    cea = run_cea()
    with pytest.raises(ValueError):
        solve_chamber(cea, **kwargs)
