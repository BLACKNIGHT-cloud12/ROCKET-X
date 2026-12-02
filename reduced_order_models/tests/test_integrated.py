import math

from reduced_order_models.integrated import EngineConfig, run_engine_1d


def test_integrated_baseline_lox_ch4():
    res = run_engine_1d(EngineConfig())
    assert math.isclose(res.chamber.mdot_total_kg_s, res.flow.mdot_kg_s, rel_tol=0.002)
    assert math.isclose(res.flow.isp_s, res.cea.isp_vac_s, rel_tol=0.005)
    assert 240.0e3 < res.flow.thrust_n < 246.0e3


def test_integrated_interface_respects_chamber_inlet_mach():
    res = run_engine_1d(EngineConfig(contraction_ratio=3.5))
    # 1D nozzle inlet (contraction_ratio=3.5) must match chamber exit Mach
    assert math.isclose(res.flow.mach[0], res.chamber.mach_chamber, rel_tol=1e-6)
    assert math.isclose(res.flow.p_pa[0] / 1e5, res.chamber.p_static_chamber_bar, rel_tol=1e-6)
