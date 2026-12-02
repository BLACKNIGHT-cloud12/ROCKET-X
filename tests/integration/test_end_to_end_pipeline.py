import json
import subprocess
import sys
from pathlib import Path


def test_cli_end_to_end_lox_ch4_and_lh2(tmp_path):
    out_json = tmp_path / "run_summary.json"
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_engine_pipeline.py"

    proc = subprocess.run(
        [sys.executable, str(script), "--ox", "LOX", "--fuel", "CH4", "--pc-bar", "70", "--mr", "3.5", "--eps", "40", "--out", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(script.parents[1]), "PATH": "/usr/bin:/bin"},
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert 365.0 < data["nozzle_1d"]["isp_s"] < 370.0
    assert 240.0 < data["nozzle_1d"]["thrust_kn"] < 246.0
    assert data["thermal"]["peak_t_wall_hot_k"] < 973.0
    assert data["structural"]["min_jacket_safety_factor"] > 3.5

    # Also verify LOX/LH2 works end-to-end cleanly
    proc_h2 = subprocess.run(
        [sys.executable, str(script), "--ox", "LOX", "--fuel", "LH2", "--pc-bar", "100", "--mr", "6.0", "--eps", "40"],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(script.parents[1]), "PATH": "/usr/bin:/bin"},
    )
    data_h2 = json.loads(proc_h2.stdout)
    assert data_h2["nozzle_1d"]["isp_s"] > 440.0
