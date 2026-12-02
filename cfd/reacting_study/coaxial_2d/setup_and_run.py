"""Milestone 05 scoped reacting-flow feasibility case: 2D axisymmetric CH4/O2 coaxial flame."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

TUTORIAL_CONST = Path(
    "/usr/lib/openfoam/openfoam2606/tutorials/combustion/reactingFoam/laminar/counterFlowFlame2D/constant"
)


def build_case(case_dir: Path, end_time: float = 0.008, nprocs: int = 4) -> None:
    """Create a 1,500-cell 2D axisymmetric wedge coaxial CH4/O2 reactingFoam case."""
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    # Copy verified JANAF thermo & 1-step CH4 mechanism from OpenFOAM 2606 tutorial
    for fname in ("reactions", "thermo.compressibleGas"):
        shutil.copy2(TUTORIAL_CONST / fname, case_dir / "constant" / fname)

    half_w = math.radians(2.5)
    cw, sw = math.cos(half_w), math.sin(half_w)
    r_vals = [0.0, 0.004, 0.010, 0.020]
    x_vals = [0.0, 0.120]

    verts = []
    for x in x_vals:
        verts.append(f"    ({x} 0 0)")
    for r in r_vals[1:]:
        for x in x_vals:
            verts.append(f"    ({x} {r*cw:.12g} {-r*sw:.12g})")
    for r in r_vals[1:]:
        for x in x_vals:
            verts.append(f"    ({x} {r*cw:.12g} {r*sw:.12g})")

    # Vertex layout:
    # axis: 0(x=0), 1(x=L)
    # -z:   2(r1,0), 3(r1,L), 4(r2,0), 5(r2,L), 6(r3,0), 7(r3,L)
    # +z:   8(r1,0), 9(r1,L), 10(r2,0), 11(r2,L), 12(r3,0), 13(r3,L)
    (case_dir / "system" / "blockMeshDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
mergeType points;
scale 1;

vertices
(
{chr(10).join(verts)}
);

blocks
(
    hex (0 1 3 2 0 1 9 8)    (60 6 1) simpleGrading (1 1 1)
    hex (2 3 5 4 8 9 11 10)  (60 9 1) simpleGrading (1 1 1)
    hex (4 5 7 6 10 11 13 12) (60 10 1) simpleGrading (1 1 1)
);

edges ( );

boundary
(
    fuelInlet
    {{
        type patch;
        faces ( (0 2 8 0) );
    }}
    oxInlet
    {{
        type patch;
        faces ( (2 4 10 8) );
    }}
    inletWall
    {{
        type wall;
        faces ( (4 6 12 10) );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (1 3 9 1)
            (3 5 11 9)
            (5 7 13 11)
        );
    }}
    wall
    {{
        type wall;
        faces ( (6 12 13 7) );
    }}
    wedge1
    {{
        type wedge;
        faces
        (
            (0 2 3 1)
            (2 4 5 3)
            (4 6 7 5)
        );
    }}
    wedge2
    {{
        type wedge;
        faces
        (
            (0 1 9 8)
            (8 9 11 10)
            (10 11 13 12)
        );
    }}
);
mergePatchPairs ( );
""",
        encoding="utf-8",
    )

    def write_scalar(name: str, dims: str, internal: str, fuel_v: str, ox_v: str, out_bc: str = "zeroGradient") -> None:
        (case_dir / "0" / name).write_text(
            f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      {name};
}}
dimensions      {dims};
internalField   uniform {internal};
boundaryField
{{
    fuelInlet {{ type fixedValue; value uniform {fuel_v}; }}
    oxInlet   {{ type fixedValue; value uniform {ox_v}; }}
    inletWall {{ type zeroGradient; }}
    outlet    {{ type {out_bc}; }}
    wall      {{ type zeroGradient; }}
    wedge1    {{ type wedge; }}
    wedge2    {{ type wedge; }}
}}
""",
            encoding="utf-8",
        )

    # 70 bar chamber, pre-heated reactants (600 K), hot ignition buffer (2200 K N2/CO2)
    (case_dir / "0" / "p").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 7e6;
boundaryField
{
    fuelInlet { type zeroGradient; }
    oxInlet   { type zeroGradient; }
    inletWall { type zeroGradient; }
    outlet    { type fixedValue; value uniform 7e6; }
    wall      { type zeroGradient; }
    wedge1    { type wedge; }
    wedge2    { type wedge; }
}
""",
        encoding="utf-8",
    )

    write_scalar("T", "[0 0 0 1 0 0 0]", "2200", "600", "600")
    write_scalar("CH4", "[0 0 0 0 0 0 0]", "0", "1", "0")
    write_scalar("O2", "[0 0 0 0 0 0 0]", "0", "0", "1")
    write_scalar("CO2", "[0 0 0 0 0 0 0]", "0", "0", "0")
    write_scalar("H2O", "[0 0 0 0 0 0 0]", "0", "0", "0")
    write_scalar("N2", "[0 0 0 0 0 0 0]", "1", "0", "0")
    write_scalar("Ydefault", "[0 0 0 0 0 0 0]", "0", "0", "0")
    write_scalar("alphat", "[1 -1 -1 0 0 0 0]", "0", "0", "0", out_bc="calculated;\n        value uniform 0")

    (case_dir / "0" / "U").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (20 0 0);
boundaryField
{
    fuelInlet { type fixedValue; value uniform (20 0 0); }
    oxInlet   { type fixedValue; value uniform (35 0 0); }
    inletWall { type slip; }
    outlet    { type inletOutlet; inletValue uniform (20 0 0); value uniform (20 0 0); }
    wall      { type slip; }
    wedge1    { type wedge; }
    wedge2    { type wedge; }
}
""",
        encoding="utf-8",
    )

    shutil.copy2(TUTORIAL_CONST / "thermophysicalProperties", case_dir / "constant" / "thermophysicalProperties")
    shutil.copy2(TUTORIAL_CONST / "combustionProperties", case_dir / "constant" / "combustionProperties")
    shutil.copy2(TUTORIAL_CONST / "chemistryProperties", case_dir / "constant" / "chemistryProperties")
    (case_dir / "constant" / "turbulenceProperties").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}
simulationType  laminar;
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "controlDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}
application     reactingFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1e-6;
writeControl    adjustable;
writeInterval   {end_time / 2.0:.6g};
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
adjustTimeStep  yes;
maxCo           0.5;
maxDeltaT       5e-5;
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "fvSchemes").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
ddtSchemes          { default Euler; }
gradSchemes         { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss limitedLinearV 1;
    div(phi,Yi_h)   Gauss limitedLinear 1;
    div(phi,K)      Gauss limitedLinear 1;
    div(phid,p)     Gauss limitedLinear 1;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes    { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes       { default corrected; }
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "fvSolution").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    "rho.*" { solver diagonal; }
    p { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0.05; }
    pFinal { $p; relTol 0.0; }
    "(U|h)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.1; }
    "(U|h)Final" { $U; relTol 0; }
    Yi { $hFinal; }
}
PIMPLE
{
    momentumPredictor no;
    nOuterCorrectors  1;
    nCorrectors       2;
    nNonOrthogonalCorrectors 0;
}
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "decomposeParDict").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}
numberOfSubdomains {nprocs};
method          scotch;
""",
        encoding="utf-8",
    )


def summarize_case(case_dir: Path) -> dict[str, float]:
    times = sorted(
        (float(p.name), p)
        for p in case_dir.iterdir()
        if p.is_dir() and p.name not in ("0", "constant", "system", "postProcessing")
        and re.match(r"^[0-9.eE+-]+$", p.name)
    )
    tdir = times[-1][1]

    def read_field(name: str) -> np.ndarray:
        txt = (tdir / name).read_text(encoding="utf-8")
        m = re.search(r"internalField\s+nonuniform List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", txt, re.S)
        return np.fromstring(m.group(2), sep=" ")

    temp = read_field("T")
    y_sum = sum(read_field(sp) for sp in ("CH4", "O2", "CO2", "H2O", "N2"))
    return {
        "latest_time_s": float(tdir.name),
        "n_cells": int(len(temp)),
        "t_min_k": float(np.min(temp)),
        "t_max_k": float(np.max(temp)),
        "y_sum_min": float(np.min(y_sum)),
        "y_sum_max": float(np.max(y_sum)),
        "max_co2_mass_frac": float(np.max(read_field("CO2"))),
        "max_h2o_mass_frac": float(np.max(read_field("H2O"))),
    }


def main() -> None:
    case_dir = Path(__file__).resolve().parent / "case"
    build_case(case_dir, end_time=0.008, nprocs=4)
    cmd = (
        f"source /usr/lib/openfoam/openfoam2606/etc/bashrc && "
        f"blockMesh -case {case_dir} >/dev/null && "
        f"decomposePar -case {case_dir} -force >/dev/null && "
        f"mpirun -np 4 reactingFoam -case {case_dir} -parallel > {case_dir}/log.reactingFoam 2>&1 && "
        f"reconstructPar -case {case_dir} -latestTime >/dev/null"
    )
    subprocess.run(["bash", "-c", cmd], check=True)
    stats = summarize_case(case_dir)
    print(stats)


if __name__ == "__main__":
    main()
