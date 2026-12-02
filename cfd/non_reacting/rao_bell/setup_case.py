"""Build an OpenFOAM 2D axisymmetric (wedge) case for the ROCKET-X Rao 80% bell nozzle.

Reuses Milestone 01 (NASA CEA LOX/CH4 gas properties) and Milestone 03
(C1 Rao bell contour + quasi-1D solver for smooth supersonic initialization).
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

from reduced_order_models.nozzle_1d import build_rao_bell, solve_nozzle_1d
from thermochemistry.cea_runner import run_cea

R_UNIVERSAL = 8314.462618  # J / (kmol * K)
BAR_TO_PA = 1.0e5


def _write_nonuniform_scalar(path: Path, obj: str, dims: str, values: np.ndarray, boundary_block: str) -> None:
    body = "\n".join(f"{v:.8g}" for v in values)
    path.write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      {obj};
}}

dimensions      {dims};
internalField   nonuniform List<scalar>
{len(values)}
(
{body}
)
;

boundaryField
{{
{boundary_block}
}}
""",
        encoding="utf-8",
    )


def _write_nonuniform_vector(path: Path, values: np.ndarray, boundary_block: str) -> None:
    body = "\n".join(f"({vx:.8g} 0 0)" for vx in values)
    path.write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}

dimensions      [0 1 -1 0 0 0 0];
internalField   nonuniform List<vector>
{len(values)}
(
{body}
)
;

boundaryField
{{
{boundary_block}
}}
""",
        encoding="utf-8",
    )


def write_case(case_dir: Path, scale: int = 1, end_time: float = 0.002, nprocs: int = 6) -> None:
    """Create blockMeshDict and OpenFOAM dictionaries for the LOX/CH4 Rao 80% bell."""
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    nozzle = build_rao_bell(
        throat_diameter_m=0.150,
        contraction_ratio=3.5,
        expansion_ratio=40.0,
        bell_fraction=0.80,
        theta_n_deg=33.0,
        theta_e_deg=7.5,
    )

    p0_pa = cea.pc_bar * BAR_TO_PA
    t0_k = cea.tc_k
    gamma = cea.gamma_chamber
    mw = cea.mw_chamber_g_mol
    r_spec = R_UNIVERSAL / mw
    cp = gamma * r_spec / (gamma - 1.0)

    i_th = nozzle.throat_index
    x_key = [float(nozzle.x_m[0]), float(nozzle.x_m[i_th]), float(nozzle.x_m[-1])]
    r_key = [float(nozzle.r_m[0]), float(nozzle.r_m[i_th]), float(nozzle.r_m[-1])]

    half_wedge = math.radians(2.5)
    c_w = math.cos(half_wedge)
    s_w = math.sin(half_wedge)

    verts = []
    for x in x_key:
        verts.append(f"    ({x:.14g} 0 0)")
    for x, r in zip(x_key, r_key):
        verts.append(f"    ({x:.14g} {r * c_w:.14g} {-r * s_w:.14g})")
    for x, r in zip(x_key, r_key):
        verts.append(f"    ({x:.14g} {r * c_w:.14g} {r * s_w:.14g})")

    def poly_pts(x_arr: np.ndarray, r_arr: np.ndarray, sign: float) -> str:
        return "\n".join(
            f"        ({x:.14g} {r * c_w:.14g} {sign * r * s_w:.14g})"
            for x, r in zip(x_arr, r_arr)
        )

    # Cluster axial cells gently toward the throat (x=0): 0.4x at throat on conv, 3.0x stretch toward exit
    nx_conv = 40 * scale
    nx_div = 120 * scale
    nr = 24 * scale

    x_conv, r_conv = nozzle.x_m[1:i_th], nozzle.r_m[1:i_th]
    x_div, r_div = nozzle.x_m[i_th + 1 : -1], nozzle.r_m[i_th + 1 : -1]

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
    hex (0 1 4 3 0 1 7 6) ({nx_conv} {nr} 1) simpleGrading (0.4 1 1)
    hex (1 2 5 4 1 2 8 7) ({nx_div} {nr} 1) simpleGrading (3.0 1 1)
);

edges
(
    polyLine 3 4
    (
{poly_pts(x_conv, r_conv, -1.0)}
    )
    polyLine 6 7
    (
{poly_pts(x_conv, r_conv, +1.0)}
    )
    polyLine 4 5
    (
{poly_pts(x_div, r_div, -1.0)}
    )
    polyLine 7 8
    (
{poly_pts(x_div, r_div, +1.0)}
    )
);

boundary
(
    inlet
    {{
        type patch;
        faces ( (0 3 6 0) );
    }}
    outlet
    {{
        type patch;
        faces ( (2 5 8 2) );
    }}
    wall
    {{
        type wall;
        faces
        (
            (3 6 7 4)
            (4 7 8 5)
        );
    }}
    wedge1
    {{
        type wedge;
        faces
        (
            (0 3 4 1)
            (1 4 5 2)
        );
    }}
    wedge2
    {{
        type wedge;
        faces
        (
            (0 1 7 6)
            (1 2 8 7)
        );
    }}
);

mergePatchPairs ( );
""",
        encoding="utf-8",
    )

    # Placeholder uniform 0/ fields so blockMesh & writeCellCentres can run first
    (case_dir / "0" / "p").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}}

dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p0_pa:.1f};
boundaryField
{{
    inlet {{ type totalPressure; p0 uniform {p0_pa:.1f}; gamma {gamma:.6f}; value uniform {p0_pa:.1f}; }}
    outlet {{ type zeroGradient; }}
    wall {{ type zeroGradient; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
        encoding="utf-8",
    )

    (case_dir / "0" / "T").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      T;
}}

dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t0_k:.2f};
boundaryField
{{
    inlet {{ type totalTemperature; T0 uniform {t0_k:.2f}; gamma {gamma:.6f}; value uniform {t0_k:.2f}; }}
    outlet {{ type zeroGradient; }}
    wall {{ type zeroGradient; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
        encoding="utf-8",
    )

    (case_dir / "0" / "U").write_text(
        """FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}

dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    inlet {{ type pressureInletOutletVelocity; value uniform (200 0 0); }}
    outlet {{ type zeroGradient; }}
    wall {{ type slip; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}
""",
        encoding="utf-8",
    )

    (case_dir / "constant" / "thermophysicalProperties").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      thermophysicalProperties;
}}

thermoType
{{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}

mixture
{{
    specie {{ molWeight {mw:.6f}; }}
    thermodynamics {{ Cp {cp:.4f}; Hf 0; }}
    transport {{ mu 0; Pr 0.7; }}
}}
""",
        encoding="utf-8",
    )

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

application     rhoCentralFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1e-7;
writeControl    adjustable;
writeInterval   {end_time / 2.0:.6g};
purgeWrite      3;
writeFormat     ascii;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   6;
adjustTimeStep  yes;
maxCo           0.4;
maxDeltaT       1e-4;

functions
{{
    massFlowInlet
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   25;
        log             false;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       sum;
        fields          (phi);
    }}
    massFlowOutlet
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   25;
        log             false;
        writeFields     false;
        regionType      patch;
        name            outlet;
        operation       sum;
        fields          (phi);
    }}
}}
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

fluxScheme          Kurganov;
ddtSchemes          { default Euler; }
gradSchemes         { default Gauss linear; }
divSchemes          { default none; div(tauMC) Gauss linear; }
laplacianSchemes    { default Gauss linear corrected; }
interpolationSchemes
{
    default         linear;
    reconstruct(rho) vanLeer;
    reconstruct(U)  vanLeerV;
    reconstruct(T)  vanLeer;
}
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
    "(rho|rhoU|rhoE)" { solver diagonal; }
    U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-10; relTol 0; }
    e { $U; }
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


def initialize_from_1d(case_dir: Path) -> None:
    """Populate 0/{p,T,U} cell values from Milestone 03 1D solver after blockMesh."""
    cea = run_cea(ox="LOX", fuel="CH4", pc_bar=70.0, mr=3.5, eps=40.0)
    nozzle = build_rao_bell(
        throat_diameter_m=0.150,
        contraction_ratio=3.5,
        expansion_ratio=40.0,
        bell_fraction=0.80,
        theta_n_deg=33.0,
        theta_e_deg=7.5,
    )
    sol = solve_nozzle_1d(
        nozzle,
        p0_pa=cea.pc_bar * BAR_TO_PA,
        t0_k=cea.tc_k,
        gamma=cea.gamma_chamber,
        mw_g_mol=cea.mw_chamber_g_mol,
        p_ambient_pa=0.0,
    )

    ctext = (case_dir / "0" / "C").read_text(encoding="utf-8")
    m = re.search(r"internalField\s+nonuniform List<vector>\s+(\d+)\s*\((.*?)\)\s*;", ctext, re.S)
    vecs = re.findall(r"\(([^)]+)\)", m.group(2))
    x_cells = np.array([float(s.split()[0]) for s in vecs])

    p_init = np.interp(x_cells, sol.x_m, sol.p_pa)
    t_init = np.interp(x_cells, sol.x_m, sol.t_k)
    u_init = np.interp(x_cells, sol.x_m, sol.v_m_s)

    p0_pa = cea.pc_bar * BAR_TO_PA
    t0_k = cea.tc_k
    gamma = cea.gamma_chamber

    _write_nonuniform_scalar(
        case_dir / "0" / "p",
        "p",
        "[1 -1 -2 0 0 0 0]",
        p_init,
        f"""    inlet {{ type totalPressure; p0 uniform {p0_pa:.1f}; gamma {gamma:.6f}; value uniform {p0_pa:.1f}; }}
    outlet {{ type zeroGradient; }}
    wall {{ type zeroGradient; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}""",
    )
    _write_nonuniform_scalar(
        case_dir / "0" / "T",
        "T",
        "[0 0 0 1 0 0 0]",
        t_init,
        f"""    inlet {{ type totalTemperature; T0 uniform {t0_k:.2f}; gamma {gamma:.6f}; value uniform {t0_k:.2f}; }}
    outlet {{ type zeroGradient; }}
    wall {{ type zeroGradient; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}""",
    )
    _write_nonuniform_vector(
        case_dir / "0" / "U",
        u_init,
        f"""    inlet {{ type pressureInletOutletVelocity; value uniform ({sol.v_m_s[0]:.2f} 0 0); }}
    outlet {{ type zeroGradient; }}
    wall {{ type slip; }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}""",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup OpenFOAM Rao 80% bell LOX/CH4 case.")
    parser.add_argument("--case-dir", type=Path, default=Path(__file__).resolve().parent / "coarse")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--end-time", type=float, default=0.002)
    parser.add_argument("--nprocs", type=int, default=6)
    parser.add_argument("--init-1d", action="store_true", help="Interpolate Milestone 03 1D solution onto 0/C.")
    args = parser.parse_args()

    if args.init_1d:
        initialize_from_1d(args.case_dir)
        print(f"Initialized 0/{{p,T,U}} from Milestone 03 1D solver in {args.case_dir}")
    else:
        write_case(args.case_dir, scale=args.scale, end_time=args.end_time, nprocs=args.nprocs)
        print(f"Generated Rao bell OpenFOAM case in {args.case_dir} (scale={args.scale})")


if __name__ == "__main__":
    main()
