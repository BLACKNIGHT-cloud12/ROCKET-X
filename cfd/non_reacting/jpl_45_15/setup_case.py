"""Build an OpenFOAM 2D axisymmetric (wedge) case for the NASA/JPL 45-15 deg nozzle.

Reference:
    L. H. Back, P. F. Massier, and H. L. Gier,
    "Comparisons of Experimental with Predicted Wall Static-Pressure Distributions
    in Conical Supersonic Nozzles," JPL Technical Report No. 32-654 (1964), Fig. 4
    (Test 351: Pt = 250.2 psia = 17.2507 bar, Tt = 1500 R = 833.33 K).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

INCH_TO_M = 0.0254
PSI_TO_PA = 6894.757293168

# JPL TR 32-654 Fig. 4 (45-15 deg nozzle, rc/rth = 0.625) geometry in inches
R_TH_IN = 0.800
R_C_IN = 0.500
R_I_IN = 0.800
Z_TH_IN = 2.554
Z_I2_IN = 0.876
Z_EXIT_IN = 7.285
BETA_C = math.radians(45.0)
ALPHA_D = math.radians(15.0)

# Test 351 operating point (unseparated hot-flow air/methanol-combustion products)
PT_PA = 250.2 * PSI_TO_PA  # 1,725,068 Pa (17.25 bar)
TT_K = 1500.0 / 1.8        # 833.333 K
GAMMA = 1.35               # Report Fig. 4 high-temperature air value
MW_AIR = 28.96             # g/mol
R_AIR = 8314.462618 / MW_AIR
CP_AIR = GAMMA * R_AIR / (GAMMA - 1.0)  # ~1107.1 J/(kg*K) for gamma = 1.35


def jpl_45_15_contour_m() -> dict[str, object]:
    """Return exact C1-continuous (z, r) coordinates in meters for the 45-15 nozzle."""
    z_c1 = Z_TH_IN - R_C_IN * math.sin(BETA_C)
    r_c1 = R_TH_IN + R_C_IN * (1.0 - math.cos(BETA_C))
    z_c2 = Z_TH_IN + R_C_IN * math.sin(ALPHA_D)
    r_c2 = R_TH_IN + R_C_IN * (1.0 - math.cos(ALPHA_D))

    # Straight 45-deg cone back to z_i2, then 0.800 in inlet arc to straight approach
    r_i2 = r_c1 + (z_c1 - Z_I2_IN) * math.tan(BETA_C)
    z_i1 = Z_I2_IN - R_I_IN * math.sin(BETA_C)
    r_in = r_i2 + R_I_IN * (1.0 - math.cos(BETA_C))
    r_exit = r_c2 + (Z_EXIT_IN - z_c2) * math.tan(ALPHA_D)

    # Polyline 1: approach duct [0, z_i1] + inlet arc [z_i1, z_i2] + 45-deg cone [z_i2, z_c1]
    z_app = np.linspace(0.0, z_i1, 10, endpoint=False)
    r_app = np.full_like(z_app, r_in)

    th_in = np.linspace(0.0, BETA_C, 25, endpoint=False)
    z_in_arc = z_i1 + R_I_IN * np.sin(th_in)
    r_in_arc = (r_in - R_I_IN) + R_I_IN * np.cos(th_in)

    z_cone = np.linspace(Z_I2_IN, z_c1, 20, endpoint=False)
    r_cone = r_i2 - (z_cone - Z_I2_IN) * math.tan(BETA_C)

    z_conv = np.concatenate([z_app, z_in_arc, z_cone])[1:]  # exclude endpoints
    r_conv = np.concatenate([r_app, r_in_arc, r_cone])[1:]

    # Polyline 2: throat arc [z_c1, z_c2]
    th_th = np.linspace(-BETA_C, ALPHA_D, 42)[1:-1]
    z_throat = Z_TH_IN + R_C_IN * np.sin(th_th)
    r_throat = R_TH_IN + R_C_IN * (1.0 - np.cos(th_th))

    return {
        "z_key": [0.0, z_c1 * INCH_TO_M, z_c2 * INCH_TO_M, Z_EXIT_IN * INCH_TO_M],
        "r_key": [r_in * INCH_TO_M, r_c1 * INCH_TO_M, r_c2 * INCH_TO_M, r_exit * INCH_TO_M],
        "z_conv": z_conv * INCH_TO_M,
        "r_conv": r_conv * INCH_TO_M,
        "z_throat": z_throat * INCH_TO_M,
        "r_throat": r_throat * INCH_TO_M,
        "r_th_m": R_TH_IN * INCH_TO_M,
        "z_th_m": Z_TH_IN * INCH_TO_M,
    }


def write_case(
    case_dir: Path,
    scale: int = 1,
    end_time: float = 0.006,
    nprocs: int = 6,
    viscous: bool = False,
) -> None:
    """Generate full OpenFOAM case files in case_dir with mesh refinement factor `scale`."""
    for sub in ("0", "constant", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    geom = jpl_45_15_contour_m()
    zk = geom["z_key"]
    rk = geom["r_key"]
    half_wedge = math.radians(2.5)
    c_w = math.cos(half_wedge)
    s_w = math.sin(half_wedge)

    # Vertices: indices 0..3 on axis, 4..7 on -z wedge wall, 8..11 on +z wedge wall
    verts = []
    for z in zk:
        verts.append(f"    ({z:.14g} 0 0)")
    for z, r in zip(zk, rk):
        verts.append(f"    ({z:.14g} {r * c_w:.14g} {-r * s_w:.14g})")
    for z, r in zip(zk, rk):
        verts.append(f"    ({z:.14g} {r * c_w:.14g} {r * s_w:.14g})")

    def polyline_points(z_arr: np.ndarray, r_arr: np.ndarray, sign: float) -> str:
        return "\n".join(
            f"        ({z:.14g} {r * c_w:.14g} {sign * r * s_w:.14g})"
            for z, r in zip(z_arr, r_arr)
        )

    nx0, nx1, nx2, nr = 45 * scale, 25 * scale, 75 * scale, 20 * scale
    grading = "(1 0.1 1)" if viscous else "(1 1 1)"
    block_mesh = f"""FoamFile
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
    hex (0 1 5 4 0 1 9 8) ({nx0} {nr} 1) simpleGrading {grading}
    hex (1 2 6 5 1 2 10 9) ({nx1} {nr} 1) simpleGrading {grading}
    hex (2 3 7 6 2 3 11 10) ({nx2} {nr} 1) simpleGrading {grading}
);

edges
(
    polyLine 4 5
    (
{polyline_points(geom["z_conv"], geom["r_conv"], -1.0)}
    )
    polyLine 8 9
    (
{polyline_points(geom["z_conv"], geom["r_conv"], +1.0)}
    )
    polyLine 5 6
    (
{polyline_points(geom["z_throat"], geom["r_throat"], -1.0)}
    )
    polyLine 9 10
    (
{polyline_points(geom["z_throat"], geom["r_throat"], +1.0)}
    )
);

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (0 4 8 0)
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (3 7 11 3)
        );
    }}
    wall
    {{
        type wall;
        faces
        (
            (4 8 9 5)
            (5 9 10 6)
            (6 10 11 7)
        );
    }}
    wedge1
    {{
        type wedge;
        faces
        (
            (0 4 5 1)
            (1 5 6 2)
            (2 6 7 3)
        );
    }}
    wedge2
    {{
        type wedge;
        faces
        (
            (0 1 9 8)
            (1 2 10 9)
            (2 3 11 10)
        );
    }}
);

mergePatchPairs ( );
"""
    (case_dir / "system" / "blockMeshDict").write_text(block_mesh, encoding="utf-8")

    # 0/ fields: subsonic totalPressure/totalTemperature inlet, slip wall, supersonic outlet
    (case_dir / "0" / "p").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}}

dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {PT_PA:.1f};

boundaryField
{{
    inlet
    {{
        type            totalPressure;
        p0              uniform {PT_PA:.1f};
        gamma           {GAMMA};
        value           uniform {PT_PA:.1f};
    }}
    outlet
    {{
        type            waveTransmissive;
        field           p;
        phi             phi;
        rho             rho;
        psi             thermo:psi;
        gamma           {GAMMA};
        fieldInf        25000.0;
        lInf            0.1;
        value           uniform 25000.0;
    }}
    wall
    {{
        type            zeroGradient;
    }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
        encoding="utf-8",
    )

    t_wall_bc = "        type            fixedValue;\n        value           uniform 417.0;" if viscous else "        type            zeroGradient;"
    u_wall_bc = "        type            noSlip;" if viscous else "        type            slip;"

    (case_dir / "0" / "T").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      T;
}}

dimensions      [0 0 0 1 0 0 0];
internalField   uniform {TT_K:.2f};

boundaryField
{{
    inlet
    {{
        type            totalTemperature;
        T0              uniform {TT_K:.2f};
        gamma           {GAMMA};
        value           uniform {TT_K:.2f};
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    wall
    {{
{t_wall_bc}
    }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
        encoding="utf-8",
    )

    (case_dir / "0" / "U").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}}

dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);

boundaryField
{{
    inlet
    {{
        type            pressureInletOutletVelocity;
        value           uniform (30 0 0);
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform (0 0 0);
    }}
    wall
    {{
{u_wall_bc}
    }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
        encoding="utf-8",
    )

    if viscous:
        for fname, obj, dims, val, wall_bc, inlet_bc in [
            (
                "k",
                "k",
                "[0 2 -2 0 0 0 0]",
                "2.94",
                "type            kqRWallFunction;\n        value           uniform 2.94;",
                "type            inletOutlet;\n        inletValue      uniform 2.94;\n        value           uniform 2.94;",
            ),
            (
                "omega",
                "omega",
                "[0 0 -1 0 0 0 0]",
                "352.0",
                "type            omegaWallFunction;\n        value           uniform 352.0;",
                "type            inletOutlet;\n        inletValue      uniform 352.0;\n        value           uniform 352.0;",
            ),
            (
                "nut",
                "nut",
                "[0 2 -1 0 0 0 0]",
                "0",
                "type            nutkWallFunction;\n        value           uniform 0;",
                "type            calculated;\n        value           uniform 0;",
            ),
            (
                "alphat",
                "alphat",
                "[1 -1 -1 0 0 0 0]",
                "0",
                "type            compressible::alphatWallFunction;\n        value           uniform 0;",
                "type            calculated;\n        value           uniform 0;",
            ),
        ]:
            (case_dir / "0" / fname).write_text(
                f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      {obj};
}}

dimensions      {dims};
internalField   uniform {val};

boundaryField
{{
    inlet
    {{
        {inlet_bc}
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    wall
    {{
        {wall_bc}
    }}
    wedge1 {{ type wedge; }}
    wedge2 {{ type wedge; }}
}}
""",
                encoding="utf-8",
            )

    transport_type = "sutherland" if viscous else "const"
    transport_block = (
        "        As              1.458e-06;\n        Ts              110.4;\n        Pr              0.7;"
        if viscous
        else "        mu              0;\n        Pr              0.7;"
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
    transport       {transport_type};
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}}

mixture
{{
    specie
    {{
        molWeight       {MW_AIR};
    }}
    thermodynamics
    {{
        Cp              {CP_AIR:.4f};
        Hf              0;
    }}
    transport
    {{
{transport_block}
    }}
}}
""",
        encoding="utf-8",
    )

    turb_text = (
        """simulationType  RAS;

RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""
        if viscous
        else "simulationType  laminar;\n"
    )
    (case_dir / "constant" / "turbulenceProperties").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}}

{turb_text}""",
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
writeInterval   {end_time / 3.0:.6g};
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
        writeInterval   50;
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
        writeInterval   50;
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

    extra_div = (
        "\n    div(phi,k)      Gauss upwind;\n    div(phi,omega)  Gauss upwind;"
        if viscous
        else ""
    )
    wall_dist = "\nwallDist\n{\n    method          meshWave;\n}\n" if viscous else ""

    (case_dir / "system" / "fvSchemes").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}}

fluxScheme          Kurganov;

ddtSchemes
{{
    default         Euler;
}}

gradSchemes
{{
    default         Gauss linear;
}}

divSchemes
{{
    default         none;
    div(tauMC)      Gauss linear;{extra_div}
}}

laplacianSchemes
{{
    default         Gauss linear corrected;
}}

interpolationSchemes
{{
    default         linear;
    reconstruct(rho) vanLeer;
    reconstruct(U)  vanLeerV;
    reconstruct(T)  vanLeer;
}}

snGradSchemes
{{
    default         corrected;
}}{wall_dist}
""",
        encoding="utf-8",
    )

    turb_solvers = (
        """
    "(k|omega)"
    {
        solver          smoothSolver;
        smoother        GaussSeidel;
        nSweeps         2;
        tolerance       1e-8;
        relTol          0;
    }"""
        if viscous
        else ""
    )
    (case_dir / "system" / "fvSolution").write_text(
        f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}}

solvers
{{
    "(rho|rhoU|rhoE)"
    {{
        solver          diagonal;
    }}
    U
    {{
        solver          smoothSolver;
        smoother        GaussSeidel;
        nSweeps         2;
        tolerance       1e-10;
        relTol          0;
    }}
    e
    {{
        $U;
        tolerance       1e-10;
        relTol          0;
    }}{turb_solvers}
}}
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup OpenFOAM JPL 45-15 nozzle case.")
    parser.add_argument("--case-dir", type=Path, default=Path(__file__).resolve().parent / "coarse")
    parser.add_argument("--scale", type=int, default=1, help="Mesh refinement multiplier.")
    parser.add_argument("--end-time", type=float, default=0.006, help="Simulation endTime (s).")
    parser.add_argument("--nprocs", type=int, default=6, help="MPI subdomains for decomposeParDict.")
    parser.add_argument("--viscous", action="store_true", help="Enable Sutherland viscosity + kOmegaSST RANS.")
    args = parser.parse_args()
    write_case(
        args.case_dir,
        scale=args.scale,
        end_time=args.end_time,
        nprocs=args.nprocs,
        viscous=args.viscous,
    )
    mode = "viscous kOmegaSST" if args.viscous else "inviscid Euler"
    print(f"Generated {mode} case in {args.case_dir} (scale={args.scale}, endTime={args.end_time}s)")


if __name__ == "__main__":
    main()
