"""Parametric Rao parabolic bell nozzle geometry generator (NASA SP-8120)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RaoBellNozzle:
    """Axisymmetric Rao bell contour and cross-sectional area distribution (SI)."""

    throat_diameter_m: float
    contraction_ratio: float
    expansion_ratio: float
    bell_fraction: float
    theta_n_deg: float
    theta_e_deg: float
    diverging_length_m: float
    throat_area_m2: float
    exit_area_m2: float
    throat_index: int
    x_m: np.ndarray
    r_m: np.ndarray
    area_m2: np.ndarray
    area_ratio: np.ndarray


def build_rao_bell(
    throat_diameter_m: float = 0.150,
    contraction_ratio: float = 3.5,
    expansion_ratio: float = 40.0,
    bell_fraction: float = 0.80,
    theta_n_deg: float = 33.0,
    theta_e_deg: float = 7.5,
    conv_angle_deg: float = 35.0,
    n_conv: int = 80,
    n_throat: int = 60,
    n_bell: int = 200,
) -> RaoBellNozzle:
    """Build an axisymmetric Rao parabolic bell contour centered at throat x = 0.

    Diverging contour uses NASA SP-8120 standard 0.382*Rt throat circular arc
    joined C1-continuously to a skewed parabola (exact quadratic Bezier) of
    length bell_fraction * L_cone(15 deg).
    """
    if throat_diameter_m <= 0.0:
        raise ValueError(f"throat_diameter_m must be > 0, got {throat_diameter_m}")
    if contraction_ratio <= 1.0:
        raise ValueError(f"contraction_ratio must be > 1.0, got {contraction_ratio}")
    if expansion_ratio <= 1.0:
        raise ValueError(f"expansion_ratio must be > 1.0, got {expansion_ratio}")
    if not (0.5 <= bell_fraction <= 1.2):
        raise ValueError(f"bell_fraction must be in [0.5, 1.2], got {bell_fraction}")
    if not (0.0 < theta_e_deg < theta_n_deg < 60.0):
        raise ValueError(f"Need 0 < theta_e < theta_n < 60 deg, got {theta_e_deg}, {theta_n_deg}")
    if not (10.0 <= conv_angle_deg <= 60.0):
        raise ValueError(f"conv_angle_deg must be in [10, 60], got {conv_angle_deg}")

    rt = 0.5 * throat_diameter_m
    rc = rt * math.sqrt(contraction_ratio)
    re = rt * math.sqrt(expansion_ratio)

    # 1. Converging cone + 1.5*Rt upstream throat arc
    beta_c = math.radians(conv_angle_deg)
    r_up = 1.5 * rt
    x1 = -r_up * math.sin(beta_c)
    r1 = rt + r_up * (1.0 - math.cos(beta_c))
    if r1 >= rc:
        raise ValueError("Contraction ratio too small for upstream throat arc and converging angle.")

    x0 = x1 - (rc - r1) / math.tan(beta_c)
    x_cone = np.linspace(x0, x1, n_conv, endpoint=False)
    r_cone = r1 - math.tan(beta_c) * (x_cone - x1)

    th_up = np.linspace(-beta_c, 0.0, n_throat // 2 + 1)
    x_up = r_up * np.sin(th_up)
    r_up_pts = rt + r_up * (1.0 - np.cos(th_up))

    # Throat sits at the last point of the upstream arc (x = 0.0, r = rt)
    throat_idx = len(x_cone) + len(x_up) - 1

    # 2. Downstream throat arc (0.382*Rt) from theta = 0 to theta_N
    th_n = math.radians(theta_n_deg)
    th_e = math.radians(theta_e_deg)
    r_dn = 0.382 * rt
    th_dn = np.linspace(0.0, th_n, n_throat // 2 + 1)[1:]  # exclude x = 0 duplicate
    x_dn = r_dn * np.sin(th_dn)
    r_dn_pts = rt + r_dn * (1.0 - np.cos(th_dn))

    xn = r_dn * math.sin(th_n)
    rn = rt + r_dn * (1.0 - math.cos(th_n))

    # 3. Parabolic bell via tangent intersection Q (quadratic Bezier)
    l_cone_15 = (re - rt) / math.tan(math.radians(15.0))
    ln = bell_fraction * l_cone_15
    if ln <= xn:
        raise ValueError("Diverging bell length must exceed throat inflection axial coordinate.")

    tan_n = math.tan(th_n)
    tan_e = math.tan(th_e)
    xq = ((re - ln * tan_e) - (rn - xn * tan_n)) / (tan_n - tan_e)
    rq = rn + tan_n * (xq - xn)
    if not (xn < xq < ln and rn < rq < re):
        raise ValueError(
            f"Invalid Rao parabola geometry for theta_n={theta_n_deg}, theta_e={theta_e_deg}: "
            f"control point Q=({xq:.4f}, {rq:.4f}) falls outside bounding box."
        )

    t = np.linspace(0.0, 1.0, n_bell + 1)[1:]  # exclude inflection duplicate
    x_bell = (1.0 - t) ** 2 * xn + 2.0 * (1.0 - t) * t * xq + t**2 * ln
    r_bell = (1.0 - t) ** 2 * rn + 2.0 * (1.0 - t) * t * rq + t**2 * re

    x_all = np.concatenate([x_cone, x_up, x_dn, x_bell])
    r_all = np.concatenate([r_cone, r_up_pts, r_dn_pts, r_bell])
    area_all = math.pi * r_all**2
    at = math.pi * rt**2

    return RaoBellNozzle(
        throat_diameter_m=float(throat_diameter_m),
        contraction_ratio=float(contraction_ratio),
        expansion_ratio=float(expansion_ratio),
        bell_fraction=float(bell_fraction),
        theta_n_deg=float(theta_n_deg),
        theta_e_deg=float(theta_e_deg),
        diverging_length_m=float(ln),
        throat_area_m2=float(at),
        exit_area_m2=float(area_all[-1]),
        throat_index=throat_idx,
        x_m=x_all,
        r_m=r_all,
        area_m2=area_all,
        area_ratio=area_all / at,
    )
