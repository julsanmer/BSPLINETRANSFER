import numpy as np

from dataclasses import dataclass
from scipy.interpolate import BSpline

from utils.utils import mee2rv


@dataclass
class BSplineMatrices:
    degree: int
    knots: np.ndarray
    tau_fine: np.ndarray
    tau_start: float
    tau_end: float
    b0_fine: np.ndarray
    b1_fine: np.ndarray
    b2_fine: np.ndarray
    b0_start: np.ndarray
    b1_start: np.ndarray
    b0_end: np.ndarray
    b1_end: np.ndarray


def mee_profile(
    tau: np.ndarray,
    mee0: np.ndarray,
    meef: np.ndarray,
    profile: str,
) -> np.ndarray:
    # Adimensional times
    tau = np.asarray(tau, dtype=float)

    # Initial and final MEE
    mee0 = np.asarray(mee0, dtype=float)
    meef = np.asarray(meef, dtype=float)

    if profile == "linear":
        # Linear profile
        s = tau
    elif profile == "cubic":
        # Cubic profile
        s = 3.0*tau**2 - 2.0*tau**3
    elif profile == "quintic":
        # Quintic profile
        s = 10.0*tau**3 - 15.0*tau**4 + 6.0*tau**5
    else:
        raise ValueError("profile debe ser 'linear', 'cubic' o 'quintic'")

    # Modified equinoctial elements evolution
    mee = mee0[None, :] + s[:, None] * (meef[None, :] - mee0[None, :])

    return mee


def build_bspline_matrices(
    n_ctrl: int,
    degree: int = 3,
    n_fine: int = 600,
) -> BSplineMatrices:
    tau_start = 0.0
    tau_end = 1.0
    knots = make_clamped_knots_interval(n_ctrl, degree, tau_start, tau_end)

    D1 = derivative_matrix(knots, degree)
    D2 = derivative_matrix(knots[1:-1], degree - 1)

    tau_fine = np.linspace(0.0, 1.0, n_fine)

    b0_fine = BSpline.design_matrix(tau_fine, knots, degree).toarray()
    b1_fine = BSpline.design_matrix(tau_fine, knots[1:-1], degree - 1).toarray() @ D1
    b2_fine = BSpline.design_matrix(tau_fine, knots[2:-2], degree - 2).toarray() @ D2 @ D1

    b0_start = BSpline.design_matrix([0.0], knots, degree).toarray()
    b1_start = BSpline.design_matrix([0.0], knots[1:-1], degree - 1).toarray() @ D1
    b0_end = BSpline.design_matrix([1.0], knots, degree).toarray()
    b1_end = BSpline.design_matrix([1.0], knots[1:-1], degree - 1).toarray() @ D1

    return BSplineMatrices(
        degree=degree,
        knots=knots,
        tau_fine=tau_fine,
        tau_start=tau_start,
        tau_end=tau_end,
        b0_fine=b0_fine,
        b1_fine=b1_fine,
        b2_fine=b2_fine,
        b0_start=b0_start,
        b1_start=b1_start,
        b0_end=b0_end,
        b1_end=b1_end,
    )


def derivative_matrix(knots: np.ndarray, degree: int) -> np.ndarray:
    n_ctrl = len(knots) - degree - 1
    D = np.zeros((n_ctrl - 1, n_ctrl))

    for j in range(n_ctrl - 1):
        denom = knots[j + degree + 1] - knots[j + 1]

        if abs(denom) > 1e-14:
            D[j, j] = -degree / denom
            D[j, j + 1] = degree / denom

    return D


def make_clamped_knots_interval(
    n_ctrl: int,
    degree: int,
    tau_start: float,
    tau_end: float,
) -> np.ndarray:

    knots = make_clamped_knots(n_ctrl, degree)
    return tau_start + (tau_end - tau_start) * knots


def make_clamped_knots(n_ctrl: int, degree: int) -> np.ndarray:
    if n_ctrl < degree + 1:
        raise ValueError("n_ctrl must be >= degree + 1")

    n_inner = n_ctrl - degree - 1

    if n_inner > 0:
        inner = np.linspace(0.0, 1.0, n_inner + 2)[1:-1]
    else:
        inner = np.array([])

    return np.concatenate(
        [
            np.zeros(degree + 1),
            inner,
            np.ones(degree + 1),
        ]
    )
