import contextlib
import io
import tempfile
import unittest
from math import comb
from pathlib import Path

import numpy as np

from optimizer.planar_cubic_bernstein import extraction_matrix, spline_basis
from optimizer.pythagorean_3d_sundman import SundmanTimeMap
from optimizer.sundman_hull_families import (
    FAMILIES,
    KSFamily,
    QuadrantFamily,
    TwoSplineFamily,
    build_parser,
    evaluate_dense,
    family_hull_function,
    ks_factors,
    ks_form,
    ks_lift,
    revolution_lock_margins,
    revolution_lock_plan,
    solve,
    validate,
)

DEGREE = 3
ARC = 2.3
MU = 1.0
COEFFICIENTS = {
    "two-spline": np.array([[1.00, 0.00, 0.0],
                            [1.04, 0.05, 0.6],
                            [1.09, 0.11, 1.3],
                            [1.12, 0.14, 2.1]]),
    "two-spline-quadrant": np.array([[0.71, 0.70, 0.0],
                                     [0.77, 0.70, 0.6],
                                     [0.85, 0.69, 1.3],
                                     [0.89, 0.69, 2.1]]),
    "ks": np.array([[1.00, 0.00, 0.05, 0.00],
                    [0.95, 0.35, 0.07, 0.02],
                    [0.70, 0.80, 0.10, 0.05],
                    [0.30, 1.10, 0.12, 0.09]]),
}


def bernstein_value(coefficients, sigma):
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    degree = len(coefficients) - 1
    return sum(coefficients[i] * comb(degree, i) * sigma**i
               * (1.0 - sigma)**(degree - i) for i in range(degree + 1))


class HullFunctionTests(unittest.TestCase):
    def test_hull_degree_is_six_times_the_spline_degree(self):
        for family in FAMILIES.values():
            self.assertEqual(family_hull_function(family, DEGREE)[1], 6 * DEGREE)

    def test_numerators_reproduce_the_control_acceleration(self):
        basis = spline_basis(DEGREE + 1, DEGREE)
        for name, family in FAMILIES.items():
            controls = COEFFICIENTS[name]
            hull, _ = family_hull_function(family, DEGREE)
            blocks = [np.asarray(block).reshape(-1)
                      for block in hull(*controls.T, ARC, MU)]
            for sigma in np.linspace(0.0, 1.0, 13):
                state = evaluate_dense(family, basis, controls, ARC, MU, sigma)
                weight = bernstein_value(blocks[3], sigma)
                self.assertAlmostEqual(weight, state["radius"][0]**3, places=10)
                self.assertAlmostEqual(
                    bernstein_value(blocks[4], sigma), state["radius"][0],
                    places=12)
                for numerator, control in zip(blocks[:3], state["control"]):
                    self.assertAlmostEqual(
                        bernstein_value(numerator, sigma), weight * control[0],
                        places=9)

    def test_control_matches_inverse_dynamics_in_physical_time(self):
        """Independent check: differentiate the Cartesian path in time."""
        basis = spline_basis(DEGREE + 1, DEGREE)
        sigma = np.linspace(0.0, 1.0, 20001)
        for name, family in FAMILIES.items():
            controls = COEFFICIENTS[name]
            hull, _ = family_hull_function(family, DEGREE)
            radius = np.asarray(hull(*controls.T, 1.0, MU)[4]).reshape(-1)
            time = SundmanTimeMap([radius], ARC).time(sigma)
            state = evaluate_dense(family, basis, controls, ARC, MU, sigma)
            xyz = np.column_stack(family.cartesian(state["position"]))
            velocity = np.gradient(xyz, time, axis=0, edge_order=2)
            acceleration = np.gradient(velocity, time, axis=0, edge_order=2)
            expected = np.linalg.norm(
                acceleration + MU * xyz / state["radius"][:, None]**3, axis=1)
            actual = np.linalg.norm(np.column_stack(state["control"]), axis=1)
            interior = slice(50, -50)
            np.testing.assert_allclose(
                actual[interior], expected[interior], rtol=2e-5, atol=2e-5)


class QuadrantMapTests(unittest.TestCase):
    """The quadrant map is the two-spline map rotated by 45 degrees."""

    def rotate(self, controls):
        p, q, theta = controls.T
        root = np.sqrt(0.5)
        return np.column_stack((root * (p + q), root * (p - q), theta))

    def test_rotated_controls_give_the_same_trajectory_and_thrust(self):
        basis = spline_basis(DEGREE + 1, DEGREE)
        controls = COEFFICIENTS["two-spline"]
        rotated = self.rotate(controls)
        sigma = np.linspace(0.0, 1.0, 101)
        base = evaluate_dense(TwoSplineFamily, basis, controls, ARC, MU, sigma)
        quadrant = evaluate_dense(QuadrantFamily, basis, rotated, ARC, MU, sigma)
        for key in ("position", "rate", "control"):
            np.testing.assert_allclose(
                np.column_stack(quadrant[key]), np.column_stack(base[key]),
                atol=1e-12)
        np.testing.assert_allclose(quadrant["radius"], base["radius"], atol=1e-12)
        self.assertTrue(np.all(rotated[:, :2] > 0.0))

    def test_hull_coefficients_match_after_rotation(self):
        controls = COEFFICIENTS["two-spline"]
        rotated = self.rotate(controls)
        base_hull, base_degree = family_hull_function(TwoSplineFamily, DEGREE)
        quad_hull, quad_degree = family_hull_function(QuadrantFamily, DEGREE)
        self.assertEqual(base_degree, quad_degree)
        base = base_hull(*controls.T, ARC, MU)
        quadrant = quad_hull(*rotated.T, ARC, MU)
        for index in range(5):
            np.testing.assert_allclose(
                np.asarray(quadrant[index]).reshape(-1),
                np.asarray(base[index]).reshape(-1), atol=1e-12)
        self.assertEqual(len(quadrant), 5)  # no geometry rows for the quadrant

    def test_lift_lands_in_the_open_quadrant_and_inverts_the_map(self):
        angle = np.linspace(0.0, 2.0 * np.pi, 201)
        cylindrical = np.column_stack((
            1.0 + 0.3 * np.cos(angle), angle, 0.4 * np.sin(angle)))
        lifted = QuadrantFamily.lift(cylindrical)
        self.assertTrue(np.all(lifted[:, :2] > 0.0))
        p, q, theta = lifted.T
        np.testing.assert_allclose(2.0 * p * q, cylindrical[:, 0], atol=1e-12)
        np.testing.assert_allclose(p**2 - q**2, cylindrical[:, 2], atol=1e-12)
        np.testing.assert_allclose(theta, cylindrical[:, 1], atol=1e-12)


class KSLiftTests(unittest.TestCase):
    def test_lift_is_continuous_and_reproduces_a_two_revolution_path(self):
        angle = np.linspace(0.0, 4.0 * np.pi, 4001)
        radius = 1.0 + 0.1 * angle
        xyz = np.column_stack((radius * np.cos(angle), radius * np.sin(angle),
                               0.2 * np.sin(0.5 * angle)))
        lifted = ks_lift(xyz)
        *position, lifted_radius = ks_form(tuple(lifted.T), tuple(lifted.T))
        np.testing.assert_allclose(np.column_stack(position), xyz, atol=1e-12)
        np.testing.assert_allclose(
            lifted_radius, np.linalg.norm(xyz, axis=1), atol=1e-12)
        self.assertLess(np.max(np.linalg.norm(np.diff(lifted, axis=0), axis=1)),
                        0.01)


class RevolutionLockTests(unittest.TestCase):
    def setUp(self):
        # Planar three-revolution spiral lifted to KS and fitted by a spline.
        self.degree, self.spans = 5, 8
        self.basis = spline_basis(self.degree + self.spans, self.degree)
        sigma = np.linspace(0.0, 1.0, 4001)
        angle = 6.0 * np.pi * sigma
        radius = 1.0 + 0.5 * sigma
        lifted = ks_lift(np.column_stack((
            radius * np.cos(angle), radius * np.sin(angle),
            0.05 * np.sin(angle))))
        self.reference = (sigma, lifted)
        self.controls = np.linalg.lstsq(
            self.basis(sigma), lifted, rcond=None)[0]
        self.extractions = [
            extraction_matrix(self.basis, k / self.spans, (k + 1) / self.spans,
                              self.degree) for k in range(self.spans)]

    def test_factors_reproduce_the_ks_map(self):
        u = np.random.default_rng(1).normal(size=(50, 4))
        a_re, a_im, b_re, b_im = ks_factors(u)
        a, b = a_re + 1j * a_im, b_re + 1j * b_im
        x, y, z, radius = ks_form(tuple(u.T), tuple(u.T))
        np.testing.assert_allclose(a * b, x + 1j * y, atol=1e-12)
        np.testing.assert_allclose(0.5 * (abs(a)**2 - abs(b)**2), z, atol=1e-12)
        np.testing.assert_allclose(0.5 * (abs(a)**2 + abs(b)**2), radius,
                                   atol=1e-12)

    def test_seed_satisfies_its_own_lock_and_other_counts_do_not(self):
        depth, directions = revolution_lock_plan(
            *self.reference, self.spans, np.pi / 2)
        margins = revolution_lock_margins(
            self.extractions, self.controls, self.degree, depth, directions)
        self.assertGreater(np.min(margins), 0.0)
        # The same endpoints reached with one more revolution must violate it.
        sigma = np.linspace(0.0, 1.0, 4001)
        angle = 8.0 * np.pi * sigma
        radius = 1.0 + 0.5 * sigma
        other = np.linalg.lstsq(self.basis(sigma), ks_lift(np.column_stack((
            radius * np.cos(angle), radius * np.sin(angle),
            0.05 * np.sin(angle)))), rcond=None)[0]
        self.assertLess(np.min(revolution_lock_margins(
            self.extractions, other, self.degree, depth, directions)), 0.0)


class SmallSolveTests(unittest.TestCase):
    def run_family(self, name, extra=()):
        with tempfile.TemporaryDirectory() as directory:
            args = build_parser().parse_args([
                "--family", name, "--degree", "2", "--n-ctrl", "5", "--quiet",
                "--output", str(Path(directory) / name), *extra])
            validate(args)
            with contextlib.redirect_stdout(io.StringIO()):
                return solve(args)

    def test_min_peak_solves_pass_the_numerical_checks(self):
        for family in (TwoSplineFamily, QuadrantFamily, KSFamily):
            summary = self.run_family(family.name)
            self.assertEqual(summary["status"], "Solve_Succeeded")
            self.assertTrue(summary["numerical_checks_passed"])
            self.assertLess(summary["max_endpoint_velocity_error"], 1e-9)
            self.assertLessEqual(
                summary["sampled_peak_acceleration"],
                summary["required_peak_acceleration_bound"] * (1.0 + 1e-7))

    def test_quadrant_controls_respect_the_floor_and_certify_rho(self):
        summary = self.run_family("two-spline-quadrant")
        floor = summary["control_floor"]
        self.assertAlmostEqual(floor, np.sqrt(0.5 * 0.1))
        # One free control per bounded primitive; the circular case has zero
        # endpoint rates, so no bound on the arc length is implied.
        self.assertEqual(summary["number_of_control_bound_rows"], 2)
        controls = np.asarray(summary["control_coefficients"])
        self.assertTrue(np.all(controls[:, :2] >= floor * (1.0 - 1e-9)))
        self.assertGreaterEqual(summary["minimum_rho"], 0.1 - 1e-8)

    def test_revolution_lock_keeps_the_requested_count(self):
        summary = self.run_family("ks", ("--revolution-lock",))
        lock = summary["revolution_lock"]
        self.assertTrue(summary["numerical_checks_passed"])
        self.assertAlmostEqual(summary["swept_revolutions"],
                               summary["requested_revolutions"], places=6)
        self.assertGreaterEqual(lock["solution_minimum_margin"],
                                lock["margin_floor"] * (1.0 - 1e-6))

    def test_revolution_lock_is_rejected_for_the_two_spline_family(self):
        args = build_parser().parse_args(
            ["--family", "two-spline", "--revolution-lock"])
        with self.assertRaises(ValueError):
            validate(args)

    def test_fixed_fibre_removes_the_extra_ks_variables(self):
        summary = self.run_family("ks", ("--fibre", "fixed"))
        self.assertEqual(summary["fibre_variables"], {})
        self.assertTrue(summary["numerical_checks_passed"])


if __name__ == "__main__":
    unittest.main()
