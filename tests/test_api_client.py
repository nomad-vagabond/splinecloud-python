import os
import unittest
from unittest import mock

import responses
import numpy as np
from responses import matchers

from splinecloud import (load_model, load_subset, SplineCurve, SplineSurface,
                         SplineHyperSurface, SplineCloudError)
from splinecloud._api import SPLINECLOUD_API_URL, USER_AGENT
from splinecloud.data import melt_grid, stack_subsets, role_variables
from splinecloud.splines import ExplicitSpline, ParametricCurve, ParametricSurface


NATIVE = [matchers.query_param_matcher({"spline": "native"})]


class SubsetTests(unittest.TestCase):

    @responses.activate
    def test_load_subset_decimal(self):
        subset_url = SPLINECLOUD_API_URL + '/subsets/sbt_1234567890abcdef'
        responses.add(responses.GET, subset_url, status=200, json={'table': {
            'column1': {'0': 1, '1': 2, '2': 3.0},
            'column2': {'0': 4.0, '1': 5, '2': 6},
        }})
        columns, table = load_subset(subset_url)
        self.assertEqual(columns, ['column1', 'column2'])
        self.assertEqual(table.tolist(), [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])

    @responses.activate
    def test_load_subset_mixed(self):
        subset_url = SPLINECLOUD_API_URL + '/subsets/sbt_1234567890abcdef'
        responses.add(responses.GET, subset_url, status=200, json={'table': {
            'column1': {'0': "attr1", '1': "attr2", '2': "attr3"},
            'column2': {'0': 4, '1': 5, '2': 6},
        }})
        columns, table = load_subset(subset_url)
        self.assertEqual(columns, ['column1', 'column2'])
        self.assertEqual(table.tolist(), [["attr1", 4], ["attr2", 5], ["attr3", 6]])

    @responses.activate
    def test_missing_or_private(self):
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/subsets/sbt_1234567890ab/',
                      status=404, json={"detail": "Not found."})
        with self.assertRaises(SplineCloudError):
            load_subset("sbt_1234567890ab")
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/surfaces/srf_1234567890ab/',
                      status=403)
        with self.assertRaises(SplineCloudError) as error:
            load_model("srf_1234567890ab")
        self.assertIn("not public", str(error.exception))
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/curves/spl_1234567890ab/',
                      status=500)
        with self.assertRaises(SplineCloudError):
            load_model("spl_1234567890ab")

    @responses.activate
    def test_api_url_from_the_environment(self):
        responses.add(responses.GET, 'http://127.0.0.1:8000/api/subsets/sbt_1234567890ab/',
                      status=200, json={'table': {'x': {'0': 1.0}}})
        with mock.patch.dict(os.environ, {"SPLINECLOUD_API_URL": "http://127.0.0.1:8000/api/"}):
            columns, table = load_subset("sbt_1234567890ab")
        self.assertEqual((columns, table.tolist()), (['x'], [[1.0]]))


def parametric_curve_response():
    """A parametric (freely drawn) curve, as /api/curves/<uid>/ returns it."""
    return {
        "uid": "spl_t948CUlEQBqy", "name": "Spline Curve 1", "curve_type": "smooth-bspl",
        "form": "parametric", "degree": 2, "order": 2,
        "spline": {"c": [[0.12, 0.13], [2.67, 0.44], [7.91, 0.98], [12.55, 1.41],
                         [15.96, 1.42], [17.48, 1.28]],
                   "k": 2, "t": [0, 0, 0, 0.34, 0.61, 0.85, 1, 1, 1], "w": [1] * 6},
        "labels": {"xlabel": "AoA", "ylabel": "cl"}, "relation_uid": "drl_relation0001",
        "relation_name": "Lift", "subset_uid": "sbt_subset000001",
        "scale_x": "Linear", "scale_y": "Linear",
    }


def explicit_curve_response():
    """y = 2 x on [0, 1] (degree 1), explicit schema v1."""
    return {
        "uid": "spl_t948CUlEQBqy", "name": "Spline Curve 1", "curve_type": "smooth-bspl",
        "form": "explicit", "degree": 1, "order": 1,
        "spline": {"v": 1, "nx": 1, "ny": 1, "k": [1], "t": [[0.0, 0.0, 1.0, 1.0]],
                   "shape": [2], "c": [0.0, 2.0], "domain": [[0.0, 1.0]],
                   "scales": ["Linear", "Linear"], "extrapolation": "none"},
        "labels": {"xlabel": "x", "ylabel": "y"}, "relation_uid": "drl_relation0001",
        "relation_name": "Line", "subset_uid": "sbt_subset000001",
        "scale_x": "Linear", "scale_y": "Linear",
    }


class CurveTests(unittest.TestCase):

    URL = SPLINECLOUD_API_URL + '/curves/spl_t948CUlEQBqy/'

    def _add(self, response):
        responses.add(responses.GET, self.URL, json=response, status=200, match=NATIVE)

    @responses.activate
    def test_parametric_curve(self):
        self._add(parametric_curve_response())
        curve = load_model("spl_t948CUlEQBqy")
        self.assertIsInstance(curve, SplineCurve)
        self.assertIsInstance(curve.spline, ParametricCurve)
        self.assertEqual((curve.form, curve.ndim, curve.method, curve.degree),
                         ("parametric", 1, "smooth-bspl", 2))
        self.assertEqual(curve.labels, ["AoA", "cl"])
        self.assertEqual(curve.scales, ["Linear", "Linear"])
        np.testing.assert_allclose(curve.domain, [[0.12, 17.48]])
        ## the same values as the evaluator, pointwise
        x = np.array([1.0, 5.0, 12.0])
        np.testing.assert_allclose(curve(x), curve.spline.eval(x), atol=1e-12)
        self.assertIsInstance(curve(5.0), float)
        np.testing.assert_allclose(curve.eval(x), curve(x))

    @responses.activate
    def test_parametric_curve_gradient_and_extrapolation(self):
        self._add(parametric_curve_response())
        curve = load_model(self.URL)
        ## the gradient against a central difference
        h = 1e-5
        g = curve.grad([5.0])[0, 0]
        self.assertAlmostEqual(g, (curve(5.0 + h) - curve(5.0 - h)) / (2 * h), places=6)
        ## beyond the end: NaN by default, the end value, its tangent, the edge polynomial
        end, beyond = 17.48, 18.0
        self.assertTrue(np.isnan(curve(beyond)))
        self.assertAlmostEqual(curve(beyond, extrapolate="clamp"), curve(end), places=10)
        slope = curve.grad([end])[0, 0]
        self.assertAlmostEqual(curve(beyond, extrapolate="linear"),
                               curve(end) + slope * (beyond - end), places=8)
        self.assertEqual(curve.grad([beyond], extrapolate="clamp")[0, 0], 0.0)
        self.assertAlmostEqual(curve(beyond, extrapolate="polynomial"),
                               curve.spline.eval(beyond, extrapolate=True), places=10)
        with self.assertRaises(ValueError):
            curve(beyond, extrapolate=True)             ## bools are gone: a policy name
        with self.assertRaises(TypeError):
            curve(5.0, tol=1e-8)                        ## curves take no tuning arguments

    @responses.activate
    def test_explicit_curve(self):
        ## the client asks for the native representation, and identifies itself
        responses.add(responses.GET, self.URL, json=explicit_curve_response(), status=200,
                      match=NATIVE + [matchers.header_matcher({"User-Agent": USER_AGENT})])
        curve = load_model("spl_t948CUlEQBqy")
        self.assertIsInstance(curve.spline, ExplicitSpline)
        self.assertEqual(curve.form, "explicit")
        self.assertAlmostEqual(curve(0.25), 0.5)
        np.testing.assert_allclose(curve.grad([0.25, 0.75]), [[2.0], [2.0]])
        self.assertTrue(np.isnan(curve(1.5)))
        self.assertAlmostEqual(curve(1.5, extrapolate="linear"), 3.0)
        self.assertAlmostEqual(curve(1.5, extrapolate="clamp"), 2.0)
        self.assertEqual(curve.subset_uid, "sbt_subset000001")

    @responses.activate
    def test_load_data_and_accuracy(self):
        self._add(explicit_curve_response())
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/relations/univariate/'
                      'drl_relation0001/', status=200,
                      json={"uid": "drl_relation0001", "colnum_x": 2, "colnum_y": 0})
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/subsets/sbt_subset000001/',
                      status=200, json={"table": {
                          "y": {"0": 0.0, "1": 1.1, "2": None, "3": 2.0},
                          "note": {"0": "a", "1": "b", "2": "c", "3": "d"},
                          "x": {"0": 0.0, "1": 0.5, "2": 0.7, "3": 1.0}}})
        curve = load_model("spl_t948CUlEQBqy")
        labels, data = curve.load_data()
        ## only the relation's x and y columns; the row with a gap is skipped
        self.assertEqual(labels, ["x", "y"])
        np.testing.assert_allclose(data, [[0.0, 0.0], [0.5, 1.1], [1.0, 2.0]])
        self.assertAlmostEqual(curve.fit_accuracy(method="MAE"), 0.1 / 3)
        self.assertAlmostEqual(curve.fit_accuracy([[0.5, 1.5]]), 0.5)

    @responses.activate
    def test_load_data_from_the_curve_response(self):
        ## the curve carries its relation's columns and mask: no relation request; x is the
        ## row index (column number == number of columns)
        self._add({**explicit_curve_response(), "colnum_x": 2, "colnum_y": 0,
                   "excluded_points": [False, True, False]})
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/subsets/sbt_subset000001/',
                      status=200, json={"table": {
                          "y": {"0": 0.0, "1": 1.1, "2": None, "3": 2.0},
                          "note": {"0": "a", "1": "b", "2": "c", "3": "d"}}})
        curve = load_model("spl_t948CUlEQBqy")
        labels, data = curve.load_data()
        np.testing.assert_allclose(data, [[0.0, 0.0], [1.0, 1.1], [3.0, 2.0]])
        np.testing.assert_array_equal(curve.excluded_points, [False, True, False])
        self.assertEqual(len(responses.calls), 2)       ## the curve and its subset only

    def test_version_and_user_agent(self):
        from splinecloud import __version__
        self.assertEqual(USER_AGENT, f"splinecloud-python/{__version__}")

    @responses.activate
    def test_wrong_forms(self):
        ## an explicit curve without the explicit schema (a server ignoring spline=native)
        self._add({**explicit_curve_response(),
                   "spline": {"t": [0, 0, 1, 1], "c": [[0.0, 0.0], [1.0, 2.0]], "k": 1}})
        with self.assertRaises(ValueError):
            load_model("spl_t948CUlEQBqy")
        responses.reset()
        self._add({**explicit_curve_response(), "form": "fancy"})
        with self.assertRaises(ValueError):
            load_model("spl_t948CUlEQBqy")


def lofted_surface_response():
    return {
        "uid": "srf_1234567890ab", "name": "Loft Surface 1", "form": "parametric",
        "spline": {"v": 1, "nx": 2, "ny": 1, "form": "parametric", "tu": [0, 0, 0, 1, 1, 1],
                   "tv": [0, 0, 0, 1, 1, 1], "cp": np.zeros((3, 3, 3)).tolist(),
                   "w": np.ones((3, 3)).tolist(), "ku": 2, "kv": 2,
                   "scales": ["Linear", "Linear", "Linear"]},
        "surface_type": "lofted", "labels": {"x1": "alpha", "y": "beta", "x2": "gamma"},
        "subset_uids": ["sbt_ABCD", "sbt_EFGH"], "relation_uid": "lr2_qwerty",
        "relation_name": "Lofted Relation 1",
        "scale_x1": "Linear", "scale_y": "Linear", "scale_x2": "Linear",
    }


def lofted_level_response():
    """A lofted surface whose relation models the curves' level (response_axis "z"): its
    contour lines y(x) at levels z of z = 1 + x + 2 y, the net in role order [x, y, z]
    (bilinear, as a loft between two curves: exact on x in [0, 4], y in [0, 2])."""
    cp = [[[0.0, 0.0, 1.0], [0.0, 2.0, 5.0]], [[4.0, 0.0, 5.0], [4.0, 2.0, 9.0]]]
    return {
        "uid": "srf_lofted000001", "name": "Loft Surface 1", "form": "parametric",
        "surface_type": "lofted",
        "spline": {"v": 1, "nx": 2, "ny": 1, "form": "parametric", "tu": [0, 0, 1, 1],
                   "tv": [0, 0, 1, 1], "ku": 1, "kv": 1, "cp": cp, "w": [[1, 1], [1, 1]],
                   "scales": ["Linear", "Linear", "Linear"]},
        "labels": {"x1": "Easting", "x2": "Northing", "y": "Altitude"},
        "response_axis": "z",
        "variables": {"x": "Easting", "y": "Northing", "z": "Altitude"},
        "subset_uids": ["sbt_level0000001", "sbt_level0000002"], "x2_values": [3.0, 5.0],
        "curve_uids": [], "relation_uid": "lr2_relation0001", "relation_name": "Terrain",
        "scale_x1": "Linear", "scale_x2": "Linear", "scale_y": "Linear",
    }


class LoftedSurfaceTests(unittest.TestCase):
    """Lofted (parametric) surfaces, including those whose relation models another of its
    curves' variables (response axis): evaluation and data follow the roles."""

    URL = SPLINECLOUD_API_URL + '/surfaces/srf_lofted000001/'

    def _load(self):
        responses.add(responses.GET, self.URL, json=lofted_level_response(), status=200,
                      match=NATIVE)
        return load_model("srf_lofted000001")

    @responses.activate
    def test_metadata(self):
        url = SPLINECLOUD_API_URL + '/surfaces/srf_1234567890ab/'
        responses.add(responses.GET, url, json=lofted_surface_response(), status=200)
        surface = load_model(url)
        self.assertIsInstance(surface, SplineSurface)
        self.assertIsInstance(surface.spline, ParametricSurface)
        self.assertEqual((surface.form, surface.surface_type), ("parametric", "lofted"))
        self.assertEqual(surface.input_labels, ["alpha", "gamma"])
        self.assertEqual(surface.y_label, "beta")
        self.assertEqual(surface.subset_uids, ["sbt_ABCD", "sbt_EFGH"])
        self.assertEqual(surface.relation_uid, "lr2_qwerty")

    def test_role_variables(self):
        self.assertEqual(role_variables("y"), {"x1": "x", "x2": "z", "y": "y"})
        self.assertEqual(role_variables("z"), {"x1": "x", "x2": "y", "y": "z"})
        self.assertEqual(role_variables("x"), {"x1": "y", "x2": "z", "y": "x"})
        with self.assertRaises(ValueError):
            role_variables("w")

    @responses.activate
    def test_evaluation(self):
        surface = self._load()
        self.assertEqual(surface.response_axis, "z")
        self.assertEqual(surface.variables["z"], "Altitude")
        self.assertEqual(surface.labels, ["Easting", "Northing", "Altitude"])
        np.testing.assert_allclose(surface.domain, [[0.0, 4.0], [0.0, 2.0]], atol=1e-12)
        ## altitude at (easting, northing): the inputs are the first two coordinates
        self.assertAlmostEqual(surface(1.5, 0.5), 1 + 1.5 + 2 * 0.5, places=8)
        x1, x2 = [1.0, 3.0], [0.25, 1.75]
        X1, X2 = np.meshgrid(x1, x2, indexing="ij")
        np.testing.assert_allclose(surface.eval_grid(x1, x2), 1 + X1 + 2 * X2, atol=1e-8)
        np.testing.assert_allclose(surface.eval([[1.0, 0.25], [3.0, 1.75]]),
                                   [1.5 + 1.0, 4.0 + 3.5], atol=1e-8)
        np.testing.assert_allclose(surface.grad([[1.5, 0.5]]), [[1.0, 2.0]], atol=1e-6)
        ## tuning arguments are accepted on parametric surfaces, checked by name
        self.assertAlmostEqual(surface(1.5, 0.5, tol=1e-12, max_iter=80), 3.5, places=8)
        with self.assertRaises(TypeError):
            surface(1.5, 0.5, max_x3_distance=0.2)      ## a lofted volume's argument
        with self.assertRaises(NotImplementedError):
            surface.slice({0: 1.0})

    @responses.activate
    def test_extrapolation_policies(self):
        surface = self._load()
        ## beyond x = 4 on the plane z = 1 + x + 2 y: NaN, the boundary value, then the
        ## first- and second-order expansions (both exact on a plane)
        self.assertTrue(np.isnan(surface(5.0, 1.0)))
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="clamp"), 7.0, places=6)
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="linear"), 8.0, places=6)
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="polynomial"), 8.0, places=6)
        ## clamped: flat across the edge, the edge's slope along it (z = 5 + 2 y)
        np.testing.assert_allclose(surface.grad([[5.0, 1.0]], extrapolate="clamp"),
                                   [[0.0, 2.0]], atol=1e-6)
        np.testing.assert_allclose(surface.grad([[5.0, 1.0]], extrapolate="linear"),
                                   [[1.0, 2.0]], atol=1e-6)
        ## a distance limit refuses points too far out (a share of the surface's size)
        self.assertTrue(np.isnan(surface(9.0, 1.0, extrapolate="linear", max_distance=0.5)))
        self.assertTrue(np.isfinite(surface(5.0, 1.0, extrapolate="linear",
                                            max_distance=0.5)))
        ## the other limits: a plane has no curvature (any curvature ratio passes); its
        ## boundary gradient is its characteristic one, steeper than a tiny steepness limit
        self.assertTrue(np.isfinite(surface(5.0, 1.0, extrapolate="polynomial",
                                            max_curvature_ratio=0.01)))
        self.assertTrue(np.isnan(surface(5.0, 1.0, extrapolate="linear", max_steepness=1e-6)))
        self.assertTrue(np.isfinite(surface(5.0, 1.0, extrapolate="linear",
                                            max_steepness=1e6)))
        ## the loading policy is the model's default
        responses.add(responses.GET, self.URL, json=lofted_level_response(), status=200)
        clamped = load_model("srf_lofted000001", extrapolate="clamp")
        self.assertEqual(clamped.extrapolate, "clamp")
        self.assertAlmostEqual(clamped(5.0, 1.0), 7.0, places=6)

    @responses.activate
    def test_load_data_in_roles(self):
        surface = self._load()
        for uid, rows in (("sbt_level0000001", {"x": {"0": 0.0, "1": 2.0},
                                                "y": {"0": 1.0, "1": 0.0}}),
                          ("sbt_level0000002", {"x": {"0": 0.0}, "y": {"0": 2.0}})):
            responses.add(responses.GET, SPLINECLOUD_API_URL + '/subsets/{}/'.format(uid),
                          status=200, json={"table": rows})
        labels, data = surface.load_data()
        self.assertEqual(labels, ["Easting", "Northing", "Altitude"])
        ## [x, y, level]: the level last, as the response
        np.testing.assert_allclose(data, [[0.0, 1.0, 3.0], [2.0, 0.0, 3.0], [0.0, 2.0, 5.0]])
        self.assertAlmostEqual(surface.fit_accuracy(), 0.0, places=6)


def explicit_surface_response(uid="srf_fitted000001", relation_uid="dr2_relation0001"):
    """A fitted surface as /api/surfaces/<uid>/ returns it: y = 1 + x1 + 2 x2 exactly
    (bilinear B-spline on x1 in [0, 4], x2 in [0, 2])."""
    payload = {"v": 1, "nx": 2, "ny": 1, "k": [1, 1], "t": [[0, 0, 4, 4], [0, 0, 2, 2]],
               "shape": [2, 2], "c": [1.0, 5.0, 5.0, 9.0], "domain": [[0, 4], [0, 2]],
               "scales": ["Linear", "Linear", "Linear"], "extrapolation": "none"}
    return {
        "uid": uid, "name": "Spline Surface 1", "form": "explicit", "spline": payload,
        "surface_type": "fitted", "labels": {"x1": "Re", "x2": "Mach", "y": "Cd"},
        "subset_uids": ["sbt_subset000001"], "x2_values": [], "curve_uids": [],
        "relation_uid": relation_uid, "relation_name": "Bivariate Relation 1",
        "data_relation_uid": relation_uid, "scale_x1": "Linear", "scale_x2": "Linear",
        "scale_y": "Linear", "method": "rmtb", "fit_params": {"degree": [1, 1]},
        "accuracy": {"r2": 1.0, "rmse": 0.0, "n": 4}, "fit_status": "ok",
    }


class ExplicitSurfaceTests(unittest.TestCase):

    SURFACE_URL = SPLINECLOUD_API_URL + '/surfaces/srf_fitted000001/'
    RELATION_URL = SPLINECLOUD_API_URL + '/relations/bivariate/fitted/dr2_relation0001/'

    def _add_surface(self, response=None):
        responses.add(responses.GET, self.SURFACE_URL,
                      json=response or explicit_surface_response(), status=200, match=NATIVE)

    def _load(self):
        return load_model("srf_fitted000001")

    @responses.activate
    def test_metadata(self):
        self._add_surface()
        surface = self._load()
        self.assertIsInstance(surface, SplineSurface)
        self.assertIsInstance(surface.spline, ExplicitSpline)
        self.assertEqual((surface.form, surface.method, surface.fit_status, surface.ndim),
                         ("explicit", "rmtb", "ok", 2))
        self.assertEqual(surface.labels, ["Re", "Mach", "Cd"])
        self.assertEqual(surface.scales, ["Linear", "Linear", "Linear"])
        self.assertEqual(surface.accuracy["n"], 4)
        self.assertEqual(surface.relation_uid, "dr2_relation0001")
        np.testing.assert_allclose(surface.domain, [[0, 4], [0, 2]])
        self.assertIn("srf_fitted000001", repr(surface))

    @responses.activate
    def test_unknown_form_raises(self):
        self._add_surface({**explicit_surface_response(), "form": "implicit"})
        with self.assertRaises(ValueError):
            self._load()

    @responses.activate
    def test_evaluation_contract(self):
        self._add_surface()
        surface = self._load()
        self.assertAlmostEqual(surface(1.0, 0.5), 3.0)
        self.assertIsInstance(surface(1.0, 0.5), float)
        np.testing.assert_allclose(surface(np.array([1.0, 2.0]), np.array([0.5, 1.5])),
                                   [3.0, 6.0])
        np.testing.assert_allclose(surface(np.array([[1.0], [2.0]]), np.array([0.0, 1.0])),
                                   [[2.0, 4.0], [3.0, 5.0]])        ## broadcasting
        np.testing.assert_allclose(surface.eval([[1.0, 0.5], [2.0, 1.5]]), [3.0, 6.0])
        Y = surface.eval_grid([0.0, 2.0, 4.0], [0.0, 1.0])
        X1, X2 = np.meshgrid([0.0, 2.0, 4.0], [0.0, 1.0], indexing="ij")
        np.testing.assert_allclose(Y, 1 + X1 + 2 * X2)
        np.testing.assert_allclose(surface.grad([[1.0, 0.5], [2.0, 1.0]]), [[1, 2], [1, 2]])
        with self.assertRaises(TypeError):
            surface(1.0, 0.5, tol=1e-8)             ## explicit models: no tuning arguments
        with self.assertRaises(TypeError):
            surface(1.0)
        with self.assertRaises(ValueError):
            surface.eval([[1.0, 0.5, 0.0]])

    @responses.activate
    def test_out_of_domain(self):
        self._add_surface()
        surface = self._load()
        self.assertTrue(np.isnan(surface(5.0, 1.0)))
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="linear"), 8.0)
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="clamp"), 7.0)
        self.assertAlmostEqual(surface(5.0, 1.0, extrapolate="polynomial"), 8.0)
        g = surface.grad([[5.0, 1.0]])
        self.assertTrue(np.all(np.isnan(g)))
        np.testing.assert_allclose(surface.grad([[5.0, 1.0]], extrapolate="clamp"), [[0, 2]])
        np.testing.assert_allclose(surface.grad([[5.0, 1.0]], extrapolate="linear"), [[1, 2]])
        for bad in (True, False, "cubic"):
            with self.assertRaises(ValueError):
                surface(5.0, 1.0, extrapolate=bad)

    @responses.activate
    def test_slice(self):
        self._add_surface()
        surface = self._load()
        curve = surface.slice({1: 1.0})
        self.assertIsInstance(curve, SplineCurve)
        self.assertEqual(curve.labels, ["Re", "Cd"])
        self.assertAlmostEqual(curve(2.0), 5.0)
        self.assertAlmostEqual(surface.slice({"Re": 2.0})(1.0), 5.0)
        with self.assertRaises(ValueError):
            surface.slice({0: 1.0, 1: 1.0})          ## nothing left free
        self.assertAlmostEqual(surface.spline.to_parametric().eval_point(2.0, 1.0), 5.0,
                               places=8)

    @responses.activate
    def test_load_data_long_form(self):
        self._add_surface()
        responses.add(responses.GET, self.RELATION_URL, status=200, json={
            "uid": "dr2_relation0001", "data_format": "vector",
            "data_mapping": {"x1_idx": 2, "x2_idx": 0, "y_idx": 1},
            "excluded_points": [False, True, False],
        })
        subset_url = SPLINECLOUD_API_URL + '/subsets/sbt_subset000001/'
        responses.add(responses.GET, subset_url, status=200, json={"table": {
            "mach": {"0": 0.1, "1": 0.2, "2": 0.3, "3": 0.4},
            "cd": {"0": 1.0, "1": 2.0, "2": None, "3": 4.0},     ## row 2: a gap
            "re": {"0": 10, "1": 20, "2": 30, "3": 40},
        }})
        surface = self._load()
        labels, data = surface.load_data()
        self.assertEqual(labels, ["Re", "Mach", "Cd"])
        np.testing.assert_allclose(data, [[10, 0.1, 1.0], [20, 0.2, 2.0], [40, 0.4, 4.0]])
        np.testing.assert_array_equal(surface.excluded_points, [False, True, False])
        self.assertEqual(surface.load_relation()["uid"], "dr2_relation0001")

    def _add_grid_relation(self, mapping, table, excluded=None):
        self._add_surface()
        responses.add(responses.GET, self.RELATION_URL, status=200, json={
            "uid": "dr2_relation0001", "data_format": "matrix", "data_mapping": mapping,
            "excluded_points": excluded,
        })
        subset_url = SPLINECLOUD_API_URL + '/subsets/sbt_subset000001/'
        responses.add(responses.GET, subset_url, status=200, json={"table": table})

    @responses.activate
    def test_load_data_grid_headers(self):
        ## x1 down the first column, x2 in the headers, one empty cell
        self._add_grid_relation(
            {"x1_col": 0, "x2_source": "header", "x2_row": None, "y_cols": None},
            {"Re \\ Mach": {"0": 10, "1": 20},
             "0.6": {"0": 1.0, "1": None},
             "0.8": {"0": 3.0, "1": 4.0}},
            excluded=[False, True, False])
        surface = self._load()
        labels, data = surface.load_data()
        self.assertEqual(surface.data_format, "matrix")
        ## row by row, then column by column; the empty cell is skipped
        np.testing.assert_allclose(data, [[10, 0.6, 1.0], [10, 0.8, 3.0], [20, 0.8, 4.0]])
        np.testing.assert_array_equal(surface.excluded_points, [False, True, False])

    @responses.activate
    def test_load_data_grid_row(self):
        ## x2 in the first row (empty top-left cell), which isn't a data row; y_cols subset
        self._add_grid_relation(
            {"x1_col": 0, "x2_source": "row", "x2_row": 0, "y_cols": [2, 3]},
            {"A": {"0": None, "1": 1.0, "2": 2.0, "3": None},
             "B": {"0": 0.1, "1": 5.0, "2": 6.0, "3": 7.0},
             "C": {"0": 0.2, "1": 8.0, "2": 9.0, "3": 9.5},
             "D": {"0": 0.3, "1": 10.0, "2": 11.0, "3": 12.0}})
        surface = self._load()
        labels, data = surface.load_data()
        ## row 3 has no x1 value: none of its cells is a point
        np.testing.assert_allclose(data, [[1, 0.2, 8], [1, 0.3, 10], [2, 0.2, 9], [2, 0.3, 11]])
        self.assertIsNone(surface.excluded_points)

    @responses.activate
    def test_load_data_stacked(self):
        ## two contour lines (x, y) at z = 2 and z = 1, a third subset without z; the surface
        ## lists the first two, the relation's sources list them in z order
        self._add_surface({**explicit_surface_response(),
                           "subset_uids": ["sbt_subset000002", "sbt_subset000001"]})
        sources = [
            {"subset_uid": "sbt_subset000002", "z": 1.0, "n_points": 2},
            {"subset_uid": "sbt_subset000001", "z": 2.0, "n_points": 1},
            {"subset_uid": "sbt_subset000003", "z": None, "n_points": 1},
        ]
        responses.add(responses.GET, self.RELATION_URL, status=200, json={
            "uid": "dr2_relation0001", "data_format": "stacked", "subset": None,
            "data_mapping": {"x1_idx": 0, "x2_idx": 1, "y_idx": "z"}, "sources": sources,
            "excluded_points": [False, True, False],
        })
        tables = {
            "sbt_subset000001": {"x": {"0": 0.5, "1": 0.7}, "y": {"0": 5.0, "1": None}},
            "sbt_subset000002": {"x": {"0": 0.1, "1": 0.2}, "y": {"0": 1.0, "1": 2.0}},
            "sbt_subset000003": {"x": {"0": 9.0}, "y": {"0": 9.0}},
        }
        for uid, table in tables.items():
            responses.add(responses.GET, SPLINECLOUD_API_URL + '/subsets/{}/'.format(uid),
                          status=200, json={"table": table})
        surface = self._load()
        labels, data = surface.load_data()
        self.assertEqual(surface.data_format, "stacked")
        self.assertEqual(surface.sources, sources)
        ## subset by subset in sources order; the row with a gap and the subset without z out
        np.testing.assert_allclose(data, [[0.1, 1.0, 1.0], [0.2, 2.0, 1.0], [0.5, 5.0, 2.0]])
        np.testing.assert_array_equal(surface.excluded_points, [False, True, False])

    def test_stack_subsets_z_role(self):
        ## z as the first input: x1 = z, x2 = column 0, y = column 1
        tables = {"sbt_a": (["x", "y"], np.array([[1.0, 10.0], [2.0, 20.0]], dtype=object))}
        data = stack_subsets([{"subset_uid": "sbt_a", "z": 7.0}], tables,
                             {"x1_idx": "z", "x2_idx": 0, "y_idx": 1})
        np.testing.assert_allclose(data, [[7.0, 1.0, 10.0], [7.0, 2.0, 20.0]])
        with self.assertRaises(ValueError):
            stack_subsets([], tables, {"x1_idx": 0, "x2_idx": 1, "y_idx": 1})

    def test_melt_grid_errors(self):
        table = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0]])
        with self.assertRaises(ValueError):    ## a header that isn't an x2 value
            melt_grid(["x", "0.5", "alpha"], table, {"x1_col": 0, "x2_source": "header"})
        bad = np.array([[1.0, "n/a", 3.0], [2.0, 4.0, 5.0]], dtype=object)
        with self.assertRaises(ValueError):    ## a cell that isn't a number
            melt_grid(["x", "0.5", "0.7"], bad, {"x1_col": 0, "x2_source": "header"})
        np.testing.assert_allclose(
            melt_grid(["x", "0.5", "0.7"], table, {"x1_col": 0, "x2_source": "header"}),
            [[1, 0.5, 2], [1, 0.7, 3], [2, 0.5, 4], [2, 0.7, 5]])
        ## the x2 row is never a data row, even with a value in its x1 cell
        np.testing.assert_allclose(
            melt_grid(["A", "B", "C"], table, {"x1_col": 0, "x2_source": "row", "x2_row": 0}),
            [[2, 2, 4], [2, 3, 5]])

    def test_melt_grid_labeled_values(self):
        ## "Re=1e5" headers and "alpha: -4" x1 cells, as on SplineCloud
        table = np.array([["alpha: -4", 1.0, 2.0], ["alpha: 0", 3.0, 4.0]], dtype=object)
        np.testing.assert_allclose(
            melt_grid(["", "Re=1e5", "re=3e5"], table, {"x1_col": 0, "x2_source": "header"}),
            [[-4, 1e5, 1], [-4, 3e5, 2], [0, 1e5, 3], [0, 3e5, 4]])
        with self.assertRaises(ValueError):    ## two labels on one axis
            melt_grid(["", "Re=1e5", "Mach=0.6"], table, {"x1_col": 0, "x2_source": "header"})
        with self.assertRaises(ValueError):    ## "12:30" isn't a labelled value
            melt_grid(["", "12:30", "Re=3e5"], table, {"x1_col": 0, "x2_source": "header"})

    @responses.activate
    def test_load_data_grid_stale_mask(self):
        ## a mask that doesn't match the points (the data changed) is not applied
        self._add_grid_relation(
            {"x1_col": 0, "x2_source": "header", "x2_row": None, "y_cols": None},
            {"x": {"0": 1, "1": 2}, "0.5": {"0": 1.0, "1": 2.0}, "0.7": {"0": 3.0, "1": 4.0}},
            excluded=[True, False])
        surface = self._load()
        self.assertEqual(len(surface.load_data()[1]), 4)
        self.assertIsNone(surface.excluded_points)

    @responses.activate
    def test_load_model_ids(self):
        self._add_surface()
        self.assertIsInstance(self._load(), SplineSurface)
        self.assertIsInstance(load_model(self.SURFACE_URL), SplineSurface)
        with self.assertRaises(ValueError):
            load_model("sbt_subset000001")      ## data, not a model: load_subset
        with self.assertRaises(ValueError):
            load_model("xyz_unknown00001")
        with self.assertRaises(ValueError):
            load_model("srf_short")
        with self.assertRaises(ValueError):
            load_model("srf_fitted000001", extrapolate="cubic")


def linear_hypersurface_payload(nx=3, log_last=False):
    """Degree-1 explicit spline of y = x1 + 2 x2 + ... + nx * xn on [0, 2]^nx (clamped knots
    [0, 0, 1, 2, 2]): its coefficients are y at the nodes 0, 1, 2, so it reproduces y exactly.
    log_last: the last input is logarithmic, x in [1, 100] (log10 knots), y uses log10 of it."""
    nodes = np.arange(3.0)
    grids = np.meshgrid(*[nodes] * nx, indexing="ij")
    c = sum((d + 1) * g for d, g in enumerate(grids))
    scales = ["Linear"] * nx + ["Linear"]
    if log_last:
        scales[nx - 1] = "Logarithmic"
    t = [[0.0, 0.0, 1.0, 2.0, 2.0]] * nx
    return {"v": 1, "nx": nx, "ny": 1, "k": [1] * nx, "t": t, "shape": [3] * nx,
            "c": c.ravel().tolist(), "domain": [[0.0, 2.0]] * nx, "scales": scales,
            "extrapolation": "none"}


def hypersurface_response(nx=3, log_last=False, uid="hsf_hyper0000001"):
    names = ["Re", "Pr", "L/D", "Tw"][:nx]
    return {
        "uid": uid, "name": "Spline Hypersurface 1", "description": "", "local_id": 1,
        "data_relation_uid": "drn_relation0001", "relation_name": "Multivariate Relation 1",
        "form": "explicit", "nx": nx, "spline": linear_hypersurface_payload(nx, log_last),
        "labels": {"inputs": names, "y": "Nu"},
        "scales": {"inputs": ["Linear"] * nx, "y": "Linear"},
        "subset_uids": ["sbt_subset000001"], "method": "rmtb",
        "fit_params": {"degree": [1] * nx}, "accuracy": {"r2": 1.0, "rmse": 0.0},
        "fit_status": "ok",
    }


class HypersurfaceTests(unittest.TestCase):

    HSF_URL = SPLINECLOUD_API_URL + '/hypersurfaces/hsf_hyper0000001/'
    REL_URL = SPLINECLOUD_API_URL + '/relations/multivariate/fitted/drn_relation0001/'
    SUBSET_URL = SPLINECLOUD_API_URL + '/subsets/sbt_subset000001/'

    def _add(self, response=None):
        responses.add(responses.GET, self.HSF_URL, json=response or hypersurface_response(),
                      status=200, match=NATIVE)

    def _add_relation(self, excluded=None, hypersurfaces=None):
        responses.add(responses.GET, self.REL_URL, status=200, json={
            "uid": "drn_relation0001", "name": "Multivariate Relation 1", "describ": "",
            "nx": 3, "subset": {"uid": "sbt_subset000001"},
            "data_mapping": {"input_idx": [2, 0, 1], "y_idx": 3},
            "labels": {"inputs": ["Re", "Pr", "L/D"], "y": "Nu"},
            "scales": {"inputs": ["Linear"] * 3, "y": "Linear"},
            "excluded_points": excluded, "datapoint_weights": None,
            "hypersurfaces": hypersurfaces if hypersurfaces is not None
            else [hypersurface_response()],
        })
        responses.add(responses.GET, self.SUBSET_URL, status=200, json={"table": {
            "pr": {"0": 0.5, "1": 1.0, "2": 1.5, "3": 2.0},
            "ld": {"0": 0.1, "1": 0.2, "2": 0.3, "3": None},     ## row 3: a gap
            "re": {"0": 1.0, "1": 1.5, "2": 0.5, "3": 1.0},
            "nu": {"0": 2.5, "1": 4.1, "2": 3.9, "3": 5.0},
        }})

    def _load(self, **kwargs):
        return load_model("hsf_hyper0000001", **kwargs)

    @responses.activate
    def test_load_and_metadata(self):
        self._add()
        hs = self._load()
        self.assertIsInstance(hs, SplineHyperSurface)
        self.assertIsInstance(hs.spline, ExplicitSpline)
        self.assertEqual(hs.ndim, 3)
        self.assertEqual(hs.labels, ["Re", "Pr", "L/D", "Nu"])
        self.assertEqual((hs.form, hs.method, hs.fit_status), ("explicit", "rmtb", "ok"))
        self.assertEqual(hs.relation_uid, "drn_relation0001")
        self.assertEqual(hs.scales, ["Linear"] * 4)
        self.assertIsInstance(load_model(self.HSF_URL), SplineHyperSurface)

    @responses.activate
    def test_evaluation(self):
        self._add()
        hs = self._load()
        y = lambda x1, x2, x3: x1 + 2 * x2 + 3 * x3
        self.assertAlmostEqual(hs(1.0, 0.5, 1.5), y(1.0, 0.5, 1.5))
        points = np.array([[0.2, 1.3, 0.7], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(hs.eval(points), [y(*p) for p in points])
        np.testing.assert_allclose(hs(points[:, 0], points[:, 1], points[:, 2]),
                                   [y(*p) for p in points])
        grid = hs.eval_grid([0, 1], [0, 1, 2], [0, 0.5, 1, 2])
        self.assertEqual(grid.shape, (2, 3, 4))
        self.assertAlmostEqual(grid[1, 2, 1], y(1, 2, 0.5))

    @responses.activate
    def test_out_of_domain_and_policies(self):
        self._add()
        hs = self._load()
        self.assertTrue(np.isnan(hs(3.0, 0.0, 0.0)))
        self.assertAlmostEqual(hs.eval([[3.0, 0.0, 0.0]], extrapolate="linear")[0], 3.0)
        self.assertAlmostEqual(hs.eval([[3.0, 0.0, 0.0]], extrapolate="clamp")[0], 2.0)
        grad = hs.grad([[1.0, 1.0, 1.0], [5.0, 1.0, 1.0]])
        np.testing.assert_allclose(grad[0], [1.0, 2.0, 3.0])
        self.assertTrue(np.all(np.isnan(grad[1])))
        np.testing.assert_allclose(hs.grad([[5.0, 1.0, 1.0]], extrapolate="linear")[0],
                                   [1.0, 2.0, 3.0])
        ## the loading policy overrides the server's suggestion; a call overrides both
        self._add()
        clamped = self._load(extrapolate="clamp")
        self.assertAlmostEqual(clamped(3.0, 0.0, 0.0), 2.0)
        self.assertTrue(np.isnan(clamped(3.0, 0.0, 0.0, extrapolate="none")))
        with self.assertRaises(TypeError):
            hs(1.0, 1.0, 1.0, max_x3_distance=0.2)

    @responses.activate
    def test_slice_by_label_and_index(self):
        self._add()
        hs = self._load()
        surface = hs.slice({"Pr": 1.0})                 ## y(Re, L/D) at Pr = 1
        self.assertIsInstance(surface, SplineSurface)
        self.assertEqual(surface.labels, ["Re", "L/D", "Nu"])
        self.assertAlmostEqual(surface(0.5, 2.0), 0.5 + 2.0 + 6.0)
        curve = hs.slice({0: 1.0, "L/D": 0.5})          ## y(Pr)
        self.assertIsInstance(curve, SplineCurve)
        self.assertAlmostEqual(curve(2.0), 1.0 + 4.0 + 1.5)
        with self.assertRaises(ValueError):
            hs.slice({"Mach": 1.0})
        with self.assertRaises(ValueError):
            hs.slice({5: 1.0})
        with self.assertRaises(ValueError):
            hs.slice({0: 1.0, 1: 1.0, 2: 1.0})

    @responses.activate
    def test_log_axis(self):
        self._add(hypersurface_response(log_last=True))
        hs = self._load()
        ## x3 = 10 -> log10 = 1; x3 = 100 -> 2
        self.assertAlmostEqual(hs(1.0, 1.0, 10.0), 1.0 + 2.0 + 3.0)
        self.assertAlmostEqual(hs(0.0, 0.0, 100.0), 6.0)
        np.testing.assert_allclose(hs.domain[2], [1.0, 100.0])
        self.assertTrue(np.isnan(hs(0.0, 0.0, 0.5)))

    @responses.activate
    def test_four_inputs(self):
        self._add(hypersurface_response(nx=4))
        hs = self._load()
        self.assertEqual(hs.ndim, 4)
        self.assertAlmostEqual(hs(1.0, 1.0, 1.0, 0.5), 1 + 2 + 3 + 2)
        self.assertEqual(hs.slice({"Tw": 1.0, "Re": 0.0}).ndim, 2)

    @responses.activate
    def test_wrong_payloads(self):
        surface_like = hypersurface_response()
        surface_like["spline"] = {**linear_hypersurface_payload(2), "nx": 2}
        self._add(surface_like)
        with self.assertRaises(ValueError):
            self._load()
        responses.reset()
        self._add({**hypersurface_response(), "form": "implicit"})
        with self.assertRaises(ValueError):
            self._load()

    @responses.activate
    def test_load_data_and_accuracy(self):
        self._add()
        self._add_relation(excluded=[False, True, False])
        hs = self._load()
        labels, data = hs.load_data()
        self.assertEqual(labels, ["Re", "Pr", "L/D", "Nu"])
        ## inputs in input_idx order (re, pr, ld), then nu; the row with a gap is skipped
        np.testing.assert_allclose(data, [[1.0, 0.5, 0.1, 2.5], [1.5, 1.0, 0.2, 4.1],
                                          [0.5, 1.5, 0.3, 3.9]])
        np.testing.assert_array_equal(hs.excluded_points, [False, True, False])
        ## without the excluded point: residuals 2.5 - 2.3 and 3.9 - 4.4
        self.assertAlmostEqual(hs.fit_accuracy(method="MAE"), (0.2 + 0.5) / 2)

    @responses.activate
    def test_load_data_stale_mask(self):
        self._add()
        self._add_relation(excluded=[False, True])      ## doesn't match the 3 points
        hs = self._load()
        hs.load_data()
        self.assertIsNone(hs.excluded_points)

    @responses.activate
    def test_relation_uids_are_not_models(self):
        second = hypersurface_response(uid="hsf_hyper0000002")
        second["name"] = "Spline Hypersurface 2"
        self._add_relation(hypersurfaces=[hypersurface_response(), second])
        with self.assertRaises(ValueError) as error:
            load_model("drn_relation0001")
        ## the error lists the relation's models
        self.assertIn("hsf_hyper0000001 (Spline Hypersurface 1)", str(error.exception))
        self.assertIn("hsf_hyper0000002", str(error.exception))
        ## a relation that can't be listed still gives the error
        responses.add(responses.GET, SPLINECLOUD_API_URL + '/relations/lofted/'
                      'lr2_relation0001/', status=404)
        with self.assertRaises(ValueError):
            load_model("lr2_relation0001")
        ## the raw relation, from a model
        self._add()
        self.assertEqual(self._load().load_relation()["data_mapping"]["y_idx"], 3)


if __name__ == '__main__':
    unittest.main()
