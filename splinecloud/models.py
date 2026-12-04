# -*- coding: utf-8 -*-
"""
SplineCloud models - curves, surfaces and hypersurfaces loaded from the API - with one
interface whatever their form:

- explicit models are functions y = f(x1, ..., xn) evaluated directly (an ExplicitSpline);
- parametric ones (curves drawn freely, lofted surfaces and volumes) are evaluated by
  inverting their parametric map (ParametricCurve, ParametricSurface, ParametricVolume).

Every model has the same evaluation contract (``model(x1, ..., xn)``, ``eval``,
``eval_grid``, ``grad``, ``slice``), the same ``extrapolate=`` policies and the same
metadata. Physical values in and out: logarithmic axes are handled inside.
"""
import math

import numpy as np
from scipy.interpolate import PPoly, bisplev

from ._api import api_url, _get_json, _uid_from
from .data import role_variables, stack_subsets, melt_grid, load_subset, _long_form, _mask
from .splines.explicit import ExplicitSpline
from .splines.parametric_curve import ParametricCurve
from .splines.parametric_surface import ParametricSurface
from .splines.parametric_volume import ParametricVolume


EXPLICIT, PARAMETRIC = "explicit", "parametric"
LOG = "Logarithmic"
EXTRAPOLATION_POLICIES = ("none", "linear", "clamp", "polynomial")
## lofted surfaces: control net in role order [x1, x2, y] (SplineCloud contract C.3)
PARAMETRIC_SURFACE_VERSION = 1
## lofted surfaces extrapolate from the nearest boundary point: its value, or the first or
## second order Taylor expansion from it
SURFACE_EXTRAPOLATION_ORDER = {"clamp": 0, "linear": 1, "polynomial": 2}
## points this close to a range's end (a share of the range) count as inside it
RANGE_RTOL = 1e-12
LN10 = math.log(10.0)
## lofted volumes, "linear" beyond the stations: the step of dy/dx3's own x1, x2 derivatives
## (central differences), a share of the cross-section's extent along each input
LINEAR_X3_GRADIENT_STEP = 1e-5

## the tuning arguments of parametric evaluation and their defaults; None = no limit
SURFACE_OPTIONS = {"tol": 1e-10, "max_iter": 50, "max_distance": None,
                   "max_curvature_ratio": None, "max_steepness": None}
VOLUME_OPTIONS = dict(SURFACE_OPTIONS, max_iter=60, max_x3_distance=0.5)

MODEL_ROUTES = {"spl_": "curves", "srf_": "surfaces", "hsf_": "hypersurfaces"}
## the relation behind a model, by uid prefix: its API route and its list of models
RELATION_ROUTES = {"drl_": ("relations/univariate", "curves"),
                   "dr2_": ("relations/bivariate/fitted", "surfaces"),
                   "lr2_": ("relations/lofted", None),
                   "drn_": ("relations/multivariate/fitted", "hypersurfaces"),
                   "lr3_": ("relations/multivariate/lofted", "hypersurfaces")}


def _physical(values, log):
    return np.power(10.0, values) if log else values


def _parametric_box(surface, log_x1, log_x2, n=61):
    """The (x1, x2) bounding box of a parametric surface, physical: its map sampled on a
    parameter grid that includes the edges."""
    u = np.linspace(surface.tu[surface.ku], surface.tu[-surface.ku - 1], n)
    v = np.linspace(surface.tv[surface.kv], surface.tv[-surface.kv - 1], n)
    box = []
    for tck, log in ((surface._tck_x1, log_x1), (surface._tck_x2, log_x2)):
        values = bisplev(u, v, tck)
        box.append(_physical(np.array([values.min(), values.max()]), log))
    return np.array(box)


def _surface_options(options):
    """The model's tuning arguments in the parametric surface evaluator's terms."""
    def limit(name, default):
        value = options.get(name)
        return (value is not None), (default if value is None else value)

    limit_distance, distance_threshold = limit("max_distance", 0.5)
    limit_consistency, consistency_threshold = limit("max_curvature_ratio", 0.5)
    limit_steepness, steepness_threshold = limit("max_steepness", 10.0)
    return dict(tol=options["tol"], max_iter=options["max_iter"],
                limit_distance=limit_distance, distance_threshold=distance_threshold,
                limit_consistency=limit_consistency,
                consistency_threshold=consistency_threshold,
                limit_steepness=limit_steepness, steepness_threshold=steepness_threshold)


class _Model:
    """
    What every SplineCloud model shares: metadata, the evaluation contract, extrapolation
    policies, data and accuracy. Subclasses set ``ndim`` and the evaluation by form.

    Metadata (None where the API doesn't provide it): ``uid``, ``name``, ``description``,
    ``form`` ("explicit" or "parametric"), ``relation_uid``, ``relation_name``, ``ndim``,
    ``input_labels``, ``y_label``, ``labels`` (inputs, then y), ``scales`` (inputs, then y:
    "Linear" or "Logarithmic"), ``domain``, and the fit report ``method``, ``fit_params``,
    ``accuracy``, ``fit_status``. ``spline`` is the evaluator.
    """

    ndim = None
    _kind = "model"

    def _init_metadata(self, data, extrapolate):
        self.uid = data.get("uid")
        self.name = data.get("name")
        self.description = data.get("description")
        self.form = data.get("form") or EXPLICIT
        self.relation_uid = data.get("relation_uid")
        self.relation_name = data.get("relation_name")
        self.method = data.get("method")
        self.fit_params = data.get("fit_params")
        self.accuracy = data.get("accuracy")
        self.fit_status = data.get("fit_status")
        self.excluded_points = None     ## set by load_data()
        self.extrapolate = self._default_policy(data, extrapolate)

    def _default_policy(self, data, extrapolate):
        ## explicit splines carry the policy the server suggests
        suggested = (data.get("spline") or {}).get("extrapolation") if self.form == EXPLICIT \
            else None
        policy = extrapolate or suggested or "none"
        self._check_policy(policy)
        return policy

    @classmethod
    def _derived(cls, spline, form, input_labels, y_label, scales, extrapolate, **metadata):
        """A model built from an evaluator (a slice of another model), not from the API."""
        model = cls.__new__(cls)
        model._init_metadata(dict(metadata, form=form), extrapolate)
        model.spline = spline
        model.input_labels, model.y_label, model.scales = input_labels, y_label, scales
        return model

    def __repr__(self):
        inputs = ", ".join(str(label) for label in self.input_labels)
        return (f"<{type(self).__name__} {self.uid or ''} {self.name or ''!r}: "
                f"{self.y_label} = f({inputs}), {self.form}>")

    @property
    def labels(self):
        """``[x1 label, ..., xn label, y label]``."""
        return list(self.input_labels) + [self.y_label]

    def axis_index(self, axis) -> int:
        """An input by its index or its label."""
        if isinstance(axis, (int, np.integer)):
            if not 0 <= axis < self.ndim:
                raise ValueError(f"Input {axis} doesn't exist (inputs 0 .. {self.ndim - 1})")
            return int(axis)
        if axis in self.input_labels:
            if list(self.input_labels).count(axis) > 1:
                raise ValueError(f"Several inputs are labelled {axis!r}: use the index")
            return list(self.input_labels).index(axis)
        raise ValueError(f"No input labelled {axis!r} (inputs: {self.input_labels})")

    ## ------------------------------------------------------- policies and options

    def _unsupported_policies(self):
        return ()

    def _check_policy(self, policy):
        if policy not in EXTRAPOLATION_POLICIES:
            raise ValueError(f"Invalid extrapolation policy {policy!r}: use one of "
                             f"{EXTRAPOLATION_POLICIES}")
        if policy in self._unsupported_policies():
            raise ValueError(f"Extrapolation {policy!r} isn't defined for {self._what()}")

    def _policy(self, extrapolate):
        policy = self.extrapolate if extrapolate is None else extrapolate
        self._check_policy(policy)
        return policy

    def _what(self):
        return f"this {self.form} {self._kind}"

    def _option_defaults(self):
        return {}

    def _options(self, options):
        defaults = self._option_defaults()
        for name in options:
            if name in defaults:
                continue
            if name in VOLUME_OPTIONS:
                where = ("lofted volumes" if name == "max_x3_distance"
                         else "parametric models")
                raise TypeError(f"{name} applies to {where}; this {self._kind} is {self.form}")
            raise TypeError(f"Unexpected keyword argument {name!r}")
        return dict(defaults, **options)

    ## ------------------------------------------------------------- evaluation

    def _points(self, points):
        points = np.asarray(points, dtype=float)
        if self.ndim == 1 and points.ndim <= 1:
            points = points.reshape(-1, 1)
        points = np.atleast_2d(points)
        if points.ndim != 2 or points.shape[1] != self.ndim:
            raise ValueError(f"Expected points of shape (m, {self.ndim}), got {points.shape}")
        return points

    def __call__(self, *xs, extrapolate=None, **options):
        """
        y at ``(x1, ..., xn)``, pointwise with NumPy broadcasting: a float for scalars,
        else an array of the broadcast shape. NaN outside the model unless extrapolated.
        """
        if len(xs) != self.ndim:
            raise TypeError(f"Expected {self.ndim} inputs, got {len(xs)}")
        arrays = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])
        shape = arrays[0].shape
        y = self.eval(np.stack([a.ravel() for a in arrays], axis=-1), extrapolate=extrapolate,
                      **options)
        return float(y[0]) if shape == () else y.reshape(shape)

    def eval(self, points, extrapolate=None, **options):
        """
        y at ``(m, n)`` points (``(m,)`` for a curve): an ``(m,)`` array, NaN outside the
        model unless extrapolated.

        ``extrapolate``: None (the model's ``extrapolate`` policy), "none", "linear",
        "clamp" or "polynomial". Parametric models also take keyword-only tuning arguments
        (``tol``, ``max_iter``, ``max_distance``, ``max_curvature_ratio``,
        ``max_steepness``; lofted volumes ``max_x3_distance``).
        """
        return self._eval(self._points(points), self._policy(extrapolate),
                          self._options(options))

    def eval_grid(self, *axes, extrapolate=None, **options):
        """y on the outer product of one 1-D array per input: shape
        ``(len(ax1), ..., len(axn))``."""
        if len(axes) != self.ndim:
            raise TypeError(f"Expected {self.ndim} axes, got {len(axes)}")
        axes = [np.atleast_1d(np.asarray(a, dtype=float)) for a in axes]
        return self._eval_grid(axes, self._policy(extrapolate), self._options(options))

    def _eval_grid(self, axes, policy, options):
        mesh = np.meshgrid(*axes, indexing="ij")
        points = np.stack([m.ravel() for m in mesh], axis=-1)
        return self._eval(points, policy, options).reshape(mesh[0].shape)

    def grad(self, points, extrapolate=None, **options):
        """The gradient dy/dx_i at ``(m, n)`` points: an ``(m, n)`` array, physical units."""
        return self._grad(self._points(points), self._policy(extrapolate),
                          self._options(options))

    def slice(self, fixed):
        """
        The lower-dimensional model with some inputs fixed: ``{input: value}``, an input
        by its label or index, e.g. ``hs.slice({"Pr": 7.0})``. Inputs keep their order.
        """
        if not fixed:
            raise ValueError("Fix at least one input")
        fixed = {self.axis_index(axis): float(value) for axis, value in fixed.items()}
        if len(fixed) >= self.ndim:
            raise ValueError("Leave at least one input free")
        return self._slice(fixed)

    ## explicit models: one implementation for every number of inputs

    def _explicit_eval(self, points, policy, options):
        return self.spline.eval_points(points, extrapolate=policy)

    def _explicit_grad(self, points, policy, options):
        return self.spline.grad(points, extrapolate=policy)

    def _explicit_slice(self, fixed):
        spline = self.spline.slice(fixed)
        free = [i for i in range(self.ndim) if i not in fixed]
        name = ", ".join(f"{self.input_labels[i]} = {v:g}" for i, v in sorted(fixed.items()))
        cls = _MODEL_CLASSES[len(free)]
        return cls._derived(
            spline, EXPLICIT, [self.input_labels[i] for i in free], self.y_label,
            [self.scales[i] for i in free] + [self.scales[-1]], self.extrapolate,
            name=f"{self.name} at {name}", relation_uid=self.relation_uid,
            relation_name=self.relation_name)

    ## ------------------------------------------------------- data and accuracy

    def load_relation(self):
        """The relation behind the model, as the API returns it (a dict): its column
        mapping, masks and sibling models."""
        if not self.relation_uid:
            raise ValueError(f"This {self._kind} has no relation to load")
        route, _models = RELATION_ROUTES[self.relation_uid[:4]]
        return _get_json(api_url() + f"/{route}/{self.relation_uid}/",
                         params={"spline": "native"}, what="relation")

    def load_data(self):
        """
        The points the model was built from: ``labels, data`` with ``data`` an
        ``(N, n + 1)`` array of ``[x1, ..., xn, y]``. ``excluded_points`` marks the points
        left out of the fit (None when nothing is excluded).
        """
        raise NotImplementedError

    def fit_accuracy(self, points=None, method="RMSE", weights=None) -> float:
        """
        RMSE, MSE or MAE of the model against ``(N, n + 1)`` points ``[x1, ..., xn, y]``,
        or against the points it was built from (``load_data``, without the excluded ones).
        Points the model doesn't reach (NaN) are left out.
        """
        if points is None:
            _labels, points = self.load_data()
            if self.excluded_points is not None:
                points = points[~self.excluded_points]
        points = np.asarray(points, dtype=float)
        weights = np.ones(len(points)) if weights is None else np.asarray(weights, float)
        residuals = weights * (points[:, self.ndim] - self.eval(points[:, :self.ndim]))
        residuals = residuals[np.isfinite(residuals)]
        if method in ("RMSE", "MSE"):
            error = float(np.mean(residuals ** 2))
            return math.sqrt(error) if method == "RMSE" else error
        if method == "MAE":
            return float(np.mean(np.abs(residuals)))
        raise ValueError(f"Invalid method {method!r}: use 'RMSE', 'MSE' or 'MAE'")


class SplineCurve(_Model):
    """
    A spline curve y = f(x) (``spl_`` uids): explicit (a function of x) or parametric
    (drawn freely, evaluated by inverting x(t)).

    ``subset_uid`` is the subset the curve was fitted to; ``method`` its curve type
    (e.g. "smooth-bspl"), ``degree`` its degree.
    """

    ndim = 1
    _kind = "curve"

    def __init__(self, data, extrapolate=None):
        self.form = data.get("form") or PARAMETRIC
        params = data["spline"]
        labels = data.get("labels") or {}
        self.input_labels = [labels.get("xlabel")]
        self.y_label = labels.get("ylabel")
        self.scales = [data.get("scale_x") or "Linear", data.get("scale_y") or "Linear"]
        if self.form == EXPLICIT:
            if "v" not in params:
                raise ValueError("The server returned this explicit curve in the legacy "
                                 "parametric form instead of the explicit schema")
            self.spline = ExplicitSpline.from_json(params)
        elif self.form == PARAMETRIC:
            c = np.asarray(params["c"], dtype=float)
            self.spline = ParametricCurve((np.asarray(params["t"]), c[:, 0], c[:, 1],
                                           params["k"]),
                                          log_x=self.scales[0] == LOG,
                                          log_y=self.scales[1] == LOG)
        else:
            raise ValueError(f"Unsupported curve form {self.form!r}: upgrade splinecloud")
        self._init_metadata(dict(data, method=data.get("curve_type")), extrapolate)
        self.subset_uid = data.get("subset_uid")
        self.degree = data.get("degree")
        ## the relation's columns and exclusion mask (servers before 2026-12 leave them out)
        self._columns = (data.get("colnum_x"), data.get("colnum_y"))
        self._excluded = data.get("excluded_points")

    ## parametric: x(t) is inverted on its monotonic pieces; the curve spans x(t0) .. x(t1)

    def _x_range(self):
        intervals = self.spline.spline_x.ppoly.pintervals
        return sorted((intervals[0][0], intervals[-1][1]))

    def _derivatives(self):
        if not hasattr(self, "_dxdt"):
            for name, ppoly in (("_dxdt", self.spline.spline_x.ppoly),
                                ("_dydt", self.spline.spline_y.ppoly)):
                setattr(self, name, PPoly(ppoly.c, ppoly.x, extrapolate=True).derivative())
        return self._dxdt, self._dydt

    def _parametric_point(self, x, policy):
        """(t, slope in scaled space or None, x used) at a scaled x; t None when refused."""
        lo, hi = self._x_range()
        tol = RANGE_RTOL * (hi - lo)
        outside = x < lo - tol or x > hi + tol
        ppoly_x = self.spline.spline_x.ppoly
        if not outside or policy == "none":
            return ppoly_x.evalinv(x, extrapolate=False), x
        if policy == "polynomial":
            return ppoly_x.evalinv(x, extrapolate=True), x
        end = lo if x < lo else hi                          ## clamp, linear: from the end
        return ppoly_x.evalinv(end, extrapolate=False), end

    def _scaled(self, x):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log10(x) if self.scales[0] == LOG else x

    def _eval(self, points, policy, options):
        if self.form == EXPLICIT:
            return self._explicit_eval(points, policy, options)
        dxdt, dydt = self._derivatives()
        y = np.full(len(points), np.nan)
        for i, x in enumerate(self._scaled(points[:, 0])):
            if not np.isfinite(x):
                continue
            t, at = self._parametric_point(x, policy)
            if t is None:
                continue
            value = float(self.spline.spline_y.ppoly(t))
            if policy == "linear" and at != x:
                value += float(dydt(t) / dxdt(t)) * (x - at)
            y[i] = value
        return _physical(y, self.scales[1] == LOG)

    def _grad(self, points, policy, options):
        if self.form == EXPLICIT:
            return self._explicit_grad(points, policy, options)
        dxdt, dydt = self._derivatives()
        g = np.full(len(points), np.nan)
        y = self._eval(points, policy, options)
        for i, x in enumerate(self._scaled(points[:, 0])):
            if not np.isfinite(x) or not np.isfinite(y[i]):
                continue
            t, at = self._parametric_point(x, policy)
            g[i] = 0.0 if (policy == "clamp" and at != x) else float(dydt(t) / dxdt(t))
        if self.scales[1] == LOG:
            g = g * y * math.log(10)
        if self.scales[0] == LOG:
            g = g / (points[:, 0] * math.log(10))
        return g[:, None]

    def _slice(self, fixed):
        raise ValueError("A curve has a single input: nothing to slice")

    @property
    def domain(self):
        """``[[x_min, x_max]]``, physical."""
        if self.form == EXPLICIT:
            return self.spline.domain
        return _physical(np.array([self._x_range()]), self.scales[0] == LOG)

    def load_data(self):
        """The ``[x, y]`` points the curve was fitted to: the relation's x and y columns of
        its subset (rows with a gap skipped), with ``excluded_points`` lined up with them."""
        columns, excluded = self._columns, self._excluded
        if None in columns:                     ## an older server: ask the relation
            relation = self.load_relation()
            columns = (relation["colnum_x"], relation["colnum_y"])
            excluded = relation.get("excluded_points")
        _labels, table = load_subset(self.subset_uid)
        data = _long_form(table, columns)
        self.excluded_points = _mask(excluded, len(data))
        return self.labels, data


class SplineSurface(_Model):
    """
    A spline surface y = f(x1, x2) (``srf_`` uids): explicit (fitted to a table of points on
    SplineCloud), or parametric (lofted through curves).

    Surface metadata: ``surface_type``, ``response_axis`` and ``variables`` (which variable
    of a lofted or stacked relation the surface models), ``subset_uids``, and after
    ``load_data()``: ``data_format`` ("vector", "matrix" or "stacked") and ``sources``
    (the subsets of a stacked relation).
    """

    ndim = 2
    _kind = "surface"

    def __init__(self, data, extrapolate=None):
        self.form = data.get("form") or PARAMETRIC
        params = data["spline"]
        labels = data.get("labels") or {}
        self.input_labels = [labels.get("x1"), labels.get("x2")]
        self.y_label = labels.get("y")
        self.scales = list(params.get("scales") or [data.get("scale_x1") or "Linear",
                                                    data.get("scale_x2") or "Linear",
                                                    data.get("scale_y") or "Linear"])
        if self.form == EXPLICIT:
            if params.get("v") != 1 or params.get("nx") != 2 or params.get("ny", 1) != 1:
                raise ValueError("An explicit surface needs the explicit schema v1 with nx = 2")
            self.spline = ExplicitSpline.from_json(params)
        elif self.form == PARAMETRIC:
            if params.get("v") != PARAMETRIC_SURFACE_VERSION or \
                    params.get("form", PARAMETRIC) != PARAMETRIC:
                raise ValueError("Unsupported parametric surface payload (schema version {}): "
                                 "this client reads the parametric surface schema v1"
                                 .format(params.get("v")))
            log_x1, log_x2, log_y = (scale == LOG for scale in self.scales)
            self.spline = ParametricSurface(
                params["tu"], params["tv"], np.asarray(params["cp"], dtype=float),
                int(params["ku"]), int(params["kv"]), w=params.get("w"),
                log_x1=log_x1, log_x2=log_x2, log_y=log_y)
        else:
            raise ValueError(f"Unsupported surface form {self.form!r}: upgrade splinecloud")
        self._init_metadata(dict(data, relation_uid=data.get("relation_uid")
                                 or data.get("data_relation_uid")), extrapolate)
        self.surface_type = data.get("surface_type")
        self.response_axis = data.get("response_axis")
        self.variables = data.get("variables")
        self.subset_uids = data.get("subset_uids") or []
        self.x2_values = data.get("x2_values") or []
        self.curve_uids = data.get("curve_uids") or []
        self.data_format = None
        self.sources = None

    def _option_defaults(self):
        return SURFACE_OPTIONS if self.form == PARAMETRIC else {}

    def _parametric_args(self, policy, options):
        return dict(_surface_options(options), extrapolate=policy != "none",
                    extrapolation_order=SURFACE_EXTRAPOLATION_ORDER.get(policy, 2))

    def _eval(self, points, policy, options):
        if self.form == EXPLICIT:
            return self._explicit_eval(points, policy, options)
        args = self._parametric_args(policy, options)
        y = np.full(len(points), np.nan)
        for i, (x1, x2) in enumerate(points):
            value = self.spline.eval_point(x1, x2, **args)
            if value is not None:
                y[i] = value
        return y

    def _eval_grid(self, axes, policy, options):
        if self.form == EXPLICIT:
            return super()._eval_grid(axes, policy, options)
        return self.spline.eval_grid(axes[0], axes[1], **self._parametric_args(policy, options))[2]

    def _grad(self, points, policy, options):
        if self.form == EXPLICIT:
            return self._explicit_grad(points, policy, options)
        args = self._parametric_args(policy, options)
        g = np.full((len(points), 2), np.nan)
        for i, (x1, x2) in enumerate(points):
            value, gradient = self.spline.eval_point(x1, x2, compute_gradients=True, **args)
            if value is not None and gradient[0] is not None:
                g[i] = gradient
        return g

    def _slice(self, fixed):
        if self.form == EXPLICIT:
            return self._explicit_slice(fixed)
        raise NotImplementedError("Slicing a parametric surface isn't supported yet")

    @property
    def domain(self):
        """``[[x1_min, x1_max], [x2_min, x2_max]]``, physical; the bounding box of a
        parametric surface."""
        if self.form == EXPLICIT:
            return self.spline.domain
        return _parametric_box(self.spline, self.scales[0] == LOG, self.scales[1] == LOG)

    def _load_subsets(self):
        return [load_subset(uid) for uid in self.subset_uids]

    def load_data(self):
        """
        The ``[x1, x2, y]`` points the surface was built from.

        Explicit surfaces: long-form relations read their mapped columns (rows with a gap
        skipped); grid (matrix) relations are melted into one point per filled cell, row
        by row; stacked relations read every subset, the z role from each subset's z, in
        the relation's ``sources`` order. The points line up with the relation's exclusion
        mask (``excluded_points``). Parametric (lofted) surfaces: the points of their curves'
        subsets, each at its curve's level, in the surface's roles.
        """
        if self.form == PARAMETRIC:
            roles = role_variables(self.response_axis or "y")
            data = []
            for level, (_columns, table) in zip(self.x2_values, self._load_subsets()):
                for point in table:
                    values = {"x": point[0], "y": point[1], "z": level}
                    data.append([values[roles["x1"]], values[roles["x2"]], values[roles["y"]]])
            return self.labels, np.array(data, dtype=float)

        relation = self.load_relation()
        self.data_format = relation.get("data_format", "vector")
        mapping = relation["data_mapping"]
        subsets = self._load_subsets()
        if self.data_format == "stacked":
            self.sources = relation.get("sources") or []
            tables = dict(zip(self.subset_uids, subsets))
            for source in self.sources:
                ## a subset added to the relation after this surface was fitted
                if source["subset_uid"] not in tables:
                    tables[source["subset_uid"]] = load_subset(source["subset_uid"])
            data = stack_subsets(self.sources, tables, mapping)
        elif self.data_format == "matrix":
            columns, table = subsets[0]
            data = melt_grid(columns, table, mapping)
        elif self.data_format == "vector":
            _columns, table = subsets[0]
            data = _long_form(table, (mapping["x1_idx"], mapping["x2_idx"], mapping["y_idx"]))
        else:
            raise ValueError(f"Unknown data format {self.data_format!r}")
        self.excluded_points = _mask(relation.get("excluded_points"), len(data))
        return self.labels, data


class SplineHyperSurface(_Model):
    """
    A spline hypersurface y = f(x1, ..., xn), n = 3 or 4 (``hsf_`` uids): explicit (fitted
    to a table of points on SplineCloud), or parametric - a lofted volume through 2-D models,
    the stations, at values of x3.

    Lofted volumes also have ``stations`` (``[{"x3", "surface_uid"}]`` in x3 order),
    ``x3_stations``, ``slice_at(x3)`` and ``load_station_surfaces()``. Between the stations
    they are smooth and pass through every station exactly.
    """

    _kind = "hypersurface"

    def __init__(self, data, extrapolate=None):
        self.form = data.get("form") or EXPLICIT
        params = data["spline"]
        labels = data.get("labels") or {}
        if self.form == EXPLICIT:
            if params.get("v") != 1 or (params.get("nx") or 0) < 3 or params.get("ny", 1) != 1:
                raise ValueError("An explicit hypersurface needs the explicit schema v1 with "
                                 "nx >= 3")
            self.spline = ExplicitSpline.from_json(params)
        elif self.form == PARAMETRIC:
            self.spline = ParametricVolume(params)
        else:
            raise ValueError(f"Unsupported hypersurface form {self.form!r}: "
                             "upgrade splinecloud")
        self.ndim = int(params.get("nx") or 3)
        self.input_labels = list(labels.get("inputs") or [None] * self.ndim)
        self.y_label = labels.get("y")
        self.scales = list(params.get("scales") or ["Linear"] * (self.ndim + 1))
        self._init_metadata(dict(data, relation_uid=data.get("data_relation_uid")
                                 or data.get("loft_relation_uid")), extrapolate)
        self.subset_uids = data.get("subset_uids") or []
        self.stations = list(data.get("stations") or [])
        self._station_surfaces = None

    def _option_defaults(self):
        return VOLUME_OPTIONS if self.form == PARAMETRIC else {}

    ## lofted volumes: x3 picks the cross-section (exact), (x1, x2) are evaluated on it

    @property
    def x3_stations(self):
        """The stations' x3 values (physical, ascending); a lofted volume's only."""
        return [station["x3"] for station in self.stations]

    def _x3_used(self, x3, policy, options):
        """The x3 to slice at, or None where the policy refuses x3 beyond the stations;
        "clamp" and "linear" take the nearest end of the stations' range."""
        w = self.spline.x3_to_w(x3)
        beyond = -w if w < 0 else w - 1.0
        if beyond <= RANGE_RTOL:
            return x3
        if policy in ("clamp", "linear"):
            return min(max(x3, self.spline.x3_bounds[0]), self.spline.x3_bounds[1])
        if policy == "polynomial" and beyond <= options["max_x3_distance"]:
            return x3
        return None

    def _section_args(self, policy, options):
        return dict(_surface_options(options), extrapolate=policy != "none",
                    extrapolation_order=SURFACE_EXTRAPOLATION_ORDER.get(policy, 2))

    ## "linear" beyond the stations: the first-order Taylor step along x3 from the nearest
    ## end of the stations' range, in scaled space (log10 on log axes), as curves and
    ## surfaces extrapolate

    def _scaled(self, value, axis):
        return math.log10(value) if self.scales[axis] == LOG else value

    def _to_scaled_slopes(self, y, gradient, point):
        """A physical gradient at a physical point in scaled space (dY/dX_i)."""
        slopes = np.array(gradient, dtype=float)
        if self.scales[3] == LOG:
            slopes /= y * LN10
        for axis in range(3):
            if self.scales[axis] == LOG:
                slopes[axis] *= point[axis] * LN10
        return slopes

    def _boundary_slopes(self, x1, x2, x3_end, args):
        """Y and (dY/dX1, dY/dX2, dY/dX3) at (x1, x2) on the station at x3_end, scaled;
        None where refused."""
        y, gradient = self.spline.eval_point(x1, x2, x3_end, compute_gradients=True,
                                             w_distance_threshold=np.inf, **args)
        if y is None or any(g is None or not np.isfinite(g) for g in gradient):
            return None
        return self._scaled(y, 3), self._to_scaled_slopes(y, gradient, (x1, x2, x3_end))

    def _linear_x3(self, x1, x2, x3, x3_end, args, compute_gradients=False):
        """
        y beyond the stations under "linear": Y = Y_e + dY/dX3_e (X3 - X3_e), where e is the
        point at (x1, x2) on the nearest station. With ``compute_gradients`` also the
        physical gradient: dY/dX3 is dY/dX3_e, and dY/dX1, dY/dX2 take dY/dX3_e's own
        change with them (central differences). None (gradient: NaN) where refused.
        """
        boundary = self._boundary_slopes(x1, x2, x3_end, args)
        if boundary is None:
            return (None, np.full(3, np.nan)) if compute_gradients else None
        y_e, slopes = boundary
        step = self._scaled(x3, 2) - self._scaled(x3_end, 2)
        y = y_e + slopes[2] * step
        if self.scales[3] == LOG:
            y = 10.0 ** y
        if not compute_gradients:
            return y

        scaled = [self._scaled(x1, 0), self._scaled(x2, 1)]
        extent = self.spline.slice_at(x3_end)._extent
        total = slopes.copy()
        for axis in range(2):
            h = LINEAR_X3_GRADIENT_STEP * (extent[axis] or 1.0)
            ends = []
            for sign in (1.0, -1.0):
                shifted = list(scaled)
                shifted[axis] += sign * h
                physical = [10.0 ** v if self.scales[i] == LOG else v
                            for i, v in enumerate(shifted)]
                side = self._boundary_slopes(*physical, x3_end, args)
                ends.append(None if side is None else side[1][2])
            if ends[0] is not None and ends[1] is not None:
                total[axis] += step * (ends[0] - ends[1]) / (2 * h)
            elif ends[0] is not None or ends[1] is not None:
                total[axis] += step * ((ends[0] - slopes[2]) / h if ends[0] is not None
                                       else (slopes[2] - ends[1]) / h)
            else:
                total[axis] = np.nan

        ## back to physical units at the point
        gradient = total * (y * LN10 if self.scales[3] == LOG else 1.0)
        for axis, value in enumerate((x1, x2, x3)):
            if self.scales[axis] == LOG:
                gradient[axis] /= value * LN10
        return y, gradient

    def _eval(self, points, policy, options):
        if self.form == EXPLICIT:
            return self._explicit_eval(points, policy, options)
        args = self._section_args(policy, options)
        y = np.full(len(points), np.nan)
        for i, (x1, x2, x3) in enumerate(points):
            used = self._x3_used(x3, policy, options)
            if used is None:
                continue
            if policy == "linear" and used != x3:
                value = self._linear_x3(x1, x2, x3, used, args)
            else:
                value = self.spline.slice_at(used, extrapolate=True).eval_point(x1, x2, **args)
            if value is not None:
                y[i] = value
        return y

    def _eval_grid(self, axes, policy, options):
        if self.form == EXPLICIT:
            return super()._eval_grid(axes, policy, options)
        args = self._section_args(policy, options)
        Y = np.full([len(a) for a in axes], np.nan)
        for k, x3 in enumerate(axes[2]):
            used = self._x3_used(x3, policy, options)
            if used is None:
                continue
            if policy == "linear" and used != x3:
                for i, j in np.ndindex(len(axes[0]), len(axes[1])):
                    value = self._linear_x3(axes[0][i], axes[1][j], x3, used, args)
                    if value is not None:
                        Y[i, j, k] = value
            else:
                section = self.spline.slice_at(used, extrapolate=True)
                Y[:, :, k] = section.eval_grid(axes[0], axes[1], **args)[2]
        return Y

    def _grad(self, points, policy, options):
        """
        Lofted volumes: dy/dx1, dy/dx2 from the cross-section at x3 (its extrapolated
        gradient beyond its (x1, x2) range), dy/dx3 at fixed (x1, x2). Beyond the stations
        "polynomial" gives the extended polynomial's derivative, "clamp" dy/dx3 = 0 (y no
        longer depends on x3), "linear" the Taylor step's (see _linear_x3); NaN where the
        point is refused.
        """
        if self.form == EXPLICIT:
            return self._explicit_grad(points, policy, options)
        args = self._section_args(policy, options)
        g = np.full((len(points), 3), np.nan)
        for i, (x1, x2, x3) in enumerate(points):
            used = self._x3_used(x3, policy, options)
            if used is None:
                continue
            if policy == "linear" and used != x3:
                g[i] = self._linear_x3(x1, x2, x3, used, args, compute_gradients=True)[1]
                continue
            ## _x3_used has checked the distance beyond the stations already
            value, gradient = self.spline.eval_point(x1, x2, used, compute_gradients=True,
                                                     w_distance_threshold=np.inf, **args)
            if value is None:
                continue
            g[i] = [np.nan if d is None else d for d in gradient]
            if used != x3:
                g[i, 2] = 0.0
        return g

    def _slice(self, fixed):
        if self.form == EXPLICIT:
            return self._explicit_slice(fixed)
        if list(fixed) != [2]:
            raise NotImplementedError("A lofted volume slices along x3 only: use slice_at(x3)")
        return self.slice_at(fixed[2])

    def slice_at(self, x3, extrapolate=None):
        """
        The lofted volume's exact cross-section at x3, a parametric SplineSurface over
        (x1, x2). Beyond the stations it follows the extrapolation policy: "none" raises
        ValueError, "clamp" gives the outermost station's surface, "polynomial" extends
        the volume (up to ``max_x3_distance`` of the stations' range). "linear" raises
        NotImplementedError there: its step along x3 at fixed (x1, x2) isn't a parametric
        surface (evaluate the volume instead).
        """
        if self.form != PARAMETRIC:
            raise ValueError("slice_at is for lofted volumes: use slice({input: value})")
        policy = self._policy(extrapolate)
        x3 = float(x3)
        used = self._x3_used(x3, policy, VOLUME_OPTIONS)
        if used is None:
            raise ValueError(f"x3 = {x3:g} lies beyond the stations "
                             f"{tuple(self.spline.x3_bounds)} (extrapolate={policy!r})")
        if policy == "linear" and used != x3:
            raise NotImplementedError(
                f"x3 = {x3:g} lies beyond the stations {tuple(self.spline.x3_bounds)}: a "
                "lofted volume's linear extension isn't a parametric surface there. Evaluate "
                "the volume (eval, eval_grid), or slice with extrapolate='clamp' or "
                "'polynomial'")
        section = self.spline.slice_at(used, extrapolate=True)
        label = self.input_labels[2]
        return SplineSurface._derived(
            section, PARAMETRIC, self.input_labels[:2], self.y_label,
            [self.scales[0], self.scales[1], self.scales[3]], self.extrapolate,
            name=f"{self.name} at {label} = {x3:g}", relation_uid=self.relation_uid,
            relation_name=self.relation_name)

    def load_station_surfaces(self):
        """The stations' surfaces (SplineSurface models, in x3 order; cached)."""
        if self.form != PARAMETRIC:
            raise ValueError("Only lofted volumes have stations")
        if self._station_surfaces is None:
            self._station_surfaces = [load_model(station["surface_uid"])
                                      for station in self.stations]
        return self._station_surfaces

    @property
    def domain(self):
        """``(n, 2)`` ``[min, max]`` per input, physical; for a lofted volume the bounding
        box of its stations' cross-sections and the stations' x3 range."""
        if self.form == EXPLICIT:
            return self.spline.domain
        boxes = [_parametric_box(self.spline.slice_at(x3, extrapolate=True),
                                 self.scales[0] == LOG, self.scales[1] == LOG)
                 for x3 in self.x3_stations or self.spline.x3_bounds]
        lo = np.min([box[:, 0] for box in boxes], axis=0)
        hi = np.max([box[:, 1] for box in boxes], axis=0)
        return np.vstack([np.column_stack([lo, hi]), [self.spline.x3_bounds]])

    def load_data(self):
        """
        The ``[x1, ..., xn, y]`` points the hypersurface was built from: an explicit one's
        relation columns (rows with a gap skipped; ``excluded_points`` lines up with them),
        a lofted volume's station points, each with its station's x3.
        """
        if self.form == PARAMETRIC:
            parts = []
            for x3, surface in zip(self.x3_stations, self.load_station_surfaces()):
                _labels, points = surface.load_data()
                parts.append(np.insert(points, 2, x3, axis=1))
            self.excluded_points = None
            return self.labels, (np.concatenate(parts) if parts
                                 else np.empty((0, self.ndim + 1)))

        relation = self.load_relation()
        mapping = relation["data_mapping"]
        _columns, table = load_subset(self.subset_uids[0])
        data = _long_form(table, list(mapping["input_idx"]) + [mapping["y_idx"]])
        self.excluded_points = _mask(relation.get("excluded_points"), len(data))
        return self.labels, data


_MODEL_CLASSES = {1: SplineCurve, 2: SplineSurface, 3: SplineHyperSurface,
                  4: SplineHyperSurface}
_PREFIX_CLASSES = {"spl_": SplineCurve, "srf_": SplineSurface, "hsf_": SplineHyperSurface}


def _relation_error(uid):
    """The error for a relation uid passed to load_model, listing its models if it can."""
    route, key = RELATION_ROUTES[uid[:4]]
    models = []
    if key:
        try:
            models = _get_json(api_url() + f"/{route}/{uid}/").get(key) or []
        except Exception:                       ## the error is the point; listing is a bonus
            models = []
    listed = ", ".join(f"{m.get('uid')} ({m.get('name')})" for m in models
                       if isinstance(m, dict) and m.get("uid"))
    return ValueError(f"{uid} is a relation, not a model: load one of its models"
                      + (f": {listed}" if listed else " (their uids are on SplineCloud)"))


def load_model(uid_or_url, extrapolate=None):
    """
    Load a SplineCloud model by its uid or API URL: a curve (``spl_``, SplineCurve), a
    surface (``srf_``, SplineSurface) or a hypersurface / lofted volume (``hsf_``,
    SplineHyperSurface).

    ``extrapolate`` sets the model's default extrapolation policy ("none", "linear",
    "clamp", "polynomial"); None keeps the policy the server suggests ("none" if none).
    """
    uid = _uid_from(uid_or_url)
    prefix = uid[:4]
    if prefix in RELATION_ROUTES:
        raise _relation_error(uid)
    if prefix == "sbt_":
        raise ValueError(f"{uid} is a subset, not a model: use load_subset")
    if prefix not in MODEL_ROUTES or ("/" not in uid_or_url and len(uid) != 16):
        raise ValueError(f"Can't load {uid!r}: expected a model uid (spl_, srf_ or hsf_ and "
                         "16 characters)")
    url = (uid_or_url if "/" in uid_or_url
           else api_url() + f"/{MODEL_ROUTES[prefix]}/{uid}/")
    ## spline=native: explicit curves in the explicit schema (without it the API returns every
    ## curve in the legacy parametric form)
    data = _get_json(url, params={"spline": "native"}, what=MODEL_ROUTES[prefix][:-1])
    return _PREFIX_CLASSES[prefix](data, extrapolate=extrapolate)
