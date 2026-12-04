"""
Lofted spline volumes served by SplineCloud: y = f(x1, x2, x3) as a parametric B-spline
volume, the parametric volume schema v1 (contract C.7):

    {"v": 1, "nx": 3, "ny": 1, "form": "parametric",
     "tu", "tv", "tw", "ku", "kv", "kw",
     "cp": [nu][nv][nw][4] = [x1, x2, x3, y],  "w": [nu][nv][nw] (all 1),
     "x3_range": [x3 of the first station, x3 of the last], "scales": [x1, x2, x3, y]}

Control points and x3_range are in scaled space (log10 on "Logarithmic" axes). The
volume is lofted through 2-D models (stations) so that x3 is exactly affine in w:

    x3(u, v, w) = x3_range[0] + w * (x3_range[1] - x3_range[0])

Evaluation therefore takes w straight from x3 and inverts only the slice at that w
(an exact ParametricSurface) for (x1, x2) -> (u, v). Values in and out are
physical; log axes are handled.
"""
import numpy as np
from scipy.interpolate import BSpline, bisplev

from .parametric_surface import ParametricSurface


VOLUME_SCHEMA_VERSION = 1
LOG = "Logarithmic"
LN10 = np.log(10.0)
## cross-sections kept per volume (slices at the most recent w values)
SLICE_CACHE_SIZE = 64
## the w step of dy/dx3 where (x1, x2) lie outside the slice (central difference)
W_STEP = 1e-4


class ParametricVolume:
    """
    A parametric spline volume (C.7) evaluated at physical (x1, x2, x3).

    - ``eval(x1, x2, x3)``: a float for scalars; for array-likes the outer-product grid,
      shape ``(len(x1), len(x2), len(x3))``, NaN where evaluation is refused
    - ``eval_point(x1, x2, x3)``: one point (None when refused); with ``compute_gradients``
      also ``(dy/dx1, dy/dx2, dy/dx3)``
    - ``slice_at(x3)``: the exact surface at x3, a ParametricSurface

    Without ``extrapolate``, x3 is clamped to the stations' range, and (x1, x2) outside the
    slice give None (NaN in grids), as for lofted surfaces. With it, x3 may leave the range by up to ``w_distance_threshold``
    (a share of the range; farther is refused) and (x1, x2) are extrapolated by the
    slice (ParametricSurface.eval_point, with its reliability options).
    """

    def __init__(self, payload):
        if payload.get("v") != VOLUME_SCHEMA_VERSION:
            raise ValueError(f"Unsupported volume schema version: {payload.get('v')}")
        if payload.get("form") != "parametric":
            raise ValueError("ParametricVolume needs a parametric volume payload")
        if payload.get("nx") != 3 or payload.get("ny", 1) != 1:
            raise ValueError("A parametric volume has 3 inputs and 1 output")

        self.tu = np.asarray(payload["tu"], dtype=float)
        self.tv = np.asarray(payload["tv"], dtype=float)
        self.tw = np.asarray(payload["tw"], dtype=float)
        self.ku, self.kv, self.kw = int(payload["ku"]), int(payload["kv"]), int(payload["kw"])
        self.cp = np.asarray(payload["cp"], dtype=float)            ## (nu, nv, nw, 4)
        sizes = tuple(len(t) - k - 1 for t, k in ((self.tu, self.ku), (self.tv, self.kv),
                                                 (self.tw, self.kw)))
        if self.cp.shape != sizes + (4,):
            raise ValueError(f"Control net shape {self.cp.shape} doesn't match the knots "
                             f"{sizes + (4,)}")
        weights = payload.get("w")
        if weights is not None and not np.allclose(np.asarray(weights, dtype=float), 1.0):
            raise ValueError("Rational volumes (weights other than 1) aren't supported")

        self.x3_range = tuple(float(v) for v in payload["x3_range"])    ## scaled
        self.scales = list(payload.get("scales") or ["Linear"] * 4)
        self.log_x1, self.log_x2, self.log_x3, self.log_y = (s == LOG for s in self.scales)
        self._slices = {}
        ## the control net's w-derivative, extended beyond [0, 1] as the slices are (for
        ## dy/dx3), and the slices' derivative tcks per w
        self._dw_net = BSpline(self.tw, np.moveaxis(self.cp, 2, 0), self.kw,
                               extrapolate=True).derivative()
        self._slice_derivatives = {}

    @classmethod
    def from_json(cls, payload):
        return cls(payload)

    ## ---------------------------------------------------------------- x3 and w

    @property
    def x3_bounds(self):
        """The stations' x3 range, physical."""
        lo, hi = self.x3_range
        return (10.0 ** lo, 10.0 ** hi) if self.log_x3 else (lo, hi)

    def x3_to_w(self, x3):
        """w of a physical x3 (outside [0, 1] beyond the stations)."""
        if self.log_x3:
            if x3 <= 0:
                raise ValueError("x3 must be positive on a logarithmic axis")
            x3 = np.log10(x3)
        lo, hi = self.x3_range
        return (float(x3) - lo) / (hi - lo)

    @staticmethod
    def _w_distance(w):
        """How far w lies outside [0, 1], as a share of the stations' range."""
        return -w if w < 0.0 else (w - 1.0 if w > 1.0 else 0.0)

    ## ---------------------------------------------------------------- slices

    def _build_slice(self, w):
        ## the w basis at w (extended beyond [0, 1] for extrapolation)
        basis = BSpline.design_matrix([w], self.tw, self.kw, extrapolate=True).toarray()[0]
        cp = np.tensordot(self.cp, basis, axes=(2, 0))               ## (nu, nv, 4)
        return ParametricSurface(
            self.tu, self.tv, cp[:, :, [0, 1, 3]], self.ku, self.kv,  ## [x1, x2, y]
            log_x1=self.log_x1, log_x2=self.log_x2, log_y=self.log_y)

    def _slice_at_w(self, w):
        cached = self._slices.get(w)
        if cached is not None:
            return cached
        surface = self._build_slice(w)
        if len(self._slices) >= SLICE_CACHE_SIZE:
            self._slices.pop(next(iter(self._slices)))
        self._slices[w] = surface
        return surface

    def _slice_derivative_at_w(self, w):
        """The w-derivatives of the slice's x1, x2 and y (scaled), as bisplev tcks over the
        slice's (u, v)."""
        cached = self._slice_derivatives.get(w)
        if cached is not None:
            return cached
        net = self._dw_net(w)                                           ## (nu, nv, 4)
        tcks = tuple((self.tu, self.tv, net[:, :, axis].ravel(), self.ku, self.kv)
                     for axis in (0, 1, 3))                              ## x1, x2, y
        if len(self._slice_derivatives) >= SLICE_CACHE_SIZE:
            self._slice_derivatives.pop(next(iter(self._slice_derivatives)))
        self._slice_derivatives[w] = tcks
        return tcks

    def slice_at(self, x3, extrapolate=False):
        """
        The volume's surface at a physical x3: exact (x3 is affine in w), a
        ParametricSurface over (x1, x2) with the volume's scales. At a station it
        is that station's surface. Outside the stations' range it raises ValueError unless
        ``extrapolate`` (the boundary w polynomials extended).
        """
        w = self.x3_to_w(x3)
        if not extrapolate and self._w_distance(w) > 1e-12:
            raise ValueError(f"x3 = {x3} lies outside the stations' range {self.x3_bounds}")
        return self._slice_at_w(w)

    ## ---------------------------------------------------------------- gradients

    def _scaled_gradient(self, surface, w, u, v):
        """
        (dY/dX1, dY/dX2, dY/dX3) at the slice's parameter point (u, v), scaled space (log10
        on log axes). X1, X2: the slice's gradient, g12 = J^-T [Y_u, Y_v] with
        J = d(X1, X2)/d(u, v). X3 at fixed (X1, X2): keeping them fixed as w moves takes
        d(u, v)/dw = -J^-1 [X1_w, X2_w], so dY/dw = Y_w - g12 . [X1_w, X2_w]; X3 is affine
        in w. None where J is singular.
        """
        J = surface._jacobian(u, v)
        y_uv = np.array([surface._derivative(surface._tck_y, u, v, 1, 0),
                         surface._derivative(surface._tck_y, u, v, 0, 1)])
        try:
            g12 = np.linalg.solve(J.T, y_uv)
        except np.linalg.LinAlgError:
            return None
        x1_w, x2_w, y_w = (float(bisplev(u, v, tck)) for tck in self._slice_derivative_at_w(w))
        lo, hi = self.x3_range
        g3 = (y_w - g12[0] * x1_w - g12[1] * x2_w) / (hi - lo)
        return np.array([g12[0], g12[1], g3])

    def _dx3_to_physical(self, g3, y, x3):
        """A scaled dY/dX3 in physical units (dy/dx3), at the physical y and x3."""
        if self.log_y:
            g3 *= y * LN10
        if self.log_x3:
            g3 /= x3 * LN10
        return float(g3)

    def _gradient_point(self, surface, w, x1, x2, x3, x3_fixed, tol, max_iter, extrapolate,
                        order, options):
        """
        y and (dy/dx1, dy/dx2, dy/dx3) at physical (x1, x2, x3) on the slice at w, physical
        units; (None, (None, None, None)) where refused. Inside the slice: exact. (x1, x2)
        outside it: the slice's extrapolated value and gradient, and dy/dx3 the extrapolated
        value's own (a central difference along w: the nearest boundary point and its
        Taylor terms move with w). ``x3_fixed`` (x3 clamped to the stations): dy/dx3 = 0.
        """
        failed = (None, (None, None, None))
        sx1 = np.log10(x1) if self.log_x1 else x1
        sx2 = np.log10(x2) if self.log_x2 else x2
        solved = surface._solve_uv(sx1, sx2, tol=tol, max_iter=max_iter)
        if solved is not None:
            u, v, _J = solved
            g = self._scaled_gradient(surface, w, u, v)
            y = float(bisplev(u, v, surface._tck_y))
            if self.log_y:
                y = 10.0 ** y
            if g is None:
                return y, (np.nan, np.nan, np.nan)
            if self.log_y:
                g[:2] *= y * LN10
            if self.log_x1:
                g[0] /= x1 * LN10
            if self.log_x2:
                g[1] /= x2 * LN10
            g3 = 0.0 if x3_fixed else self._dx3_to_physical(g[2], y, x3)
            return y, (float(g[0]), float(g[1]), g3)
        if not extrapolate:
            return failed

        y, g12 = surface._extrapolate_point(sx1, sx2, compute_gradients=True, order=order,
                                            **options)
        if y is None:
            return failed
        if x3_fixed:
            return y, (g12[0], g12[1], 0.0)
        ## slices built aside, not cached: two per point would evict the ones in use
        y_lo, y_hi = (self._build_slice(w_h).eval_point(
                          x1, x2, tol=tol, max_iter=max_iter, extrapolate=True,
                          extrapolation_order=order, **options)
                      for w_h in (w - W_STEP, w + W_STEP))
        if y_lo is None or y_hi is None:
            return y, (g12[0], g12[1], np.nan)
        lo, hi = self.x3_range
        g3 = (y_hi - y_lo) / (2 * W_STEP) / (hi - lo)                  ## dy/dX3, y physical
        if self.log_x3:
            g3 /= x3 * LN10
        return y, (g12[0], g12[1], float(g3))

    ## ---------------------------------------------------------------- evaluation

    def eval_point(self, x1, x2, x3, tol=1e-10, max_iter=60, extrapolate=False,
                   w_distance_threshold=0.5,
                   limit_distance=False, limit_consistency=False, limit_steepness=False,
                   consistency_threshold=0.5, distance_threshold=0.5, steepness_threshold=10,
                   extrapolation_order=2, compute_gradients=False, return_diagnostics=False):
        """
        y at one physical (x1, x2, x3); None when extrapolation is refused. With
        ``compute_gradients``, ``(y, (dy/dx1, dy/dx2, dy/dx3))``, physical units (None for
        each where refused): dy/dx3 at fixed (x1, x2), 0 where x3 is clamped to the
        stations. ``extrapolation_order``: the slice's (x1, x2) extrapolation, 0, 1 or 2.
        """
        w = self.x3_to_w(x3)
        w_dist = self._w_distance(w)
        if not extrapolate:
            w = min(max(w, 0.0), 1.0)
        elif w_dist > w_distance_threshold:
            diagnostics = {"w": w, "w_extrapolated": True, "refused": True}
            result = (None, (None, None, None)) if compute_gradients else None
            return (result, diagnostics) if return_diagnostics else result

        options = {}
        if extrapolate:
            options = dict(limit_distance=limit_distance, limit_consistency=limit_consistency,
                           limit_steepness=limit_steepness,
                           consistency_threshold=consistency_threshold,
                           distance_threshold=distance_threshold,
                           steepness_threshold=steepness_threshold)
        surface = self._slice_at_w(w)
        if compute_gradients:
            result = self._gradient_point(surface, w, x1, x2, x3,
                                          x3_fixed=not extrapolate and w_dist > 0.0,
                                          tol=tol, max_iter=max_iter, extrapolate=extrapolate,
                                          order=extrapolation_order, options=options)
            y = result[0]
        else:
            result = y = surface.eval_point(x1, x2, tol=tol, max_iter=max_iter,
                                            extrapolate=extrapolate,
                                            extrapolation_order=extrapolation_order,
                                            **options)
        if return_diagnostics:
            return result, {"w": w, "w_extrapolated": bool(extrapolate and w_dist > 0.0),
                            "refused": y is None}
        return result

    def eval(self, x1, x2, x3, tol=1e-10, max_iter=60, extrapolate=False,
             w_distance_threshold=0.5,
             limit_distance=False, limit_consistency=False, limit_steepness=False,
             consistency_threshold=0.5, distance_threshold=0.5, steepness_threshold=10,
             extrapolation_order=2, return_diagnostics=False):
        """
        y at physical (x1, x2, x3): a float for three scalars, else the outer-product grid
        of the inputs (scalars count as length 1), shape ``(len(x1), len(x2), len(x3))``,
        NaN where refused (as ParametricSurface.eval_grid). With
        ``return_diagnostics``, also a dict per point.
        """
        params = dict(tol=tol, max_iter=max_iter, extrapolate=extrapolate,
                      w_distance_threshold=w_distance_threshold,
                      limit_distance=limit_distance, limit_consistency=limit_consistency,
                      limit_steepness=limit_steepness,
                      consistency_threshold=consistency_threshold,
                      distance_threshold=distance_threshold,
                      steepness_threshold=steepness_threshold,
                      extrapolation_order=extrapolation_order)
        if not any(hasattr(x, "__iter__") for x in (x1, x2, x3)):
            return self.eval_point(x1, x2, x3, return_diagnostics=return_diagnostics,
                                   **params)

        axes = [np.atleast_1d(np.asarray(x, dtype=float)) for x in (x1, x2, x3)]
        X1, X2, X3 = np.meshgrid(*axes, indexing="ij")
        Y = np.empty(X1.shape, dtype=float)
        diagnostics = np.empty(X1.shape, dtype=object) if return_diagnostics else None
        for idx in np.ndindex(X1.shape):
            result = self.eval_point(X1[idx], X2[idx], X3[idx],
                                     return_diagnostics=return_diagnostics, **params)
            if return_diagnostics:
                result, diagnostics[idx] = result
            Y[idx] = np.nan if result is None else result
        return (Y, diagnostics) if return_diagnostics else Y
