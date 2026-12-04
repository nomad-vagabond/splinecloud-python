# splinecloud reference

This reference covers what the [README](../README.md) leaves out: the details of each kind of model, extrapolation and its tuning arguments, the data formats of explicit surfaces, errors and configuration, and the evaluators underneath the models.

- [Loading](#loading)
- [Models: what they all have](#models-what-they-all-have)
- [Evaluation](#evaluation)
- [Extrapolation](#extrapolation)
- [Curves](#curves)
- [Surfaces](#surfaces)
- [Hypersurfaces](#hypersurfaces)
- [Lofted volumes](#lofted-volumes)
- [Data and accuracy](#data-and-accuracy)
- [Errors and configuration](#errors-and-configuration)
- [The evaluators](#the-evaluators)

## Loading

```python
from splinecloud import load_model, load_subset

model = load_model(uid_or_url, extrapolate=None)
columns, table = load_subset(uid_or_url)
```

`load_model` takes a model's ID or its API URL (`https://splinecloud.com/api/curves/spl_.../`) and returns:

| ID prefix | Class | Forms |
|---|---|---|
| `spl_` | `SplineCurve` | explicit, parametric |
| `srf_` | `SplineSurface` | explicit, parametric (lofted through curves) |
| `hsf_` | `SplineHyperSurface` | explicit, parametric (a lofted volume) |

On SplineCloud, *fitted* surfaces and hypersurfaces are explicit, and *lofted* surfaces and volumes are parametric; a curve is explicit when it is a function of x. The README compares the two forms (speed, gradients, features).

`extrapolate` sets the model's default extrapolation policy (see [Extrapolation](#extrapolation)).

- A **relation's** ID (`drl_`, `dr2_`, `lr2_`, `drn_`, `lr3_`) raises `ValueError` with the relation's models listed, e.g. `drn_... is a relation, not a model: load one of its models: hsf_... (Spline Hypersurface 1)`. A model's relation is available from the model: `model.load_relation()`.
- A **subset's** ID raises `ValueError`: subsets are data, loaded with `load_subset`.
- A model that doesn't exist or isn't public raises `SplineCloudError` (see [Errors and configuration](#errors-and-configuration)).

`load_subset` returns the subset's column headers and its table as a NumPy array: floats when every cell is a number, an object array otherwise.

## Models: what they all have

Every model has these attributes, `None` where the API doesn't provide them:

| Attribute | |
|---|---|
| `uid`, `name`, `description` | identification |
| `form` | `"explicit"` (a function evaluated directly) or `"parametric"` (evaluated by inverting a parametric map) |
| `relation_uid`, `relation_name` | the relation the model belongs to |
| `ndim` | the number of inputs |
| `input_labels`, `y_label`, `labels` | the inputs' and the output's names; `labels` is `input_labels + [y_label]` |
| `scales` | `"Linear"` or `"Logarithmic"` for each input, then the output |
| `domain` | an `(ndim, 2)` array of `[min, max]` per input, physical units; for a parametric model its bounding box |
| `method`, `fit_params`, `accuracy`, `fit_status` | the fit report: the method, its parameters, `{"r2", "rmse", "n", ...}`, and `"ok"`, `"not_converged"` or `"pending"` (the data changed after the fit) |
| `extrapolate` | the default extrapolation policy (can be changed: `model.extrapolate = "linear"`) |
| `excluded_points` | after `load_data()`: the points left out of the fit, or `None` |
| `spline` | the evaluator (see [The evaluators](#the-evaluators)) |

`repr(model)` summarizes it, e.g. `<SplineSurface srf_PeVUk8LUsP3y 'Spline Surface 1': Friction factor = f(Re, Relative roughness), explicit>`. `model.axis_index(input)` turns an input label or index into its index.

Values in and out are always physical: on logarithmic axes the spline is fitted in log10 of the values, and the conversion happens inside.

## Evaluation

| Call | Input | Returns |
|---|---|---|
| `model(x1, ..., xn)` | one value or array per input, broadcast together | a float for scalars, else an array of the broadcast shape |
| `model.eval(points)` | an `(m, n)` array (`(m,)` for a curve) | an `(m,)` array |
| `model.eval_grid(ax1, ..., axn)` | one 1-D array per input | `y` on their outer product, shape `(len(ax1), ..., len(axn))` |
| `model.grad(points)` | an `(m, n)` array | `dy/dx_i`, an `(m, n)` array, physical units |
| `model.slice({input: value, ...})` | inputs by label or index | the model with those inputs fixed |

- Every call takes `extrapolate=` and, for parametric surfaces and volumes, the [tuning arguments](#tuning-arguments-of-parametric-models). Unknown keyword arguments raise `TypeError`.
- Points the model doesn't reach give NaN.
- `slice` keeps the order of the free inputs and returns a `SplineCurve`, `SplineSurface` or `SplineHyperSurface` (with no `uid`; its `name` says what was fixed). Slicing an explicit model is exact: the fixed inputs are contracted with their B-spline basis. At least one input must stay free, and the fixed values must lie in the domain.
- Not available yet: `slice` of a parametric surface, and `slice` of a lofted volume along x1 or x2 (`NotImplementedError`).

## Extrapolation

### Policies

`extrapolate=` takes `"none"`, `"linear"`, `"clamp"` or `"polynomial"`, per call or at `load_model`. `None` (the default) is the model's `extrapolate` attribute: the policy given at load time, else the one the server suggests for an explicit model, else `"none"`.

| Policy | Explicit models | Parametric curves | Parametric surfaces | Lofted volumes |
|---|---|---|---|---|
| `"none"` | NaN outside the domain | NaN beyond the ends | NaN outside | NaN beyond the stations or outside a cross-section |
| `"clamp"` | the value at the nearest domain point | the end's value | the value at the nearest boundary point | the outermost station's cross-section; clamped within it |
| `"linear"` | first-order Taylor expansion from the nearest domain point | the end's tangent | first-order Taylor expansion from the nearest boundary point | the tangent along x3 at the outermost station, at every (x1, x2), with no distance limit; first order within a cross-section |
| `"polynomial"` | the edge polynomial pieces continued | x(t) and y(t) continued | second-order Taylor expansion from the nearest boundary point | the volume continued along x3, up to `max_x3_distance`; second order within a cross-section |

On logarithmic axes, `"linear"` is linear in log10 space, so it continues a power law exactly.

Gradients beyond the domain are the derivatives of the extrapolated values: `"clamp"` gives 0 across the domain's edge and the edge's slope along it, `"linear"` the tangent's slope, `"polynomial"` the gradient of the continued spline. Beyond a parametric surface's boundary (and a lofted volume's cross-section) they are central differences of the extrapolated value, about four times the cost of the value: the nearest boundary point moves with the inputs, so the boundary's own gradient is right across the edge only.

Extrapolation has nothing to check it against: use it near the domain, and look at what it gives. The lofted volume example in the README goes below zero a few units of `AR` beyond its first station.

### Tuning arguments of parametric models

Parametric surfaces and lofted volumes find the point of their parametric map that lies over the requested inputs with Newton's method, and extrapolate from the nearest boundary point. These keyword-only arguments tune that; passing them to an explicit model or a curve raises `TypeError`.

| Argument | Default | |
|---|---|---|
| `tol` | `1e-10` | the tolerance of the inversion |
| `max_iter` | 50 (60 for volumes) | its iteration limit |
| `max_distance` | `None` | refuse extrapolation farther than this share of the surface's diagonal from its boundary |
| `max_curvature_ratio` | `None` | refuse it where the second-order term makes more than this share of the extrapolated change (the expansion isn't converging) |
| `max_steepness` | `None` | refuse it where the boundary gradient exceeds this multiple of the surface's characteristic gradient (its y range over its x1, x2 ranges) |
| `max_x3_distance` | `0.5` | lofted volumes, `"polynomial"`: how far beyond the stations, as a share of their x3 range |

`None` means no limit. A refused point gives NaN.

## Curves

`SplineCurve` (`spl_`), y = f(x):

- **Explicit** curves are functions of x - smoothing, least-squares and interpolating fits of data ordered in x - and are evaluated directly.
- **Parametric** curves - drawn freely, fitted to data not ordered in x, or with control points edited sideways - are evaluated by inverting x(t) on its monotonic pieces.

Both have the same interface. Curve attributes: `subset_uid` (the subset the curve was fitted to), `method` (the curve type, e.g. `"smooth-bspl"`), `degree`.

`load_data()` returns the `[x, y]` points of the curve's relation: its x and y columns of the subset, rows with a gap in one of them skipped, as on the platform. A relation may use the row index as x or y. `excluded_points` lines up with these points.

## Surfaces

`SplineSurface` (`srf_`), y = f(x1, x2):

- **Explicit** surfaces (`form == "explicit"`) are smooth surfaces fitted to a table of points (`surface_type == "fitted"` on SplineCloud).
- **Parametric** surfaces (`form == "parametric"`, `surface_type == "lofted"`) pass through a family of curves.

### Data formats of explicit surfaces

An explicit surface can be fitted to three kinds of tables; `load_data()` returns `[x1, x2, y]` points for all of them, and sets `surface.data_format`:

- `"vector"` - a **long table**: one row per point, x1, x2 and y columns. Rows with a gap in one of them are skipped.
- `"matrix"` - a **grid table**, such as a handbook lookup table: x1 down a column, x2 in the column headers (or in a row), y in the cells. Each filled cell is a point, row by row. Grid headers and x1 cells may be labelled, as `Re=1e5` or `Mach: 0.8`, when every value of the axis carries the same label.
- `"stacked"` - **several subsets**, such as the contour lines of a chart digitized as one subset per line: each subset holds (x, y) points at a constant z, its z value, and the surface is z = f(x, y). `load_data()` loads every subset and returns their points one after another, z filled in from each subset's value. `surface.sources` lists the subsets in that order (`subset_uid`, `z`, `n_points`); a subset without a z value is left out.

The same melting and stacking is available for tables loaded with `load_subset`:

```python
from splinecloud.data import melt_grid, stack_subsets

points = melt_grid(columns, table, mapping)       # mapping: x1_col, x2_source, x2_row, y_cols
points = stack_subsets(sources, tables, mapping)  # tables: {subset uid: (columns, table)}
```

The mappings are the relation's `data_mapping` (see `load_relation()`).

### Which variable a surface models

Lofted and stacked relations are built from curves (or subsets) at constant levels: each gives y over x at its level z. The relation's author chooses which of the three variables the surface models - by default y = f(x, z) for lofted relations (a curve family) and z = f(x, y) for stacked ones (contour lines) - and the inputs are the other two, in (x, y, z) order.

- `surface.response_axis` is that variable (`"x"`, `"y"` or `"z"`; `None` for single-subset relations), and `surface.variables` their names.
- `surface.labels` are always the roles `[x1, x2, y]`.
- `splinecloud.data.role_variables(response_axis)` gives the role -> variable map, e.g. `"z"` -> `{"x1": "x", "x2": "y", "y": "z"}`.

```python
surface = load_model("srf_...")            # a terrain lofted through its contour lines
surface.response_axis                      # 'z'
surface.variables                          # {'x': 'Easting', 'y': 'Northing', 'z': 'Altitude'}
surface.labels                             # ['Easting', 'Northing', 'Altitude']
surface(easting, northing)                 # the altitude there
```

Where a surface folds over its inputs' plane (some inputs have two responses), it returns one of them; the platform warns about such surfaces.

A parametric (lofted) surface's `load_data()` returns the points of its curves' subsets, each at its curve's level, in the surface's roles. Other surface attributes: `subset_uids`, `x2_values` (the curves' levels), `curve_uids`.

## Hypersurfaces

`SplineHyperSurface` (`hsf_`), y = f(x1, ..., xn) with n = 3 or 4. An explicit hypersurface (`form == "explicit"`) is a tensor-product B-spline fitted to a table; its inputs are in the order of its relation's input columns (`input_labels`). Slice it by label or index:

```python
surface = hs.slice({"L/D": 30.0, "Tw/Tb": 1.2})   # y(Re, Pr): a SplineSurface
curve = hs.slice({1: 7.0, 2: 30.0, 3: 1.2})       # y(Re): a SplineCurve
```

`eval_grid` evaluates the whole outer product: 4 axes of n values are n^4 points (50 values each: 6.25 million). Slices and `eval(points)` keep the work to what is needed.

## Lofted volumes

A lofted volume is a parametric `SplineHyperSurface` (`form == "parametric"`) with 3 inputs: y = f(x1, x2, x3) through 2-D models (explicit or parametric surfaces, the stations) at values of x3. x3 is exactly affine in the volume's third parameter, so a cross-section at any x3 is exact, and the volume reproduces each station.

| | |
|---|---|
| `stations` | `[{"x3", "surface_uid"}]` in x3 order (those of the volume's last build) |
| `x3_stations` | the stations' x3 values |
| `slice_at(x3, extrapolate=None)` | the exact cross-section at x3, a parametric `SplineSurface`; also `slice({2: x3})` |
| `load_station_surfaces()` | the stations' surfaces (cached) |
| `load_data()` | the stations' points `[x1, x2, x3, y]`, each with its station's x3 |
| `domain` | the stations' cross-sections' bounding box, and the stations' x3 range |
| `fit_status` | `"pending"` when a station changed after the volume was built |

Beyond the outermost stations the volume follows the extrapolation policy (see [Extrapolation](#extrapolation)): NaN by default, the outermost station's cross-section with `"clamp"`, the volume continued with `"polynomial"` (up to `max_x3_distance`), the tangent along x3 with `"linear"`: y = y_e + dy/dx3_e (x3 - x3_e) at each (x1, x2), e on the outermost station (in log10 space on logarithmic axes).

`grad` gives dy/dx1 and dy/dx2 on the cross-section at x3, and dy/dx3 at fixed (x1, x2). Inside the stations and the cross-sections it is exact; with `"clamp"` dy/dx3 is 0 beyond the stations.

`slice_at` follows the same policy, raising `ValueError` where it refuses. It always returns an exact parametric surface, so under `"linear"` it raises `NotImplementedError` beyond the stations, where the tangent along x3 at fixed (x1, x2) is no parametric surface. Evaluate the volume there instead:

```python
section = vol.eval_grid(eta_values, tr_values, [14.0], extrapolate="linear")[:, :, 0]
```

## Data and accuracy

- `labels, data = model.load_data()` returns the `(N, n + 1)` points `[x1, ..., xn, y]` the model was built from. `model.excluded_points` is then the relation's exclusion mask, one entry per point (`None` when nothing is excluded, or when the stored mask no longer matches the data).
- `model.fit_accuracy(points=None, method="RMSE", weights=None)` returns the RMSE, MSE or MAE of the model against `(N, n + 1)` points, or against its own data without the excluded points. Points the model doesn't reach (NaN) are left out.
- `model.load_relation()` returns the model's relation as the API returns it (a dict): its column mapping (`data_mapping`, or `colnum_x` / `colnum_y` for a curve), point masks (`excluded_points`, `datapoint_weights`) and its models (`curves`, `surfaces` or `hypersurfaces`, with their IDs) - for example to load a model's siblings.

## Errors and configuration

- `SplineCloudError` (a `RuntimeError`, `from splinecloud import SplineCloudError`): a request failed. HTTP 401, 403 and 404 - the model or subset doesn't exist or isn't public - give "... not found, or is not public"; other HTTP errors and invalid responses give the status.
- `ValueError`: a malformed ID, a relation's or a subset's ID passed to `load_model`, an unknown extrapolation policy, an unsupported payload (a model form this client doesn't know: upgrade `splinecloud`).
- `SPLINECLOUD_API_URL` (environment variable): the API's base URL, read at every request - e.g. `http://127.0.0.1:8000/api` for a development server. The default is `https://splinecloud.com/api`.
- Every request identifies the client with `User-Agent: splinecloud-python/<version>` (`splinecloud.__version__`), for usage statistics.

## The evaluators

The models wrap evaluators from `splinecloud.splines`, available as `model.spline`. They work in the spline's own terms and are the lower-level layer: their interface may change between minor versions.

| Evaluator | Used by | |
|---|---|---|
| `ExplicitSpline` | explicit models | a tensor-product B-spline function; `from_json(payload)`, `eval_points`, `eval_grid`, `grad`, `slice`, `to_parametric()` (the exact parametric embedding), `k` (degrees), `shape` (control points), `domain` |
| `ExplicitCurve` | | a one-input `ExplicitSpline` with the 1.x curve interface |
| `ParametricCurve` | parametric curves | `eval(x, extrapolate=False)` by inverting x(t); `spline(t)` gives `(x, y)` at parameters `t` |
| `ParametricSurface` | parametric surfaces | `eval_point(x1, x2, ...)`, `eval_grid(x1_vals, x2_vals, ...)` (returns `X1, X2, Y`), with the 1.x tuning arguments (`limit_distance` with `distance_threshold`, and so on) and `extrapolation_order` (0, 1, 2); `spline(u, v)` gives `(x1, x2, y)` at parameters `u, v` |
| `ParametricVolume` | lofted volumes | `eval_point` (with `compute_gradients=True`: `(y, (dy/dx1, dy/dx2, dy/dx3))`), `eval`, both with `extrapolation_order` (0, 1, 2) for the cross-sections; `slice_at(x3)` (a `ParametricSurface`), `x3_bounds`, `kw` (the degree along x3) |

Weighted B-splines (NURBS) aren't supported.
