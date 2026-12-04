# splinecloud

The Python client for [SplineCloud](https://splinecloud.com/): load surrogate models (and data behind them) from the platform, evaluate models locally and integrate them into your optimization pipelines. The models are served by the [SplineCloud API](https://splinecloud.com/api/docs/).

## Installation

```
pip install splinecloud
```

Requires Python >= 3.10 and SciPy >= 1.12. (Up to version 1.4 the package was called `splinecloud-scipy`: see [Migrating from splinecloud-scipy](#migrating-from-splinecloud-scipy).)

## Finding a model's ID

Every model on SplineCloud has an ID, shown in its **API link** dropdown:

<img src="docs/img/curve_api_link.png" width="80%" alt="The API link of a curve on SplineCloud">

`load_model(uid)` loads model and returns the class instance that matches its type:

| ID prefix | Model | Class |
|---|---|---|
| `spl_` | curve y = f(x) | `SplineCurve` |
| `srf_` | surface y = f(x1, x2), explicit or parametric | `SplineSurface` |
| `hsf_` | hypersurface y = f(x1, ..., xn), n = 3 or 4, explicit or parametric (a lofted volume) | `SplineHyperSurface` |
| `sbt_` | subset (data) - load it with `load_subset` | |

## The API at a glance

Every model - `SplineCurve`, `SplineSurface`, `SplineHyperSurface` - has the same interface, whatever its number of inputs n and its form (explicit or parametric - see [Explicit and parametric models](#explicit-and-parametric-models)).

### Evaluation

| Method | Input | Returns |
|---|---|---|
| `model(x1, ..., xn)` | one value or array per input, broadcast together | y: a float for scalars, else an array of the broadcast shape |
| `model.eval(points)` | points as rows of one `(m, n)` array (`(m,)` for a curve) | y: an `(m,)` array |
| `model.eval_grid(ax1, ..., axn)` | one 1-D array of values per input | y at every combination of the values: shape `(len(ax1), ..., len(axn))` |
| `model.grad(points)` | points as rows of one `(m, n)` array | the gradient dy/dx_i: an `(m, n)` array |

The three ways to evaluate a model give the same values; they differ in how the points are passed. Here with a surface, the friction factor f(Re, relative roughness):

```python
import numpy as np
from splinecloud import load_model

surf = load_model("srf_PeVUk8LUsP3y")

# inputs as separate arguments: scalars, arrays, NumPy broadcasting
surf(1e5, 0.005)                                # 0.0310: one point, a float
surf(np.array([1e4, 1e5, 1e6]), 0.005)          # [0.0390, 0.0310, 0.0306]: Re varies

# points as rows of one array: data from load_data(), samples, an optimizer's x
surf.eval([[1e5, 0.005], [1e6, 0.001]])         # [0.0310, 0.0181]

# every combination of the axes' values: an outer-product grid in one call
surf.eval_grid([1e4, 1e5, 1e6], [0.001, 0.01])  # shape (3, 2): [[0.0328, 0.0451],
                                                #                [0.0215, 0.0387],
                                                #                [0.0181, 0.0388]]
```

`surf.eval_grid(re_values, eps_values)` gives the same as `surf(RE, EPS)` on `RE, EPS = np.meshgrid(re_values, eps_values, indexing="ij")`, without building the mesh (for a lofted volume, about twice as fast). `model(...)`, `eval` and `eval_grid` work for every model. Points outside the model's domain give NaN, unless extrapolated (see below).

On logarithmic axes (`scales`) the spline is fitted in log10 of the values; every call still takes and returns physical values.

### Other operations

| Method | Returns |
|---|---|
| `model.slice({input: value})` | the model with some inputs fixed (by label or index): a lower-dimensional model, e.g. a curve from a surface |
| `model.load_data()` | `labels, data`: the `(N, n + 1)` points `[x1, ..., xn, y]` the model was built from |
| `model.fit_accuracy(points=None, method="RMSE")` | the RMSE, MSE or MAE of the model against `points`, or against its own data |
| `model.load_relation()` | the relation behind the model, as the API returns it (a dict) |

Lofted volumes also have `slice_at(x3)` (the exact cross-section at x3) and `load_station_surfaces()`.

**Not supported yet** (they raise `NotImplementedError`): `slice` of parametric surfaces and of lofted volumes along x1 or x2 (along x3, use `slice_at`).

### Common parameters

- **`extrapolate`** - what the model gives outside its domain, on `model(...)`, `eval`, `eval_grid`, `grad` and `slice_at`, or as the model's default when passed to `load_model(uid, extrapolate=...)`:
  - `"none"`: NaN (the default, unless SplineCloud suggests another policy for the model);
  - `"linear"`: the tangent at the nearest point of the domain;
  - `"clamp"`: the value at the nearest point of the domain;
  - `"polynomial"`: the spline continued.
- **Tuning arguments of parametric models** - `tol`, `max_iter`, `max_distance`, `max_curvature_ratio`, `max_steepness` and `max_x3_distance`, on the same calls, for parametric surfaces and lofted volumes only (other models raise `TypeError`): see the [reference](docs/REFERENCE.md#tuning-arguments-of-parametric-models).

### Attributes

| Attribute | |
|---|---|
| `labels`, `input_labels`, `y_label` | the names of the inputs and the output (`labels` is `input_labels + [y_label]`) |
| `scales` | `"Linear"` or `"Logarithmic"` for each input, then the output |
| `domain` | `[min, max]` of each input |
| `uid`, `name`, `form`, `relation_uid`, `relation_name` | identification; `form` is `"explicit"` or `"parametric"` |
| `method`, `fit_params`, `accuracy`, `fit_status` | the fit report |
| `extrapolate` | the model's default extrapolation policy |

Lofted volumes also have `stations` and `x3_stations`. The [reference](docs/REFERENCE.md) covers the details: every kind of model, extrapolation, the data formats of explicit surfaces, errors and configuration.

## Explicit and parametric models

Every model has a form, `model.form`, which decides how it is evaluated:

- **Explicit** models are functions y = f(x1, ..., xn) - tensor-product B-splines - evaluated directly and vectorised.
- **Parametric** models are evaluated by inverting a parametric map: for each point, Newton's method finds the parameters that lie over the requested inputs.

Both have the same interface; they differ in speed and in a few features:

| | Explicit | Parametric |
|---|---|---|
| Models | curves of data ordered in x; surfaces and hypersurfaces fitted to tables | curves fine-tuned by adjusting control polygons or fitted to data not ordered in x; lofted surfaces; lofted volumes |
| Evaluation | direct: about 1-2 µs per point | an inversion per point: about 30-500 µs per point |
| Gradients (`grad`) | exact: the spline's derivative | exact inside the domain: from the parametric map's derivatives |
| Extrapolation | all four policies | all four |
| `slice` | any inputs | lofted volumes along x3 (`slice_at`); not yet otherwise |
| Tuning arguments | - | parametric surfaces and lofted volumes |

The times are per point, measured on the models of this README over 1000 points: an explicit surface takes 0.9 µs, a parametric one 190 µs, a lofted volume 430 µs. For loops over many points - optimization, sampling - explicit models are the fast choice.

On SplineCloud, *fitted* surfaces and hypersurfaces are explicit, and *lofted* surfaces and volumes are parametric; a curve is explicit when it is a function of x.

## Curves

Curves are univariate models and can be either **explicit**, y = f(x) - fitted on SplineCloud to a table of points - or **parametric**, f = {y(t), x(t)} - constructed for data that do not follow x order(elevation isolines, profiles) or fine-tuned by changing control polygons of B-splines. `curve.form` tells about its type; both work the same (see [Explicit and parametric models](#explicit-and-parametric-models)).

**Example:**

```python
import numpy as np
from splinecloud import load_model

curve = load_model("spl_t948CUlEQBqy")     # the lift coefficient over the angle of attack
curve                                      # <SplineCurve spl_t948CUlEQBqy 'Spline Curve 1':
                                           #  Cl = f(AoA [deg]), explicit>
curve(5.0)                                 # 0.7244
curve(np.linspace(0, 20, 5))               # [nan, 0.7244, 1.1927, 1.2849, nan]
curve.domain                               # [[0.1593, 17.5772]]
```

Outside the curve's domain - here beyond the first and the last data points - the result is NaN, unless you choose an extrapolation policy - `"linear"`, `"clamp"` or `"polynomial"`, per call or when loading (`load_model(uid, extrapolate="polynomial")`):

```python
X = np.linspace(0, 20, 5)
curve(X, extrapolate="linear")             # [0.1458, 0.7244, 1.1927, 1.2849, 1.0958]
curve(X, extrapolate="polynomial")         # [0.1455, 0.7244, 1.1927, 1.2849, 1.1126]
```

`load_data()` returns the points the curve was fitted to. Plotted with them, the curve extrapolated with `"polynomial"` continues its last polynomial piece beyond the last point (17.6 deg.), to 1.11 at 20 deg., where `"linear"` would follow the end tangent (1.10):

```python
import matplotlib.pyplot as plt

labels, data = curve.load_data()           # ['AoA [deg]', 'Cl'], a (21, 2) array
X = np.linspace(0, 20, 100)
plt.plot(X, curve(X, extrapolate="polynomial"))
plt.plot(data[:, 0], data[:, 1], "o")
plt.grid()
plt.xlabel(labels[0])
plt.ylabel(labels[1])
plt.show()
```

<img src="docs/img/curve_extrapolation.png" width="50%" alt="The curve, extrapolated beyond its data points">

`fit_accuracy` measures the curve against the points it was fitted to (or against points you pass):

```python
curve.fit_accuracy()                       # RMSE: 0.0169
curve.fit_accuracy(method="MAE")           # 0.0122
```

## Surfaces

A surface y = f(x1, x2) is either **explicit** - fitted on SplineCloud to a table of points - or **parametric** - lofted through curves.

**Example:**

`srf_pRuZ7t952RuC` is an explicit surface fitted to 1500 scattered height measurements of a surface patch:

<img src="docs/img/explicit_surface_with_points.png" width="100%" alt="The height map surface on SplineCloud">

```python
surf = load_model("srf_pRuZ7t952RuC")
surf.labels                                # ['x (mm)', 'y (mm)', 'Height (um)']
surf.domain                                # [[-2.9929, 2.9968], [-2.9989, 2.993]]
surf.accuracy["rmse"], surf.fit_status     # 0.163, 'ok'

surf(0.0, 1.5)                             # 7.7003
surf.eval([[0.0, 1.5], [1.0, -1.0]])       # [7.7003, -0.1497]
surf.eval_grid([-2, 0, 2], [-1, 0, 1])     # Y, shape (3, 3)
surf.grad([[0.0, 1.5]])                    # [[-0.183, 4.039]]: dy/dx1, dy/dx2

profile = surf.slice({"y (mm)": 1.5})      # the exact profile y(x) at y = 1.5 mm: a SplineCurve
labels, data = surf.load_data()            # the (1500, 3) measured points
```

`slice` fixes an input and returns the exact profile along the other one. Plotted at three values of y, each with the measurements lying within 0.1 mm of it:

```python
import matplotlib.pyplot as plt

x = np.linspace(*surf.domain[0], 200)
for y in (-1.5, 0.0, 1.6):
    profile = surf.slice({"y (mm)": y})    # the exact profile at this y: a SplineCurve
    line, = plt.plot(x, profile(x), label=f"y = {y} mm")
    near = np.abs(data[:, 1] - y) < 0.1    # the measurements near this y
    plt.plot(data[near, 0], data[near, 2], ".", color=line.get_color())
plt.xlabel(labels[0])
plt.ylabel(labels[2])
plt.legend()
plt.grid()
plt.show()
```

<img src="docs/img/surface_slices.png" width="50%" alt="Height profiles of the surface at three values of y, with the measurements near them">

The gradient is exact, so a gradient-based optimizer finds the highest point in a few iterations, starting from the highest measurement and staying inside the domain:

```python
from scipy.optimize import minimize

def objective(xy):
    return -surf(*xy), -surf.grad([xy])[0]

start = data[np.argmax(data[:, 2]), :2]
peak = minimize(objective, x0=start, jac=True, bounds=surf.domain.tolist(), method="L-BFGS-B")
peak.x, -peak.fun                          # [-0.0081, 1.6278], 7.9712 (um)
```

Parametric surfaces, such as `srf_TtqdCzPvnmqj` (lofted through curves), load and evaluate the same way.

## Hypersurfaces

A hypersurface is a model with 3 or 4 inputs.

**Example:**

`hsf_J8jF0UP5NcBp` gives the lift force of a wing from the flight velocity, the angle of attack and the altitude, fitted to 2000 scattered points:

<img src="docs/img/hypersurface.png" width="100%" alt="The lift hypersurface on SplineCloud">

```python
lift = load_model("hsf_J8jF0UP5NcBp")
lift.labels    # ['Velocity (m/s)', 'Angle of attack (deg)', 'Altitude (km)', 'Lift (N)']
lift.domain    # [[20.14, 119.98], [-3.99, 12.0], [0.024, 9.996]]

lift(60.0, 4.0, 2.0)                       # 1772.6 (N)
lift.eval([[60.0, 4.0, 2.0],
           [100.0, 2.0, 5.0]])             # [1772.6, 2278.9]
lift.grad([[60.0, 4.0, 2.0]])              # [[57.3, 288.0, -202.7]]: per m/s, deg, km

lift(60.0, 15.0, 2.0)                      # nan: 15 deg is beyond the fitted angles
lift(60.0, 15.0, 2.0, extrapolate="clamp")   # 3026.0: at the last fitted angle
```

Fixing inputs - by label or index - gives a lower-dimensional model: a surface L(V, alpha) at an altitude, or a lift curve L(alpha) at a velocity and an altitude. Lift curves at 2 km, each with the angle of attack that gives a required lift of 3000 N, found with a root finder:

```python
import matplotlib.pyplot as plt
from scipy.optimize import brentq

V, AOA, ALT, L = lift.labels
surface = lift.slice({ALT: 2.0})           # L(V, alpha) at 2 km: a SplineSurface

altitude, weight = 2.0, 3000.0             # km, N
alpha = np.linspace(*lift.domain[1], 100)
for velocity in (30, 50, 70, 90, 110):
    curve = lift.slice({V: velocity, ALT: altitude})   # the lift curve L(alpha): a SplineCurve
    line, = plt.plot(alpha, curve(alpha), label=f"{velocity} m/s")
    if (curve(alpha[0]) - weight) * (curve(alpha[-1]) - weight) < 0:
        trim = brentq(lambda a: curve(a) - weight, alpha[0], alpha[-1])
        plt.plot(trim, weight, "o", color=line.get_color())  # 5.6, 2.6, 1.1 deg
plt.axhline(weight, color="black", lw=0.8)
plt.xlabel(AOA)
plt.ylabel(L)
plt.title(f"{ALT} = {altitude:g}")
plt.legend(title=V)
plt.grid()
plt.show()
```

<img src="docs/img/hypersurface_lift_curves.png" width="60%" 
alt="Lift curves at 2 km for five velocities, with the angle of attack giving 3000 N">

At 30 and 50 m/s the wing doesn't reach 3000 N within the fitted angles of attack.

## Lofted volumes

A lofted volume is a parametric hypersurface with 3 inputs, built on SplineCloud by stacking 2-D models - the *stations* - at values of a third input: a family of charts becomes one model, exact at every station and smooth between them.

**Example:**

`hsf_BrHAAzDBikg2` is a spanwise lift distribution coefficient `cla*(eta, TR, AR)`, lofted from four charts at aspect ratios 6, 8, 10 and 12:

<img src="docs/img/volume.png" width="100%" alt="The lofted volume on SplineCloud">

```python
vol = load_model("hsf_BrHAAzDBikg2")
vol.form                                   # 'parametric'
vol.x3_stations                            # [6.0, 8.0, 10.0, 12.0]

vol(0.5, 0.6, 9.0)                         # 0.6708: between two stations
vol.eval_grid([0.25, 0.5, 0.75], [0.6], [7.0, 9.0, 11.0])   # shape (3, 1, 3)

chart = vol.slice_at(9.0)                  # the exact chart at AR = 9: a SplineSurface
chart(0.5, 0.6)                            # 0.6708

vol(0.5, 0.6, 14.0)                        # nan: beyond the last station
vol(0.5, 0.6, 14.0, extrapolate="clamp")   # 0.8402: the last station's value
vol(0.5, 0.6, 14.0, extrapolate="polynomial")   # 0.9516: the volume continued
vol(0.5, 0.6, 14.0, extrapolate="linear")  # 0.9383: the tangent along AR at the last station

vol.grad([[0.5, 0.6, 9.0]])                # [[-0.0462, 0.2329, 0.0743]]: per eta, TR, AR

stations = vol.load_station_surfaces()     # the stations' surfaces, in AR order
labels, data = vol.load_data()             # the stations' points, each with its AR
```

## Loading data

```python
from splinecloud import load_subset

columns, table = load_subset("sbt_nDO4XmmYqeGI")
columns    # ['Throttle (%)', 'Load Currency (A)', 'Pull (g)', 'Power (W)', 'Efficiency (g/W)']
table      # array([[5.0000e-01, 6.7600e+00, 3.8500e+02, 1.0871e+02, 3.5420e+00],
           #        [6.0000e-01, 1.0200e+01, 4.9500e+02, 1.6249e+02, 3.0460e+00],
           #        ...
```

## Example notebooks

The [examples](examples) folder has a notebook for each kind of model:

- `curve_load_example.ipynb` - load a curve, evaluate it, plot it with its data;
- `curve_accuracy_example.ipynb` - the fit accuracy of a curve;
- `curve_logscale_eval_example.ipynb` - curves on logarithmic axes;
- `load_surface.ipynb`, `load_surface_logaxes.ipynb` - parametric surfaces, on linear and logarithmic axes, and optimization on them;
- `load_explicit_surface.ipynb` - explicit surfaces: a grid table, a chart with a logarithmic axis, a measured height map and its extrema;
- `load_hypersurface.ipynb` - hypersurfaces with 3 inputs: slices, a maximum, solving for an input;
- `load_hypersurface_4d.ipynb` - hypersurfaces with 4 inputs: sensitivity, effects, probe grids, sizing a pipe, a maximum checked against the data;
- `load_lofted_volume.ipynb` - a lofted volume: stations, cross-sections, beyond the stations, gradients;
- `subset_load_example.ipynb` - load data.

## Migrating from splinecloud-scipy

`splinecloud` 2.0 replaces `splinecloud-scipy` (last version 1.4.0, which keeps working with SplineCloud, except for parametric (lofted) surfaces). Install `splinecloud`, import from `splinecloud`, and replace:

| splinecloud-scipy 1.x | splinecloud 2.0 |
|---|---|
| `from splinecloud_scipy import ...` | `from splinecloud import ...` |
| `load_spline(uid)`, `load_spline_surface(uid)`, `load_spline_hypersurface(uid)` | `load_model(uid)` |
| `load_...(uid, extrapolation="linear")` | `load_model(uid, extrapolate="linear")` |
| `load_multivariate_relation(uid)`, `load_lofted_relation_3d(uid)` | `load_model(model uid)`; the relation: `model.load_relation()` |
| `spline.eval(x)`, `surface.eval_point(x1, x2)` | `model(x)`, `model(x1, x2)` |
| `surface.eval(x1_values, x2_values)` -> `X1, X2, Y` | `surface.eval_grid(x1_values, x2_values)` -> `Y` |
| `eval_points(points)` | `model.eval(points)` |
| `eval(..., compute_gradients=True)` | `model.grad(points)` |
| `extrapolate=True` / `False` | `extrapolate="polynomial"` (or `"linear"`, `"clamp"`) / `"none"` |
| `limit_distance=True, distance_threshold=d` | `max_distance=d` (likewise `max_curvature_ratio`, `max_steepness`) |
| `surface.x1_label`, `surface.scale_x1`, ... | `surface.input_labels[0]`, `surface.scales[0]`, ... |
| `curve.load_data()` -> the whole subset | `curve.load_data()` -> the curve's `[x, y]` points; the subset: `load_subset(curve.subset_uid)` |
| a lofted volume clamps x3 beyond its stations | NaN by default; `extrapolate="clamp"` |

## Notes

- Weighted B-splines (NURBS) aren't supported: curves whose control point weights were changed can't be loaded.
- A model that doesn't exist or isn't public raises `SplineCloudError`; a relation's ID passed to `load_model` raises `ValueError` listing the relation's models.

## License

MIT - see [LICENSE](LICENSE).
