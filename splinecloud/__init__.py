"""SplineCloud client for Python: load spline models and data from SplineCloud and evaluate
them locally. ``load_model(uid)`` returns a SplineCurve, SplineSurface or SplineHyperSurface;
``load_subset(uid)`` a subset's columns and table."""
from ._version import __version__
from ._api import SplineCloudError
from .data import load_subset
from .models import load_model, SplineCurve, SplineSurface, SplineHyperSurface
