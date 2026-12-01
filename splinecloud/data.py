# -*- coding: utf-8 -*-
"""Data: subsets loaded from SplineCloud and the helpers that turn tables into model
points (grid tables, stacked subsets, the variables of lofted and stacked relations)."""
import re

import numpy as np

from ._api import api_url, _get_json


## the variables a lofted or stacked relation is built from: its curves' / subsets' x and y,
## and the constant z each one stands at (a curve's level, a subset's z value)
VARIABLES = ("x", "y", "z")


def role_variables(response_axis):
    """{"x1", "x2", "y": variable}: the inputs are the variables other than the response, in
    (x, y, z) order; y is the response. E.g. "z" -> {"x1": "x", "x2": "y", "y": "z"}."""
    if response_axis not in VARIABLES:
        raise ValueError("response_axis must be one of x, y, z")
    inputs = [v for v in VARIABLES if v != response_axis]
    return {"x1": inputs[0], "x2": inputs[1], "y": response_axis}


def _long_form(table, colnums):
    """The points of a long-form relation: the mapped columns as floats, one row per table
    row with a value in every one of them (rows with a gap are skipped, as on the platform,
    so the points line up with the relation's exclusion mask). A column number equal to the
    number of columns stands for the row index."""
    data = np.column_stack([np.arange(len(table), dtype=float) if col == table.shape[1]
                            else _as_floats(table[:, col], strict=False) for col in colnums])
    return data[np.all(np.isfinite(data), axis=1)]


## the roles of a stacked relation's data_mapping, in point order [x1, x2, y], and the role
## value that stands for the subset's z instead of a column
STACKED_ROLES = ("x1_idx", "x2_idx", "y_idx")
STACKED_Z = "z"


def stack_subsets(sources, tables, mapping):
    """
    Points of a stacked relation, as SplineCloud joins them.

    Parameters
    ----------
    sources : list of dict
        The relation's ``sources``, in point order: ``{"subset_uid", "z", ...}``. A source
        whose ``z`` is None is skipped.
    tables : dict
        ``{subset uid: (columns, table)}`` (as returned by ``load_subset``).
    mapping : dict
        The relation's ``data_mapping``: each of ``x1_idx``, ``x2_idx``, ``y_idx`` is a
        column index of the subsets (they share their columns) or ``"z"``, the subset's z.

    Returns
    -------
    ndarray
        An (N, 3) array of ``[x1, x2, y]``: subset by subset, one point per row with a
        value in every mapped column, the z role filled with the subset's z.
    """
    if sum(mapping[role] == STACKED_Z for role in STACKED_ROLES) != 1:
        raise ValueError("A stacked mapping maps exactly one role to 'z'")
    colnums = [mapping[role] for role in STACKED_ROLES if mapping[role] != STACKED_Z]

    parts = []
    for source in sources:
        if source.get("z") is None:
            continue
        _columns, table = tables[source["subset_uid"]]
        values = _long_form(table, colnums)
        z = np.full(len(values), float(source["z"]))
        columns = iter(values.T)
        parts.append(np.column_stack([z if mapping[role] == STACKED_Z else next(columns)
                                      for role in STACKED_ROLES]))
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _mask(values, n_points):
    """A relation's excluded_points as a bool array, or None (nothing excluded, or a mask
    that no longer matches the data)."""
    if values is None or len(values) != n_points:
        return None
    return np.asarray(values, dtype=bool)


## "<label>=<value>" or "<label>: <value>" grid headers / cells, as SplineCloud reads them
_LABELED_VALUE = re.compile(r"^\s*(?P<label>[^=:]+?)\s*[=:]\s*(?P<value>\S.*?)\s*$")


def _axis_floats(values, what):
    """A grid axis (x1 cells, x2 headers or row) as floats: numbers, or "<label>=<value>" /
    "<label>: <value>" entries that all carry one label (case-insensitive; a label holds a
    letter). Empty entries become NaN; anything else raises ValueError."""
    result = np.full(len(values), np.nan)
    labels = set()
    for i, value in enumerate(values):
        if value is None or (isinstance(value, float) and np.isnan(value)) or \
                (isinstance(value, str) and not value.strip()):
            continue
        try:
            result[i] = float(value)
            continue
        except (TypeError, ValueError):
            pass
        match = _LABELED_VALUE.match(str(value))
        if match and re.search(r"[^\W\d_]", match.group("label")):
            try:
                result[i] = float(match.group("value"))
                labels.add(match.group("label").casefold())
                continue
            except ValueError:
                pass
        raise ValueError("{} isn't a number: {!r}".format(what, value))
    if len(labels) > 1:
        raise ValueError("{}s carry different labels: {}".format(what, sorted(labels)))
    return result


def _as_floats(values, strict=True, what="A value"):
    """values as a float array; empty cells (None, NaN, "") become NaN. Any other value that
    isn't a number raises ValueError (strict) or becomes NaN."""
    result = np.full(len(values), np.nan)
    for i, value in enumerate(values):
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        try:
            result[i] = float(value)
        except (TypeError, ValueError):
            if strict:
                raise ValueError("{} isn't a number: {!r}".format(what, value))
    return result


def melt_grid(columns, table, mapping):
    """
    Points of a grid (matrix) table, melted to long form as SplineCloud does.

    Parameters
    ----------
    columns : list of str
        Column headers (as returned by ``load_subset``).
    table : ndarray
        The table, rows by columns.
    mapping : dict
        The relation's ``data_mapping``: ``x1_col`` (column of x1 values), ``x2_source``
        (``"header"``: x2 = the y columns' headers; ``"row"``: x2 = the values of row
        ``x2_row``, which is then not a data row) and ``y_cols`` (None = every column but
        x1's).

    Returns
    -------
    ndarray
        An (N, 3) array of ``[x1, x2, y]``: one point per cell with a value whose row has an
        x1 value, row by row, then column by column.
    """
    table = np.asarray(table, dtype=object)
    x1_col, x2_source = mapping["x1_col"], mapping.get("x2_source", "header")
    x2_row = mapping.get("x2_row")
    y_cols = mapping.get("y_cols")
    if y_cols is None:
        y_cols = [c for c in range(len(columns)) if c != x1_col]

    if x2_source == "header":
        x2 = _axis_floats([columns[c] for c in y_cols], what="An x2 header")
    elif x2_source == "row":
        x2 = _axis_floats([table[x2_row, c] for c in y_cols], what="An x2 value")
    else:
        raise ValueError("Unknown x2 source '{}'".format(x2_source))
    if not np.all(np.isfinite(x2)):
        raise ValueError("Every y column needs an x2 value")

    rows = np.arange(table.shape[0])
    if x2_source == "row":
        rows = rows[rows != x2_row]
    x1 = _axis_floats(table[rows, x1_col], what="An x1 value")
    Y = np.column_stack([_as_floats(table[rows, c], what="A cell") for c in y_cols])

    keep = np.isfinite(Y) & np.isfinite(x1)[:, None]
    r_idx, c_idx = np.nonzero(keep)                     ## C order, as on the platform
    return np.column_stack([x1[r_idx], x2[c_idx], Y[r_idx, c_idx]])


def fill_array(table, subset, columns, num_rows):
    for ci, col_name in enumerate(columns):
        for ri in range(num_rows):
            table[ri, ci] = subset[col_name][ri]


def load_subset(subset_id_or_url):
    url_split = subset_id_or_url.split("/")
    if len(url_split) > 1:
        url = subset_id_or_url
    else:
        subset_id = url_split[-1]
        if "sbt_" not in subset_id or len(subset_id) != 16:
            raise ValueError("Wrong subset id was specified")
        url = api_url() + "/subsets/{}/".format(subset_id)

    subset_raw = _get_json(url, what="subset")['table']
    columns = list(subset_raw.keys())

    # Treat all column data as ordered sequences, ignoring any index keys
    subset = {
        col: list(vals.values()) if isinstance(vals, dict) else vals
        for col, vals in subset_raw.items()
    }

    num_rows = len(list(subset.values())[0])
    table = np.zeros((num_rows, len(columns)))
    try:
        fill_array(table, subset, columns, num_rows)
    except ValueError:
        table = np.empty((num_rows, len(columns)), dtype=object)
        fill_array(table, subset, columns, num_rows)

    return columns, table
