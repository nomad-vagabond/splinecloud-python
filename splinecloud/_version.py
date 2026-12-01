# -*- coding: utf-8 -*-
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("splinecloud")
except PackageNotFoundError:                 ## running from a source tree, not installed
    __version__ = "unknown"
