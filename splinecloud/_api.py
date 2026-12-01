# -*- coding: utf-8 -*-
"""HTTP access to the SplineCloud API: the API URL, requests with the client's User-Agent,
errors, and uid / URL handling."""
import json
import os

import requests

from ._version import __version__


## the default API; the SPLINECLOUD_API_URL environment variable overrides it (e.g. a
## development server), read at every request
SPLINECLOUD_API_URL = "https://splinecloud.com/api"

## identifies the client and its version to the API (usage statistics only)
USER_AGENT = "splinecloud-python/{}".format(__version__)


class SplineCloudError(RuntimeError):
    """A request to the SplineCloud API failed: the model or subset doesn't exist or isn't
    public, or the server returned an error."""


def api_url():
    """The API's base URL: SPLINECLOUD_API_URL from the environment, or the default."""
    return (os.environ.get("SPLINECLOUD_API_URL") or SPLINECLOUD_API_URL).rstrip("/")


def _get(url, params=None):
    """GET from the SplineCloud API with the client's User-Agent."""
    return requests.get(url, params=params, headers={"User-Agent": USER_AGENT})


def _get_json(url, params=None, what="resource"):
    """The JSON a GET returns; SplineCloudError for an HTTP error."""
    response = _get(url, params=params)
    if response.status_code in (401, 403, 404):
        raise SplineCloudError(f"The {what} at {url} was not found, or is not public "
                               f"(HTTP {response.status_code})")
    if not response.ok:
        raise SplineCloudError(f"SplineCloud API error for {url}: HTTP "
                               f"{response.status_code} {response.reason}")
    try:
        return json.loads(response.content)
    except ValueError as error:
        raise SplineCloudError(f"SplineCloud API returned invalid JSON for {url}") from error


def _uid_from(uid_or_url):
    """The uid at the end of a SplineCloud API or web URL (or the uid itself)."""
    parts = [part for part in uid_or_url.split("?")[0].split("/") if part]
    if not parts:
        raise ValueError("Empty uid or URL")
    return parts[-1]
