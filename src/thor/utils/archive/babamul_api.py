"""
Raw babamul API fetch layer — archived reference implementation.

WHY THIS EXISTS
---------------
Before babamul>=0.x exposed ``babamul.api.get_alerts`` with built-in
pagination, THOR drove the REST API directly via ``babamul.api._request``.
This module preserves that logic so it can be compared against or reverted to
if the package-level function ever regresses.

The active fetch code now lives in ``thor.utils.fetch_alerts.babamul_get_alerts``,
which wraps the functions here (or their successors).  This file is **not**
imported by any production code path.

WHAT THIS DOES
--------------
1. ``_coerce_alert``
   The babamul API sometimes returns ``null`` for fields the pydantic models
   require to be non-null (e.g. ``psfFluxErr``, ``prv_candidates``).  This
   recursive fixer:
     - Converts ``null`` list fields → ``[]``
     - Converts ``null`` float fields (detected by name suffix) → ``NaN``
     - Injects default values for required bool fields added after old alerts
       were saved (schema forward-compatibility).

2. ``_patched_get_object``
   Monkey-patch for ``babamul.api.get_object`` that runs ``_coerce_alert``
   before pydantic validation, so lazy photometry fetches (triggered by
   ``alert.show()``) don't crash on the same nulls.

3. ``_fetch_page``
   Single HTTP GET to ``/surveys/{survey}/alerts`` with an explicit
   ``limit`` and ``offset`` (pagination cursor).  Returns the raw ``data``
   list from the JSON response.

4. ``_fetch_raw``
   Exhausts all pages for a given JD window by calling ``_fetch_page``
   repeatedly.  Cap-detection logic:
     - If the first page is shorter than ``limit`` → no more pages, return.
     - Otherwise paginate by incrementing ``offset`` by ``limit`` each call.
     - If the API ignores ``offset`` (returns the same first page again),
       fall back to **time-splitting**: recursively halve the JD window until
       each slice fits within one page.
     - Minimum chunk = 5 minutes (1/288 day).  At the minimum, try offset
       pagination one final time as a last resort (handles bursty surveys like
       Roman).

5. ``babamul_get_alerts_raw``
   Top-level function matching the signature of the active
   ``babamul_get_alerts``.  Layers date-string → JD conversion, multi-day
   chunking, checkpoint saving, and validation on top of ``_fetch_raw``.
   See the active ``fetch_alerts.py`` for the in-use version.

PAGINATION STRATEGY (historical)
---------------------------------
The babamul REST API cap was 1 000 alerts per page (later raised to 10 000).
Our code detected a full page by checking ``len(page) == limit`` and then
issued successive requests with ``offset = len(all_so_far)``.  Some survey
endpoints did not honour ``offset`` at all (they re-returned page 0); the
time-splitting fallback handled those cases.

``babamul.api.get_alerts`` now handles all of this internally using ``skip``
(same semantics as ``offset``).  The raw approach here is kept only as
documentation of what we were working around.
"""

from __future__ import annotations

import base64
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import babamul
import babamul.api as _babamul_api
from astropy.time import Time
from babamul import LsstAlert, ZtfAlert
from babamul.api import Survey, get_args
from pydantic import ValidationError

# ---------------------------------------------------------------------------
# Null-coercion helpers
# ---------------------------------------------------------------------------

_LIST_FIELDS = frozenset(("prv_candidates", "fp_hists"))
_FLOAT_SUFFIXES = (
    "chi2", "rate", "rate_error", "dt", "jd", "mag", "err", "Err",
    "flux", "Flux",
)
# Required bool fields added to the babamul schema after old alerts were saved.
_MISSING_BOOL_DEFAULTS: dict[str, bool] = {"isNegative": False}


def _coerce_alert(obj: Any) -> Any:
    """Recursively fix API nulls that babamul pydantic models reject.

    The API can return ``null`` for fields that the model requires to be a
    list or a float.  Rather than patching every model, we fix the raw dict
    before validation:

    - ``null`` list fields  → ``[]``
    - ``null`` float fields  → ``float('nan')``  (detected by name suffix)
    - Missing required bool fields → hard-coded default (schema evolution)

    Parameters
    ----------
    obj : dict | list | scalar
        Raw JSON value from the API (may be nested).

    Returns
    -------
    Same structure with nulls replaced.
    """
    if isinstance(obj, list):
        return [_coerce_alert(i) for i in obj]
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if v is None and k in _LIST_FIELDS:
            out[k] = []
        elif v is None and any(k.endswith(s) for s in _FLOAT_SUFFIXES):
            out[k] = float("nan")
        else:
            out[k] = _coerce_alert(v)
    for field, default in _MISSING_BOOL_DEFAULTS.items():
        if field not in out:
            out[field] = default
    return out


# ---------------------------------------------------------------------------
# Monkey-patch for babamul.api.get_object
# ---------------------------------------------------------------------------

_orig_get_object = _babamul_api.get_object


def _patched_get_object(survey: str, object_id: str) -> LsstAlert | ZtfAlert:
    """get_object wrapped with _coerce_alert before pydantic validation.

    babamul's lazy photometry fetch (triggered by ``alert.show()``) calls
    ``get_object`` internally.  Some LSST objects return null for required
    float fields.  This patch coerces those nulls the same way we handle
    alerts fetched in bulk.

    Parameters
    ----------
    survey : str
        "ZTF" or "LSST".
    object_id : str
        Babamul object identifier.

    Returns
    -------
    LsstAlert | ZtfAlert
    """
    response = _babamul_api._request("GET", f"/surveys/{survey}/objects/{object_id}")
    data = response.get("data", response)
    # cutouts come back as base64 strings — decode to bytes before validation
    for key in ("cutoutScience", "cutoutTemplate", "cutoutDifference"):
        if data.get(key) and isinstance(data[key], str):
            data[key] = base64.b64decode(data[key])
    data = _coerce_alert(data)
    if survey == "ZTF":
        return ZtfAlert.model_validate(data)
    elif survey == "LSST":
        return LsstAlert.model_validate(data)
    else:
        valid_surveys = ", ".join(get_args(Survey))
        raise ValueError(
            f"Survey {survey!r} is not supported, must be one of: {valid_surveys}"
        )


# Apply patch so lazy photometry fetches go through _coerce_alert.
_babamul_api.get_object = _patched_get_object


# ---------------------------------------------------------------------------
# Low-level page fetcher
# ---------------------------------------------------------------------------

def _fetch_page(
    survey: str,
    params: dict[str, Any],
    offset: int,
    limit: int,
) -> list[dict]:
    """Fetch one page of raw alert dicts from the babamul REST API.

    Calls ``GET /surveys/{survey}/alerts`` with the supplied filter params
    plus pagination controls.

    Parameters
    ----------
    survey : str
        Survey name in lower-case (e.g. ``"lsst"``).
    params : dict
        Filter params already built (jd range, mag cuts, etc.).
    offset : int
        Number of alerts to skip — acts as the pagination cursor.
    limit : int
        Max alerts to return per page.  API supports up to 10 000.

    Returns
    -------
    list[dict]
        Raw alert dicts (not yet validated against pydantic models).
    """
    return babamul.api._request(
        "get",
        f"/surveys/{survey}/alerts",
        params={**params, "limit": limit, "offset": offset},
    ).get("data", [])


# ---------------------------------------------------------------------------
# Multi-page fetcher with time-split fallback
# ---------------------------------------------------------------------------

def _fetch_raw(
    survey: str,
    params: dict[str, Any],
    start_jd: float | None,
    end_jd: float | None,
    limit: int = 10_000,
    chunk_size: float = 1 / 96,
    verbose: bool = False,
) -> list[dict]:
    """Fetch all raw alerts for a JD window, paginating past the API cap.

    Strategy
    --------
    1. Issue one request with ``offset=0``.
    2. If the page is shorter than ``limit`` → we have everything, return.
    3. Otherwise paginate: keep issuing requests with ``offset = len(so_far)``
       until a short page comes back.
    4. If the API returns the same first page regardless of offset (offset not
       supported), fall back to **time-splitting**: split the window in half
       and recurse.  Minimum window = 5 minutes.  At that floor, try offset
       pagination one final time as a last resort.

    Parameters
    ----------
    survey : str
        Survey name, lower-case.
    params : dict
        Base filter params (no jd keys; those are added here).
    start_jd, end_jd : float | None
        Julian Date bounds for this fetch.
    limit : int
        Alerts per page.  Default 10 000 (API maximum).
    chunk_size : float
        Initial time-split chunk in days.  Default 15 min (1/96 day).
    verbose : bool
        Print pagination progress.

    Returns
    -------
    list[dict]
        All raw alert dicts for the window, potentially de-duplicated by the
        caller.
    """
    full_params: dict[str, Any] = dict(params)
    if start_jd is not None:
        full_params["start_jd"] = start_jd
    if end_jd is not None:
        full_params["end_jd"] = end_jd

    raw = _fetch_page(survey, full_params, offset=0, limit=limit)
    if len(raw) < limit:
        return raw

    # ── offset pagination ────────────────────────────────────────────────────
    if verbose:
        print(f"  paginating JD {start_jd:.4f}–{end_jd:.4f}...")
    all_raw = list(raw)

    def _same_page(page: list, reference: list) -> bool:
        """True if ``page`` looks like a re-send of page 0 (offset ignored)."""
        if not page:
            return False
        for field in ("candid", "objectId", "alertId", "alert_id", "id"):
            new_id = page[0].get(field)
            orig_id = reference[0].get(field)
            if new_id is not None and orig_id is not None:
                return new_id == orig_id
        return page[0] == reference[0]

    while True:
        page = _fetch_page(survey, full_params, offset=len(all_raw), limit=limit)
        if _same_page(page, all_raw):
            if verbose:
                print("  offset not supported — falling back to time-splitting")
            break
        all_raw.extend(page)
        if len(page) < limit:
            return all_raw

    # ── time-split fallback ──────────────────────────────────────────────────
    window = (end_jd or 0.0) - (start_jd or 0.0)
    min_chunk = 1 / 288  # 5 minutes

    if window <= min_chunk:
        # Can't split further — last-resort offset pagination.
        if verbose:
            print(
                f"  at min_chunk ({window * 24 * 3600:.0f}s window), "
                "trying offset pagination as last resort..."
            )
        _MAX_OFFSET_PAGES = 1000
        while len(all_raw) < _MAX_OFFSET_PAGES * limit:
            page = _fetch_page(survey, full_params, offset=len(all_raw), limit=limit)
            if not page or _same_page(page, all_raw):
                if verbose:
                    print(f"  offset exhausted at {len(all_raw):,} alerts")
                break
            all_raw.extend(page)
            if len(page) < limit:
                break
        else:
            print(f"  WARNING: hit {_MAX_OFFSET_PAGES}k offset limit — results may be truncated")
        return all_raw

    next_chunk = min_chunk if window <= chunk_size else chunk_size
    if verbose:
        print(
            f"  cap hit JD {start_jd:.4f}–{end_jd:.4f} "
            f"({window * 24 * 60:.0f} min), "
            f"splitting into {next_chunk * 24 * 60:.0f}-min chunks"
        )
    results: list[dict] = []
    t = start_jd or 0.0
    while t < (end_jd or 0.0):
        t_end = min(t + next_chunk, end_jd or 0.0)
        results.extend(
            _fetch_raw(survey, params, t, t_end, limit=limit,
                       chunk_size=chunk_size, verbose=verbose)
        )
        t = t_end
    return results


# ---------------------------------------------------------------------------
# Top-level function (matches active babamul_get_alerts signature)
# ---------------------------------------------------------------------------

def babamul_get_alerts_raw(
    survey: str = "LSST",
    *,
    object_id: str | None = None,
    ra: float | None = None,
    dec: float | None = None,
    radius_arcsec: float | None = None,
    start_time: float | str | None = None,
    end_time: float | str | None = None,
    min_magpsf: float | None = None,
    max_magpsf: float | None = None,
    min_drb: float | None = None,
    is_rock: bool | None = None,
    is_star: bool | None = None,
    is_near_brightstar: bool | None = None,
    is_stationary: bool | None = None,
    limit: int = 10_000,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 10,
    save: bool = True,
    strip_cutouts: bool = True,
    verbose: bool = False,
) -> list:
    """Fetch alerts by driving the babamul REST API directly.

    This is the **archived** implementation that calls ``babamul.api._request``
    directly.  It was written before ``babamul.api.get_alerts`` supported
    automatic pagination up to 100 000 alerts.

    The active replacement is ``thor.utils.fetch_alerts.babamul_get_alerts``,
    which wraps ``babamul.api.get_alerts`` and adds the same date-string
    conversion, multi-day chunking, checkpointing, and null-coercion on top.

    Key differences vs. the package function
    -----------------------------------------
    - Accepts date strings ``"MM-DD-YYYY"`` for ``start_time``/``end_time``
      (the package takes JD floats only).
    - Breaks multi-day ranges into 1-night chunks and checkpoints to disk.
    - Applies ``_coerce_alert`` to fix nulls before pydantic validation.
    - Supports ROMAN survey (returned as raw dicts; no babamul model yet).
    - Strips cutout images by default to reduce memory usage.

    Parameters
    ----------
    survey : str
        "ZTF", "LSST", or "ROMAN". Default "LSST".
    object_id : str | None
        Filter by babamul object ID.
    ra, dec : float | None
        Cone-search centre in degrees.
    radius_arcsec : float | None
        Cone radius in arcseconds (max 600).
    start_time, end_time : float | str | None
        JD float or ``"MM-DD-YYYY"`` date string.  Defaults to DP2 start /
        now.
    min_magpsf, max_magpsf : float | None
        PSF-magnitude bounds.
    min_drb : float | None
        Minimum DRB reliability score.
    is_rock, is_star, is_near_brightstar, is_stationary : bool | None
        Source-type flags (LSST/ZTF only).
    limit : int
        Alerts per API page.  Max 10 000.  Default 10 000.
    checkpoint_path : str | None
        Directory for checkpoint files.  Defaults to
        ``data/alert_download/raw_files/``.
    checkpoint_every : int
        Save a checkpoint file every N nights.  Default 10.
    save : bool
        Persist alerts to disk.  Default True.
    strip_cutouts : bool
        Drop cutout image stamps before validation.  Default True.
    verbose : bool
        Print pagination and progress messages.  Default False.

    Returns
    -------
    list of ZtfAlert | LsstAlert | dict
        Validated alert objects (or raw dicts for ROMAN).
    """
    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_jd(val: float | str) -> float:
        if isinstance(val, str):
            dt = datetime.strptime(val, "%m-%d-%Y") + timedelta(hours=12)
            return Time(dt, format="datetime", scale="utc").jd
        return val

    def _jd_to_datestr(jd: float) -> str:
        return Time(jd, format="jd").strftime("%m-%d-%Y")

    # ── Setup ─────────────────────────────────────────────────────────────────

    start = _to_jd(start_time) if start_time is not None else Time("2026-04-01").jd
    end   = _to_jd(end_time)   if end_time   is not None else Time.now().jd

    alert_model = (
        ZtfAlert if survey == "ZTF"
        else (LsstAlert if survey != "ROMAN" else None)
    )

    _lsst_ztf_only: dict[str, Any] = {}
    if survey != "ROMAN":
        _lsst_ztf_only = {
            "is_star": is_star,
            "is_near_brightstar": is_near_brightstar,
            "is_stationary": is_stationary,
            "min_drb": min_drb,
        }

    base_params = {k: v for k, v in {
        "object_id": object_id, "ra": ra, "dec": dec,
        "radius_arcsec": radius_arcsec,
        "min_magpsf": min_magpsf, "max_magpsf": max_magpsf,
        "is_rock": is_rock,
        **_lsst_ztf_only,
    }.items() if v is not None}

    _repo_root = Path(__file__).resolve().parents[4]
    base_path = (
        Path(checkpoint_path) if checkpoint_path
        else _repo_root / "data" / "alert_download" / "raw_files"
    )
    if save:
        base_path.mkdir(parents=True, exist_ok=True)

    _CUTOUT_KEYS = ("cutoutScience", "cutoutTemplate", "cutoutDifference")

    def _fetch_and_validate(
        s_jd: float | None, e_jd: float | None
    ) -> tuple[list, list]:
        s_str = f"{s_jd:.5f}" if s_jd is not None else "any"
        e_str = f"{e_jd:.5f}" if e_jd is not None else "any"
        if verbose:
            print(f"Fetching alerts for JD {s_str} to {e_str}...")
        valid, skipped = [], []
        first_error = None
        for raw in _fetch_raw(
            survey.lower(), base_params, s_jd, e_jd,
            limit=limit, verbose=verbose,
        ):
            if strip_cutouts:
                raw = {k: v for k, v in raw.items() if k not in _CUTOUT_KEYS}
            if alert_model is None:
                valid.append(raw)
                continue
            try:
                valid.append(alert_model.model_validate(_coerce_alert(raw)))
            except ValidationError as e:
                skipped.append(raw)
                if first_error is None:
                    first_error = e
        if first_error is not None:
            print(f"  First validation error: {first_error}")
        return valid, skipped

    def _save_chunk(alerts: list, s_jd: float, e_jd: float) -> Path:
        from thor.utils.fetch_alerts import save_alerts
        path = base_path / (
            f"alerts_{survey}_{_jd_to_datestr(s_jd)}"
            f"_to_{_jd_to_datestr(e_jd)}.json.gz"
        )
        save_alerts(alerts, path)
        return path

    # ── Fetch ─────────────────────────────────────────────────────────────────

    all_alerts: list = []
    all_skipped: list = []

    if start is None or end is None or math.ceil(end) - math.floor(start) <= 1:
        all_alerts, all_skipped = _fetch_and_validate(start, end)
        if save and all_alerts:
            _save_chunk(all_alerts, math.floor(start), math.ceil(end))
    else:
        chunk_alerts: list = []
        chunk_start_jd = math.floor(start)
        last_saved_jd = None
        night_start = math.floor(start)

        try:
            while night_start < math.ceil(end):
                valid, skipped = _fetch_and_validate(
                    float(night_start),
                    float(min(night_start + 1, end)),
                )
                chunk_alerts.extend(valid)
                all_skipped.extend(skipped)
                night_start += 1

                if save and night_start - chunk_start_jd >= checkpoint_every:
                    _save_chunk(chunk_alerts, chunk_start_jd, night_start)
                    last_saved_jd = night_start
                    all_alerts.extend(chunk_alerts)
                    chunk_alerts = []
                    chunk_start_jd = night_start

        except BaseException as exc:
            if chunk_alerts:
                all_alerts.extend(chunk_alerts)
                if save:
                    path = _save_chunk(chunk_alerts, chunk_start_jd, night_start)
                    print(f"\nInterrupted. Saved partial chunk to {path}.")
                else:
                    print("\nInterrupted.")
            if last_saved_jd:
                print(
                    f"Last completed checkpoint: up to "
                    f"{_jd_to_datestr(last_saved_jd)} (JD {last_saved_jd}).\n"
                    f'To resume, set start_time="{_jd_to_datestr(last_saved_jd)}".'
                )
            if not isinstance(exc, KeyboardInterrupt):
                import traceback
                print(f"Error: {exc}\nError type: {type(exc).__name__}")
                if hasattr(exc, "response") and exc.response is not None:
                    print(
                        f"Response status: {exc.response.status_code}\n"
                        f"Response body: {exc.response.text[:2000]}"
                    )
                traceback.print_exc()
            return all_alerts

        if chunk_alerts:
            if save:
                _save_chunk(chunk_alerts, chunk_start_jd, night_start)
            all_alerts.extend(chunk_alerts)

    if all_skipped:
        print(f"Skipped {len(all_skipped):,} invalid alerts.")
    print(f"Total alerts fetched: {len(all_alerts):,}.")
    return all_alerts
