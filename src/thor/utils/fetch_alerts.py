import base64
import gzip
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18 as cosmo
from astropy.time import Time
import astropy.units as u
from babamul import LsstAlert, ZtfAlert
from pydantic import ValidationError

_LIST_FIELDS = frozenset(("prv_candidates", "fp_hists"))
_FLOAT_SUFFIXES = ("chi2", "rate", "rate_error", "dt", "jd", "mag", "err", "Err", "flux", "Flux")
# Defaults injected for required fields added to the babamul schema after old alerts were saved.
_MISSING_BOOL_DEFAULTS = {"isNegative": False}


def _coerce_alert(obj):
    """Recursively fix API nulls that babamul models don't allow:
    - None list fields → []
    - None float fields (by name heuristic) → nan
    - Missing required bool fields (schema additions) → default value
    """
    if isinstance(obj, list):
        return [_coerce_alert(i) for i in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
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


# ── Monkey-patch babamul.api.get_object to coerce nulls before model validation ──
# babamul's lazy photometry fetch calls get_object internally. Some LSST alerts
# return null for fields like psfFluxErr that the model requires to be floats.
# Wrapping get_object with _coerce_alert fixes these the same way we fix saved alerts.
import babamul.api as _babamul_api

_orig_get_object = _babamul_api.get_object

def _patched_get_object(survey, object_id):
    import base64 as _base64
    from babamul import LsstAlert as _LsstAlert, ZtfAlert as _ZtfAlert
    from babamul.api import _request, get_args, Survey
    response = _request("GET", f"/surveys/{survey}/objects/{object_id}")
    data = response.get("data", response)
    for key in ["cutoutScience", "cutoutTemplate", "cutoutDifference"]:
        if data.get(key) and isinstance(data[key], str):
            data[key] = _base64.b64decode(data[key])
    data = _coerce_alert(data)
    if survey == "ZTF":
        return _ZtfAlert.model_validate(data)
    elif survey == "LSST":
        return _LsstAlert.model_validate(data)
    else:
        valid_surveys = ", ".join(get_args(Survey))
        raise ValueError(f"Survey {survey} is not supported, must be one of: {valid_surveys}")

_babamul_api.get_object = _patched_get_object

# ── Alert fetching ─────────────────────────────────────────────────────────────

def babamul_get_alerts(
    survey="LSST",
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
    max_drb: float | None = None,
    is_rock: bool | None = None,
    is_star: bool | None = None,
    is_near_brightstar: bool | None = None,
    is_stationary: bool | None = None,
    limit_babpackage: int = 100_000,
    limit_babapi: int = 50_000,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 10,
    save: bool = True,
    strip_cutouts: bool = True,
    verbose: bool = False,
):
    """
    Fetch alerts using skip-based pagination (same strategy as babamul.api.get_alerts
    internally), iterating 1-day chunks to handle multi-day ranges and large volumes.

    Parameters
    ----------
    survey : str
        Survey to query ("ZTF" or "LSST"), default "LSST".
    object_id : str | None
        Filter by object ID.
    ra : float | None
        Right Ascension in degrees (requires dec and radius_arcsec).
    dec : float | None
        Declination in degrees (requires ra and radius_arcsec).
    radius_arcsec : float | None
        Cone search radius in arcseconds (max 600).
    start_time : float | str | None
        Start filter as a JD float or date string "MM-DD-YYYY".
    end_time : float | str | None
        End filter as a JD float or date string "MM-DD-YYYY".
    min_magpsf : float | None
        Minimum PSF magnitude filter.
    max_magpsf : float | None
        Maximum PSF magnitude filter.
    min_drb : float | None
        Minimum DRB (reliability) score filter.
    max_drb : float | None
        Maximum DRB (reliability) score filter.
    is_rock : bool | None
        Filter for likely solar system objects.
    is_star : bool | None
        Filter for likely stellar sources.
    is_near_brightstar : bool | None
        Filter for sources near bright stars.
    is_stationary : bool | None
        Filter for likely stationary sources.
    limit_babpackage : int
        Max alerts per babamul.api.get_alerts call (ZTF/LSST). If a window returns
        exactly this many, the window is split in half and both halves are fetched
        separately, so all alerts are retrieved regardless of night size. Default 100_000.
    limit_babapi : int
        Alerts per raw API page for ROMAN (direct _request calls). Max ~50_000
        before hitting the 256 MB response limit. Default 50_000.
    save : bool
        If True (default), save alerts to disk in data/alert_download/raw_files/.
        For multi-day ranges, alerts are saved in chunks of checkpoint_every nights.
        For single-day fetches, all alerts are saved in one file on completion.
        Set to False to return alerts in memory only.
    strip_cutouts : bool
        If True (default), drop cutoutScience/Template/Difference before validation.
        Each cutout is ~100 KB; stripping reduces memory by ~95% for large fetches.
        Set to False only if you need to display or save the image stamps.
    verbose : bool
        If True, print progress messages. Default False.

    Returns
    -------
    list of ZtfAlert | LsstAlert
    """
    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_jd(val):
        if isinstance(val, str):
            # Offset by 12 hours so date strings map to noon UTC, the standard
            # astronomical day boundary. This means "07-06-2026" → noon UTC July 6
            # and "07-07-2026" → noon UTC July 7, bracketing the full Chilean night
            # (observations run ~22:00 UTC Jul 6 – ~11:00 UTC Jul 7).
            dt = datetime.strptime(val, "%m-%d-%Y") + timedelta(hours=12)
            return Time(dt, format="datetime", scale="utc").jd
        return val

    def _jd_to_datestr(jd):
        return Time(jd, format="jd").strftime("%m-%d-%Y")

    # ── ROMAN fetch (direct API, skip-based pagination) ───────────────────────
    # ROMAN is not supported by babamul.api.get_alerts (Survey = "ZTF"|"LSST"
    # only, no RomanAlert model). We call _request directly and return raw dicts.
    # The ROMAN endpoint supports limit= and skip= but has no babamul wrapper,
    # so we page through in limit_babapi-sized chunks manually.

    def _fetch_page(params, skip):
        return _babamul_api._request(
            "GET", f"/surveys/{survey}/alerts",
            params={**params, "limit": limit_babapi, "skip": skip},
        ).get("data", [])

    def _fetch_raw(start_jd, end_jd):
        params = {**base_params}
        if start_jd is not None:
            params["start_jd"] = start_jd
        if end_jd is not None:
            params["end_jd"] = end_jd
        all_raw = []
        while True:
            page = _fetch_page(params, skip=len(all_raw))
            all_raw.extend(page)
            if len(page) < limit_babapi:
                break
        return all_raw

    # ── ZTF/LSST fetch (babamul.api.get_alerts, time-split if cap hit) ────────
    # babamul.api.get_alerts handles skip-based pagination internally, fetching
    # in limit_babapi-sized pages up to limit_babpackage total per call. If a
    # time window returns exactly limit_babpackage alerts (cap hit), we split the
    # window in half and recurse until each sub-window fits under the cap.

    _MIN_WINDOW = 1 / 288  # 5-minute floor to prevent infinite recursion

    def _fetch_window(s_jd, e_jd):
        kw = {**base_params}
        if s_jd is not None: kw["start_jd"] = s_jd
        if e_jd is not None: kw["end_jd"] = e_jd
        try:
            result = _babamul_api.get_alerts(survey, limit=limit_babpackage, **kw)
        except ValidationError as e:
            print(f"  ValidationError for JD {s_jd:.4f}–{e_jd:.4f} (possible null field): {e}")
            return []
        except Exception as e:
            print(f"  Error for JD {s_jd:.4f}–{e_jd:.4f}: {type(e).__name__}: {e}")
            return []
        if len(result) < limit_babpackage:
            return result
        if e_jd - s_jd <= _MIN_WINDOW:
            print(f"  WARNING: at min window ({(e_jd-s_jd)*24*60:.1f} min), still at cap ({limit_babpackage:,}). Some alerts may be missed.")
            return result
        if verbose:
            print(f"  cap hit ({limit_babpackage:,}), splitting JD {s_jd:.4f}–{e_jd:.4f}...")
        mid = (s_jd + e_jd) / 2
        return _fetch_window(s_jd, mid) + _fetch_window(mid, e_jd)

    def _fetch_and_validate(start_jd, end_jd):
        start_str = f"{start_jd:.5f}" if start_jd is not None else "any"
        end_str = f"{end_jd:.5f}" if end_jd is not None else "any"
        if verbose:
            print(f"Fetching alerts for JD {start_str} to {end_str} ({_jd_to_datestr(start_jd) if start_jd else '?'})...", end=" ", flush=True)
        _CUTOUT_KEYS = ("cutoutScience", "cutoutTemplate", "cutoutDifference")

        if alert_model is None:
            # ROMAN path
            raw_list = _fetch_raw(start_jd, end_jd)
            if strip_cutouts:
                raw_list = [{k: v for k, v in r.items() if k not in _CUTOUT_KEYS} for r in raw_list]
            if verbose:
                print(f"{len(raw_list):,} alerts")
            return raw_list, []

        # ZTF / LSST path
        valid = _fetch_window(start_jd, end_jd)
        if strip_cutouts:
            for alert in valid:
                for attr in _CUTOUT_KEYS:
                    if hasattr(alert, attr):
                        setattr(alert, attr, None)
        if verbose:
            print(f"{len(valid):,} alerts")
        return valid, []

    def _save_chunk(alerts, chunk_start_jd, chunk_end_jd):
        path = Path(base_path) / f"alerts_{survey}_{_jd_to_datestr(chunk_start_jd)}_to_{_jd_to_datestr(chunk_end_jd)}.json.gz"
        save_alerts(alerts, path)
        return path

    # ── Setup ─────────────────────────────────────────────────────────────────

    start = _to_jd(start_time) if start_time is not None else Time("2026-04-01").jd
    end   = _to_jd(end_time)   if end_time   is not None else Time.now().jd

    alert_model = ZtfAlert if survey == "ZTF" else (LsstAlert if survey != "ROMAN" else None)

    # Roman uses 'reliability' instead of 'drb', and doesn't support
    # star/near_brightstar/stationary API filters. Skip these for ROMAN and
    # apply reliability filtering locally in roman_generic_filter instead.
    _lsst_ztf_only = {}
    if survey != "ROMAN":
        _lsst_ztf_only = {
            "is_star": is_star,
            "is_near_brightstar": is_near_brightstar,
            "is_stationary": is_stationary,
            "min_drb": min_drb,
            "max_drb": max_drb,
        }

    base_params = {k: v for k, v in {
        "object_id": object_id, "ra": ra, "dec": dec,
        "radius_arcsec": radius_arcsec,
        "min_magpsf": min_magpsf, "max_magpsf": max_magpsf,
        "is_rock": is_rock,
        **_lsst_ztf_only,
    }.items() if v is not None}

    _repo_root = Path(__file__).resolve().parents[3]
    base_path = Path(checkpoint_path) if checkpoint_path else _repo_root / "data" / "alert_download" / "raw_files"
    if save:
        Path(base_path).mkdir(parents=True, exist_ok=True)

    # ── Fetch ─────────────────────────────────────────────────────────────────

    all_alerts, all_skipped = [], []
    total_fetched = 0

    if start is None or end is None or math.ceil(end) - math.floor(start) <= 1:
        all_alerts, all_skipped = _fetch_and_validate(start, end)
        total_fetched = len(all_alerts)
        if save and all_alerts:
            _save_chunk(all_alerts, math.floor(start), math.ceil(end))
    else:
        chunk_alerts = []
        chunk_start_jd = math.floor(start)
        last_saved_jd = None
        night_start = math.floor(start)

        try:
            while night_start < math.ceil(end):
                valid, skipped = _fetch_and_validate(
                    float(night_start), float(min(night_start + 1, end))
                )
                chunk_alerts.extend(valid)
                all_skipped.extend(skipped)
                night_start += 1

                if save and night_start - chunk_start_jd >= checkpoint_every:
                    _save_chunk(chunk_alerts, chunk_start_jd, night_start)
                    last_saved_jd = night_start
                    total_fetched += len(chunk_alerts)
                    chunk_alerts = []  # free memory — data is on disk
                    chunk_start_jd = night_start

        except BaseException as e:
            if chunk_alerts:
                all_alerts.extend(chunk_alerts)
                if save:
                    path = _save_chunk(chunk_alerts, chunk_start_jd, night_start)
                    print(f"\nInterrupted. Saved partial chunk to {path}.")
                else:
                    print(f"\nInterrupted.")
            if last_saved_jd:
                print(f"Last completed checkpoint: up to {_jd_to_datestr(last_saved_jd)} (JD {last_saved_jd}).")
                print(f"To resume, set start_time=\"{_jd_to_datestr(last_saved_jd)}\".")
            if not isinstance(e, KeyboardInterrupt):
                import traceback
                print(f"Error: {e}")
                print(f"Error type: {type(e).__name__}")
                if hasattr(e, 'response') and e.response is not None:
                    print(f"Response status: {e.response.status_code}")
                    print(f"Response body: {e.response.text[:2000]}")
                traceback.print_exc()
            return all_alerts

        if chunk_alerts:
            if save:
                _save_chunk(chunk_alerts, chunk_start_jd, night_start)
            all_alerts.extend(chunk_alerts)
            total_fetched += len(chunk_alerts)

    if all_skipped:
        print(f"Skipped {len(all_skipped):,} invalid alerts.")

    print(f"Total alerts fetched: {total_fetched:,}.")
    return all_alerts

# ── I/O ───────────────────────────────────────────────────────────────────────

def save_alerts(alerts, path="alerts.json.gz"):
    """
    Save a list of ZtfAlert or LsstAlert objects to a gzip-compressed JSON file.
    If the file already exists, appends new alerts, skipping any whose objectId
    is already present.
    Function called within babamul_get_alerts

    Parameters
    ----------
    alerts : list of ZtfAlert | LsstAlert
    path : str or Path
        Destination file path. Defaults to "alerts.json.gz".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _object_hook(obj):
        if "__bytes__" in obj:
            return base64.b64decode(obj["__bytes__"])
        return obj

    def _default(obj):
        if isinstance(obj, bytes):
            return {"__bytes__": base64.b64encode(obj).decode()}
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    existing = []
    existing_ids = set()
    if path.exists():
        try:
            with gzip.open(path, "rt") as f:
                existing = json.load(f, object_hook=_object_hook)
            existing_ids = {r.get("objectId") for r in existing}
        except (json.JSONDecodeError, EOFError, OSError) as e:
            print(f"Warning: could not read existing file ({e}), starting fresh.")
            existing = []

    new_records = []
    for a in alerts:
        if isinstance(a, dict):
            oid = a.get("objectId")
            if oid not in existing_ids:
                new_records.append(a)
        else:
            if a.objectId not in existing_ids:
                new_records.append(a.model_dump())
    skipped = len(alerts) - len(new_records)

    with gzip.open(path, "wt") as f:
        json.dump(existing + new_records, f, default=_default)

    print(f"Saved {len(new_records):,} new alerts to {path} (skipped {skipped:,} duplicates, {len(existing):,} already existed).")


def save_objects(ids, path="objects.json.gz"):
    """
    Save a list of object IDs to a gzip-compressed JSON file.
    If the file already exists, appends new IDs, skipping duplicates.
    Used to save candidates locally, as alternative to working on Fritz.

    Parameters
    ----------
    ids : list of str
    path : str or Path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids = set()
    if path.exists():
        try:
            with gzip.open(path, "rt") as f:
                existing_ids = set(json.load(f))
        except (json.JSONDecodeError, EOFError, OSError) as e:
            print(f"Warning: could not read existing file ({e}), starting fresh.")

    new_ids = [i for i in ids if i not in existing_ids]
    skipped = len(ids) - len(new_ids)

    with gzip.open(path, "wt") as f:
        json.dump(list(existing_ids) + new_ids, f)

    print(f"Saved {len(new_ids):,} new object IDs to {path} (skipped {skipped:,} duplicates, {len(existing_ids):,} already existed).")


def load_objects(path):
    """
    Load a list of object IDs saved by save_objects.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    list of str
    """
    with gzip.open(Path(path), "rt") as f:
        ids = json.load(f)
    print(f"Loaded {len(ids):,} object IDs from {path}.")
    return ids


def fetch_latest_alerts(object_ids, survey="LSST", save=True, verbose=True):
    """
    Fetch the current object record for each object ID using a single API call
    per object (get_object), which is much faster than pulling full alert history.

    Parameters
    ----------
    object_ids : list of str
    survey : str
        "LSST" or "ZTF". Default "LSST".
    save : bool
        If True (default), save the fetched alerts to
        data/alert_download/raw_files/latest_alerts_{survey}.json.gz.
    verbose : bool
        If True (default), print progress per object.

    Returns
    -------
    list of ZtfAlert | LsstAlert
        One alert per successfully fetched object ID.
    """
    latest = []
    failed = []
    for oid in object_ids:
        if verbose:
            print(f"Fetching {oid}...")
        try:
            alert = _babamul_api.get_object(survey, oid)
            latest.append(alert)
        except Exception as e:
            failed.append(oid)
            if verbose:
                print(f"  Failed for {oid}: {e}")
    print(f"Fetched {len(latest):,}/{len(object_ids):,} objects ({len(failed):,} failed).")
    if save and latest:
        _repo_root = Path(__file__).resolve().parents[3]
        out_path = _repo_root / "data" / "alert_download" / "raw_files" / f"latest_alerts_{survey}.json.gz"
        save_alerts(latest, out_path)
    return latest


def load_alerts(path, survey="LSST"):
    """
    Load alerts from one or more gzip-compressed JSON files saved by save_alerts.

    Parameters
    ----------
    path : str or Path or list of (str or Path)
        Single file path or list of file paths to load and combine.
    survey : str
        "LSST" or "ZTF", used to select the correct model class.

    Returns
    -------
    list of ZtfAlert | LsstAlert
    """
    def _object_hook(obj):
        if "__bytes__" in obj:
            return base64.b64decode(obj["__bytes__"])
        return obj

    def _load_one(p):
        with gzip.open(Path(p), "rt") as f:
            data = json.load(f, object_hook=_object_hook)
        print(f"Loaded {len(data):,} alerts from {p}.")
        return data

    model = ZtfAlert if survey == "ZTF" else LsstAlert

    if isinstance(path, (list, tuple)):
        data = []
        for p in path:
            data.extend(_load_one(p))
    else:
        data = _load_one(path)

    alerts = [model.model_validate(_coerce_alert(a)) for a in data]
    # The main alerts API doesn't return photometry history inline — those fields
    # are fetched lazily by babamul when show() is called. _coerce_alert converts
    # the None values to [] so pydantic accepts them, but that tricks babamul into
    # thinking photometry was already fetched. Reset to None to re-enable lazy fetch.
    for alert in alerts:
        if not alert.prv_candidates and not alert.fp_hists:
            alert.prv_candidates = None
            alert.fp_hists = None
    return alerts


def combine_alert_files(input_dir, output_path, pattern="*.json.gz", input_files=None, delete_raw=False):
    """
    Combine alert chunk files into a single .json.gz file.

    Parameters
    ----------
    input_dir : str or Path
        Directory containing chunk files (e.g. "data/alert_download/raw_files").
    output_path : str or Path
        Destination file for the combined output.
    pattern : str
        Glob pattern to match chunk files. Default "*.json.gz". Ignored if input_files is given.
    input_files : list of str, optional
        Specific filenames (within input_dir) to combine. If provided, pattern is ignored.
    delete_raw : bool
        If True, delete the input chunk files after combining. Default False.
    """
    input_dir = Path(input_dir)
    if input_files is not None:
        files = [input_dir / f for f in input_files]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(f"Missing files: {[str(f) for f in missing]}")
    else:
        files = sorted(input_dir.glob(pattern))
    if not files:
        print(f"No files matching '{pattern}' found in {input_dir}.")
        return

    combined = []
    for f in files:
        with gzip.open(f, "rt") as fh:
            combined.extend(json.load(fh))
        print(f"  {f.name}: {len(combined):,} alerts total")

    # Deduplicate by objectId, keeping the first occurrence
    seen = set()
    deduped = []
    for alert in combined:
        oid = alert.get("objectId")
        if oid not in seen:
            seen.add(oid)
            deduped.append(alert)
    n_dupes = len(combined) - len(deduped)
    if n_dupes:
        print(f"  Removed {n_dupes:,} duplicate alerts ({len(deduped):,} unique).")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt") as fh:
        json.dump(deduped, fh)
    print(f"Saved {len(deduped):,} alerts to {output_path}.")

    if delete_raw:
        for f in files:
            f.unlink()
        print(f"Deleted {len(files)} raw chunk files from {input_dir}.")


# ── Positional separation utilities ───────────────────────────────────────────

_Z_COLS = ("z", "z_phot", "zphot", "photoz", "z_best", "redshift")
_Z_UNC_COLS = ("z_err", "z_unc", "z_phot_err", "zphot_err", "ez_best", "redshift_err")


def angular_sep_to_parsecs_with_error(redshift, separation_arcsec, sigma_sep_arcsec, sigma_z):
    """
    Convert angular separation to physical separation in parsecs,
    with error propagation from position and redshift uncertainties.

    Uses angular diameter distance d_A, which correctly accounts for photons
    traveling through expanding space.

    Parameters
    ----------
    redshift : float
    separation_arcsec : float
    sigma_sep_arcsec : float
        Combined 1-sigma angular separation uncertainty in arcsec.
    sigma_z : float
        1-sigma redshift uncertainty.

    Returns
    -------
    sep_pc : float
    sep_err_pc : float
    """
    arcsec_to_rad = (1 * u.arcsec).to(u.rad).value
    d_A_pc = cosmo.angular_diameter_distance(redshift).to(u.pc).value

    sep_rad = separation_arcsec * arcsec_to_rad
    sep_pc = d_A_pc * sep_rad

    sigma_sep_rad = sigma_sep_arcsec * arcsec_to_rad
    err_position = d_A_pc * sigma_sep_rad

    dz = 1e-4
    d_A_plus  = cosmo.angular_diameter_distance(redshift + dz).to(u.pc).value
    d_A_minus = cosmo.angular_diameter_distance(redshift - dz).to(u.pc).value
    dd_A_dz = (d_A_plus - d_A_minus) / (2 * dz)
    err_redshift = dd_A_dz * sep_rad * sigma_z

    sep_err_pc = np.sqrt(err_position**2 + err_redshift**2)
    return sep_pc, sep_err_pc


def get_catalog_separation_parsecs(alert, catalog_entry: dict, catalog_name: str):
    """
    Compute physical separation (pc) between an alert and a catalog crossmatch entry,
    with full error propagation.

    Position uncertainty priority:
      1. Per-source: catalog_entry['pos_unc'] (arcsec) if present and not None.
      2. Global: global_ra_unc_mas / global_dec_unc_mas from catalogs_catalog.py,
         combined in quadrature.
      3. Fallback: 0.05 arcsec (50 mas).

    The angular separation is always computed from SkyCoord.

    Parameters
    ----------
    alert : LsstAlert | ZtfAlert | dict
    catalog_entry : dict
        Single row from catalog_crossmatch output.
    catalog_name : str
        Catalog stem or filename (e.g. 'COSMOS2025_cut' or 'COSMOS2025_cut.fits').

    Returns
    -------
    (sep_pc, sep_err_pc) : (float, float) or (None, None) if z unavailable.
    """
    from thor.catalogs_catalog import catalogs as _catalogs_meta

    # --- alert position ---
    if hasattr(alert, 'candidate'):
        alert_ra  = alert.candidate.ra
        alert_dec = alert.candidate.dec
        alert_ra_unc_deg  = alert.candidate.raErr  or 0.0
        alert_dec_unc_deg = alert.candidate.decErr or 0.0
    else:
        alert_ra  = alert['ra']
        alert_dec = alert['dec']
        alert_ra_unc_deg  = alert.get('raErr')  or 0.0
        alert_dec_unc_deg = alert.get('decErr') or 0.0

    # --- catalog position ---
    catalog_ra  = catalog_entry.get('ra')
    catalog_dec = catalog_entry.get('dec')
    if catalog_ra is None or catalog_dec is None:
        return None, None

    # --- redshift ---
    cols_lower = {k.lower(): k for k in catalog_entry}
    z_key = next((cols_lower[c] for c in _Z_COLS if c in cols_lower), None)
    if z_key is None:
        return None, None
    z = catalog_entry[z_key]
    if z is None or z <= 0:
        return None, None

    z_unc_key = next((cols_lower[c] for c in _Z_UNC_COLS if c in cols_lower), None)
    z_unc = catalog_entry[z_unc_key] if z_unc_key is not None else 0.0
    if z_unc is None:
        z_unc = 0.0

    # --- angular separation ---
    c1 = SkyCoord(ra=alert_ra * u.deg, dec=alert_dec * u.deg)
    c2 = SkyCoord(ra=catalog_ra * u.deg, dec=catalog_dec * u.deg)
    sep_arcsec = c1.separation(c2).to(u.arcsec).value

    # --- catalog position uncertainty ---
    pos_unc = catalog_entry.get('pos_unc')
    if pos_unc is not None:
        catalog_sigma_arcsec = float(pos_unc)
    else:
        meta_key = catalog_name if catalog_name.endswith('.fits') else catalog_name + '.fits'
        meta = _catalogs_meta.get(meta_key, {})
        ra_mas  = meta.get("global_ra_unc_mas")
        dec_mas = meta.get("global_dec_unc_mas")
        ra_unc  = (ra_mas  / 1000.0) if ra_mas  is not None else 0.0
        dec_unc = (dec_mas / 1000.0) if dec_mas is not None else 0.0
        if ra_unc > 0.0 or dec_unc > 0.0:
            catalog_sigma_arcsec = np.sqrt(ra_unc**2 + dec_unc**2)
        else:
            catalog_sigma_arcsec = 0.05  # 50 mas fallback

    # --- alert position uncertainty (deg -> arcsec) ---
    alert_ra_unc_arcsec  = alert_ra_unc_deg  * 3600 * np.cos(np.radians(alert_dec))
    alert_dec_unc_arcsec = alert_dec_unc_deg * 3600

    sigma_sep_arcsec = np.sqrt(
        alert_ra_unc_arcsec**2 + alert_dec_unc_arcsec**2
        + catalog_sigma_arcsec**2
    )

    return angular_sep_to_parsecs_with_error(
        redshift=z,
        separation_arcsec=sep_arcsec,
        sigma_sep_arcsec=sigma_sep_arcsec,
        sigma_z=z_unc,
    )