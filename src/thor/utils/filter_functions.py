import os
from pathlib import Path
from babamul import LsstAlert, ZtfAlert
from babamul.models import add_cross_matches
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams["font.family"] = "Liberation Serif"
import pandas as pd
import numpy as np
from collections import defaultdict

from thor.utils.fetch_alerts import babamul_get_alerts, get_catalog_separation_parsecs



def generic_filter(alerts: list[ZtfAlert | LsstAlert]) -> list[ZtfAlert | LsstAlert]:
    """
    Filter with high level cuts to select generically for astrophysical sources.
    Used when fetching alerts from Babamul API and filtering locally
    https://sdm-schemas.lsst.io/apdb.html
    """
    def _keep(alert: ZtfAlert | LsstAlert) -> bool:
        if isinstance(alert, ZtfAlert):
            return False  # for now we read from the no ztf match topic
        if isinstance(alert, LsstAlert):
            if alert.candidate.isDipole:  # Source well fit by a dipole, ie image subtraction artifact
                return False
            if alert.candidate.psfFlux_flag:  # Failure to derive linear least-squares fit of psf model.
                return False
            # Only consider alerts with a reasonable PSF fit (using a threshold on the reduced chi2 of the PSF fit)
            if alert.candidate.psfChi2 / alert.candidate.psfNdata > 10.0:
                return False
            if alert.candidate.snr < 3.0:
                return False
            if alert.candidate.extendedness is None:  # 0-1 where 1=extended.
                return False
            if alert.candidate.shape_flag:  # set if anything went wrong when measuring the shape
                return False
            if alert.candidate.centroid_flag:  # set if anything went wrong when fitting the centroid
                return False

        if alert.drb < 0.4:  # Only consider alerts with a real-bogus score above 0.4
            return False
        if alert.properties.rock:  # Exclude alerts that are likely to be known SSOs
            return False
        if alert.properties.star:  # Exclude likely stars (PS1 PSC for ZTF, LSPSC for LSST)
            return False
        if alert.properties.near_brightstar:  # same here
            return False
        if not alert.candidate.isdiffpos:  # Only consider positive subtractions
            return False
        # Filter for bright mag in PSF photometry - currently don't do this, as our sources are dim
        # if alert.candidate.magpsf is None or alert.candidate.magpsf > 21.5:
        #     return False
        return alert.properties.stationary  # Must be detected at least twice with sufficient time separation

    return [a for a in alerts if _keep(a)]


def roman_generic_filter(alerts: list[dict]) -> list[dict]:
    """
    Filter Roman alerts (raw dicts) with generic quality cuts.
    Uses 'reliability' (instead of drb) and 'psfRChi2' (instead of psfChi2/psfNdata).
    Skips LSST-only fields (isDipole, extendedness, shape_flag, centroid_flag, star,
    near_brightstar, stationary) which Roman does not provide.
    """
    def _keep(alert: dict) -> bool:
        candidate = alert.get("candidate", alert)
        reliability = alert.get("reliability") or candidate.get("reliability")
        if reliability is not None and reliability < 0.4:
            return False
        psf_rchi2 = candidate.get("psfRChi2")
        if psf_rchi2 is not None and psf_rchi2 > 10.0:
            return False
        snr = candidate.get("snr")
        if snr is not None and snr < 3.0:
            return False
        is_rock = alert.get("properties", {}).get("rock") or candidate.get("is_rock")
        if is_rock:
            return False
        isdiffpos = candidate.get("isdiffpos")
        if isdiffpos is not None and not isdiffpos:
            return False
        return True

    return [a for a in alerts if _keep(a)]


def _alert_ra(a) -> float:
    """Extract RA from a babamul alert model or a raw Roman dict."""
    if isinstance(a, dict):
        return a.get("ra") or a.get("candidate", {}).get("ra")
    return a.candidate.ra


def _alert_dec(a) -> float:
    """Extract Dec from a babamul alert model or a raw Roman dict."""
    if isinstance(a, dict):
        return a.get("dec") or a.get("candidate", {}).get("dec")
    return a.candidate.dec


def _alert_id(a, fallback_index: int) -> str:
    """Extract objectId from a babamul alert model or a raw Roman dict."""
    if isinstance(a, dict):
        return a.get("objectId", str(fallback_index))
    return a.objectId


def _band_mags_from_alerts(
    object_alerts: list[ZtfAlert | LsstAlert],
) -> dict[str, list[float]]:
    """
    Extract {band: [magnitudes]} from a list of per-epoch alerts.

    For ZTF uses candidate.fid + candidate.magpsf.
    For LSST converts candidate.psfFlux (nJy) to AB magnitude using zp=31.4.
    """
    ZTF_FID = {1: "g", 2: "r", 3: "i"}
    LSST_ZP = 31.4  # AB mag, flux in nJy

    band_mags: dict[str, list[float]] = {}
    for a in object_alerts:
        if isinstance(a, ZtfAlert):
            band = ZTF_FID.get(a.candidate.fid)
            mag = a.candidate.magpsf
        else:
            band = str(a.candidate.band) if a.candidate.band is not None else None
            flux = a.candidate.psfFlux
            mag = (-2.5 * np.log10(flux) + LSST_ZP) if (flux and flux > 0) else None
        if band and mag is not None:
            band_mags.setdefault(band, []).append(mag)
    return band_mags


def _band_series_from_alerts(
    object_alerts: list[ZtfAlert | LsstAlert],
) -> dict[str, list[tuple[float, float]]]:
    """
    Extract {band: [(time, mag), ...]} from a list of per-epoch alerts, sorted by time.

    Multiple detections in the same band on the same night (same integer day) are
    collapsed to a single point: the median magnitude at the median time.

    Time is JD for ZTF and MJD for LSST 
    """
    ZTF_FID = {1: "g", 2: "r", 3: "i"}
    LSST_ZP = 31.4

    # group raw detections by (band, night)
    nightly: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for a in object_alerts:
        if isinstance(a, ZtfAlert):
            band = ZTF_FID.get(a.candidate.fid)
            mag = a.candidate.magpsf
            t = a.candidate.jd
        else:
            band = str(a.candidate.band) if a.candidate.band is not None else None
            flux = a.candidate.psfFlux
            mag = (-2.5 * np.log10(flux) + LSST_ZP) if (flux and flux > 0) else None
            t = a.candidate.midpointMjdTai
        if band and mag is not None and t is not None:
            nightly[(band, int(t))].append((t, mag))

    # collapse each night to median time + median magnitude
    series: dict[str, list[tuple[float, float]]] = {}
    for (band, _night), pts in nightly.items():
        t_med = float(np.median([p[0] for p in pts]))
        m_med = float(np.median([p[1] for p in pts]))
        series.setdefault(band, []).append((t_med, m_med))

    for band in series:
        series[band].sort(key=lambda x: x[0])
    return series


def _is_rising(
    object_alerts: list[ZtfAlert | LsstAlert],
    min_separation_days: float = 1.0,
) -> bool:
    """
    Return True if at least one band has three detections each separated by at
    least ``min_separation_days``, and those three show a rising brightness trend.

    Requires the first such trio per band (greedy earliest selection).
    Returns False if no band can produce three sufficiently separated detections.
    """
    series = _band_series_from_alerts(object_alerts)

    for pts in series.values():
        # greedily pick detections at least min_separation_days apart
        separated = [pts[0]]
        for t, mag in pts[1:]:
            if t - separated[-1][0] >= min_separation_days:
                separated.append((t, mag))
            if len(separated) == 3:
                break

        if len(separated) < 3:
            continue

        ts = np.array([p[0] for p in separated])
        mags = np.array([p[1] for p in separated])
        slope = np.polyfit(ts - ts[0], mags, 1)[0]
        if slope < 0:  # magnitude decreasing = brightness rising
            return True

    return False


def tde_filter(
    alerts: list[ZtfAlert | LsstAlert],
    min_detections: int = 2,
    milliquas_radius_arcsec: float = 3.0,
) -> list[ZtfAlert | LsstAlert]:
    """
    Filter alerts for TDE candidates.

    Applies the following cuts in order:
    1. Minimum historical detections (ndethist) (note - could be covered by rising cut).
    2. Reject alerts with a Milliquas crossmatch within ``milliquas_radius_arcsec``
       (removes known/likely AGN/quasars).
    3. rising FIXME had bug with fetching past alerts, decided to remove for now

    Parameters
    ----------
    alerts : list of ZtfAlert | LsstAlert
    min_detections : int
        Minimum number of historical detections required. Default 5.
    milliquas_radius_arcsec : float
        Reject alerts with a Milliquas match closer than this. Default 3.0.

    Returns
    -------
    list of ZtfAlert | LsstAlert
    """
    # --- 1. Detection count cut ---
    passed = [
        a for a in alerts
        if a.candidate.ndethist is not None and a.candidate.ndethist >= min_detections
    ]
    print(f"After detection count filter (>={min_detections}), {len(passed)} remain.")

    # Fetch cross-matches in bulk for alerts that don't have them yet
    needs_xmatch = [a for a in passed if a.cross_matches is None]
    if needs_xmatch:
        add_cross_matches(needs_xmatch)

    # --- 2. Milliquas cut: reject known AGN/quasars ---
    def _has_milliquas_match(alert: ZtfAlert | LsstAlert) -> bool:
        xm = alert.cross_matches
        if xm is None or not xm.milliquasar:
            return False
        return any(
            m.distance_arcsec is not None and m.distance_arcsec <= milliquas_radius_arcsec
            for m in xm.milliquasar
        )

    passed = [a for a in passed if not _has_milliquas_match(a)]
    print(f"After Milliquas cut (<={milliquas_radius_arcsec}\"), {len(passed)} remain.")

    #FIXME currently not cutting on rising here - this function had bug
    # # Fetch all per-band alerts once for each surviving object
    # object_alerts_map = {a.objectId: babamul_get_alerts(a) for a in passed}

    # # --- 3. Rising brightness cut ---
    # passed = [a for a in passed if _is_rising(object_alerts_map[a.objectId])]
    # print(f"After rising cut, {len(passed)} remain.")

    return passed

def nearby_tde_filter(
    alerts: list[ZtfAlert | LsstAlert],
    min_detections: int = 5,
    milliquas_radius_arcsec: float = 3.0,
    wise_w1w2_max: float = 0.8,
    max_gr: float = 0.3,
) -> list[ZtfAlert | LsstAlert]:
    """
    Filter alerts for TDE candidates.

    Applies the following cuts in order:
    1. Minimum historical detections (ndethist).
    2. Reject alerts with a Milliquas crossmatch within ``milliquas_radius_arcsec``
       (removes known/likely AGN/quasars).
    3. Colour cut: fetch all per-band alerts for each object via the API and
       require median g-r < ``max_gr``. Alerts with only one band observed are
       passed through (colour cannot be measured).
    4. rising brightness cut: require at least one band to have three detections

    Parameters
    ----------
    alerts : list of ZtfAlert | LsstAlert
    min_detections : int
        Minimum number of historical detections required. Default 5.
    milliquas_radius_arcsec : float
        Reject alerts with a Milliquas match closer than this. Default 3.0.
    wise_w1w2_max : float
        (Reserved) Maximum allowed w1-w2 from the closest CatWISE match. Default 0.8.
    max_gr : float
        Maximum allowed median g-r colour. Default 0.3.

    Returns
    -------
    list of ZtfAlert | LsstAlert
    """
    # --- 1. Detection count cut ---
    passed = [
        a for a in alerts
        if a.candidate.ndethist is not None and a.candidate.ndethist >= min_detections
    ]
    print(f"After detection count filter (>={min_detections}), {len(passed)} remain.")

    # Fetch cross-matches in bulk for alerts that don't have them yet
    needs_xmatch = [a for a in passed if a.cross_matches is None]
    if needs_xmatch:
        add_cross_matches(needs_xmatch)

    # --- 2. Milliquas cut: reject known AGN/quasars ---
    def _has_milliquas_match(alert: ZtfAlert | LsstAlert) -> bool:
        xm = alert.cross_matches
        if xm is None or not xm.milliquasar:
            return False
        return any(
            m.distance_arcsec is not None and m.distance_arcsec <= milliquas_radius_arcsec
            for m in xm.milliquasar
        )

    passed = [a for a in passed if not _has_milliquas_match(a)]
    print(f"After Milliquas cut (<={milliquas_radius_arcsec}\"), {len(passed)} remain.")

    # Fetch all per-band alerts once for each surviving object
    object_alerts_map = {a.objectId: babamul_get_alerts(survey=a.survey, object_id=a.objectId) for a in passed}

    # --- 3. g-r colour cut ---
    def _is_blue(alert: ZtfAlert | LsstAlert) -> bool:
        band_mags = _band_mags_from_alerts(object_alerts_map[alert.objectId])
        if "g" not in band_mags or "r" not in band_mags:
            return True  # can't compute colour, pass through
        return float(np.median(band_mags["g"]) - np.median(band_mags["r"])) < max_gr

    passed = [a for a in passed if _is_blue(a)]
    print(f"After g-r < {max_gr} colour cut, {len(passed)} remain.")

    # --- 4. Rising brightness cut ---
    passed = [a for a in passed if _is_rising(object_alerts_map[a.objectId])]
    print(f"After rising cut, {len(passed)} remain.")

    return passed


def filter_alerts(
    alerts: list[ZtfAlert | LsstAlert] | dict,
    *filters,
) -> list[ZtfAlert | LsstAlert] | dict:
    """
    Apply a sequence of filter functions to a list of alerts or crossmatch dict.

    Each filter must accept a list and return a list. Filters are applied in order.
    If a dict (output of catalog_crossmatch) is passed, alerts are extracted,
    filtered, and the dict is rebuilt keeping only surviving objects.

    Parameters
    ----------
    alerts : list of ZtfAlert | LsstAlert, or dict (catalog_crossmatch output)
    *filters : callable
        Filter functions to apply, e.g. generic_filter, tde_filter.
    """
    if isinstance(alerts, dict):
        alert_list = [v["LSST"] for v in alerts.values()]
        for f in filters:
            alert_list = f(alert_list)
        surviving_ids = {_alert_id(a, j) for j, a in enumerate(alert_list)}
        result = {obj_id: obj for obj_id, obj in alerts.items() if obj_id in surviving_ids}
        print(f"After filtering, {len(result)} remain.")
        return result
    else:
        result = alerts
        for f in filters:
            result = f(result)
        print(f"After filtering, {len(result)} remain.")
        return result

def deduplicate_alerts(alerts) -> list:
    """
    deduplicate alerts by object objectId, keeping the most recent alert for each.
    Supports both babamul model objects and raw Roman dicts.
    """
    def _jd(a):
        if isinstance(a, dict):
            return a.get("candidate", a).get("jd", 0.0) or 0.0
        return a.candidate.jd or 0.0

    alerts_to_scan = {}
    for a in alerts:
        oid = _alert_id(a, id(a))
        if oid not in alerts_to_scan or _jd(a) > _jd(alerts_to_scan[oid]):
            alerts_to_scan[oid] = a
    alerts_to_scan = list(alerts_to_scan.values())
    print(f"After deduplication, {len(alerts_to_scan)} unique alerts remain.")
    return alerts_to_scan


def catalog_filter(
    crossmatched_objects: dict,
    z_min: float = 0.3,
) -> dict:
    """
    Filter crossmatched objects dict by crossmatched catalog object features.
    
    Checks common redshift column names: z, Z_BEST, ZPHOT, zfinal, zpdf_med.
    An object passes if at least one matched catalog has a redshift >= z_min.

    Parameters
    ----------
    crossmatched_objects : dict
        Output of catalog_crossmatch.
    z_min : float
        Minimum redshift. Default 0.3.

    Returns
    -------
    dict
        Filtered subset of crossmatched_objects.
    """
    Z_COLS = {'z', 'Z_BEST', 'ZPHOT', 'zfinal', 'zpdf_med'}

    result = {}
    for obj_id, obj in crossmatched_objects.items():
        for key, data in obj.items():
            if key == "LSST" or data is None:
                continue
            z_val = next((data[c] for c in Z_COLS if c in data and data[c] is not None), None)
            if z_val is not None and z_val >= z_min:
                result[obj_id] = obj
                break

    print(f"After catalog_filter (z>={z_min}): {len(result)}/{len(crossmatched_objects)} objects remain.")
    return result


def catalog_crossmatch(
    alerts: list[ZtfAlert | LsstAlert] | None = None,
    ra: float | list[float] | None = None,
    dec: float | list[float] | None = None,
    catalog_name: str | list[str] | None = None,
    catalog_path: str | None = None,
    radius_arcsec: float = 2.0,
    method: str = "conesearch",
    priors: dict | None = None,
    likes: dict | None = None,
):
    """
    Crossmatch alerts or coordinates against one or all .fits catalogs in catalog_path.

    Parameters
    ----------
    alerts : list of ZtfAlert | LsstAlert, optional
        Pre-filtered alerts.
    ra : float or list of float, optional
        RA(s) in degrees. Used instead of alerts when provided.
    dec : float or list of float, optional
        Dec(s) in degrees. Used instead of alerts when provided.
    catalog_name : str or list[str] or None
        Filename(s) of specific catalog(s) to use (e.g. 'COSMOS2025_cut.fits').
        If None, crossmatches against all .fits files in catalog_path.
    catalog_path : str or Path, optional
        Directory containing .fits catalogs. Defaults to data/catalogs/ at the repo root.
    radius_arcsec : float
        Match radius in arcseconds (conesearch only). Default 2.0.
    method : str
        'conesearch' (default) or 'prost'. conesearch keeps the closest match per
        catalog; prost runs full probabilistic host association via astro_prost.
    priors : dict, optional
        Prior distributions for prost (e.g. {"offset": uniform(...)}). If None,
        defaults to offset-only with uniform(0, 10) prior.
    likes : dict, optional
        Likelihood functions for prost (e.g. {"offset": gamma(...)}). If None,
        defaults to gamma(a=0.75) offset likelihood.

    Returns
    -------
    For method='conesearch': dict keyed by objectId (or integer index), values are
        dicts with per-catalog row data.
    For method='prost': pd.DataFrame returned directly by associate_sample.
    """
    if alerts is None and ra is None:
        raise ValueError("Provide either alerts or ra/dec coordinates.")

    if catalog_path is None:
        catalog_path = Path(__file__).resolve().parents[3] / "data" / "catalogs"
    catalog_path = Path(catalog_path)

    fits_files = sorted(f for f in os.listdir(catalog_path) if f.endswith('.fits'))
    if not fits_files:
        raise FileNotFoundError(f"No .fits files found in {catalog_path}")

    if catalog_name is not None:
        fits_files = [catalog_name] if isinstance(catalog_name, str) else list(catalog_name)

    if alerts is not None:
        ra_list   = [_alert_ra(a)              for a in alerts]
        dec_list  = [_alert_dec(a)             for a in alerts]
        name_list = [_alert_id(a, j) for j, a in enumerate(alerts)]
    else:
        ra_list  = [ra]  if isinstance(ra,  (int, float)) else list(ra)
        dec_list = [dec] if isinstance(dec, (int, float)) else list(dec)
        name_list = [str(i) for i in range(len(ra_list))]

    if method == "prost":
        return _crossmatch_prost(
            ra_list, dec_list, name_list, fits_files, catalog_path, priors, likes
        )

    # --- conesearch (original behaviour) ---
    input_coords = SkyCoord(ra=ra_list, dec=dec_list, unit="deg")

    def _safe_val(v):
        import numpy.ma as ma
        if isinstance(v, ma.core.MaskedConstant):
            return None
        if hasattr(v, 'item'):
            return v.item()
        return v

    catalog_results = {}
    for fname in fits_files:
        stem = fname.replace('.fits', '')
        cat = Table.read(catalog_path / fname)
        names = [n for n in cat.colnames if len(cat[n].shape) <= 1]
        cat = cat[names]

        ra_col  = next((c for c in cat.colnames if c.lower() == 'ra'),  None)
        dec_col = next((c for c in cat.colnames if c.lower() == 'dec'), None)
        if ra_col is None or dec_col is None:
            print(f"Skipping {fname}: no ra/dec columns found.")
            continue

        cat_coords = SkyCoord(ra=cat[ra_col], dec=cat[dec_col], unit="deg")
        idx, sep, _ = input_coords.match_to_catalog_sky(cat_coords)
        sep_arcsec = sep.to(u.arcsec).value
        within = sep_arcsec <= radius_arcsec

        row_dicts = []
        for j, (i, matched) in enumerate(zip(idx, within)):
            if matched:
                row_dict = {c: _safe_val(cat[c][i]) for c in cat.colnames}
                row_dict['conesearch_arcsecs'] = float(sep_arcsec[j])
                alert_or_coord = alerts[j] if alerts is not None else {"ra": ra_list[j], "dec": dec_list[j]}
                sep_pc, sep_err_pc = get_catalog_separation_parsecs(alert_or_coord, row_dict, fname)
                row_dict['sep_pc']     = sep_pc
                row_dict['sep_err_pc'] = sep_err_pc
                row_dicts.append((j, row_dict))
            else:
                row_dicts.append((j, None))

        catalog_results[stem] = row_dicts
        print(f"{fname}: {within.sum()}/{len(input_coords)} matched within {radius_arcsec}\".")

    result = {}
    inputs = alerts if alerts is not None else list(range(len(ra_list)))
    for j, inp in enumerate(inputs):
        obj_id = _alert_id(inp, j) if alerts is not None else j
        cat_entries = {stem: rows[j][1] for stem, rows in catalog_results.items()}
        if any(v is not None for v in cat_entries.values()):
            result[obj_id] = {"LSST": inp, **cat_entries}

    print(f"Total: {len(result)}/{len(inputs)} inputs matched in at least one catalog.")
    return result


# Prost catalog keys are cached across calls so FITS files are only loaded once.
_PROST_REGISTERED: set[str] = set()

_Z_COL_CANDIDATES = ("z", "z_phot", "zphot", "photoz", "z_best", "redshift")
_ZSTD_COL_CANDIDATES = ("z_err", "z_phot_err", "zphot_err", "ez_best", "redshift_err")


def _fits_stem_to_prost_key(fname: str) -> str:
    """ASTRODEEP_ABELL2744_cut.fits -> astrodeepabell2744 (matches prost's sanitize_input)"""
    import re
    stem = fname.replace('.fits', '').replace('_cut', '')
    return re.sub(r'[_\-\s]', '', stem).lower()


def _crossmatch_prost(ra_list, dec_list, name_list, fits_files, catalog_path, priors, likes):
    from scipy.stats import gamma, uniform
    from thor.utils.prost_catalogs import register_local_catalog
    from astro_prost import associate_sample

    prost_keys = []
    # keep loaded DataFrames so we can look up per-row source catalog labels after prost runs
    key_to_df: dict[str, pd.DataFrame] = {}

    for fname in fits_files:
        key = _fits_stem_to_prost_key(fname)
        if key not in _PROST_REGISTERED:
            df = Table.read(catalog_path / fname).to_pandas()
            cols_lower = {c.lower(): c for c in df.columns}

            z_col = next((cols_lower[c] for c in _Z_COL_CANDIDATES if c in cols_lower), None)
            if z_col is None:
                print(f"Skipping {fname} for prost: no redshift column found.")
                continue

            z_std_col = next((cols_lower[c] for c in _ZSTD_COL_CANDIDATES if c in cols_lower), None)

            # ensure required columns exist
            if 'id' not in cols_lower:
                df = df.reset_index(drop=True)
                df.insert(0, 'id', df.index.astype(str))
            else:
                df['id'] = df['id'].astype(str)

            # decode bytes columns (FITS strings round-trip as bytes)
            for col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].apply(
                        lambda v: v.decode() if isinstance(v, bytes) else v
                    )

            register_local_catalog(key, df, catalog_label=fname, z_col=z_col, z_std_col=z_std_col)
            _PROST_REGISTERED.add(key)
            print(f"Registered {fname} as prost catalog '{key}' (z={z_col}, z_std={z_std_col}).")
            key_to_df[key] = df
        else:
            # already registered in a previous call — reload for the lookup
            df = Table.read(catalog_path / fname).to_pandas()
            if 'id' in df.columns:
                df['id'] = df['id'].astype(str)
            key_to_df[key] = df

        prost_keys.append(key)

    if not prost_keys:
        raise ValueError("No catalogs could be registered for prost (missing redshift columns?).")

    if len(name_list) == 0:
        print("Prost: 0 transients to associate — skipping.")
        return pd.DataFrame()

    if priors is None:
        priors = {"offset": uniform(loc=0, scale=10)}
    if likes is None:
        likes = {"offset": gamma(a=0.75)}

    transient_catalog = pd.DataFrame({
        'name': name_list,
        'ra':   ra_list,
        'dec':  dec_list,
    })

    # parallel=False: worker processes spawned by ProcessPoolExecutor don't
    # inherit the in-process catalog registrations made by register_local_catalog.
    results = associate_sample(
        transient_catalog,
        priors=priors,
        likes=likes,
        catalogs=prost_keys,
        name_col='name',
        coord_cols=('ra', 'dec'),
        save=False,
        parallel=False,
    )

    # --- look up per-row source catalog label from the field file's 'catalog' column ---
    def _resolve_source_catalog(row, prefix="host"):
        prost_key = str(row.get("best_cat", "")) if prefix == "host" else str(row.get(f"{prefix}_best_cat", ""))
        obj_id    = row.get(f"{prefix}_objID")
        if prost_key not in key_to_df or obj_id is None or (isinstance(obj_id, float) and np.isnan(obj_id)):
            return prost_key
        field_df = key_to_df[prost_key]
        if "catalog" not in field_df.columns:
            return prost_key
        match = field_df[field_df["id"] == str(obj_id)]
        if match.empty:
            return prost_key
        val = match["catalog"].iloc[0]
        return val.decode() if isinstance(val, bytes) else str(val)

    results["source_catalog"] = results.apply(_resolve_source_catalog, axis=1)

    confident = results[results['host_total_posterior'] > 0.3]
    print(f"\nProst: {len(confident)}/{len(results)} transients with host_total_posterior > 0.3:")
    for _, row in confident.iterrows():
        print(
            f"  {row['name']}  ->  host {row['host_objID']}  "
            f"(cat={row['source_catalog']}, posterior={row['host_total_posterior']:.3f}, "
            f"ra={row['host_ra']:.5f}, dec={row['host_dec']:.5f})"
        )

    return results


_CATALOG_GROUPS = {
    "ASTRODEEP": "ASTRODEEP",
    "CLAUDS": "CLAUDS",
    "COSMOS2025": "COSMOS2025",
}
_CATALOG_COLORS = {
    "ASTRODEEP": "#4477AA",
    "CLAUDS": "#EE6677",
    "COSMOS2025": "#228833",
}


def _resolve_catalog_path(catalog_path: str | Path | None) -> Path:
    if catalog_path is None:
        return Path(__file__).resolve().parents[3] / "data" / "catalogs"
    return Path(catalog_path)


def _load_redshifts(catalog_path: Path, z_range: tuple[float, float]) -> dict[str, np.ndarray]:
    """Return dict mapping source catalog label → combined valid-z array.

    Reads the 'catalog' column from each field FITS file to group objects by
    their source catalog (ASTRODEEP, CLAUDS, COSMOS2025).  SPECZ_LBG rows are
    skipped.  For ASTRODEEP rows, zspec is preferred over zphot where valid.
    """
    fits_files = sorted(f for f in os.listdir(catalog_path) if f.endswith(".fits"))
    if not fits_files:
        raise FileNotFoundError(f"No .fits files found in {catalog_path}")

    grouped: dict[str, list[np.ndarray]] = {g: [] for g in _CATALOG_GROUPS}
    for fname in fits_files:
        t = Table.read(catalog_path / fname)
        df = t.to_pandas()
        if "catalog" not in df.columns or "z" not in df.columns:
            continue
        # decode bytes if needed
        df["catalog"] = df["catalog"].apply(
            lambda v: v.decode() if isinstance(v, bytes) else str(v)
        )
        for group in _CATALOG_GROUPS:
            mask = df["catalog"].str.contains(group, regex=False)
            subset = df[mask].copy()
            if subset.empty:
                continue
            if group == "ASTRODEEP" and "zspec" in df.columns and "zphot" in df.columns:
                zspec = pd.to_numeric(subset["zspec"], errors="coerce").fillna(-1).values
                zphot = pd.to_numeric(subset["zphot"], errors="coerce").fillna(-1).values
                z = np.where(zspec > 0, zspec, zphot)
            else:
                z = pd.to_numeric(subset["z"], errors="coerce").values
            valid = np.isfinite(z) & (z >= z_range[0]) & (z <= z_range[1])
            grouped[group].append(z[valid])

    return {
        g: np.concatenate(arrs) if arrs else np.array([])
        for g, arrs in grouped.items()
        if arrs
    }


def plot_redshift_histogram(
    catalog_path: str | Path | None = None,
    z_bins: int | np.ndarray = 100,
    z_range: tuple[float, float] = (0.0, 8.0),
    z_max: float | None = None,
    ax: "plt.Axes | None" = None,
) -> "plt.Axes":
    """
    Plot a stacked histogram of galaxy counts as a function of redshift.

    Files are grouped by catalog family (ASTRODEEP, CLAUDS, COSMOS2025); all
    fields within the same family are merged into one color.  SPECZ files are
    skipped.  For ASTRODEEP, ``zspec`` is used when valid (> 0), else ``zphot``.
    All other catalogs use the ``z`` column.

    Parameters
    ----------
    catalog_path : str or Path, optional
        Directory containing the ``.fits`` catalogs.  Defaults to
        ``data/catalogs/`` at the repo root.
    z_bins : int or array-like
        Number of bins or explicit bin edges passed to ``plt.hist``. Default 100.
    z_range : (float, float)
        (z_min, z_max) range for the histogram. Default (0.0, 8.0).
    z_max : float, optional
        Override the upper redshift limit.  Shorthand for setting ``z_range[1]``.
    ax : matplotlib Axes, optional
        Axes to draw on.  A new figure is created when *None* (default).

    Returns
    -------
    matplotlib.axes.Axes
    """
    if z_max is not None:
        z_range = (z_range[0], z_max)
    catalog_path = _resolve_catalog_path(catalog_path)
    grouped_z = _load_redshifts(catalog_path, z_range)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    groups = list(grouped_z.keys())
    ax.hist(
        [grouped_z[g] for g in groups],
        bins=z_bins,
        range=z_range,
        stacked=True,
        label=groups,
        color=[_CATALOG_COLORS[g] for g in groups],
        edgecolor="none",
        alpha=0.85,
    )

    ax.set_yscale("log")
    ax.set_xlabel("Redshift $z$", fontsize=26)
    ax.set_ylabel("Galaxy count", fontsize=26)
    ax.set_title("Galaxy count vs. redshift by catalog", fontsize=28)
    ax.tick_params(labelsize=16)
    ax.legend(fontsize=14, loc="upper right", framealpha=0.7)
    ax.set_xlim(z_range)
    plt.tight_layout()
    plt.show()
    return ax


def plot_luminosity_mass_distribution(
    catalog_path: str | Path | None = None,
) -> tuple["plt.Figure", np.ndarray]:
    """
    Two-panel figure showing galaxy luminosity and stellar mass from COSMOS2025.

    Left panel  : 2-D hexbin of redshift vs. absolute r-band magnitude (``mabs_r``),
                  representing the redshift–luminosity parameter space.
    Right panel : Histogram of log10 stellar mass (``mass_med``) split by redshift
                  slice, showing the mass distribution sampled by the catalog.

    Sentinel values (``mabs_r < -40``, ``mass_med < 0``) are masked out.

    Parameters
    ----------
    catalog_path : str or Path, optional
        Directory containing the ``.fits`` catalogs.  Defaults to
        ``data/catalogs/`` at the repo root.

    Returns
    -------
    fig, axes : (Figure, ndarray of Axes)
    """
    catalog_path = _resolve_catalog_path(catalog_path)

    df = Table.read(catalog_path / "COSMOS.fits").to_pandas()
    if "catalog" in df.columns:
        df["catalog"] = df["catalog"].apply(
            lambda v: v.decode() if isinstance(v, bytes) else str(v)
        )
        df = df[df["catalog"].str.contains("COSMOS2025", regex=False)]
    z      = pd.to_numeric(df["z"],        errors="coerce").values
    mabs_r = pd.to_numeric(df["mabs_r"],   errors="coerce").values
    mass   = pd.to_numeric(df["mass_med"], errors="coerce").values

    # mask sentinels
    good = np.isfinite(z) & np.isfinite(mabs_r) & np.isfinite(mass) & (z > 0) & (z < 10) & (mabs_r > -40) & (mass > 0)
    z, mabs_r, mass = z[good], mabs_r[good], mass[good]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- left: z vs mabs_r hexbin ---
    ax = axes[0]
    hb = ax.hexbin(z, mabs_r, gridsize=80, cmap="viridis", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log$_{10}$(count)")
    ax.set_xlabel("Redshift $z$", fontsize=18)
    ax.set_ylabel("Absolute $r$-band magnitude $M_r$", fontsize=18)
    ax.set_title("Redshift vs. Luminosity (COSMOS2025)", fontsize=18)
    ax.tick_params(labelsize=14)
    ax.invert_yaxis()

    # --- right: stellar mass histogram by redshift slice ---
    ax = axes[1]
    z_slices = [(0, 1), (1, 2), (2, 4), (4, 10)]
    slice_colors = ["#4477AA", "#228833", "#EE6677", "#AA3377"]
    mass_bins = np.linspace(5, 13, 60)
    for (zlo, zhi), col in zip(z_slices, slice_colors):
        sel = (z >= zlo) & (z < zhi)
        ax.hist(
            mass[sel],
            bins=mass_bins,
            histtype="stepfilled",
            alpha=0.5,
            color=col,
            label=f"$z$ = {zlo}–{zhi}",
        )
        ax.hist(mass[sel], bins=mass_bins, histtype="step", linewidth=1.2, color=col)

    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}(M_\star / M_\odot)$", fontsize=18)
    ax.set_ylabel("Galaxy count", fontsize=18)
    ax.set_title("Stellar Mass Distribution (COSMOS2025)", fontsize=18)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=13)

    plt.tight_layout()
    plt.show()
    return fig, axes

