import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

import dotenv
import requests

from thor.utils import filter_functions
from thor.utils.filter_functions import catalog_filter
from thor.utils.fetch_alerts import babamul_get_alerts, angular_sep_to_parsecs_with_error
from thor.utils.bookkeeeping import Slacker, RateLimiter, post_candidate_to_fritz, post_auto_annotation_fritz

Z_COLS     = {"z", "Z_BEST", "ZPHOT", "zfinal", "zpdf_med"}
Z_UNC_COLS = {"z_unc", "z_err", "z_phot_err", "zphot_err", "ez_best", "redshift_err"}


def _is_already_exists_error(e: Exception) -> bool:
    """Return True if the exception indicates the object already exists on Fritz."""
    if isinstance(e, requests.HTTPError) and e.response is not None:
        if e.response.status_code == 409:
            return True
        if e.response.status_code == 400:
            text = e.response.text.lower()
            if "already exists" in text or "duplicate" in text:
                return True
    return False


def _fritz_call_with_retry(fn, *args, fail_log, obj_id, label, **kwargs):
    """Call a Fritz API function; retry once after 5 s on failure and log persistent errors.

    Duplicate/already-exists responses (HTTP 409 or 400 with 'already exists'/'duplicate'
    in the body) are silently ignored — they indicate the object was posted in a prior run.
    """
    try:
        fn(*args, **kwargs)
    except Exception as e:
        if _is_already_exists_error(e):
            return
        time.sleep(5)
        try:
            fn(*args, **kwargs)
        except Exception as e2:
            if _is_already_exists_error(e2):
                return
            fail_log.parent.mkdir(parents=True, exist_ok=True)
            with open(fail_log, "a") as f:
                f.write(f"object_id={obj_id}  call={label}  error={e2}\n")


def _launch_scan_notebook(object_ids):
    """Write a temporary notebook pre-loaded with candidates and open it."""
    object_ids_repr = json.dumps(list(object_ids))
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            {
                "cell_type": "code",
                "id": "scan-setup",
                "metadata": {},
                "outputs": [],
                "source": (
                    "import dotenv\n"
                    "dotenv.load_dotenv()\n"
                    "\n"
                    "import babamul.api as _api\n"
                    "from babamul import LsstAlert\n"
                    "from babamul.jupyter import scan_alerts\n"
                    "\n"
                    f"object_ids = {object_ids_repr}\n"
                    "\n"
                    "alerts = []\n"
                    "for oid in object_ids:\n"
                    "    try:\n"
                    "        alerts.append(_api.get_object('LSST', oid))\n"
                    "    except Exception as e:\n"
                    "        print(f'Failed {oid}: {e}')\n"
                    "\n"
                    "print(f'Loaded {len(alerts)} alerts.')\n"
                    "scan_alerts(alerts)"
                ),
            }
        ],
    }

    tmp = tempfile.NamedTemporaryFile(
        suffix=".ipynb", prefix="thor_scan_", delete=False, mode="w"
    )
    json.dump(nb, tmp)
    tmp.close()
    print(f"\nOpening scan notebook — press Ctrl+C in this terminal when done to close and clean up.")
    try:
        subprocess.run(["jupyter", "notebook", tmp.name], env=os.environ.copy())
    finally:
        os.unlink(tmp.name)


def _print_match_report(crossmatched_objects):
    n = len(crossmatched_objects)
    print(f"\nMatched Object IDs: {n}")

    if n > 100:
        print(f"More than 100 matches ({n} total) — skipping per-object summary.")
        return

    # column widths
    id_w   = max(len("LSST Object ID"), max(len(str(oid)) for oid in crossmatched_objects))
    cat_w  = 30
    z_w    = 14  # "1.234±0.056"
    sep_w  = 10
    dist_w = 18  # "1234.56±789.01 kpc"

    header = (
        f"{'LSST Object ID':<{id_w}}  "
        f"{'Catalog':<{cat_w}}  "
        f"{'z':>{z_w}}  "
        f"{'Sep (\")':>{sep_w}}  "
        f"{'Dist (kpc)':>{dist_w}}"
    )
    divider = "-" * len(header)
    print(divider)
    print(header)
    print(divider)

    for obj_id, obj in crossmatched_objects.items():
        first = True
        for catalog, data in obj.items():
            if catalog == "LSST" or data is None:
                continue
            z_val     = next((data[c] for c in Z_COLS     if c in data and data[c] is not None), None)
            z_unc_val = next((data[c] for c in Z_UNC_COLS if c in data and data[c] is not None), None)
            sep_val   = data.get("conesearch_arcsecs")
            sep_pc    = data.get("sep_pc")
            sep_err_pc = data.get("sep_err_pc")

            if z_val is not None and z_unc_val is not None:
                z_str = f"{z_val:.3f}±{z_unc_val:.3f}"
            elif z_val is not None:
                z_str = f"{z_val:.3f}"
            else:
                z_str = "—"

            sep_str  = f"{sep_val:.2f}" if sep_val is not None else "—"
            if sep_pc is not None and sep_err_pc is not None:
                dist_str = f"{sep_pc/1000:.2f}±{sep_err_pc/1000:.2f} kpc"
            else:
                dist_str = "—"

            id_str = str(obj_id) if first else ""
            print(
                f"{id_str:<{id_w}}  "
                f"{catalog:<{cat_w}}  "
                f"{z_str:>{z_w}}  "
                f"{sep_str:>{sep_w}}  "
                f"{dist_str:>{dist_w}}"
            )
            first = False

    print(divider)


def _print_prost_report(results_df):
    if results_df.empty:
        print("\nMatched Object IDs: 0")
        return
    matched = results_df[results_df['best_cat'].notna()]
    n = len(matched)
    print(f"\nMatched Object IDs: {n}")

    if n > 100:
        print(f"More than 100 matches ({n} total) — skipping per-object summary.")
        return

    if n == 0:
        return

    def _isnan(v):
        try:
            return math.isnan(v)
        except (TypeError, ValueError):
            return v is None

    id_w   = max(len("LSST Object ID"), matched['name'].astype(str).str.len().max())
    cat_w  = 30
    z_w    = 14  # "1.234±0.056"
    sep_w  = 10
    dist_w = 18  # "1234.56±789.01 kpc"
    post_w = 10

    header = (
        f"{'LSST Object ID':<{id_w}}  "
        f"{'Catalog':<{cat_w}}  "
        f"{'z':>{z_w}}  "
        f"{'Sep (\")':>{sep_w}}  "
        f"{'Dist (kpc)':>{dist_w}}  "
        f"{'Posterior':>{post_w}}"
    )
    divider = "-" * len(header)
    print(divider)
    print(header)
    print(divider)

    for _, row in matched.iterrows():
        first = True
        for prefix in ("host", "host_2"):
            objid    = row.get(f"{prefix}_objID")
            post_val = row.get(f"{prefix}_total_posterior")
            if objid is None or _isnan(objid):
                continue
            if _isnan(post_val) or post_val < 0.3:
                continue
            z_val     = row.get(f"{prefix}_redshift_mean")
            z_unc_val = row.get(f"{prefix}_redshift_std")
            sep_val   = row.get(f"{prefix}_offset_mean")   # arcsec
            sep_unc   = row.get(f"{prefix}_offset_std")
            cat       = row.get("best_cat", "—")

            if not _isnan(z_val) and not _isnan(z_unc_val):
                z_str = f"{z_val:.3f}±{z_unc_val:.3f}"
            elif not _isnan(z_val):
                z_str = f"{z_val:.3f}"
            else:
                z_str = "—"

            sep_str = f"{sep_val:.2f}" if not _isnan(sep_val) else "—"

            if not _isnan(z_val) and z_val > 0 and not _isnan(sep_val):
                sigma_sep = sep_unc if (sep_unc is not None and not _isnan(sep_unc)) else 0.0
                sigma_z   = z_unc_val if (z_unc_val is not None and not _isnan(z_unc_val)) else 0.0
                sep_pc, sep_err_pc = angular_sep_to_parsecs_with_error(z_val, sep_val, sigma_sep, sigma_z)
                dist_str = f"{sep_pc/1000:.2f}±{sep_err_pc/1000:.2f} kpc"
            else:
                dist_str = "—"

            post_str = f"{post_val:.3f}" if not _isnan(post_val) else "—"
            id_str   = str(row['name']) if first else ""

            print(
                f"{id_str:<{id_w}}  "
                f"{cat:<{cat_w}}  "
                f"{z_str:>{z_w}}  "
                f"{sep_str:>{sep_w}}  "
                f"{dist_str:>{dist_w}}  "
                f"{post_str:>{post_w}}"
            )
            first = False

    print(divider)


def build_catalog_dict(row) -> dict:
    """
    organize prost output to post as auto annoatation on Fritz
    """
    if isinstance(row, pd.DataFrame):                                                                                                                                                    
        row = row.iloc[0]                                                                                                                                                                
                                                                                                                                                                                        
    def r3(val):                                                                                                                                                                         
        try:                                                                                                                                                                           
            return float(round(float(val), 3))
        except (TypeError, ValueError):
            return val

    def native(val):
        try:
            return int(val)
        except (TypeError, ValueError):
            return val                                                                                                                                                                   

    def clean(d):                                                                                                                                                                        
        return {k: v for k, v in d.items() if not (v is None or v != v or v == 0)}                                                                                                     

    catalog = str(row.get('source_catalog') or row['best_cat'])
    result = {catalog: clean({
        'host1_id': native(row['host_objID']),
        'host1_total_posterior': r3(row['host_total_posterior']),
        'host1_ra': r3(row['host_ra']),                                                                                                                                                  
        'host1_dec': r3(row['host_dec']),
        'host1_redshift_mean': r3(row['host_redshift_mean']),                                                                                                                            
        'host1_redshift_std': r3(row['host_redshift_std']),                                                                                                                            
        'host1_redshift_info': str(row['host_redshift_info']),                                                                                                                           
        'host1_absmag_mean': r3(row['host_absmag_mean']),
        'host1_absmag_std': r3(row['host_absmag_std']),                                                                                                                                  
        'host1_offset_mean': r3(row['host_offset_mean']),                                                                                                                              
        'host1_offset_std': r3(row['host_offset_std']),                                                                                                                                  
    })}
                                                                                                                                                                                        
    if row['host_2_total_posterior'] >= 0.1:                                                                                                                                           
        result[catalog].update(clean({
            'host2_id': native(row['host_2_objID']),
            'host2_total_posterior': r3(row['host_2_total_posterior']),
            'host2_ra': r3(row['host_2_ra']),                                                                                                                                            
            'host2_dec': r3(row['host_2_dec']),
            'host2_redshift_mean': r3(row['host_2_redshift_mean']),                                                                                                                      
            'host2_redshift_std': r3(row['host_2_redshift_std']),                                                                                                                      
            'host2_redshift_info': str(row['host_2_redshift_info']),                                                                                                                     
            'host2_absmag_mean': r3(row['host_2_absmag_mean']),
            'host2_absmag_std': r3(row['host_2_absmag_std']),                                                                                                                            
            'host2_absmag_info': str(row['host_2_absmag_info']),                                                                                                                       
            'host2_offset_mean': r3(row['host_2_offset_mean']),                                                                                                                          
            'host2_offset_std': r3(row['host_2_offset_std']),
        }))                                                                                                                                                                              
                                                                                                                                                                                        
    return result


def _fetch_roman_per_field(start: str, end: str, save: bool) -> list[dict]:
    """
    Fetch Roman alerts field-by-field using tiled 600" cone searches.

    Roman's API does not support offset pagination, so fetching the full sky
    hits the per-window cap.  By restricting each query to a 600"-radius circle
    we keep alert density well under the cap.  The field bounding boxes from
    catalogs_catalog.py are covered with a grid of overlapping tiles.

    Returns a deduplicated list of raw alert dicts (keyed by objectId).
    """
    from thor.catalogs_catalog import catalogs as _catalog_meta

    # 600" is the documented API radius limit.
    # Grid spacing = radius × √2 guarantees every point in the bounding box
    # is within 600" of at least one tile centre.
    _MAX_RADIUS_ARCSEC = 600
    _SPACING_DEG       = (_MAX_RADIUS_ARCSEC / 3600) * math.sqrt(2)   # ≈ 0.236°

    seen: dict[str, dict] = {}  # objectId → alert, for deduplication

    for fname, meta in _catalog_meta.items():
        ra_lo,  ra_hi  = meta["ra_range"]
        dec_lo, dec_hi = meta["dec_range"]

        # Build grid of tile centres covering the bounding box
        ra_centers, dec_centers = [], []
        r = ra_lo
        while r < ra_hi:
            ra_centers.append(r)
            r += _SPACING_DEG
        ra_centers.append(ra_hi)   # ensure far edge is included

        d = dec_lo
        while d < dec_hi:
            dec_centers.append(d)
            d += _SPACING_DEG
        dec_centers.append(dec_hi)

        n_tiles = len(ra_centers) * len(dec_centers)
        field   = fname.replace(".fits", "")
        print(f"{field}: {n_tiles} tiles ({len(ra_centers)} RA × {len(dec_centers)} Dec)...")

        for ra_c in ra_centers:
            for dec_c in dec_centers:
                tile_alerts = babamul_get_alerts(
                    survey="ROMAN",
                    start_time=start,
                    end_time=end,
                    ra=ra_c,
                    dec=dec_c,
                    radius_arcsec=_MAX_RADIUS_ARCSEC,
                    is_rock=False,
                    save=save,
                )
                for alert in tile_alerts:
                    oid = alert.get("objectId")
                    if oid is not None and oid not in seen:
                        seen[oid] = alert

        print(f"  {field}: {len(seen):,} unique alerts accumulated so far.")

    total = len(seen)
    print(f"Roman per-field fetch complete: {total:,} unique alerts across all fields.")
    return list(seen.values())


def main():
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser(description="Fetch LSST alerts and crossmatch against catalogs.")
    parser.add_argument("--start", required=True, help="Start date (MM-DD-YYYY).")
    parser.add_argument("--end", required=True, help="End date (MM-DD-YYYY).")
    parser.add_argument(
        "--additional_filtering",
        default=None,
        choices=["tde_filter"],
        help="Optional additional filter to apply after crossmatch (default: none).",
    )
    parser.add_argument(
        "--save_raw_alerts",
        action="store_true",
        help="Save fetched alerts to data/alert_download/raw_files/ (default: off).",
    )
    parser.add_argument(
        "--save_result",
        "--save_results",
        action="store_true",
        help="Save crossmatch results to data/crossmatch_results/ (default: off).",
    )
    parser.add_argument(
        "--post_fritz",
        action="store_true",
        help="Post crossmatch candidates to Fritz (default: off).",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Open a temporary Jupyter notebook to scan candidates with scan_alerts (default: off).",
    )
    parser.add_argument(
        "--slack",
        action="store_true",
        help="Send crossmatch results summary to Slack (default: off).",
    )
    parser.add_argument(
        "--method",
        default="conesearch",
        choices=["conesearch", "prost"],
        help="Crossmatch method: conesearch (default) or prost (probabilistic host association).",
    )
    parser.add_argument(
        "--survey",
        default="LSST",
        choices=["ZTF", "LSST", "ROMAN"],
        help="Survey to fetch alerts from (default: LSST).",
    )
    args = parser.parse_args()

    if args.survey == "ROMAN" and args.additional_filtering is not None:
        parser.error("--additional_filtering is not supported for --survey ROMAN (tde_filter requires babamul model objects).")

    # ── Fetch alerts ──────────────────────────────────────────────────────────
    if args.survey == "ROMAN":
        # Fetch per catalog field using tiled cone searches to avoid the
        # per-window cap that affects full-sky Roman fetches.
        loaded_alerts = _fetch_roman_per_field(args.start, args.end, args.save_raw_alerts)
    else:
        fetch_kwargs = dict(
            survey=args.survey,
            start_time=args.start,
            end_time=args.end,
            min_drb=0.4,
            is_rock=False,
            save=args.save_raw_alerts,
            is_star=False,
            is_near_brightstar=False,
            is_stationary=True,
        )
        loaded_alerts = babamul_get_alerts(**fetch_kwargs)
    print(f"Loaded {len(loaded_alerts):,} alerts.")

    # ── Generic cuts ──────────────────────────────────────────────────────────
    if args.survey == "ROMAN":
        filtered_alerts = filter_functions.filter_alerts(
            loaded_alerts,
            filter_functions.roman_generic_filter,
        )
    else:
        filtered_alerts = filter_functions.filter_alerts(
            loaded_alerts,
            filter_functions.generic_filter,
        )

    # ── Deduplicate to unique objects ─────────────────────────────────────────
    filtered_objects = filter_functions.deduplicate_alerts(filtered_alerts)

    # ── Optional additional filtering (alert-based, method-independent) ───────
    if args.additional_filtering == "tde_filter":
        filtered_objects = filter_functions.filter_alerts(
            filtered_objects,
            filter_functions.tde_filter,
        )

    # ── Crossmatch against all available catalogs ─────────────────────────────
    if args.method == "prost":
        # Pre-filter with a fast cone search to avoid running prost on alerts
        # with no catalog coverage at all.
        cone_matches = filter_functions.catalog_crossmatch(
            alerts=filtered_objects,
            method="conesearch",
            radius_arcsec=10.0,
        )
        n_before = len(filtered_objects)
        filtered_objects = [
            a for j, a in enumerate(filtered_objects)
            if filter_functions._alert_id(a, j) in cone_matches
        ]
        n_after = len(filtered_objects)
        print(f"10\" pre-filter: cut {n_before - n_after} candidates, running prost on {n_after}.")
        if n_after == 0:
            print("No candidates remain after pre-filter — skipping prost.")
            return

    import time
    _t0 = time.monotonic()
    crossmatched_objects = filter_functions.catalog_crossmatch(
        alerts=filtered_objects,
        method=args.method,
    )
    _elapsed_min = (time.monotonic() - _t0) / 60
    print(f"\nRan crossmatch in {_elapsed_min:.1f} minutes on {len(filtered_objects):,} alerts from {args.start} to {args.end}.")

    if args.method == "prost" and not crossmatched_objects.empty:
        _PROST_SEP_ARCSEC = 2.0
        n_before = len(crossmatched_objects)
        crossmatched_objects = crossmatched_objects[
            crossmatched_objects['host_offset_mean'].notna() &
            (crossmatched_objects['host_offset_mean'] <= _PROST_SEP_ARCSEC)
        ].reset_index(drop=True)
        print(f"Separation <= {_PROST_SEP_ARCSEC}\": {len(crossmatched_objects)}/{n_before} prost matches retained.")

        _Z_MIN = 0.3
        n_before = len(crossmatched_objects)
        crossmatched_objects = crossmatched_objects[
            crossmatched_objects['host_redshift_mean'].notna() &
            (crossmatched_objects['host_redshift_mean'] >= _Z_MIN)
        ].reset_index(drop=True)
        print(f"z >= {_Z_MIN}: {len(crossmatched_objects)}/{n_before} prost matches retained.")

    if args.method == "conesearch" and crossmatched_objects:
        crossmatched_objects = catalog_filter(crossmatched_objects)

    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "data" / "crossmatch_results"

    # ── prost returns a DataFrame; handle separately ──────────────────────────
    if args.method == "prost":
        _print_prost_report(crossmatched_objects)
        if args.post_fritz and len(crossmatched_objects) > 500:
            slacker = Slacker(webhook_url=os.environ.get("slack_webhook_kira"))
            date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            slacker.generic_slack_message(
                f"Crossmatch on {date_str} passed {len(crossmatched_objects)} candidates — skipping automated post to Fritz"
            )
        elif args.post_fritz:
            fritztoken = os.getenv("fritz_token")
            filterid = [int(os.getenv("filterid").split("#")[0].strip())]
            groupid = [int(os.getenv("groupid").split("#")[0].strip())]
            boomid = int(os.getenv("boom_broker_id", "1"))
            passedtime = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            fritz_limiter = RateLimiter(max_calls=50, period=10)
            date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
            fail_log = out_dir / f"failed_fritz_posts_{date_str}.txt"
            for _, row in crossmatched_objects.iterrows():
                objectid = str(row["name"])
                _fritz_call_with_retry(
                    post_candidate_to_fritz,
                    object_id=objectid,
                    ra=float(row["ra"]),
                    dec=float(row["dec"]),
                    time=passedtime,
                    filter_ids=filterid,
                    broker_id=boomid,
                    group_ids=groupid,
                    token=fritztoken,
                    fail_log=fail_log,
                    obj_id=objectid,
                    label="post_candidate",
                )
                fritz_limiter()
                catalog_dict = build_catalog_dict(row)
                for catalog_id in catalog_dict:
                    _fritz_call_with_retry(
                        post_auto_annotation_fritz,
                        object_id=objectid,
                        catalog_id=catalog_id,
                        catalog_dict=catalog_dict,
                        group_ids=groupid,
                        fritz_token=fritztoken,
                        fail_log=fail_log,
                        obj_id=objectid,
                        label=f"post_annotation:{catalog_id}",
                    )
                    fritz_limiter()
            if fail_log.exists():
                Slacker(webhook_url=os.environ.get("slack_webhook_kira")).generic_slack_message(
                    f"Some candidates failed to post to Fritz — inspect logs in data/crossmatch_results/{fail_log.name}"
                )
        if args.save_result:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"crossmatch_candidates_{timestamp}.csv"
            crossmatched_objects.to_csv(out_file, index=False)
            print(f"\nSaved {len(crossmatched_objects):,} prost results to {out_file}")
        if args.scan and not crossmatched_objects.empty:
            if args.survey == "ROMAN":
                print("--scan is not supported for ROMAN (babamul scan_alerts requires a babamul model).")
            else:
                _launch_scan_notebook(crossmatched_objects['name'].tolist())
        return

    # ── Report ────────────────────────────────────────────────────────────────
    if not crossmatched_objects:
        print("\nNo crossmatch candidates found.")
        return

    _print_match_report(crossmatched_objects)

    # ── Post candidates to Fritz ───────────────────────────────────────────────
    if args.post_fritz and len(crossmatched_objects) > 500:
        slacker = Slacker(webhook_url=os.environ.get("slack_webhook_kira"))
        date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        slacker.generic_slack_message(
            f"Crossmatch on {date_str} passed {len(crossmatched_objects)} candidates — skipping automated post to Fritz"
        )
    elif args.post_fritz:
        fritztoken = os.getenv("fritz_token")
        filterid = [int(os.getenv("filterid"))]
        groupid = [int(os.getenv("groupid"))]
        boomid = int(os.getenv("broker_id", "1")) # boomid = 1
        passedtime = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        fritz_limiter = RateLimiter(max_calls=50, period=10)
        date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
        fail_log = out_dir / f"failed_fritz_posts_{date_str}.txt"
        for obj_id, obj in crossmatched_objects.items():
            alert = obj["LSST"]
            # Support both babamul model objects and raw Roman dicts
            if isinstance(alert, dict):
                alert_ra  = alert.get("ra") or alert.get("candidate", {}).get("ra")
                alert_dec = alert.get("dec") or alert.get("candidate", {}).get("dec")
            else:
                alert_ra  = alert.candidate.ra
                alert_dec = alert.candidate.dec
            _fritz_call_with_retry(
                post_candidate_to_fritz,
                object_id=str(obj_id),
                ra=alert_ra,
                dec=alert_dec,
                time=passedtime,
                filter_ids=filterid,
                broker_id=boomid,
                group_ids=groupid,
                token=fritztoken,
                fail_log=fail_log,
                obj_id=str(obj_id),
                label="post_candidate",
            )
            fritz_limiter()
        if args.method == "prost":
            for _, row in crossmatched_objects.iterrows():
                objectid = str(row["name"])
                catalog_dict = build_catalog_dict(row)
                for catalog_id in catalog_dict:
                    _fritz_call_with_retry(
                        post_auto_annotation_fritz,
                        object_id=objectid,
                        catalog_id=catalog_id,
                        catalog_dict=catalog_dict,
                        group_ids=groupid,
                        fritz_token=fritztoken,
                        fail_log=fail_log,
                        obj_id=objectid,
                        label=f"post_annotation:{catalog_id}",
                    )
                    fritz_limiter()
        if fail_log.exists():
            Slacker(webhook_url=os.environ.get("slack_webhook_kira")).generic_slack_message(
                f"Some candidates failed to post to Fritz — inspect logs in data/crossmatch_results/{fail_log.name}"
            )

    # ── Optionally send Slack ────────────────────────────────────────────────────────────────
    if args.slack:
        slacker = Slacker(webhook_url=os.environ.get("slack_webhook_kira"))
        slacker.slack_crossmatch_results(len(loaded_alerts), len(crossmatched_objects))

    # ── Optionally scan in Jupyter ────────────────────────────────────────────
    if args.scan:
        if args.survey == "ROMAN":
            print("--scan is not supported for ROMAN (babamul scan_alerts requires a babamul model).")
        else:
            _launch_scan_notebook(list(crossmatched_objects.keys()))

    # ── Optionally save results ───────────────────────────────────────────────
    if not args.save_result:
        return

    serializable = {
        obj_id: {k: v for k, v in obj.items() if k != "LSST"}
        for obj_id, obj in crossmatched_objects.items()
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"crossmatch_candidates_{timestamp}.json"

    with open(out_file, "w") as f:
        json.dump(serializable, f, indent=2, default=str)

    print(f"\nSaved {len(serializable):,} crossmatch candidates to {out_file}")


if __name__ == "__main__":
    main()
