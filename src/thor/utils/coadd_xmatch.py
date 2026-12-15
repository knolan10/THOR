"""
Crossmatch DP2 coadd objects against catalogs and filter for
objects that are significantly brighter in DP2.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u
from scipy.integrate import trapezoid
from scipy.stats import siegelslopes


_REPO_ROOT = Path(__file__).resolve().parents[3]

# Filter curve files for COSMOS2025 instruments (wavelength in Å, throughput 0–1)
_COSMOS_FILTER_FILES = {
    "u": _REPO_ROOT / "data" / "filters" / "u_megaprime_sagem.res",
    "g": _REPO_ROOT / "data" / "filters" / "g_HSC.txt",
    "r": _REPO_ROOT / "data" / "filters" / "r_HSC.txt",
    "i": _REPO_ROOT / "data" / "filters" / "i_HSC.txt",
}

# LSST total throughput filter directory (wavelength in nm → converted to Å on load)
_LSST_FILTER_DIR = _REPO_ROOT / "src" / "thor" / "utils" / "data" / "filters"

# dp2 band -> COSMOS2025 magnitude column
_BAND_MAP = {
    "u": "mag_model_cfht-u",
    "g": "mag_model_hsc-g",
    "r": "mag_model_hsc-r",
    "i": "mag_model_hsc-i",
}

# dp2 band -> COSMOS2025 magnitude error column
_BAND_ERR_MAP = {
    "u": "mag_err_model_cfht-u",
    "g": "mag_err_model_hsc-g",
    "r": "mag_err_model_hsc-r",
    "i": "mag_err_model_hsc-i",
}

# Reference color used as the independent variable in each band's color-term fit.
# g-r is used for all optical bands; a bluer color (g-i mapped to g-r proxy) could
# be substituted for u if its residuals look large.
_BAND_COLOR = {
    "u": ("cosmos_mag_model_hsc-g", "cosmos_mag_model_hsc-r"),
    "g": ("cosmos_mag_model_hsc-g", "cosmos_mag_model_hsc-r"),
    "r": ("cosmos_mag_model_hsc-g", "cosmos_mag_model_hsc-r"),
    "i": ("cosmos_mag_model_hsc-g", "cosmos_mag_model_hsc-r"),
}


def _flat_fnu_offset(wl_aa: np.ndarray, thru: np.ndarray) -> float:
    """
    Compute the AB magnitude offset for a flat f_ν SED relative to a
    monochromatic reference at the filter's pivot wavelength.

        λ_pivot = sqrt( ∫T λ dλ / ∫T/λ dλ )
        Δm = -2.5 * log10( ∫T/λ dλ / (T_peak / λ_pivot) )

    Parameters
    ----------
    wl_aa : array
        Wavelength grid in Angstroms.
    thru : array
        Filter throughput (arbitrary normalisation).

    Returns
    -------
    float  Δm in magnitudes.
    """
    lambda_pivot = np.sqrt(
        trapezoid(thru * wl_aa, wl_aa) / trapezoid(thru / wl_aa, wl_aa)
    )
    integral_t_over_lam = trapezoid(thru / wl_aa, wl_aa)
    ref = thru.max() / lambda_pivot
    return float(-2.5 * np.log10(integral_t_over_lam / ref))


def compute_flat_fnu_offsets(verbose: bool = True) -> dict[str, float]:
    """
    For each band, compute the net flat-f_ν magnitude offset needed to convert
    COSMOS2025 instrument magnitudes to the LSST system:

        offset[band] = Δm_cosmos_filter − Δm_lsst_filter

    Add this offset to a COSMOS magnitude to bring it onto the LSST scale
    (for a source with a flat f_ν SED).

    Returns
    -------
    dict  band -> offset in magnitudes.
    """
    offsets = {}
    for band, cosmos_path in _COSMOS_FILTER_FILES.items():
        cosmos_data = np.loadtxt(cosmos_path, usecols=(0, 1))
        cosmos_wl, cosmos_thru = cosmos_data[:, 0], cosmos_data[:, 1]
        # wavelengths already in Å

        lsst_path = _LSST_FILTER_DIR / f"total_{band}.dat"
        lsst_data = np.loadtxt(lsst_path, comments="#", usecols=(0, 1))
        lsst_wl = lsst_data[:, 0] * 10.0  # nm → Å
        lsst_thru = lsst_data[:, 1]

        delta_cosmos = _flat_fnu_offset(cosmos_wl, cosmos_thru)
        delta_lsst = _flat_fnu_offset(lsst_wl, lsst_thru)
        net = delta_cosmos - delta_lsst
        offsets[band] = net
        if verbose:
            print(f"  {band}: Δm_cosmos={delta_cosmos:+.4f}  Δm_lsst={delta_lsst:+.4f}  net={net:+.4f}")
    return offsets


def plot_filter_curves(ax=None):
    """
    Plot COSMOS instrument (HSC/CFHT) and LSST transmission curves for all
    bands on a single axes, normalised to peak throughput.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.  A new figure is created if not provided.

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    _BAND_COLORS = {"u": "violet", "g": "steelblue", "r": "seagreen", "i": "darkorange"}

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))

    for band, cosmos_path in _COSMOS_FILTER_FILES.items():
        cosmos_data = np.loadtxt(cosmos_path, usecols=(0, 1))
        wl, thru = cosmos_data[:, 0], cosmos_data[:, 1]
        thru = thru / thru.max()
        ax.plot(wl, thru, color=_BAND_COLORS[band], ls="--", lw=1.2,
                label=f"{band} COSMOS (HSC/CFHT)")

        lsst_data = np.loadtxt(_LSST_FILTER_DIR / f"total_{band}.dat", comments="#", usecols=(0, 1))
        wl_lsst = lsst_data[:, 0] * 10.0  # nm → Å
        thru_lsst = lsst_data[:, 1] / lsst_data[:, 1].max()
        ax.plot(wl_lsst, thru_lsst, color=_BAND_COLORS[band], ls="-", lw=1.8,
                label=f"{band} LSST")

    ax.set_xlabel("Wavelength (Å)")
    ax.set_ylabel("Normalised throughput")
    ax.set_title("Filter transmission curves: COSMOS instruments (dashed) vs LSST (solid)")
    ax.legend(ncol=1, fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", borderaxespad=0)
    ax.set_xlim(3000, 9000)
    ax.set_ylim(0, 1.05)
    return ax


def fit_color_terms(
    merged: pd.DataFrame,
    dp2_type: str = "psf",
    verbose: bool = True,
    max_fit_points: int = 10_000,
) -> dict[str, tuple[float, float]]:
    """
    Fit empirical linear color terms between DP2 and COSMOS2025 magnitudes
    using the full matched population (robust to the small fraction of
    transients via Siegel slope estimation).

    The model per band is::

        dp2_mag - cosmos_mag = slope * (blue_col - red_col) + intercept

    so the corrected cosmos magnitude that predicts the expected dp2 magnitude is::

        cosmos_mag_corrected = cosmos_mag + slope * color + intercept

    Parameters
    ----------
    merged : pd.DataFrame
        Output of the conesearch step (before magnitude filtering).
    dp2_type : str
        'psf' or 'cModel'.
    verbose : bool
        Print fitted terms per band.

    Returns
    -------
    dict
        ``{band: (slope, intercept)}`` for each band in ``_BAND_MAP``.
        Bands with too few valid points get ``(0.0, 0.0)``.
    """
    terms = {}
    for band, cosmos_col in _BAND_MAP.items():
        dp2_col = f"{band}_{dp2_type}Mag"
        cosmos_mag_col = f"cosmos_{cosmos_col}"
        blue_col, red_col = _BAND_COLOR[band]

        missing = [c for c in (dp2_col, cosmos_mag_col, blue_col, red_col) if c not in merged.columns]
        if missing:
            if verbose:
                print(f"  {band} {dp2_type}: skipping — missing columns {missing}")
            terms[band] = (0.0, 0.0)
            continue

        color = merged[blue_col] - merged[red_col]
        delta = merged[dp2_col] - merged[cosmos_mag_col]
        valid = (
            np.isfinite(delta) & np.isfinite(color)
            & merged[dp2_col].between(10, 35)
            & merged[cosmos_mag_col].between(10, 35)
            & merged[blue_col].between(10, 35)
            & merged[red_col].between(10, 35)
        )

        if valid.sum() < 20:
            if verbose:
                print(f"  {band} {dp2_type}: too few valid points ({valid.sum()}), skipping.")
            terms[band] = (0.0, 0.0)
            continue

        # siegelslopes is O(n²) — subsample to keep memory manageable
        n_valid = valid.sum()
        if n_valid > max_fit_points:
            sample_idx = np.random.default_rng(42).choice(
                np.where(valid)[0], size=max_fit_points, replace=False
            )
            d_fit = delta.iloc[sample_idx].values
            c_fit = color.iloc[sample_idx].values
        else:
            d_fit = delta[valid].values
            c_fit = color[valid].values

        res = siegelslopes(d_fit, c_fit)
        terms[band] = (float(res.slope), float(res.intercept))

        if verbose:
            n_used = min(n_valid, max_fit_points)
            print(
                f"  {band} {dp2_type}: slope={res.slope:+.4f}, intercept={res.intercept:+.4f}"
                f"  (n={n_used:,}/{n_valid:,}, color = {blue_col.split('_')[-1]} - {red_col.split('_')[-1]})"
            )

    return terms


def crossmatch_dp2_cosmos(
    dp2_path: str | None = None,
    cosmos_path: str | None = None,
    radius_arcsec: float = 1.0,
    sigma_thresh: float = 5.0,
    dp2_type: str = "psf",
    zmin: float | None = None,
    zmax: float | None = None,
    bands_brighter: list[str] | None = None,
    cut_cat_error_mag: float | None = None,
    cut_dp2_error_mag: float | None = None,
    filter_correction: bool = True,
    remove_agn: bool = False,
    cat_band_map: dict[str, str] | None = None,
    cat_band_err_map: dict[str, str] | None = None,
    max_mag: float | None = None,
    exclude_cosmos: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Crossmatch DP2 coadd objects against COSMOS2025, apply empirical filter
    color-term corrections, and return objects where any DP2 band
    magnitude is more than ``sigma_thresh`` sigma brighter than the
    color-corrected COSMOS2025 model magnitude.

    Parameters
    ----------
    dp2_path : str, optional
        Path to the DP2 parquet file.  Defaults to
        data/coadd_experiments/dp2_objects_cosmos.parquet under the repo root.
    cosmos_path : str, optional
        Path to the COSMOS2025 FITS catalog.  Defaults to
        data/catalogs/COSMOS.fits under the repo root (COSMOS2025 rows filtered automatically).
    radius_arcsec : float
        Conesearch match radius in arcseconds (default 1.0").
    sigma_thresh : float
        Sigma threshold for brightness excess (default 5.0).
    dp2_type : str
        Which DP2 magnitude type to use for color-term fitting and sigma
        calculation: 'psf' (default) or 'cModel'.
    zmin : float, optional
        If set, discard COSMOS2025 objects with z < zmin before crossmatching.
    zmax : float, optional
        If set, discard COSMOS2025 objects with z > zmax before crossmatching.
    cut_cat_error_mag : float, optional
        If set (e.g. 0.2), drop COSMOS2025 rows where any of the g, r, i
        ``mag_err_model_hsc-{g,r,i}`` values are >= this threshold before
        crossmatching.  If None (default), no catalog mag error cut is applied.
    bands_brighter : list of str, optional
        If None (default), keep objects that are >sigma_thresh brighter in any
        band.  If a list e.g. ['g', 'r'], require brightening in ALL listed
        bands.
    cut_dp2_error_mag : float, optional
        If set (e.g. 0.2), drop DP2 objects where any of the g, r, i
        ``{band}_{dp2_type}MagErr`` values are >= this threshold before
        crossmatching.
    filter_correction : bool
        If True (default), apply a flat-f_ν filter offset to convert COSMOS
        instrument magnitudes (HSC/CFHT) to the LSST system using the
        downloaded filter transmission curves.  If False, compare DP2 directly
        against the raw COSMOS magnitudes with no correction.
    remove_agn : bool
        If True, crossmatch the bright candidates against Milliquas within
        5 arcsec and remove any matches.  Requires
        ``data/milliquas.zip`` under the repo root.
    cat_band_map : dict, optional
        Mapping of dp2 band name -> catalog magnitude column name.
        Defaults to the COSMOS2025 mapping if None.
        Example for CLAUDS: ``{"i": "i"}``.
    cat_band_err_map : dict, optional
        Mapping of dp2 band name -> catalog magnitude error column name.
        Defaults to the COSMOS2025 mapping if None.
        Example for CLAUDS: ``{"i": "i_err"}``.
    exclude_cosmos : bool
        If True, remove DP2 objects that fall within the COSMOS field
        footprint (RA 149.1–151.1°, Dec 1.2–3.2°) before crossmatching.
    max_mag : float, optional
        If set, discard bright candidates where the magnitude difference
        (dp2 - catalog) in any of the filter bands is more negative than
        ``-max_mag`` (i.e. brightening larger than this many magnitudes is
        rejected as likely spurious).  E.g. ``max_mag=2`` removes anything
        brighter by more than 2 mag.

    Returns
    -------
    bright : pd.DataFrame
        Objects passing the magnitude filter.  Includes ``conesearch_arcsecs``,
        per-band corrected cosmos magnitudes ``{band}_cosmos_corrected``,
        and per-band sigma columns ``{band}_{dp2_type}_sigma``.
    merged : pd.DataFrame
        All matched objects before magnitude filtering (useful for inspecting
        the color-term fit quality).
    """
    if dp2_path is None:
        dp2_path = _REPO_ROOT / "data" / "coadd_experiments" / "dp2_objects_cosmos.parquet"
    if cosmos_path is None:
        cosmos_path = _REPO_ROOT / "data" / "catalogs" / "COSMOS.fits"

    band_map = cat_band_map if cat_band_map is not None else _BAND_MAP
    band_err_map = cat_band_err_map if cat_band_err_map is not None else _BAND_ERR_MAP

    # ------------------------------------------------------------------ load
    dp2 = pd.read_parquet(dp2_path)
    cosmos = Table.read(cosmos_path).to_pandas()
    # field files contain multiple source catalogs; keep only COSMOS2025 rows
    if "catalog" in cosmos.columns:
        cosmos["catalog"] = cosmos["catalog"].apply(
            lambda v: v.decode() if isinstance(v, bytes) else str(v)
        )
        n_before = len(cosmos)
        cosmos = cosmos[cosmos["catalog"].str.contains("COSMOS2025", regex=False)].reset_index(drop=True)
        print(f"Filtered to COSMOS2025 rows: {len(cosmos):,}/{n_before:,} objects retained.")
    if cut_cat_error_mag is not None:
        n_before = len(cosmos)
        err_cols = [c for c in band_err_map.values() if c in cosmos.columns]
        mask = np.ones(len(cosmos), dtype=bool)
        for c in err_cols:
            mask &= cosmos[c] < cut_cat_error_mag
        cosmos = cosmos[mask].reset_index(drop=True)
        print(f"Catalog mag error < {cut_cat_error_mag} cut: {len(cosmos):,}/{n_before:,} objects retained.")
    if zmin is not None:
        n_before = len(cosmos)
        cosmos = cosmos[cosmos["z"] >= zmin].reset_index(drop=True)
        print(f"z >= {zmin} cut: {len(cosmos):,}/{n_before:,} COSMOS2025 objects retained.")
    if zmax is not None:
        n_before = len(cosmos)
        cosmos = cosmos[cosmos["z"] <= zmax].reset_index(drop=True)
        print(f"z <= {zmax} cut: {len(cosmos):,}/{n_before:,} COSMOS2025 objects retained.")
    if cut_dp2_error_mag is not None:
        n_before = len(dp2)
        err_cols = [f"{b}_{dp2_type}MagErr" for b in ("g", "r", "i")]
        err_cols = [c for c in err_cols if c in dp2.columns]
        mask = np.ones(len(dp2), dtype=bool)
        for c in err_cols:
            mask &= dp2[c] < cut_dp2_error_mag
        dp2 = dp2[mask].reset_index(drop=True)
        print(f"DP2 mag error < {cut_dp2_error_mag} cut (g/r/i {dp2_type}MagErr): {len(dp2):,}/{n_before:,} DP2 objects retained.")
    print(f"Loaded {len(dp2):,} DP2 objects and {len(cosmos):,} COSMOS2025 objects.")

    # ------------------------------------------------------------ conesearch
    # Same SkyCoord match_to_catalog_sky pattern as
    # filter_functions.catalog_crossmatch (conesearch branch).
    dp2_coords = SkyCoord(ra=dp2["coord_ra"].values, dec=dp2["coord_dec"].values, unit="deg")
    cosmos_coords = SkyCoord(ra=cosmos["ra"].values, dec=cosmos["dec"].values, unit="deg")

    idx, sep, _ = dp2_coords.match_to_catalog_sky(cosmos_coords)
    sep_arcsec = sep.to(u.arcsec).value
    within = sep_arcsec <= radius_arcsec

    n_matched = int(within.sum())
    print(f"Crossmatch: {n_matched:,}/{len(dp2):,} DP2 objects matched within {radius_arcsec}\".")

    dp2_matched = dp2[within].copy().reset_index(drop=True)
    cosmos_matched = cosmos.iloc[idx[within]].reset_index(drop=True)
    cosmos_matched = cosmos_matched.add_prefix("cosmos_")

    merged = pd.concat([dp2_matched, cosmos_matched], axis=1)
    merged["conesearch_arcsecs"] = sep_arcsec[within]

    # ------------------------------------------------------ fit color terms
    if filter_correction:
        print("\nComputing flat-f_ν filter offsets (COSMOS → LSST):")
        flat_offsets = compute_flat_fnu_offsets(verbose=True)
    else:
        print("\nSkipping filter correction (filter_correction=False).")
        flat_offsets = {}

    # --------------------------------------------------------- mag filter
    # For each band, compute the color-corrected cosmos magnitude and
    # sigma = (cosmos_corrected - dp2_mag) / dp2_mag_err.
    # A positive sigma means dp2 is brighter than the corrected cosmos prediction.
    filter_bands = list(bands_brighter) if bands_brighter is not None else list(band_map.keys())
    invalid = [b for b in filter_bands if b not in band_map]
    if invalid:
        raise ValueError(f"Unknown bands in bands_brighter: {invalid}. Valid: {list(band_map)}")

    mode = f"all of {filter_bands}" if bands_brighter is not None else "any band"
    print(f"\nApplying >{sigma_thresh}σ brightness filter ({mode}):")

    # per-band bright mask: True where dp2 is >sigma_thresh brighter in that band
    band_masks: dict[str, np.ndarray] = {}

    for band, cosmos_col in band_map.items():
        cosmos_mag_col = f"cosmos_{cosmos_col}"
        if cosmos_mag_col not in merged.columns:
            print(f"  Warning: '{cosmos_mag_col}' not in catalog — skipping band {band}.")
            continue

        offset = flat_offsets.get(band, 0.0)

        corrected_col = f"{band}_cosmos_corrected"
        valid_cosmos = merged[cosmos_mag_col].between(10, 35)
        merged[corrected_col] = np.where(
            valid_cosmos,
            merged[cosmos_mag_col] + offset,
            np.nan,
        )

        cosmos_err_col = f"cosmos_{band_err_map[band]}"

        band_bright = np.zeros(len(merged), dtype=bool)
        for mag_type in ("psf", "cModel"):
            mag_col = f"{band}_{mag_type}Mag"
            err_col = f"{band}_{mag_type}MagErr"
            if mag_col not in merged.columns or err_col not in merged.columns:
                continue
            sigma_col = f"{band}_{mag_type}_sigma"
            diff_col = f"{band}_{mag_type}_mag_diff"
            if cosmos_err_col in merged.columns:
                combined_err = np.sqrt(merged[err_col] ** 2 + merged[cosmos_err_col] ** 2)
            else:
                combined_err = merged[err_col]
            merged[sigma_col] = (merged[corrected_col] - merged[mag_col]) / combined_err
            merged[diff_col] = merged[mag_col] - merged[corrected_col]  # negative = dp2 brighter
            band_bright |= (merged[sigma_col] > sigma_thresh).fillna(False)

        band_masks[band] = band_bright

    if bands_brighter is None:
        # any band
        bright_mask = np.zeros(len(merged), dtype=bool)
        for mask in band_masks.values():
            bright_mask |= mask
    else:
        # all required bands must pass
        bright_mask = np.ones(len(merged), dtype=bool)
        for band in filter_bands:
            if band in band_masks:
                bright_mask &= band_masks[band]
            else:
                bright_mask[:] = False  # required band missing from catalog

    bright = merged[bright_mask].copy()
    bright["objectId"] = bright["objectId"].astype("Int64")
    bright = bright.drop_duplicates(subset="objectId").reset_index(drop=True)
    print(
        f"\n{len(bright):,}/{n_matched:,} matched objects are "
        f">{sigma_thresh}σ brighter in {mode}."
    )

    if max_mag is not None:
        n_before = len(bright)
        diff_cols = [f"{b}_{dp2_type}_mag_diff" for b in filter_bands
                     if f"{b}_{dp2_type}_mag_diff" in bright.columns]
        max_mask = np.ones(len(bright), dtype=bool)
        for c in diff_cols:
            max_mask &= bright[c] >= -max_mag
        bright = bright[max_mask].reset_index(drop=True)
        print(f"max_mag < {max_mag} cut: {len(bright):,}/{n_before:,} candidates retained.")

    if remove_agn:
        import zipfile
        mq_path = _REPO_ROOT / "data" / "milliquas.zip"
        mq_cols = ["ra", "dec", "name", "type", "rmag", "bmag",
                   "comment", "r", "b", "z_mq", "cite", "ref2", "extra"]
        with zipfile.ZipFile(mq_path) as zf:
            with zf.open("milliquas.txt") as f:
                mq = pd.read_csv(f, sep=r"\s+", header=None, names=mq_cols,
                                 na_values=["-"], usecols=range(13), engine="python")
        mq_coords = SkyCoord(ra=mq["ra"].values, dec=mq["dec"].values, unit="deg")
        bright_coords = SkyCoord(ra=bright["coord_ra"].values, dec=bright["coord_dec"].values, unit="deg")
        idx, sep, _ = bright_coords.match_to_catalog_sky(mq_coords)
        agn_mask = sep.to(u.arcsec).value <= 5.0
        n_agn = int(agn_mask.sum())
        bright = bright[~agn_mask].reset_index(drop=True)
        print(f"AGN removal (Milliquas ≤5\"): {n_agn} removed, {len(bright):,} remaining.")

    return bright, merged
