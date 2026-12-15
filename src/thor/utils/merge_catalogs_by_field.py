"""
Merge raw catalogs (from data/catalogs/raw_catalogs/) into per-sky-field FITS files
(in data/catalogs/).

For each raw catalog:
  - Objects whose RA/Dec fall within an existing field's bounding box are appended
    to that field file.
  - Objects that don't match any existing field are grouped and written to a new field
    file named after their RA/Dec range (e.g. RA149.3-150.8_DEC1.6-2.8.fits).

A 'catalog' column records which raw catalog each row came from (derived from the
filename stem).  Columns present in one source but not another are filled with NaN.
Re-running is safe: if a catalog_label is already present in a field file it is
skipped so objects are not duplicated.

Usage:
    python -m thor.utils.merge_catalogs_by_field
    # or to process only specific raw files:
    python -m thor.utils.merge_catalogs_by_field COSMOS2025_cut.fits CLAUDS_COSMOS_cut.fits
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CAT_DIR   = _REPO_ROOT / "data" / "catalogs"
_RAW_DIR   = _CAT_DIR / "raw_catalogs"

# Padding added to each side of a field's bounding box when testing whether a new
# object falls "inside" that field (degrees).
_FIELD_PADDING_DEG = 0.2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _catalog_label_from_filename(fname: str) -> str:
    """
    Derive a human-readable source-catalog label from a raw filename.

    Examples:
      COSMOS2025_cut.fits            -> COSMOS2025
      CLAUDS_SourceExtractor_COSMOS_cut.fits -> CLAUDS
      ASTRODEEP_JADESGS_cut.fits     -> ASTRODEEP
      SPECZ_LBG_cats_cut.fits        -> SPECZ_LBG
      MyNewCatalog_v2_cut.fits       -> MyNewCatalog_v2
    """
    known_prefixes = ["COSMOS2025", "CLAUDS", "ASTRODEEP", "SPECZ_LBG"]
    stem = Path(fname).stem.replace("_cut", "")
    for prefix in known_prefixes:
        if stem.startswith(prefix):
            return prefix
    return stem


def _read_raw(path: Path) -> pd.DataFrame:
    """Read a raw FITS catalog, keep only scalar columns, normalise id and catalog to str."""
    t = Table.read(path)
    scalar_cols = [c for c in t.colnames if len(t[c].shape) <= 1]
    df = t[scalar_cols].to_pandas()
    if "id" in df.columns:
        df["id"] = df["id"].astype(str)
    if "catalog" in df.columns:
        df["catalog"] = df["catalog"].apply(
            lambda v: v.decode() if isinstance(v, bytes) else str(v)
        )
    return df


def _get_ra_dec_col(df: pd.DataFrame) -> tuple[str, str]:
    ra_col  = next((c for c in df.columns if c.lower() == "ra"),  None)
    dec_col = next((c for c in df.columns if c.lower() == "dec"), None)
    if ra_col is None or dec_col is None:
        raise ValueError(f"DataFrame has no ra/dec columns (found: {list(df.columns)})")
    return ra_col, dec_col


def _field_bounds(df: pd.DataFrame) -> dict:
    ra_col, dec_col = _get_ra_dec_col(df)
    return {
        "ra_min":  float(df[ra_col].min()),
        "ra_max":  float(df[ra_col].max()),
        "dec_min": float(df[dec_col].min()),
        "dec_max": float(df[dec_col].max()),
    }


def _in_field(raw_df: pd.DataFrame, bounds: dict, padding: float = _FIELD_PADDING_DEG) -> pd.Series:
    ra_col, dec_col = _get_ra_dec_col(raw_df)
    return (
        raw_df[ra_col].between(bounds["ra_min"] - padding, bounds["ra_max"] + padding)
        & raw_df[dec_col].between(bounds["dec_min"] - padding, bounds["dec_max"] + padding)
    )


def _new_field_name(df: pd.DataFrame) -> str:
    b = _field_bounds(df)
    return (
        f"RA{b['ra_min']:.2f}-{b['ra_max']:.2f}"
        f"_DEC{b['dec_min']:.2f}-{b['dec_max']:.2f}"
    )


def _merge_into_field(existing_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    """Outer-join concat, preserving column union."""
    return pd.concat([existing_df, new_df], axis=0, ignore_index=True, sort=False)


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def _has_specz(df: pd.DataFrame) -> pd.Series:
    """True where the row has a valid spectroscopic redshift."""
    if "zspec" in df.columns:
        return pd.to_numeric(df["zspec"], errors="coerce").fillna(-1) > 0
    return pd.Series(False, index=df.index)


def _z_unc(df: pd.DataFrame) -> pd.Series:
    """Return z uncertainty series, NaN where missing (treated as worst)."""
    for col in ("z_unc", "z_err", "z_phot_err"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def _union_find_clusters(pairs: list[tuple[int, int]], n: int) -> list[int]:
    """Return cluster label per row index using union-find."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for a, b in pairs:
        union(a, b)

    return [find(i) for i in range(n)]


def deduplicate_field(df: pd.DataFrame, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """
    Within a merged field DataFrame, find spatially coincident objects
    (within radius_arcsec) across different source catalogs and keep only
    the best representative per group.

    Ranking (best = kept):
      1. Has spectroscopic redshift (zspec > 0)
      2. Smallest z uncertainty

    For each kept row, the 'catalog' column is updated to a comma-separated
    list of all source catalogs that contributed to that group, and a
    'n_catalog_matches' column records the group size.

    Rows from the same catalog are never merged with each other (they are
    treated as distinct objects even if closer than radius_arcsec).
    """
    ra_col, dec_col = _get_ra_dec_col(df)
    df = df.reset_index(drop=True)
    n = len(df)

    coords = SkyCoord(
        ra=pd.to_numeric(df[ra_col], errors="coerce").values,
        dec=pd.to_numeric(df[dec_col], errors="coerce").values,
        unit="deg",
    )

    # find all pairs within radius — search_around_sky returns (idx1, idx2, sep, ...)
    idx1, idx2, sep, _ = coords.search_around_sky(coords, radius_arcsec * u.arcsec)

    # keep only cross-catalog pairs (same catalog → not duplicates)
    if "catalog" in df.columns:
        cat_series = df["catalog"].apply(lambda v: v.decode() if isinstance(v, bytes) else str(v))
        cat_arr = cat_series.values
    else:
        cat_arr = np.full(n, "")
    cross = [
        (int(i), int(j))
        for i, j in zip(idx1, idx2)
        if i < j and cat_arr[i] != cat_arr[j]
    ]

    if not cross:
        df["n_catalog_matches"] = 1
        return df

    labels = _union_find_clusters(cross, n)
    df["_cluster"] = labels

    has_specz = _has_specz(df)
    z_unc_vals = _z_unc(df)

    kept_indices = []
    cluster_catalog_map: dict[int, list[str]] = {}

    for cluster_id, group in df.groupby("_cluster"):
        if len(group) == 1:
            kept_indices.append(group.index[0])
            cluster_catalog_map[cluster_id] = [cat_arr[group.index[0]]]
            continue

        # rank: spec-z first, then smallest uncertainty
        g_specz = has_specz.loc[group.index]
        g_unc   = z_unc_vals.loc[group.index]

        best_idx = (
            group.index
            .to_series()
            .sort_values(key=lambda idx: (
                (~g_specz.loc[idx]).astype(int) * 1e9
                + g_unc.loc[idx].fillna(1e9)
            ))
            .iloc[0]
        )

        kept_indices.append(best_idx)
        cluster_catalog_map[cluster_id] = sorted(set(cat_arr[i] for i in group.index))

    result = df.loc[kept_indices].copy().reset_index(drop=True)

    # update catalog column to list all contributing sources
    result["catalog"] = result["_cluster"].map(
        lambda cid: ", ".join(cluster_catalog_map.get(cid, [cat_arr[cid]]))
    )
    result["n_catalog_matches"] = result["_cluster"].map(
        lambda cid: len(cluster_catalog_map.get(cid, [1]))
    )
    result = result.drop(columns=["_cluster"])

    n_removed = n - len(result)
    if n_removed:
        print(f"  Deduplication: removed {n_removed:,} duplicate rows ({len(result):,} unique objects remain)")

    return result


def _write_fits(df: pd.DataFrame, out_path: Path) -> None:
    table = Table.from_pandas(df)
    table.write(out_path, overwrite=True)
    print(f"  Wrote {len(df):,} rows → {out_path.name}")


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def update_field_catalogs(
    raw_files: list[str] | None = None,
    cat_dir: Path = _CAT_DIR,
    raw_dir: Path = _RAW_DIR,
) -> None:
    """
    Process raw catalog files and merge them into per-field FITS files.

    Parameters
    ----------
    raw_files : list of str, optional
        Filenames (not paths) within raw_dir to process.  If None, all .fits
        files in raw_dir are processed.
    cat_dir : Path
        Directory containing field FITS files (output location).
    raw_dir : Path
        Directory containing raw per-source FITS files.
    """
    # --- discover raw files to process ---
    if raw_files is None:
        to_process = sorted(raw_dir.glob("*.fits"))
    else:
        to_process = [raw_dir / f for f in raw_files]

    if not to_process:
        print("No raw catalog files found.")
        return

    # --- load existing field catalogs and their bounding boxes ---
    field_files = sorted(cat_dir.glob("*.fits"))
    field_data: dict[str, pd.DataFrame] = {}   # field stem -> DataFrame
    field_bounds: dict[str, dict] = {}          # field stem -> bounds dict

    for ff in field_files:
        df = _read_raw(ff)
        if "n_catalog_matches" not in df.columns and "catalog" in df.columns:
            # first run after deduplication was introduced — clean up existing files
            print(f"Loaded existing field: {ff.name} ({len(df):,} rows) — deduplicating ...")
            df = deduplicate_field(df)
            _write_fits(df, ff)
        else:
            print(f"Loaded existing field: {ff.name} ({len(df):,} rows)")
        field_data[ff.stem] = df
        field_bounds[ff.stem] = _field_bounds(df)

    print()

    # track which field files were modified so we only write those
    modified_fields: set[str] = set()
    # accumulate unmatched rows across all raw files: list of DataFrames
    unmatched_dfs: list[pd.DataFrame] = []

    for raw_path in to_process:
        if not raw_path.exists():
            print(f"Warning: {raw_path.name} not found, skipping.")
            continue

        label = _catalog_label_from_filename(raw_path.name)
        print(f"Processing {raw_path.name}  (catalog label: '{label}') ...")

        raw_df = _read_raw(raw_path)
        try:
            ra_col, dec_col = _get_ra_dec_col(raw_df)
        except ValueError:
            print(f"  No ra/dec columns found, skipping.")
            continue
        raw_df["catalog"] = label
        remaining_mask = pd.Series(True, index=raw_df.index)

        for field_name, bounds in field_bounds.items():
            overlap_mask = _in_field(raw_df, bounds) & remaining_mask
            n_overlap = int(overlap_mask.sum())
            if n_overlap == 0:
                continue

            existing_df = field_data[field_name]

            # skip if this catalog label is already in the field (re-run safety)
            if "catalog" in existing_df.columns and label in existing_df["catalog"].values:
                print(f"  '{label}' already present in {field_name}.fits — skipping {n_overlap:,} rows.")
                remaining_mask &= ~overlap_mask
                continue

            subset = raw_df[overlap_mask].copy()
            field_data[field_name] = _merge_into_field(existing_df, subset)
            # update bounds to include new objects
            field_bounds[field_name] = _field_bounds(field_data[field_name])
            modified_fields.add(field_name)
            remaining_mask &= ~overlap_mask
            print(f"  → {n_overlap:,} rows matched {field_name}.fits")

        n_unmatched = int(remaining_mask.sum())
        if n_unmatched:
            print(f"  → {n_unmatched:,} rows did not match any existing field")
            unmatched_dfs.append(raw_df[remaining_mask].copy())

    # --- handle unmatched rows: group spatially, create new field files ---
    if unmatched_dfs:
        unmatched = pd.concat(unmatched_dfs, axis=0, ignore_index=True, sort=False)
        _assign_new_fields(unmatched, field_data, field_bounds, modified_fields, cat_dir)

    # --- write modified field files ---
    print()
    if not modified_fields and not unmatched_dfs:
        print("Nothing to update.")
        return

    for field_name in sorted(modified_fields):
        out_path = cat_dir / f"{field_name}.fits"
        print(f"Updating {field_name}.fits ...")
        field_data[field_name] = deduplicate_field(field_data[field_name])
        _write_fits(field_data[field_name], out_path)

    _update_catalogs_catalog(field_data, cat_dir)
    print("\nDone.")


def _assign_new_fields(
    unmatched: pd.DataFrame,
    field_data: dict[str, pd.DataFrame],
    field_bounds: dict[str, dict],
    modified_fields: set[str],
    cat_dir: Path,
    gap_deg: float = 2.0,
) -> None:
    """
    Cluster unmatched rows into spatial groups and create or extend field files.

    Rows are sorted by RA; a new cluster starts whenever the RA gap to the
    previous row exceeds gap_deg (a simple but effective split for well-separated
    fields).
    """
    ra_col, dec_col = _get_ra_dec_col(unmatched)
    sorted_df = unmatched.sort_values(ra_col).reset_index(drop=True)
    ra_vals = sorted_df[ra_col].values

    # find cluster break points
    breaks = np.where(np.diff(ra_vals) > gap_deg)[0] + 1
    split_indices = [0] + list(breaks) + [len(sorted_df)]

    for i in range(len(split_indices) - 1):
        cluster = sorted_df.iloc[split_indices[i]:split_indices[i + 1]].copy()
        field_name = _new_field_name(cluster)
        out_path = cat_dir / f"{field_name}.fits"

        if field_name in field_data:
            # another raw file already created this new field this run; merge and re-dedup
            merged = _merge_into_field(field_data[field_name], cluster)
            field_data[field_name] = deduplicate_field(merged)
        else:
            field_data[field_name] = deduplicate_field(cluster)
            field_bounds[field_name] = _field_bounds(field_data[field_name])

        modified_fields.add(field_name)
        b = _field_bounds(cluster)
        print(
            f"  New field '{field_name}': {len(cluster):,} rows  "
            f"RA=[{b['ra_min']:.2f}, {b['ra_max']:.2f}]  "
            f"Dec=[{b['dec_min']:.2f}, {b['dec_max']:.2f}]"
        )


def _update_catalogs_catalog(field_data: dict[str, pd.DataFrame], cat_dir: Path) -> None:
    """
    Rewrite catalogs_catalog.py to reflect the current set of field FITS files.
    Preserves hand-written metadata (links, ebv, etc.) for known fields; new
    fields get placeholder values derived from the data.
    """
    cc_path = Path(__file__).resolve().parents[2] / "thor" / "catalogs_catalog.py"
    if not cc_path.exists():
        print(f"Warning: {cc_path} not found, skipping catalogs_catalog update.")
        return

    # read existing entries so we can preserve hand-written metadata
    existing_meta: dict[str, dict] = {}
    try:
        ns: dict = {}
        exec(cc_path.read_text(), ns)
        existing_meta = ns.get("catalogs", {})
    except Exception as e:
        print(f"Warning: could not parse existing catalogs_catalog.py ({e}), will overwrite.")

    lines = ["catalogs = {\n"]
    for field_name in sorted(field_data.keys()):
        fname = f"{field_name}.fits"
        df = field_data[field_name]
        b = _field_bounds(df)
        ra_col, dec_col = _get_ra_dec_col(df)
        if "catalog" in df.columns:
            raw_cats = df["catalog"].dropna().apply(
                lambda v: v.decode() if isinstance(v, bytes) else str(v)
            )
            # catalog column may contain comma-separated lists (from prior dedup runs)
            cats = sorted({s.strip() for entry in raw_cats for s in entry.split(",")})
        else:
            cats = []
        n = len(df)

        # carry over hand-written metadata if available
        meta = existing_meta.get(fname, {})
        link     = meta.get("link", "")
        ebv      = meta.get("ebv", None)
        z_max    = meta.get("z_max", None)
        z_median = meta.get("z_median", None)
        cov      = meta.get("coverage_deg2", None)
        ra_unc   = meta.get("global_ra_unc_mas", None)
        dec_unc  = meta.get("global_dec_unc_mas", None)
        color    = meta.get("color", None)

        lines.append(f'    "{fname}": {{\n')
        lines.append(f'        # source catalogs: {", ".join(cats)}\n')
        if link:
            lines.append(f'        "link": {link!r},\n')
        if color is not None:
            lines.append(f'        "color": {color!r},\n')
        lines.append(f'        "ra_range": [{b["ra_min"]:.4f}, {b["ra_max"]:.4f}],\n')
        lines.append(f'        "dec_range": [{b["dec_min"]:.4f}, {b["dec_max"]:.4f}],\n')
        lines.append(f'        "coverage_deg2": {cov!r},\n')
        lines.append(f'        "ebv": {ebv!r},\n')
        lines.append(f'        "global_ra_unc_mas": {ra_unc!r},\n')
        lines.append(f'        "global_dec_unc_mas": {dec_unc!r},\n')
        lines.append(f'        "z_max": {z_max!r},\n')
        lines.append(f'        "z_median": {z_median!r},\n')
        lines.append(f'        "number_objects": {n},\n')
        lines.append(f'    }},\n')

    lines.append("}\n")
    cc_path.write_text("".join(lines))
    print(f"Updated {cc_path.name}")


if __name__ == "__main__":
    args = sys.argv[1:] if len(sys.argv) > 1 else None
    update_field_catalogs(raw_files=args)
