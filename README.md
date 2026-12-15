## THOR (Transients at High Observed Redshifts) identifies distant Tidal Disruption Events (TDEs) in [LSST data](https://rubinobservatory.org/).

This work simulates expected rates, SEDs, and lightcurves for TDEs and other transients across redshifts. It filters the LSST alert stream for high redshift objects, through catalog crossmatching and photometric selection techniques.


### Getting started

Create an environement and install packages. For example:
  ```bash
  git clone https://github.com/knolan10/THOR.git
  cd THOR
  uv venv --python 3.12 && source .venv/bin/activate
  uv pip install -r requirementstxt
  uv pip install -e .
  ```
  
Some [example notebooks](docs/notebooks/) demonstrate fetching and filtering LSST alerts, and visualizing the LSST alert stream.

To fetch and visualise alerts for a given night, run:

```bash
python src/thor/alert_download.py
# or with a date range:
python src/thor/alert_download.py 07-01-2026 07-31-2026
# or for Roman:
python src/thor/alert_download.py --survey ROMAN
python src/thor/alert_download.py 12-06-2026 12-07-2026 --survey ROMAN
# add --save to write alerts to data/alert_download/raw_files/
python src/thor/alert_download.py 07-01-2026 07-31-2026 --save
```

This uses the Babamul alert broker to fetch alerts, which requires user credentials stored in a .env file locally. Omit dates to default to the previous night. The generated skymap is saved to `data/plots/`. Default survey is LSST; pass `--survey ROMAN` for Roman.

To fetch alerts, crossmatch against available catalogs, and save candidates, run:

```bash
python src/thor/crossmatch_alerts.py --start 06-28-2026 --end 06-30-2026
```

To apply additional TDE-specific filtering, pass `--additional_filtering tde_filter`. Add flag `--save_raw_alerts` to save raw alerts to `data/alert_download/raw_files/`, and flag `--save_results` in order to save the crossmatch details locally to `data/alert_download/`. A summary of results will be printed in command line, but the `--scan` flag can also be included to open a temp jupyter notebook in browser and use Babamul's scanning tool. Pass `--slack` to send a summary of results to Slack.

Pass `--post_fritz` to automatically post crossmatch candidates to [Fritz](https://fritz.science/) as scannable candidates with catalog crossmatch annotations; this requires `fritz_token`, `filterid`, `groupid`, and `broker_id` set in a local `.env` file. If more than 500 candidates are found, Fritz posting is skipped and a Slack notification is sent instead.

Pass `--survey ROMAN` (or `--survey ZTF`) to fetch from Roman or ZTF instead of LSST (default). Roman alerts are returned as raw dicts and filtered with a Roman-specific quality cut using `reliability` and `psfRChi2`; API-side filters unavailable for Roman (`is_star`, `is_near_brightstar`, `is_stationary`) are skipped automatically.

Pass `--method prost` to use probabilistic host association via [astro_prost](https://github.com/alexandergagliano/galaxy-association) instead of cone search. For efficiency, this will run a 10 arcsec consearch first to remove alerts with no nearby hosts.

```bash
python src/thor/crossmatch_alerts.py --start 06-28-2026 --end 06-30-2026 --method prost --additional_filtering tde_filter --scan
```

Results are saved as a `.csv` (one row per transient) if . Transients with a host posterior > 0.3 are printed to the command line.

The script currently uses galaxy offset as the default scoring property, with a `uniform(0, 10)` prior and `gamma(a=0.75)` likelihood. Redshift information is loaded from catalogs where available and can be included in scoring via custom priors. For more flexibility, see the Prost section of the [crossmatching notebook](docs/notebooks/Example_LSST_Catalog_Crossmatching.ipynb) or the [astro_prost documentation](https://github.com/alexandergagliano/galaxy-association) for the full list of supported properties and association options.


To crossmatch a CSV catalog of objects (e.g. from a follow-up survey) against all available catalogs, run:

```bash
python -m thor.generic_crossmatch data/decam_objects.csv --method conesearch --save
```

The input CSV must have `ra` and `dec` columns (degrees) and an `objid`, `id`, or `name` column as the object identifier. Results are returned as a dictionary keyed by objid, with each matched catalog row stored under its catalog name, and optionally saved to `data/crossmatch_results/`.

To crossmatch one or more RA/Dec coordinates against all available catalogs and print results, run:

```bash
python -m thor.catalog_crossmatch_from_coords --coords 150.1234,2.5678 34.5678,-5.1234
```

Pass `--radius` to change the match radius (default 5") and `--catalog` to restrict to a specific catalog file.

### Data

Large data files (catalogs, simulation results, alert stream outputs) are not tracked in this repository. They are all saved locally in `THOR/data`.

In `data/catalogs` we keep all catalogs used for crossmatching. These catalogs are recorded in [`catalogs_catalog`](src/thor/catalogs_catalog.py). Most catalogs used have had basic quality cuts to select only galaxies, and have been reduced to selected columns. Catalogs are saved as one FITS file per sky field (COSMOS, XMMLSS, JADESGS, DEEP23, ABELL2744), merging all source catalogs (COSMOS2025, CLAUDS, ASTRODEEP) that overlap that field into a single file with a `catalog` column recording the origin; columns present in one source but not another are filled with NaN. Raw per-source files are archived in `data/catalogs/raw_catalogs/`.

In `data/alert_download` we save alerts fetched with the [Babamul alert broker](https://babamul.caltech.edu/).

`data/` also contains the [Elassticc data](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/ELASTICC2_TRAINING_SAMPLE_2/
) used for contaminant transients for filter development. It contains the [rubin pointing database](https://s3df.slac.stanford.edu/data/rubin/sim-data/sims_featureScheduler_runs5.3/baseline/) used to simulate LSST lightcurves.


[![Template](https://img.shields.io/badge/Template-LINCC%20Frameworks%20Python%20Project%20Template-brightgreen)](https://lincc-ppt.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/THOR?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/THOR/)
[![GitHub Workflow Status](https://img.shields.io/github/actions/workflow/status/knolan10/THOR/smoke-test.yml)](https://github.com/knolan10/THOR/actions/workflows/smoke-test.yml)
[![Codecov](https://codecov.io/gh/knolan10/THOR/branch/main/graph/badge.svg)](https://codecov.io/gh/knolan10/THOR)
[![Benchmarks](https://img.shields.io/github/actions/workflow/status/knolan10/THOR/asv-main.yml?label=benchmarks)](https://knolan10.github.io/THOR/)

For questions [Report an issue](https://github.com/knolan10/THOR/issues) or reach out at kinolan@unc.edu.

This project was automatically generated using the LINCC-Frameworks [python-project-template](https://github.com/lincc-frameworks/python-project-template).


