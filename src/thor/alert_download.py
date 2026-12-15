#!/usr/bin/env python3
"""
Fetch and visualise alerts for a given date range.

Usage
-----
    python alert_download.py                               # LSST, previous night
    python alert_download.py 07-01-2026 07-02-2026         # LSST, date range
    python alert_download.py --survey ROMAN                # Roman, previous night
    python alert_download.py 12-06-2026 12-07-2026 --survey ROMAN
    python alert_download.py 07-01-2026 07-31-2026 --save  # save alerts to disk
"""

import argparse
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

load_dotenv()

from thor.utils.fetch_alerts import babamul_get_alerts
from thor.utils.rubin_stats_visualizations import plot_skymap, summarize_night


def _previous_night():
    """Return (start, end) strings for the previous UTC night."""
    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)
    return yesterday.strftime("%m-%d-%Y"), today.strftime("%m-%d-%Y")


def main():
    parser = argparse.ArgumentParser(description="Fetch and summarise alerts from Rubin/LSST or Roman.")
    parser.add_argument("start", nargs="?", help="Start date MM-DD-YYYY (default: yesterday)")
    parser.add_argument("end",   nargs="?", help="End date   MM-DD-YYYY (default: today)")
    parser.add_argument(
        "--survey",
        default="LSST",
        choices=["LSST", "ROMAN"],
        help="Survey to fetch alerts from (default: LSST).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save fetched alerts to data/alert_download/raw_files/.",
    )
    args = parser.parse_args()

    if args.start and args.end:
        start, end = args.start, args.end
    elif args.start or args.end:
        parser.error("Provide both start and end dates, or neither.")
    else:
        start, end = _previous_night()

    print(f"Fetching {args.survey} alerts from {start} to {end}...")

    fetch_kwargs = dict(
        survey=args.survey,
        start_time=start,
        end_time=end,
        save=args.save,
    )

    alerts = babamul_get_alerts(**fetch_kwargs)

    print(f"Fetched {len(alerts):,} alerts.")

    if not alerts:
        print("No alerts returned.")
        return

    summarize_night(alerts)

    title = f"{args.survey} Alert Skymap  {start} to {end}"
    plot_skymap(alerts, heatmap=True, plot_ddf=True, title=title, save=True)


if __name__ == "__main__":
    main()
