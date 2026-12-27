#!/usr/bin/env python3
"""
Cross-check the API numbers against Origin's own CSV export.

The CSV is an independent source of truth for the same meter, so summing
its 30-minute rows per day and comparing against what the API reports
validates the whole chain at once: unit conversion (Wh -> kWh), timezone
and day-boundary handling, and that HOURLY buckets add up to the same
totals as DAILY. Power bought and solar sold are checked separately.

Usage:
    set -a; source tools/origin_secrets.env; set +a
    docker cp A-*-ELECTRICITY-*.csv homeassistant:/tmp/origin_energy_test/usage.csv
    docker exec -i -e ORIGIN_SESSION_COOKIE \
        homeassistant python3 /tmp/origin_energy_test/verify_against_csv.py \
        /tmp/origin_energy_test/usage.csv

Add --summary to leave out the daily figures, for sharing a result.
"""
import asyncio
import csv
import getpass
import os
import sys
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import aiohttp

from origin_energy.api import (
    OriginEnergyApiClient,
    OriginEnergyApiError,
    chunk_days,
    parse_api_datetime,
    pick_service,
)
from origin_energy.auth import OriginEnergyAuthError, async_login_with_cookie
from origin_energy.const import BROWSER_HEADERS

TOLERANCE_KWH = 0.01

# CSV "Usage Type" -> the API field that should match it.
FIELDS = {"Consumption": "totalConsumedEnergy", "Feed In": "totalFeedInEnergy"}


async def fetch_chunked(
    api: OriginEnergyApiClient,
    agreement_id: str,
    start: datetime,
    end: datetime,
    time_unit: str,
) -> list[dict]:
    """Fetch a range in gateway-sized windows, mirroring the coordinator."""
    by_start: dict[str, dict] = {}
    window = timedelta(days=chunk_days(time_unit))
    window_start = start
    while window_start < end:
        window_end = min(window_start + window, end)
        result = await api.async_get_usage(
            agreement_id, window_start, window_end, time_unit
        )
        for point in result.points:
            by_start[point["startDate"]] = point
        window_start = window_end
    return list(by_start.values())


def load_csv(path: str) -> tuple[dict[str, dict[str, float]], datetime, datetime]:
    """Sum the CSV's interval rows into per-day kWh totals for each usage type."""
    by_type: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    starts: list[datetime] = []
    ends: list[datetime] = []
    widths: set[int] = set()

    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            start = datetime.fromisoformat(row["From (date/time)"])
            end = datetime.fromisoformat(row["To (date/time)"])
            starts.append(start)
            ends.append(end)
            widths.add(round((end - start).total_seconds() / 60))
            # Group by the local calendar date the interval starts in --
            # the same convention Origin's DAILY totals use.
            by_type[row["Usage Type"]][start.date().isoformat()] += float(
                row["Amount Used"]
            )

    print(f"CSV: {len(starts)} rows, interval widths (min): {sorted(widths)}")
    print(f"CSV: {min(starts).isoformat()} .. {max(starts).isoformat()}")

    # A download often stops partway through its last day, which could never
    # match a full day from the API.
    partial = set()
    if (first := min(starts)).time() != time(0):
        partial.add(first.date().isoformat())
    if (last := max(ends) + timedelta(seconds=1)).time() != time(0):
        partial.add(last.date().isoformat())
    for day in sorted(partial):
        print(f"CSV: {day} is incomplete, leaving it out")
        for by_day in by_type.values():
            by_day.pop(day, None)
    return by_type, min(starts), max(starts)


def roll_up(points: list[dict], field: str) -> dict[str, float]:
    """Sum points into local days, skipping hours with no reading."""
    by_day: dict[str, float] = defaultdict(float)
    for point in points:
        if point.get(field) is not None:
            by_day[point["startDate"][:10]] += abs(point[field]) / 1000
    return by_day


def compare(
    usage_type: str,
    csv_daily: dict[str, float],
    daily: list[dict],
    hourly: list[dict],
    summary: bool,
) -> bool:
    """Print one usage type's comparison. True if every day agrees."""
    field = FIELDS[usage_type]
    api_daily, api_hourly = roll_up(daily, field), roll_up(hourly, field)
    print(f"\n{usage_type}")
    if not summary:
        print(f"{'date':12} {'CSV':>10} {'API daily':>10} {'API hourly':>11}")

    compared = mismatches = 0
    for day, wanted in sorted(csv_daily.items()):
        found = [api_daily.get(day), api_hourly.get(day)]
        if found == [None, None]:
            continue
        compared += 1
        good = all(v is None or abs(wanted - v) <= TOLERANCE_KWH for v in found)
        mismatches += not good
        if not summary:
            d, h = (float("nan") if v is None else v for v in found)
            print(f"{day:12} {wanted:10.3f} {d:10.3f} {h:11.3f}  {'OK' if good else 'DIFF'}")
    print(
        f"{compared} of {len(csv_daily)} days compared, "
        f"{mismatches} outside +/-{TOLERANCE_KWH} kWh"
    )
    return compared > 0 and not mismatches


def signs(points: list[dict], field: str) -> str:
    values = [p[field] for p in points if p.get(field)]
    return f"{sum(v > 0 for v in values)} positive, {sum(v < 0 for v in values)} negative"


async def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--summary"]
    summary = "--summary" in sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    csv_types, csv_start, csv_end = load_csv(args[0])

    cookie = os.environ.get("ORIGIN_SESSION_COOKIE") or getpass.getpass(
        "auth0 session cookie value: "
    ).strip()

    async with aiohttp.ClientSession(headers=BROWSER_HEADERS) as session:
        try:
            tokens = await async_login_with_cookie(session, cookie)
        except OriginEnergyAuthError as err:
            print(f"AUTH FAILED: {err}")
            return
        api = OriginEnergyApiClient(session, tokens.access_token)

        services = await api.async_get_services("ELECTRICITY")
        if not services:
            print("No electricity service found")
            return
        # Same selection the integration makes: an account can list a
        # closed agreement alongside the live one.
        service = pick_service(services)

        # Widen by a day each side so boundary days are fully covered, but
        # stay inside the agreement, before which there is nothing to find.
        start = csv_start - timedelta(days=1)
        valid_from = parse_api_datetime(service.get("validFrom"))
        if valid_from is not None:
            start = max(start, valid_from)
        end = csv_end + timedelta(days=1)

        fetched: dict[str, list[dict]] = {}
        for time_unit in ("HOURLY", "DAILY"):
            try:
                fetched[time_unit] = await fetch_chunked(
                    api, service["agreementId"], start, end, time_unit
                )
            except OriginEnergyApiError as err:
                # Still worth comparing whichever granularity did work.
                print(f"{time_unit} FAILED: {err}")
                fetched[time_unit] = []

    daily, hourly = fetched["DAILY"], fetched["HOURLY"]
    print(f"API: {len(daily)} daily points, {len(hourly)} hourly points")
    results = [
        compare(usage_type, csv_types[usage_type], daily, hourly, summary)
        for usage_type in FIELDS
        if usage_type in csv_types
    ]
    if "Feed In" in csv_types:
        print(f"\nSign of totalFeedInEnergy: {signs(hourly, 'totalFeedInEnergy')}")
        print(f"Sign of totalEarnings: {signs(hourly, 'totalEarnings')}")
        silent = sum(
            bool(p.get("totalFeedInEnergy")) and not p.get("totalEarnings") for p in hourly
        )
        print(f"Hours with export but no earnings: {silent}")
    if results and all(results) and daily and hourly:
        print(
            "\nAPI matches Origin's own export: unit conversion, day "
            "boundaries and HOURLY->daily rollup all reconcile."
        )


if __name__ == "__main__":
    asyncio.run(main())
