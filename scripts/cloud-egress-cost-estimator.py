#!/usr/bin/env python3
"""
cloud-egress-cost-estimator
Restore egress cost estimator (multi-cloud)

WHAT THIS DOES
    Estimates the dollar cost of pulling a full restore's worth of data
    OUT of one or more cloud storage tiers (e.g. S3 Standard vs. Glacier,
    Azure Hot vs. Archive, GCS Standard vs. Coldline). It combines:
      - the size of the dataset to restore (GB)
      - a per-tier egress price ($/GB), retrieval fee ($/GB), and optional
        flat per-request or per-restore-job fee
      - an optional network egress price override (some providers charge
        internet egress separately from retrieval)
    and reports total estimated cost per tier, sorted cheapest first.

WHAT THIS ASSUMES
    - This tool does NOT call any cloud provider API and does NOT need
      credentials. It is a pure calculator driven by prices you supply,
      because published egress/retrieval pricing varies by region,
      account negotiated discounts, and changes over time. Hardcoding
      provider prices here would silently go stale and mislead you.
    - You supply tier definitions either via a JSON/CSV pricing file
      (--pricing-file) or via repeated --tier flags on the command line.
    - "Full restore" is modeled as a single bulk transfer of
      --dataset-size-gb out of each tier. If your restore is chunked
      into multiple jobs (common for archive tiers with per-request
      fees), use --requests to model the per-request fee multiplied
      across the number of retrieval requests needed.
    - All prices are in the same currency; the tool does not convert
      currencies and just labels output with --currency (default: USD).

HOW TO RUN IT
    # Using a pricing file (JSON or CSV), see --help for the schema:
    python3 cloud_egress_cost_estimator.py \
        --dataset-size-gb 5000 \
        --pricing-file ./tier_prices.json \
        --json

    # Using inline tier definitions (repeatable --tier flag):
    python3 cloud_egress_cost_estimator.py \
        --dataset-size-gb 5000 \
        --tier "name=S3 Standard,egress=0.09,retrieval=0.0,flat_fee=0.0" \
        --tier "name=S3 Glacier Deep Archive,egress=0.09,retrieval=0.02,flat_fee=0.0,requests=1,per_request_fee=0.10"

    Environment variable overrides (useful in CI so no flags leak into
    shell history / process listings):
        EGRESS_ESTIMATOR_PRICING_FILE   same as --pricing-file
        EGRESS_ESTIMATOR_CURRENCY       same as --currency

    Exit codes:
        0  success
        2  bad input / usage error
        3  pricing file missing, unreadable, or fails validation

PRICING FILE SCHEMA (JSON)
    A list of tier objects:
    [
      {
        "name": "S3 Standard",
        "egress_per_gb": 0.09,
        "retrieval_per_gb": 0.0,
        "flat_fee": 0.0,
        "requests": 1,
        "per_request_fee": 0.0
      },
      ...
    ]

PRICING FILE SCHEMA (CSV)
    Header row required, same field names as above:
    name,egress_per_gb,retrieval_per_gb,flat_fee,requests,per_request_fee
    S3 Standard,0.09,0.0,0.0,1,0.0
"""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional


REQUIRED_NUMERIC_FIELDS = ("egress_per_gb", "retrieval_per_gb")
OPTIONAL_NUMERIC_FIELDS = ("flat_fee", "requests", "per_request_fee")


@dataclass
class Tier:
    name: str
    egress_per_gb: float
    retrieval_per_gb: float
    flat_fee: float = 0.0
    requests: int = 1
    per_request_fee: float = 0.0

    def total_cost(self, dataset_size_gb: float) -> float:
        return (
            dataset_size_gb * self.egress_per_gb
            + dataset_size_gb * self.retrieval_per_gb
            + self.flat_fee
            + self.requests * self.per_request_fee
        )


class InputError(Exception):
    """Raised for any problem with user-supplied input (exit code 2)."""


class PricingFileError(Exception):
    """Raised for any problem with the pricing file (exit code 3)."""


def parse_tier_flag(raw: str) -> Tier:
    """
    Parse a single --tier flag of the form:
        name=<str>,egress=<float>,retrieval=<float>[,flat_fee=<float>]
        [,requests=<int>][,per_request_fee=<float>]

    We use a simple key=value,key=value grammar (not JSON) here because
    it is easier to type correctly on a command line without shell
    quoting headaches, at the cost of not supporting commas in names.
    """
    fields = {}
    for chunk in raw.split(","):
        if "=" not in chunk:
            raise InputError(
                f"--tier entry {raw!r} has malformed segment {chunk!r}; "
                "expected key=value"
            )
        key, _, value = chunk.partition("=")
        fields[key.strip()] = value.strip()

    if "name" not in fields or not fields["name"]:
        raise InputError(f"--tier entry {raw!r} is missing a required 'name'")

    try:
        egress = float(fields.get("egress", fields.get("egress_per_gb", "nan")))
    except ValueError:
        raise InputError(f"--tier entry {raw!r} has a non-numeric egress value")
    if egress != egress:  # NaN check without importing math
        raise InputError(f"--tier entry {raw!r} is missing a required 'egress' value")

    try:
        retrieval = float(fields.get("retrieval", fields.get("retrieval_per_gb", "0")))
        flat_fee = float(fields.get("flat_fee", "0"))
        requests = int(float(fields.get("requests", "1")))
        per_request_fee = float(fields.get("per_request_fee", "0"))
    except ValueError as exc:
        raise InputError(f"--tier entry {raw!r} has a non-numeric field: {exc}")

    return Tier(
        name=fields["name"],
        egress_per_gb=egress,
        retrieval_per_gb=retrieval,
        flat_fee=flat_fee,
        requests=requests,
        per_request_fee=per_request_fee,
    )


def _coerce_row(row: dict, source_label: str) -> Tier:
    name = str(row.get("name", "")).strip()
    if not name:
        raise PricingFileError(f"{source_label}: a tier entry is missing 'name'")

    values = {}
    for field_name in REQUIRED_NUMERIC_FIELDS:
        if field_name not in row or row[field_name] in (None, ""):
            raise PricingFileError(
                f"{source_label}: tier {name!r} is missing required field {field_name!r}"
            )
        try:
            values[field_name] = float(row[field_name])
        except (TypeError, ValueError):
            raise PricingFileError(
                f"{source_label}: tier {name!r} has non-numeric {field_name!r}"
            )

    for field_name in OPTIONAL_NUMERIC_FIELDS:
        raw_value = row.get(field_name, None)
        if raw_value in (None, ""):
            continue
        try:
            values[field_name] = float(raw_value)
        except (TypeError, ValueError):
            raise PricingFileError(
                f"{source_label}: tier {name!r} has non-numeric {field_name!r}"
            )

    if "requests" in values:
        values["requests"] = int(values["requests"])

    return Tier(name=name, **values)


def load_pricing_file(path: str) -> List[Tier]:
    if not os.path.isfile(path):
        raise PricingFileError(f"pricing file not found: {path}")
    if not os.access(path, os.R_OK):
        raise PricingFileError(f"pricing file is not readable (check permissions): {path}")

    ext = os.path.splitext(path)[1].lower()
    try:
        with open(path, "r", newline="") as fh:
            if ext == ".json":
                data = json.load(fh)
                if not isinstance(data, list):
                    raise PricingFileError(
                        f"{path}: expected a JSON list of tier objects at the top level"
                    )
                rows = data
            elif ext == ".csv":
                rows = list(csv.DictReader(fh))
            else:
                # Best-effort: try JSON first, then CSV, so users don't
                # have to fight file extensions in ad hoc scripts.
                fh.seek(0)
                text = fh.read()
                try:
                    data = json.loads(text)
                    if not isinstance(data, list):
                        raise ValueError
                    rows = data
                except (json.JSONDecodeError, ValueError):
                    rows = list(csv.DictReader(text.splitlines()))
    except json.JSONDecodeError as exc:
        raise PricingFileError(f"{path}: invalid JSON ({exc})")
    except OSError as exc:
        raise PricingFileError(f"{path}: could not read file ({exc})")

    if not rows:
        raise PricingFileError(f"{path}: no tier entries found")

    tiers = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise PricingFileError(f"{path}: entry {i} is not an object/row")
        tiers.append(_coerce_row(row, source_label=f"{path} entry {i}"))
    return tiers


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cloud-egress-cost-estimator",
        description=(
            "Estimate the dollar cost of a full restore (data egress + "
            "retrieval fees) from one or more cloud storage tiers."
        ),
        epilog=(
            "Prices are never hardcoded or fetched from the network; you "
            "must supply them via --pricing-file or --tier so estimates "
            "reflect your actual negotiated rates and current provider "
            "pricing. See the script's header comment for file schemas."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset-size-gb",
        type=float,
        required=True,
        help="Size of the data to restore, in gigabytes (GB). Required.",
    )
    parser.add_argument(
        "--pricing-file",
        default=os.environ.get("EGRESS_ESTIMATOR_PRICING_FILE"),
        help=(
            "Path to a JSON or CSV file describing tier pricing. "
            "Defaults to $EGRESS_ESTIMATOR_PRICING_FILE if set. "
            "See header comment in this script for the schema."
        ),
    )
    parser.add_argument(
        "--tier",
        action="append",
        default=None,
        metavar="name=...,egress=...,retrieval=...[,flat_fee=...][,requests=...][,per_request_fee=...]",
        help=(
            "Define one pricing tier inline. Repeatable. Can be combined "
            "with --pricing-file (inline tiers are appended after file tiers)."
        ),
    )
    parser.add_argument(
        "--currency",
        default=os.environ.get("EGRESS_ESTIMATOR_CURRENCY", "USD"),
        help="Currency label for display only; no conversion is performed. "
        "Defaults to $EGRESS_ESTIMATOR_CURRENCY or 'USD'.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the report as JSON instead of a human-readable table.",
    )
    return parser


def render_text_report(tiers_costs: List[dict], dataset_size_gb: float, currency: str) -> str:
    lines = []
    lines.append(
        f"Full restore cost estimate for {dataset_size_gb:g} GB "
        f"(sorted cheapest to most expensive):"
    )
    lines.append("")

    name_width = max(len(t["name"]) for t in tiers_costs)
    name_width = max(name_width, len("TIER"))
    header = f"{'TIER':<{name_width}}  {'TOTAL':>14}  {'EGRESS':>12}  {'RETRIEVAL':>12}  {'FEES':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for t in tiers_costs:
        lines.append(
            f"{t['name']:<{name_width}}  "
            f"{currency} {t['total_cost']:>10,.2f}  "
            f"{currency} {t['egress_cost']:>8,.2f}  "
            f"{currency} {t['retrieval_cost']:>8,.2f}  "
            f"{currency} {t['fees']:>6,.2f}"
        )

    lines.append("")
    cheapest = tiers_costs[0]
    most_expensive = tiers_costs[-1]
    if len(tiers_costs) > 1 and most_expensive["total_cost"] > 0:
        savings = most_expensive["total_cost"] - cheapest["total_cost"]
        lines.append(
            f"Cheapest: {cheapest['name']} ({currency} {cheapest['total_cost']:,.2f}). "
            f"Restoring from here instead of {most_expensive['name']} saves "
            f"{currency} {savings:,.2f}."
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dataset_size_gb <= 0:
        print("error: --dataset-size-gb must be greater than 0", file=sys.stderr)
        return 2

    tiers: List[Tier] = []

    try:
        if args.pricing_file:
            tiers.extend(load_pricing_file(args.pricing_file))
    except PricingFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    try:
        if args.tier:
            for raw in args.tier:
                tiers.append(parse_tier_flag(raw))
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not tiers:
        print(
            "error: no pricing tiers supplied. Use --pricing-file and/or "
            "--tier (at least one is required). Run with --help for the "
            "pricing file schema and examples.",
            file=sys.stderr,
        )
        return 2

    # Duplicate tier names make the report ambiguous to act on.
    seen_names = set()
    for t in tiers:
        if t.name in seen_names:
            print(f"error: duplicate tier name {t.name!r}; tier names must be unique", file=sys.stderr)
            return 2
        seen_names.add(t.name)

    results = []
    for t in tiers:
        egress_cost = args.dataset_size_gb * t.egress_per_gb
        retrieval_cost = args.dataset_size_gb * t.retrieval_per_gb
        fees = t.flat_fee + t.requests * t.per_request_fee
        total = egress_cost + retrieval_cost + fees
        results.append(
            {
                "name": t.name,
                "dataset_size_gb": args.dataset_size_gb,
                "egress_cost": egress_cost,
                "retrieval_cost": retrieval_cost,
                "fees": fees,
                "total_cost": total,
                "currency": args.currency,
            }
        )

    results.sort(key=lambda r: r["total_cost"])

    if args.json:
        print(
            json.dumps(
                {
                    "dataset_size_gb": args.dataset_size_gb,
                    "currency": args.currency,
                    "tiers": results,
                    "cheapest_tier": results[0]["name"] if results else None,
                },
                indent=2,
            )
        )
    else:
        print(render_text_report(results, args.dataset_size_gb, args.currency))

    return 0


if __name__ == "__main__":
    sys.exit(main())
