#!/usr/bin/env python3
"""Multi-cloud protected-resource inventory.

What it does:
    Queries AWS, Azure, GCP, and OCI backup/protection control planes via their
    official CLIs and normalises protected (and discoverable unprotected)
    resources into a single, human-actionable inventory report with optional
    JSON output.

What it assumes:
    - Python 3.8+ standard library only (no third-party packages required).
    - Official provider CLIs (`aws`, `az`, `gcloud`, `oci`) are installed on
      PATH (or overridden via flags / environment variables) for whichever
      providers are selected, and are already authenticated for read-only
      inventory queries.
    - Required scope settings (such as AWS region or OCI compartment OCID)
      are supplied via CLI flags, environment variables, or active CLI profile
      defaults. Missing tools or credentials fail explicitly rather than
      silently returning an empty report.

How to run:
    python3 multicloud-inventory.py --help
    python3 multicloud-inventory.py --providers aws,azure --stale-hours 24
    python3 multicloud-inventory.py --providers aws,azure,gcp,oci --json
    python3 multicloud-inventory.py --providers gcp --gcp-project "$PROJECT_ID" --only-findings
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_PROVIDERS = ("aws", "azure", "gcp", "oci")
STATUS_SEVERITY = {
    "FAILED": 0,
    "UNPROTECTED": 1,
    "STALE": 2,
    "UNKNOWN": 3,
    "PROTECTED": 4,
}
_FRACTIONAL_SECONDS_RE = re.compile(r"(\.\d{6})\d+")


class ProviderError(RuntimeError):
    """Raised when a provider CLI, credential check, or API query fails."""


@dataclass
class ResourceRecord:
    """Normalised protection record across all supported cloud providers."""

    provider: str
    account_or_scope: str
    region: str
    resource_id: str
    resource_name: str
    resource_type: str
    protection_service: str
    protection_status: str
    policy_or_vault: str
    last_backup_at: Optional[str]
    last_backup_age_hours: Optional[float]
    last_backup_result: str
    recommended_action: str


@dataclass
class ProviderIssue:
    """Structured error captured when a provider cannot be inventoried."""

    provider: str
    stage: str
    message: str


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be positive, got {value}.")
    return value


def _parse_timestamp(value: Any) -> Optional[datetime]:
    """Parse ISO-8601/RFC3339 timestamps or epoch seconds into UTC datetime."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None

    # Python < 3.11 rejects trailing 'Z' and >6 fractional digits (common in Azure).
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    text = _FRACTIONAL_SECONDS_RE.sub(r"\1", text)

    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _age_hours(now: datetime, then: Optional[datetime]) -> Optional[float]:
    if then is None:
        return None
    delta = (now - then).total_seconds() / 3600.0
    # Clamp slight clock skew on very recent snapshots to 0.0.
    return round(max(0.0, delta), 1)


def _evaluate_backup_health(
    *,
    has_policy: bool,
    last_backup: Optional[datetime],
    last_result: str,
    now: datetime,
    stale_hours: int,
    explicit_error: bool = False,
) -> Tuple[str, Optional[float], str]:
    """Map provider-specific state into a normalised status and human action."""
    age = _age_hours(now, last_backup)
    upper_result = last_result.upper()

    if explicit_error or any(tok in upper_result for tok in ("FAIL", "ERROR", "PARTIAL")):
        return (
            "FAILED",
            age,
            "Investigate failed backup job/policy and trigger an on-demand backup.",
        )

    if not has_policy and last_backup is None:
        return (
            "UNPROTECTED",
            None,
            "Assign a backup policy or automated snapshot schedule.",
        )

    if not has_policy and last_backup is not None:
        return (
            "UNPROTECTED",
            age,
            "Only manual/unscheduled backup exists; attach an automated backup policy.",
        )

    if last_backup is None or age is None:
        return (
            "STALE",
            None,
            "Policy is attached but no completed backup exists; verify first run.",
        )

    if age > float(stale_hours):
        return (
            "STALE",
            age,
            f"Latest backup is {age:.1f}h old (exceeds {stale_hours}h); verify schedule health.",
        )

    return ("PROTECTED", age, "No action required.")


def _resolve_cli(binary_name: str, provider: str) -> str:
    resolved = shutil.which(binary_name)
    if not resolved:
        raise ProviderError(
            f"{provider.upper()} CLI binary {binary_name!r} was not found on PATH. "
            f"Install it or override the binary via flag/environment variable."
        )
    return resolved


def _run_cli(
    cmd: Sequence[str],
    *,
    provider: str,
    stage: str,
    timeout: int,
    allow_empty_stdout: bool = False,
) -> Any:
    """Execute a provider CLI command and return parsed JSON."""
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProviderError(
            f"{provider.upper()} command timed out after {timeout}s during {stage}."
        ) from exc
    except OSError as exc:
        raise ProviderError(
            f"Failed to execute {provider.upper()} CLI during {stage}: {exc}"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        # Keep the error concise while preserving the actionable root cause.
        detail_lines = [line.strip() for line in detail.splitlines() if line.strip()]
        summary = " | ".join(detail_lines[:4])
        raise ProviderError(f"{provider.upper()} {stage} failed: {summary}")

    raw = proc.stdout.strip()
    if not raw:
        if allow_empty_stdout:
            return None
        raise ProviderError(f"{provider.upper()} {stage} returned empty output.")

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            f"{provider.upper()} {stage} returned invalid JSON: {exc}"
        ) from exc


def _run_cli_text(
    cmd: Sequence[str],
    *,
    provider: str,
    stage: str,
    timeout: int,
) -> str:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProviderError(
            f"{provider.upper()} command timed out after {timeout}s during {stage}."
        ) from exc
    except OSError as exc:
        raise ProviderError(
            f"Failed to execute {provider.upper()} CLI during {stage}: {exc}"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise ProviderError(f"{provider.upper()} {stage} failed: {detail}")
    return proc.stdout.strip()


def collect_aws(args: argparse.Namespace, now: datetime) -> List[ResourceRecord]:
    cli = _resolve_cli(args.aws_bin, "aws")

    region = (
        args.aws_region
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
    )
    if not region:
        configured = _run_cli_text(
            [cli, "configure", "get", "region"],
            provider="aws",
            stage="region lookup",
            timeout=args.timeout,
        ) if os.environ.get("AWS_PROFILE") or os.environ.get("AWS_CONFIG_FILE") else ""
        region = configured or None
    if not region:
        # Attempt default profile config lookup without assuming a specific region name.
        try:
            region = _run_cli_text(
                [cli, "configure", "get", "region"],
                provider="aws",
                stage="region lookup",
                timeout=args.timeout,
            ) or None
        except ProviderError:
            region = None
    if not region:
        raise ProviderError(
            "AWS region is not set. Provide --aws-region, set AWS_REGION / "
            "AWS_DEFAULT_REGION, or configure a default region in your AWS profile."
        )

    identity = _run_cli(
        [cli, "sts", "get-caller-identity", "--region", region, "--output", "json"],
        provider="aws",
        stage="credential check (sts get-caller-identity)",
        timeout=args.timeout,
    )
    account_id = str(identity.get("Account") or "unknown")

    protected_items: List[Dict[str, Any]] = []
    next_token: Optional[str] = None
    while True:
        cmd = [
            cli,
            "backup",
            "list-protected-resources",
            "--region",
            region,
            "--output",
            "json",
        ]
        if next_token:
            cmd.extend(["--starting-token", next_token])
        payload = _run_cli(
            cmd,
            provider="aws",
            stage="backup list-protected-resources",
            timeout=args.timeout,
        )
        protected_items.extend(payload.get("Results") or [])
        next_token = payload.get("NextToken")
        if not next_token:
            break

    # Cross-reference recent failed jobs so a recent failure overrides an older success.
    failed_by_arn: Dict[str, datetime] = {}
    try:
        failed_payload = _run_cli(
            [
                cli,
                "backup",
                "list-backup-jobs",
                "--region",
                region,
                "--by-state",
                "FAILED",
                "--output",
                "json",
            ],
            provider="aws",
            stage="backup list-backup-jobs (FAILED)",
            timeout=args.timeout,
        )
        for job in failed_payload.get("BackupJobs") or []:
            arn = job.get("ResourceArn")
            created = _parse_timestamp(job.get("CreationDate"))
            if arn and created:
                prev = failed_by_arn.get(arn)
                if prev is None or created > prev:
                    failed_by_arn[arn] = created
    except ProviderError:
        # Least-privilege roles may allow ListProtectedResources without ListBackupJobs.
        pass

    records: List[ResourceRecord] = []
    for item in protected_items:
        arn = str(item.get("ResourceArn") or "")
        name = str(item.get("ResourceName") or arn.split("/")[-1] or arn)
        rtype = str(item.get("ResourceType") or "aws:resource")
        vault_arn = str(item.get("LastBackupVaultArn") or "")
        vault_name = vault_arn.split(":")[-1] if vault_arn else ""
        last_backup = _parse_timestamp(item.get("LastBackupTime"))
        latest_failure = failed_by_arn.get(arn)

        explicit_error = False
        last_result = "COMPLETED" if last_backup is not None else "NONE"
        effective_ts = last_backup
        if latest_failure is not None and (last_backup is None or latest_failure >= last_backup):
            explicit_error = True
            last_result = "FAILED"
            effective_ts = latest_failure

        status, age, action = _evaluate_backup_health(
            has_policy=True,
            last_backup=effective_ts,
            last_result=last_result,
            now=now,
            stale_hours=args.stale_hours,
            explicit_error=explicit_error,
        )
        records.append(
            ResourceRecord(
                provider="aws",
                account_or_scope=account_id,
                region=region,
                resource_id=arn,
                resource_name=name,
                resource_type=rtype,
                protection_service="aws-backup",
                protection_status=status,
                policy_or_vault=vault_name,
                last_backup_at=_format_utc(effective_ts),
                last_backup_age_hours=age,
                last_backup_result=last_result,
                recommended_action=action,
            )
        )

    return records


def collect_azure(args: argparse.Namespace, now: datetime) -> List[ResourceRecord]:
    cli = _resolve_cli(args.azure_bin, "azure")
    subscription = args.azure_subscription or os.environ.get("AZURE_SUBSCRIPTION_ID")

    account_cmd = [cli, "account", "show", "--output", "json"]
    if subscription:
        account_cmd.extend(["--subscription", subscription])
    account_info = _run_cli(
        account_cmd,
        provider="azure",
        stage="credential check (az account show)",
        timeout=args.timeout,
    )
    sub_id = str(account_info.get("id") or subscription or "unknown")

    vaults = _run_cli(
        [cli, "backup", "vault", "list", "--subscription", sub_id, "--output", "json"],
        provider="azure",
        stage="backup vault list",
        timeout=args.timeout,
        allow_empty_stdout=True,
    ) or []

    records: List[ResourceRecord] = []
    for vault in vaults:
        vault_name = str(vault.get("name") or "")
        rg = str(vault.get("resourceGroup") or "")
        vault_location = str(vault.get("location") or "unknown")
        if not vault_name or not rg:
            continue

        items = _run_cli(
            [
                cli,
                "backup",
                "item",
                "list",
                "--subscription",
                sub_id,
                "--resource-group",
                rg,
                "--vault-name",
                vault_name,
                "--output",
                "json",
            ],
            provider="azure",
            stage=f"backup item list ({rg}/{vault_name})",
            timeout=args.timeout,
            allow_empty_stdout=True,
        ) or []

        for item in items:
            props = item.get("properties") or {}
            source_id = str(props.get("sourceResourceId") or item.get("id") or "")
            friendly_name = str(
                props.get("friendlyName")
                or item.get("name")
                or source_id.split("/")[-1]
            )
            workload = str(props.get("workloadType") or "azure:resource")
            policy_name = str(props.get("policyName") or vault_name)
            prot_state = str(props.get("protectionState") or "")
            last_status = str(props.get("lastBackupStatus") or "NONE")
            last_backup = _parse_timestamp(props.get("lastBackupTime"))

            lower_state = prot_state.lower()
            has_policy = lower_state not in ("protectionstopped", "notprotected", "")
            explicit_error = "error" in lower_state or "warning" in lower_state

            status, age, action = _evaluate_backup_health(
                has_policy=has_policy,
                last_backup=last_backup,
                last_result=last_status,
                now=now,
                stale_hours=args.stale_hours,
                explicit_error=explicit_error,
            )
            if lower_state == "irpending" and status != "FAILED":
                status = "STALE"
                action = "Initial backup replication is pending; monitor completion."

            records.append(
                ResourceRecord(
                    provider="azure",
                    account_or_scope=sub_id,
                    region=str(item.get("location") or vault_location),
                    resource_id=source_id,
                    resource_name=friendly_name,
                    resource_type=f"azure:{workload}",
                    protection_service="azure-backup",
                    protection_status=status,
                    policy_or_vault=f"{vault_name}/{policy_name}" if policy_name != vault_name else vault_name,
                    last_backup_at=_format_utc(last_backup),
                    last_backup_age_hours=age,
                    last_backup_result=last_status.upper(),
                    recommended_action=action,
                )
            )

    return records


def collect_gcp(args: argparse.Namespace, now: datetime) -> List[ResourceRecord]:
    cli = _resolve_cli(args.gcloud_bin, "gcp")

    active_accounts = _run_cli(
        [cli, "auth", "list", "--filter=status:ACTIVE", "--format=json"],
        provider="gcp",
        stage="credential check (gcloud auth list)",
        timeout=args.timeout,
    )
    if not active_accounts:
        raise ProviderError(
            "No active GCP credentials found (`gcloud auth list` returned no active account). "
            "Run `gcloud auth login` or activate a service account."
        )

    project = (
        args.gcp_project
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or os.environ.get("CLOUDSDK_CORE_PROJECT")
    )
    if not project:
        project = _run_cli_text(
            [cli, "config", "get-value", "project"],
            provider="gcp",
            stage="project lookup",
            timeout=args.timeout,
        )
        if project == "(unset)":
            project = ""
    if not project:
        raise ProviderError(
            "GCP project is not set. Provide --gcp-project, set GOOGLE_CLOUD_PROJECT / "
            "CLOUDSDK_CORE_PROJECT, or run `gcloud config set project <project-id>`."
        )

    records: List[ResourceRecord] = []
    service_errors: List[str] = []
    successful_services = 0

    # 1. Persistent disks + snapshot schedules + snapshots.
    try:
        disks = _run_cli(
            [cli, "compute", "disks", "list", "--project", project, "--format=json"],
            provider="gcp",
            stage="compute disks list",
            timeout=args.timeout,
            allow_empty_stdout=True,
        ) or []
        snapshots = _run_cli(
            [cli, "compute", "snapshots", "list", "--project", project, "--format=json"],
            provider="gcp",
            stage="compute snapshots list",
            timeout=args.timeout,
            allow_empty_stdout=True,
        ) or []
        successful_services += 1

        latest_snap_by_disk: Dict[str, Tuple[datetime, str]] = {}
        for snap in snapshots:
            source_disk = str(snap.get("sourceDisk") or "")
            created = _parse_timestamp(snap.get("creationTimestamp"))
            snap_status = str(snap.get("status") or "UNKNOWN")
            if not source_disk or created is None:
                continue
            prev = latest_snap_by_disk.get(source_disk)
            if prev is None or created > prev[0]:
                latest_snap_by_disk[source_disk] = (created, snap_status)

        for disk in disks:
            self_link = str(disk.get("selfLink") or "")
            name = str(disk.get("name") or self_link)
            zone_url = str(disk.get("zone") or "")
            zone = zone_url.split("/")[-1] if zone_url else "unknown"
            policies = [str(p).split("/")[-1] for p in (disk.get("resourcePolicies") or [])]
            has_policy = len(policies) > 0
            snap_info = latest_snap_by_disk.get(self_link)
            last_backup = snap_info[0] if snap_info else None
            last_result = snap_info[1] if snap_info else "NONE"
            explicit_error = last_result.upper() == "FAILED"

            status, age, action = _evaluate_backup_health(
                has_policy=has_policy,
                last_backup=last_backup,
                last_result=last_result,
                now=now,
                stale_hours=args.stale_hours,
                explicit_error=explicit_error,
            )
            records.append(
                ResourceRecord(
                    provider="gcp",
                    account_or_scope=project,
                    region=zone,
                    resource_id=self_link or name,
                    resource_name=name,
                    resource_type="gcp:compute-disk",
                    protection_service="gcp-compute-snapshot",
                    protection_status=status,
                    policy_or_vault=", ".join(policies),
                    last_backup_at=_format_utc(last_backup),
                    last_backup_age_hours=age,
                    last_backup_result=last_result.upper(),
                    recommended_action=action,
                )
            )
    except ProviderError as exc:
        service_errors.append(str(exc))

    # 2. Cloud SQL instances + automated backup configuration.
    try:
        sql_instances = _run_cli(
            [cli, "sql", "instances", "list", "--project", project, "--format=json"],
            provider="gcp",
            stage="sql instances list",
            timeout=args.timeout,
            allow_empty_stdout=True,
        ) or []
        successful_services += 1

        for inst in sql_instances:
            name = str(inst.get("name") or "")
            self_link = str(inst.get("selfLink") or name)
            region = str(inst.get("region") or "unknown")
            backup_cfg = (inst.get("settings") or {}).get("backupConfiguration") or {}
            enabled = bool(backup_cfg.get("enabled"))

            last_backup: Optional[datetime] = None
            last_result = "NONE"
            if enabled and name:
                runs = _run_cli(
                    [
                        cli,
                        "sql",
                        "backups",
                        "list",
                        "--instance",
                        name,
                        "--project",
                        project,
                        "--limit",
                        "5",
                        "--format=json",
                    ],
                    provider="gcp",
                    stage=f"sql backups list ({name})",
                    timeout=args.timeout,
                    allow_empty_stdout=True,
                ) or []
                for run in runs:
                    ts = _parse_timestamp(run.get("endTime") or run.get("startTime") or run.get("windowStartTime"))
                    if ts is not None and (last_backup is None or ts > last_backup):
                        last_backup = ts
                        last_result = str(run.get("status") or "UNKNOWN")

            status, age, action = _evaluate_backup_health(
                has_policy=enabled,
                last_backup=last_backup,
                last_result=last_result,
                now=now,
                stale_hours=args.stale_hours,
                explicit_error=last_result.upper() == "FAILED",
            )
            records.append(
                ResourceRecord(
                    provider="gcp",
                    account_or_scope=project,
                    region=region,
                    resource_id=self_link,
                    resource_name=name,
                    resource_type="gcp:cloud-sql",
                    protection_service="gcp-cloud-sql-backup",
                    protection_status=status,
                    policy_or_vault="automated-backup" if enabled else "",
                    last_backup_at=_format_utc(last_backup),
                    last_backup_age_hours=age,
                    last_backup_result=last_result.upper(),
                    recommended_action=action,
                )
            )
    except ProviderError as exc:
        service_errors.append(str(exc))

    if successful_services == 0:
        raise ProviderError(" ; ".join(service_errors) or "All GCP inventory queries failed.")

    return records


def collect_oci(args: argparse.Namespace, now: datetime) -> List[ResourceRecord]:
    cli = _resolve_cli(args.oci_bin, "oci")

    compartment_id = (
        args.oci_compartment
        or os.environ.get("OCI_COMPARTMENT_ID")
        or os.environ.get("OCI_TENANCY")
    )
    if not compartment_id:
        raise ProviderError(
            "OCI compartment is not set. Provide --oci-compartment or set "
            "OCI_COMPARTMENT_ID / OCI_TENANCY."
        )

    oci_base: List[str] = [cli]
    if args.oci_profile:
        oci_base.extend(["--profile", args.oci_profile])
    oci_region = args.oci_region or os.environ.get("OCI_REGION")
    if oci_region:
        oci_base.extend(["--region", oci_region])

    # Validate credentials and compartment accessibility up front.
    _run_cli(
        oci_base + ["iam", "compartment", "get", "--compartment-id", compartment_id],
        provider="oci",
        stage="credential check (iam compartment get)",
        timeout=args.timeout,
    )

    volumes_resp = _run_cli(
        oci_base + ["bv", "volume", "list", "--compartment-id", compartment_id, "--all"],
        provider="oci",
        stage="bv volume list",
        timeout=args.timeout,
        allow_empty_stdout=True,
    )
    volumes = (volumes_resp or {}).get("data") or []

    backups_resp = _run_cli(
        oci_base + ["bv", "backup", "list", "--compartment-id", compartment_id, "--all"],
        provider="oci",
        stage="bv backup list",
        timeout=args.timeout,
        allow_empty_stdout=True,
    )
    backups = (backups_resp or {}).get("data") or []

    latest_backup_by_vol: Dict[str, Tuple[datetime, str, str]] = {}
    for bkp in backups:
        vol_id = str(bkp.get("volume-id") or "")
        created = _parse_timestamp(bkp.get("time-created"))
        state = str(bkp.get("lifecycle-state") or "UNKNOWN")
        btype = str(bkp.get("type") or "")
        if not vol_id or created is None:
            continue
        prev = latest_backup_by_vol.get(vol_id)
        if prev is None or created > prev[0]:
            latest_backup_by_vol[vol_id] = (created, state, btype)

    records: List[ResourceRecord] = []
    for vol in volumes:
        if str(vol.get("lifecycle-state") or "").upper() == "TERMINATED":
            continue
        vol_id = str(vol.get("id") or "")
        name = str(vol.get("display-name") or vol_id)
        ad = str(vol.get("availability-domain") or oci_region or "unknown")

        policy_id = ""
        if vol_id:
            assign_resp = _run_cli(
                oci_base
                + [
                    "bv",
                    "volume-backup-policy-assignment",
                    "get-volume-backup-policy-asset-assignment",
                    "--asset-id",
                    vol_id,
                ],
                provider="oci",
                stage=f"bv policy assignment lookup ({name})",
                timeout=args.timeout,
                allow_empty_stdout=True,
            )
            assignments = (assign_resp or {}).get("data") or []
            if assignments:
                policy_id = str(assignments[0].get("policy-id") or "")

        bkp_info = latest_backup_by_vol.get(vol_id)
        last_backup = bkp_info[0] if bkp_info else None
        last_result = bkp_info[1] if bkp_info else "NONE"
        has_policy = bool(policy_id)
        explicit_error = last_result.upper() in ("FAULTY", "FAILED")

        status, age, action = _evaluate_backup_health(
            has_policy=has_policy,
            last_backup=last_backup,
            last_result=last_result,
            now=now,
            stale_hours=args.stale_hours,
            explicit_error=explicit_error,
        )
        records.append(
            ResourceRecord(
                provider="oci",
                account_or_scope=compartment_id,
                region=ad,
                resource_id=vol_id,
                resource_name=name,
                resource_type="oci:block-volume",
                protection_service="oci-block-volume-backup",
                protection_status=status,
                policy_or_vault=policy_id,
                last_backup_at=_format_utc(last_backup),
                last_backup_age_hours=age,
                last_backup_result=last_result.upper(),
                recommended_action=action,
            )
        )

    return records


COLLECTORS: Dict[str, Callable[[argparse.Namespace, datetime], List[ResourceRecord]]] = {
    "aws": collect_aws,
    "azure": collect_azure,
    "gcp": collect_gcp,
    "oci": collect_oci,
}


def _parse_providers(raw_values: Iterable[str]) -> List[str]:
    selected: List[str] = []
    seen = set()
    for chunk in raw_values:
        for item in chunk.split(","):
            name = item.strip().lower()
            if not name:
                continue
            if name not in SUPPORTED_PROVIDERS:
                valid = ", ".join(SUPPORTED_PROVIDERS)
                raise argparse.ArgumentTypeError(
                    f"Unsupported provider {name!r}. Choose from: {valid}."
                )
            if name not in seen:
                seen.add(name)
                selected.append(name)
    if not selected:
        raise argparse.ArgumentTypeError("At least one provider must be specified.")
    return selected


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _summarize_counts(records: Sequence[ResourceRecord]) -> Dict[str, int]:
    counts = {status: 0 for status in STATUS_SEVERITY}
    for rec in records:
        counts[rec.protection_status] = counts.get(rec.protection_status, 0) + 1
    return counts


def _filter_records(
    records: Sequence[ResourceRecord],
    *,
    only_findings: bool,
    status_filter: str,
) -> List[ResourceRecord]:
    filtered = list(records)
    if only_findings:
        filtered = [r for r in filtered if r.protection_status != "PROTECTED"]
    if status_filter != "all":
        target = status_filter.upper()
        filtered = [r for r in filtered if r.protection_status == target]
    filtered.sort(
        key=lambda r: (
            STATUS_SEVERITY.get(r.protection_status, 99),
            r.provider,
            r.region,
            r.resource_name.lower(),
        )
    )
    return filtered


def _render_human_report(
    *,
    now: datetime,
    providers: Sequence[str],
    stale_hours: int,
    records: Sequence[ResourceRecord],
    displayed: Sequence[ResourceRecord],
    issues: Sequence[ProviderIssue],
) -> str:
    counts = _summarize_counts(records)
    lines: List[str] = [
        "Multi-Cloud Protected-Resource Inventory",
        f"Generated (UTC): {_format_utc(now)} | Providers: {', '.join(providers)} | Stale threshold: {stale_hours}h",
        (
            f"Totals: {len(records)} resources | "
            f"PROTECTED={counts['PROTECTED']} "
            f"STALE={counts['STALE']} "
            f"UNPROTECTED={counts['UNPROTECTED']} "
            f"FAILED={counts['FAILED']} "
            f"UNKNOWN={counts['UNKNOWN']}"
        ),
    ]

    if issues:
        lines.append("")
        lines.append("Provider Errors:")
        for issue in issues:
            lines.append(f"  - [{issue.provider.upper()}] ({issue.stage}): {issue.message}")

    findings = [r for r in displayed if r.protection_status != "PROTECTED"]
    if findings:
        lines.append("")
        lines.append(f"Actionable Findings ({len(findings)}):")
        for rec in findings:
            age_str = f"{rec.last_backup_age_hours:.1f}h" if rec.last_backup_age_hours is not None else "never"
            lines.append(
                f"  - [{rec.protection_status}] {rec.provider}/{rec.region} "
                f"{rec.resource_name} ({rec.resource_type}) | last_backup={age_str} | "
                f"Action: {rec.recommended_action}"
            )

    lines.append("")
    if not displayed:
        lines.append("No matching resources to display.")
    else:
        headers = ("PROVIDER", "STATUS", "REGION", "TYPE", "NAME", "LAST_BACKUP", "AGE_H", "POLICY/VAULT")
        widths = (8, 11, 16, 20, 26, 20, 7, 22)
        header_row = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
        lines.append(header_row)
        lines.append("  ".join("-" * w for w in widths))
        for rec in displayed:
            age_txt = f"{rec.last_backup_age_hours:.1f}" if rec.last_backup_age_hours is not None else "-"
            last_txt = rec.last_backup_at or "-"
            row = (
                _truncate(rec.provider, widths[0]).ljust(widths[0]),
                _truncate(rec.protection_status, widths[1]).ljust(widths[1]),
                _truncate(rec.region, widths[2]).ljust(widths[2]),
                _truncate(rec.resource_type, widths[3]).ljust(widths[3]),
                _truncate(rec.resource_name, widths[4]).ljust(widths[4]),
                _truncate(last_txt, widths[5]).ljust(widths[5]),
                _truncate(age_txt, widths[6]).rjust(widths[6]),
                _truncate(rec.policy_or_vault or "-", widths[7]).ljust(widths[7]),
            )
            lines.append("  ".join(row))
        lines.append("")
        lines.append("Tip: pass --json for full resource IDs, scopes, and structured remediation fields.")

    return "\n".join(lines) + "\n"


def _render_json_report(
    *,
    now: datetime,
    providers: Sequence[str],
    stale_hours: int,
    records: Sequence[ResourceRecord],
    displayed: Sequence[ResourceRecord],
    issues: Sequence[ProviderIssue],
) -> str:
    payload = {
        "generated_at": _format_utc(now),
        "providers_requested": list(providers),
        "stale_threshold_hours": stale_hours,
        "summary": {
            "total_discovered": len(records),
            "total_returned": len(displayed),
            "by_status": _summarize_counts(records),
            "provider_errors": len(issues),
        },
        "errors": [asdict(issue) for issue in issues],
        "resources": [asdict(rec) for rec in displayed],
    }
    return json.dumps(payload, indent=2) + "\n"


def build_parser() -> argparse.ArgumentParser:
    default_providers = os.environ.get("MULTICLOUD_PROVIDERS", ",".join(SUPPORTED_PROVIDERS))
    parser = argparse.ArgumentParser(
        prog="multicloud-inventory",
        description="Normalise AWS, Azure, GCP, and OCI resource protection state into one report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--providers",
        action="append",
        default=[],
        metavar="LIST",
        help=(
            "Comma-separated or repeatable list of cloud providers to inventory "
            f"({', '.join(SUPPORTED_PROVIDERS)}). Defaults to $MULTICLOUD_PROVIDERS "
            f"or all ({default_providers})."
        ),
    )
    parser.add_argument(
        "--stale-hours",
        type=int,
        default=_env_int("MULTICLOUD_STALE_HOURS", 24),
        help="Mark protected resources with backups older than this many hours as STALE.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=_env_int("MULTICLOUD_CMD_TIMEOUT", 60),
        help="Per-command timeout in seconds when invoking cloud CLIs.",
    )
    parser.add_argument(
        "--status-filter",
        choices=["all", "protected", "stale", "unprotected", "failed", "unknown"],
        default="all",
        help="Filter report output to a single normalised protection status.",
    )
    parser.add_argument(
        "--only-findings",
        action="store_true",
        help="Exclude PROTECTED resources so only items needing attention are shown.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help=(
            "Continue querying remaining providers if one fails; errors are still "
            "reported and cause a non-zero exit code."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the normalised inventory report as JSON.",
    )
    parser.add_argument(
        "--output",
        default="-",
        metavar="PATH",
        help="Write the report to PATH instead of stdout ('-' writes to stdout).",
    )

    aws_group = parser.add_argument_group("AWS options")
    aws_group.add_argument(
        "--aws-bin",
        default=os.environ.get("AWS_CLI_BIN", "aws"),
        help="AWS CLI executable name or path (env: AWS_CLI_BIN).",
    )
    aws_group.add_argument(
        "--aws-region",
        default=None,
        help="AWS region to query (env: AWS_REGION or AWS_DEFAULT_REGION).",
    )

    azure_group = parser.add_argument_group("Azure options")
    azure_group.add_argument(
        "--azure-bin",
        default=os.environ.get("AZURE_CLI_BIN", "az"),
        help="Azure CLI executable name or path (env: AZURE_CLI_BIN).",
    )
    azure_group.add_argument(
        "--azure-subscription",
        default=None,
        help="Azure subscription ID (env: AZURE_SUBSCRIPTION_ID).",
    )

    gcp_group = parser.add_argument_group("GCP options")
    gcp_group.add_argument(
        "--gcloud-bin",
        default=os.environ.get("GCLOUD_CLI_BIN", "gcloud"),
        help="Google Cloud CLI executable name or path (env: GCLOUD_CLI_BIN).",
    )
    gcp_group.add_argument(
        "--gcp-project",
        default=None,
        help="GCP project ID (env: GOOGLE_CLOUD_PROJECT or CLOUDSDK_CORE_PROJECT).",
    )

    oci_group = parser.add_argument_group("OCI options")
    oci_group.add_argument(
        "--oci-bin",
        default=os.environ.get("OCI_CLI_BIN", "oci"),
        help="OCI CLI executable name or path (env: OCI_CLI_BIN).",
    )
    oci_group.add_argument(
        "--oci-compartment",
        default=None,
        help="OCI compartment or tenancy OCID (env: OCI_COMPARTMENT_ID or OCI_TENANCY).",
    )
    oci_group.add_argument(
        "--oci-region",
        default=None,
        help="OCI region identifier (env: OCI_REGION).",
    )
    oci_group.add_argument(
        "--oci-profile",
        default=os.environ.get("OCI_CLI_PROFILE"),
        help="OCI CLI config profile name (env: OCI_CLI_PROFILE).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        parser = build_parser()
        args = parser.parse_args(argv)
        raw_providers = args.providers or [
            os.environ.get("MULTICLOUD_PROVIDERS", ",".join(SUPPORTED_PROVIDERS))
        ]
        providers = _parse_providers(raw_providers)
    except (argparse.ArgumentTypeError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.stale_hours <= 0 or args.timeout <= 0:
        print("Configuration error: --stale-hours and --timeout must be positive integers.", file=sys.stderr)
        return 2

    now = datetime.now(timezone.utc)
    records: List[ResourceRecord] = []
    issues: List[ProviderIssue] = []

    for provider in providers:
        collector = COLLECTORS[provider]
        try:
            records.extend(collector(args, now))
        except ProviderError as exc:
            issue = ProviderIssue(provider=provider, stage="collect", message=str(exc))
            issues.append(issue)
            if not args.continue_on_error:
                print(f"Error: {issue.message}", file=sys.stderr)
                return 1

    displayed = _filter_records(
        records,
        only_findings=args.only_findings,
        status_filter=args.status_filter,
    )

    if args.as_json:
        output_text = _render_json_report(
            now=now,
            providers=providers,
            stale_hours=args.stale_hours,
            records=records,
            displayed=displayed,
            issues=issues,
        )
    else:
        output_text = _render_human_report(
            now=now,
            providers=providers,
            stale_hours=args.stale_hours,
            records=records,
            displayed=displayed,
            issues=issues,
        )

    if args.output == "-":
        sys.stdout.write(output_text)
    else:
        try:
            with open(args.output, "w", encoding="utf-8") as handle:
                handle.write(output_text)
        except OSError as exc:
            print(f"Failed to write output file {args.output!r}: {exc}", file=sys.stderr)
            return 1

    if issues:
        for issue in issues:
            print(f"Error [{issue.provider.upper()}]: {issue.message}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
