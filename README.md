# multicloud-protection

Command-line utilities for auditing and costing multi-cloud data protection across AWS, Azure, GCP, and OCI.

The scripts read cloud provider protection metadata (backup jobs, snapshots, replication state, and tiered storage configuration) and produce consolidated reports. Input is provider CLI/API output or exported inventory data; output is normalised tabular or JSON reports suitable for further analysis.

## Scripts

| Script | Purpose |
|---|---|
| `multicloud-inventory` | Normalise AWS/Azure/GCP/OCI protection state into one report. |
| `cloud-egress-cost-estimator` | Estimate the cost of a full restore from each cloud tier. |

## Requirements

- Python 3.9+
- Read access to provider protection/backup APIs (AWS Backup, Azure Backup, GCP Backup and DR, OCI Cloud Backup) or exported inventory files
- Provider CLI credentials configured for any live API calls

## Usage

```bash
python multicloud-inventory.py --input inventory.json --output report.csv
python cloud-egress-cost-estimator.py --input inventory.json --tier all
```

Run each script with `--help` for the full list of options.

These scripts are generalised from production data-protection work and contain no customer data or site-specific configuration.
