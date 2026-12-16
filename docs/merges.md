# Verified improvements

[Current results](../README.md#simulated-results) · CPU simulation · newest first

Each row records a published change to the best configuration for one workload. Lift is measured against its previous best in percentage points (pp). Commit IDs refer to the league’s solution repository.

| Time (UTC) | Workload | Team | Change | On time | Lift | Commit |
| --- | --- | --- | --- | ---: | ---: | --- |
| 2026-12-16 17:24 | cache-churn | Nova | Batch tokens 8,192 → 1,024 · GPU memory 70% → 90% | 28.827% → 28.895% | +0.068 pp | `e637125fa0` |
| 2026-12-16 17:24 | cache-churn | Nova | GPU memory 90% → 70% | 28.818% → 28.827% | +0.009 pp | `913aa97380` |
| 2026-12-16 17:19 | shift | Helix | Batch tokens 512 → 1,024 | 78.670% → 78.698% | +0.028 pp | `96613685de` |
| 2026-12-16 17:19 | shift | Helix | Batch tokens 2,048 → 512 | 78.637% → 78.670% | +0.033 pp | `1590117a02` |
