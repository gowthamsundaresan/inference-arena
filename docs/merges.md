# Verified improvements

[Current results](../README.md#simulated-results) · CPU simulation · newest first

Each row records a published change to the best configuration for one workload. Lift is measured against its previous best in percentage points (pp). Commit IDs refer to the league’s solution repository.

| Time (UTC) | Workload | Team | Change | On time | Lift | Commit |
| --- | --- | --- | --- | ---: | ---: | --- |
| 2026-12-16 17:06 | shift | Orbit | Batch tokens 2,048 → 8,192 · Concurrent sequences 256 → 512 | 78.354% → 78.609% | +0.255 pp | `aa2752433e` |
| 2026-12-16 17:05 | shift | Vega | Batch tokens 8,192 → 2,048 | 78.327% → 78.354% | +0.028 pp | `f61d1761c5` |
| 2026-12-16 17:05 | long-tail | Helix | Batch tokens 8,192 → 9,216 | 97.902% → 98.027% | +0.124 pp | `a9df73465b` |
| 2026-12-16 17:05 | cache-churn | Orbit | Concurrent sequences 256 → 512 | 28.614% → 28.818% | +0.204 pp | `fbfb8e00e1` |
| 2026-12-16 17:02 | long-decode | Helix | Concurrent sequences 256 → 512 · GPU memory 90% → 95% | 50.169% → 58.062% | +7.893 pp | `4ce9d0528d` |
| 2026-12-16 17:01 | burst | Atlas | Concurrent sequences 256 → 512 | 97.807% → 100.000% | +2.193 pp | `ef273ea104` |
