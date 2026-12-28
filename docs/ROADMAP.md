# F1-SIM — proposed roadmap

This roadmap is future work, not a delivery or performance claim. Prioritize reproducible research before adding features.

| Priority | Milestone | Acceptance evidence |
|---|---|---|
| P0 | Repair and consolidate research entrypoints | Correct syntax/undefined helpers, one documented train and predict CLI, pinned tested dependency set, relative data paths, trusted artifact manifest; clean checkout runs a fixture without external data retrieval. |
| P0 | Dataset provenance and quality | Document source terms, extraction version and checksums; publish distinct driver/race and pit-event counts, missingness, zero-stop/DNF policy, duplicate and range checks; safely parse list columns. |
| P0 | Leakage-resistant baseline | Group/time split by event/season before fitting feature transforms; compare count/lap models against simple baselines; commit generated metric JSON and confusion/error plots only for a documented reproducible run. |
| P1 | Robust inference and visualization | Validate schemas, bounded ordered lap outputs, missing/unseen input handling, model metadata and uncertainty; deterministic replay fixture and chart tests. |
| P1 | Counterfactual simulator | Replace placeholder predictor with calibrated lap/stint model and event-specific pit losses; scenario tests for safety cars, pit timing and tire constraints; report assumptions, paired scenario deltas and uncertainty. |
| P2 | Policy research | Evaluate alternative strategy objectives against the baseline on held-out race scenarios; publish limitations and ablation analysis; no claims about real-world winning or time saved without evidence. |
| P2 | Shareable research report | Add verified paper citation if available, reproducible run manifest, safe examples and explicit measured-versus-planned comparison; optional interactive retrospective dashboard only after validated outputs. |

## Release gates

1. **Reproducibility:** passing fixture tests, pinned environment, dataset and artifact lineage.
2. **Model reliability:** leak-free evaluation and recorded metrics; proposed numeric targets set only after baseline measurement.
3. **Simulation credibility:** calibrated assumptions, verified edge cases and uncertainty documented.
4. **Portfolio readiness:** a reviewer can trace every quantitative claim to a committed, reproducible report; data source rights and research credit established.

There is no claimed production deployment, researcher adoption or measured race-time gain at the present baseline.
