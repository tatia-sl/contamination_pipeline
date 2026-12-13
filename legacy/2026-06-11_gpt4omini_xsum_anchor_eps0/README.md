# GPT-4o-mini on XSum: June 2026 stability re-run

A later re-run of the stability detector (`SProb`), kept for reference. It is not used in the reported results.

| | Reported run (`outputs/`, `runs/`, `logs/`) | This re-run |
|---|---|---|
| `anchor_eps` | 0.15 | 0.0 |
| Items with `SProb = 3` | 4 | 1 |
| `SProb_aggregate` | 3 | 2 |
| `UAR_mean` / `mNED_mean` | 0.9507 / 0.4737 | 0.9495 / 0.4701 |

The thesis, the risk summary and the management report are based on the run with `anchor_eps = 0.15`, which is also the value in `configs/run_config.yaml`.
