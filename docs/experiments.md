# Reproduction configurations

The released presets retain the implemented architecture and training settings. No experiment logs or numerical result tables are bundled.

| Config | Use |
|---|---|
| `route1_default.json` | General 768-dimensional default configuration |
| `transformer_low_lr.json` | Two-layer Transformer, FFN/head 2048, LR 1e-4 |
| `dw_wide_deep.json` | Six-layer DW mixer, FFN/head 3072, LR 1e-4 |
| `mlp_wide_deep.json` | Four-layer temporal MLP, FFN/head 3072, LR 1e-4 |
| `route1_serial_768.json` | Nine jobs: three backbones with base, lower-LR and wider/deeper settings |
| `route1_ablation_transformer.json` | Fixed Transformer control and ten ablations |

Queue jobs use micro-batch 16, accumulation 16 (effective batch 256), up to 50 epochs and patience 10. Model/optimizer initialization is from scratch, except explicit interrupted-run resume. Individual development presets and the nine-job queue preserve the original sampling implementation; the ablation queue adds an independent `shuffle_seed` so initialization and dropout cannot change window order across interventions. Its complete control must therefore also be retrained.

## Ablations

| Group | Intervention |
|---|---|
| A00 | Complete Transformer control |
| A01 | Replace GE with normalized continuous positions |
| A02 | Finest GE prefix only; retain total spatial embedding width |
| A03 | Mask the 13 additional observed motion channels, retain the fusion network |
| A04 | Concatenation/linear fusion without cross-attention |
| A05 | Spatial-query-to-motion attention only |
| A06 | Motion-query-to-space attention only, using unmodified spatial tokens |
| A07 | Last-two-point CV instead of KF reference and reference direction |
| A08 | Residuals in original E/N/ALT axes, retaining the KF trajectory |
| A09 | K=6 DCT position basis, without integration |
| A10 | Direct 36x3 position residuals, without DCT/integration |

A03 removes extra motion observations, not motion derivable from positions. A07 replaces the complete physical reference strategy, including the velocity used for alignment. A09 retains 18 outputs and tests the integration response; A10 has 108 outputs and tests the whole structured head. Parameter changes are recorded explicitly rather than described as parameter-matched comparisons.

The KF/motion-frame, CV/motion-frame and KF/global-frame cases use distinct train-only residual-scale caches. `configs/nasa_ge_bits.json` supplies only the recorded bit widths for planning parameter counts; training refits and validates its own statistics.

## Run control and records

The serial controller binds the source, config and checkpoint hashes, trains one group at a time, stops on failure and supports epoch-boundary recovery. Use a new output directory after changing code/config. `--status` reads the current queue; completed groups are verified and skipped on resume. A controller crash can be recovered with foreground `--run` after confirming the earlier process has exited.

Each run writes its resolved config, train-only statistics, runtime parameter count, `epoch_*.json`, `progress.json`, `best.pt` and `last.pt`. Serial queues add `controller.log`, per-attempt logs and `status.json`. All of these generated files belong under ignored `artifacts/` paths.

Ablation evaluation is explicit and is blocked until every training group completes. Each group's validation-best checkpoint is frozen by hash before test evaluation. The test entry point uses all windows from the trajectory test partition and compares data/window-order fingerprints across groups. Repeated evaluation can skip previously verified groups. Run `--summarize` for JSON/Markdown comparisons.

Oracle diagnostics use train/validation future targets to measure representation capacity. They are not forecasting results and never choose a model from test targets. The release implements no future phase conditioning, missing-data KF updates, or online autoregressive decoding. Single-seed differences should not be interpreted as statistical significance.
