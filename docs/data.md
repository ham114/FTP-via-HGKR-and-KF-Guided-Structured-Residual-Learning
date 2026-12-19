# NASA data protocol

The dataset was constructed by randomly selecting **550 trajectories from each** of the NASA Dashlink **tail652, tail653, tail664, and tail665** collections, giving **2,200 trajectories in total**.

Only part of this collection is made available for validation: [validation trajectory subset (MEGA)](https://mega.nz/folder/XtQBTI4L#5fEuyYYiPP68dTE7PTA_zA). The download does not contain the full 2,200-trajectory dataset. The data entry point expects processed per-flight CSVs with the columns below; it does not convert arbitrary raw Dashlink archives into that processed format.

## Bundled reference configuration

The existing split metadata in `configs/splits/nasa_paper_test_fixed.json` describes **552 processed flight CSVs**. These files constitute a reference configuration, not the complete 2,200-trajectory collection. Use that split only when the input filenames match its listed memberships; the validation download should not be assumed to have identical membership. For any different collection, prepare matching disjoint split metadata before running the strict cache validator.

Required CSV columns:

| Columns | Meaning / source unit |
|---|---|
| LATP, LONP | Latitude and longitude in degrees |
| ALT | Altitude in feet |
| PTCH, ROLL, MH, TRK | Pitch, roll, magnetic heading and track in degrees |
| GS | Ground speed in knots |
| ALTR | Altitude rate in feet/minute |
| LONG, VRTG, LATG | Longitudinal, vertical and lateral source accelerations; original source units |
| PH_NEW | Integer phase metadata, required for cache compatibility; never used by the forecasting network |

The cache projects latitude/longitude to each flight's first-point horizontal E/N frame and converts ALT to metres. The third coordinate is **altitude**, not strict geometric ENU Up. GS is converted to m/s and ALTR to m/s. Source acceleration values are preserved without unverified unit conversion. Non-finite values are rejected; no additional interpolation, clipping or smoothing is silently applied to the source data.

For the bundled 552-trajectory reference configuration, the membership is 447 train / 50 validation / 55 test flights. Validation is split only from the 497-flight parent training partition; the 55-flight parent test partition is preserved. Split identities are validated before building a cache. The parent split is bundled in `nasa_paper_split.json` and referenced relative to the derived split file. Membership matches the research runs, while portable metadata serialization and its hashes differ from environment-specific historical files. Build a new cache with the released metadata.

Windows contain 36 observed and 36 future samples, with a 5-second sample interval and 1-second spacing between window origins. The matching collection yields 218,925 complete test windows. The nine-configuration and ablation queues use the same deterministic 16,384 training / 2,048 validation windows; `0` as a cap means all windows. The cache and motion/GE statistics are fitted only on training flights. Local residual scales are fitted only on selected training windows.

To verify membership without building the cache:

```bash
python scripts/prepare_data.py --config configs/transformer_low_lr.json --check-only
```

`scripts/create_split.py` can reproduce the validation partition from the bundled parent split and the matching CSV directory:

```bash
python scripts/create_split.py --paper-split configs/splits/nasa_paper_split.json --data-dir data/raw/nasa --output artifacts/recreated_split.json
```

The generated parent-file reference is relative to the output split. The script preserves existing files unless their contents already match.
