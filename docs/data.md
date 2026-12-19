# NASA data protocol

The dataset was constructed by randomly selecting **550 trajectories from each** of the NASA Dashlink **tail652, tail653, tail664, and tail665** collections, giving **2,200 trajectories in total**.

Only part of this collection is made available for validation: [validation trajectory subset (MEGA)](https://mega.nz/folder/XtQBTI4L#5fEuyYYiPP68dTE7PTA_zA). The download does not contain the full 2,200-trajectory dataset. The data entry point expects processed per-flight CSVs with the columns below; it does not convert arbitrary raw Dashlink archives into that processed format.

Trajectories are partitioned into training, validation, and test sets in an **8:1:1 ratio by the total number of trajectories**. Each complete trajectory belongs to one partition; windows are constructed only after the trajectory split.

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

Windows contain 36 observed and 36 future samples, with a 5-second sample interval and 1-second spacing between window origins. The number of windows depends on the trajectories in each partition. The nine-configuration and ablation queues use the same deterministic caps of 16,384 training / 2,048 validation windows; `0` as a cap means all windows. The cache and motion/GE statistics are fitted only on training flights. Local residual scales are fitted only on selected training windows.

Create a seeded trajectory split locally, then verify its membership without building the cache:

```bash
python scripts/create_split.py --data-dir data/raw/nasa --output data/splits/nasa_8_1_1.json
python scripts/prepare_data.py --config configs/transformer_low_lr.json --check-only
```

The split manifest is generated under the ignored `data/` directory and is not distributed as a fixed filename list. Existing different manifests are not overwritten. Split overlap and complete CSV membership are checked before cache preparation.
