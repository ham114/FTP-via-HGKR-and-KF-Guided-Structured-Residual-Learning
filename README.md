# Flight Trajectory Prediction via HGKR and KF-Guided Structured Residual Learning

Research implementation for NASA Dashlink flight trajectory forecasting. The model combines hierarchical binary position encoding, continuous motion observations, sequential cross-attention, a fixed constant-velocity Kalman reference, and a motion-aligned integrated residual decoder. It predicts all 36 future three-dimensional positions in one forward pass.

This release contains the method, data preprocessing, training/evaluation/inference entry points, three backbone options, the nine-configuration training queue, and eleven controlled ablation configurations. The full dataset, model weights and generated experiment records are not bundled in this repository. A subset of trajectories is linked below for validation.

## Installation

Python 3.11 and PyTorch 2.6.0 are the reference environment. The implementation is also tested locally with PyTorch 2.4.1. Only PyTorch, NumPy and pandas are needed for the model and data pipeline.

```bash
conda env create -f environment.yml
conda activate hgkr
# CUDA 11.8 build; use the CPU alternative below when appropriate.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e . --no-deps
```

CPU alternative: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.

Run a synthetic end-to-end check without NASA data:

```bash
python scripts/route1.py smoke --config configs/transformer_low_lr.json --device cpu
python -m unittest discover -s tests -v
```

The `Route1Model` class and `route1_*` script names are retained for implementation/checkpoint compatibility; they implement the HGKR/KF method in this repository.

## Data

The dataset was constructed by randomly selecting **550 trajectories from each** of the NASA Dashlink **tail652, tail653, tail664, and tail665** collections, giving **2,200 trajectories in total**.

Only a subset of these trajectories is provided for validation:

[Download the validation trajectory subset (MEGA)](https://mega.nz/folder/XtQBTI4L#5fEuyYYiPP68dTE7PTA_zA)

This link provides validation data only, rather than the full trajectory collection. Place the processed CSV files in `data/raw/nasa/`. The expected columns, units, and use of the bundled reference split are described in [docs/data.md](docs/data.md). The existing split files describe a 552-trajectory reference configuration and apply only to matching file memberships; they should not be interpreted as a split of all 2,200 trajectories or assumed to match the linked subset.

All example paths are relative to this repository. Edit a local config copy if your data is elsewhere; `configs/local/` and runtime outputs are ignored by Git.

```bash
python scripts/prepare_data.py --config configs/transformer_low_lr.json
```

## Train, evaluate and infer

The single-run Transformer preset uses D=768, two Transformer layers, FFN/head width 2048 and learning rate 1e-4. The DW and temporal-MLP presets are also included. These presets retain the recorded development hyperparameters; they do not load pretrained or trained weights.

```bash
python scripts/route1.py train --config configs/transformer_low_lr.json --output artifacts/transformer
python scripts/route1.py evaluate --checkpoint artifacts/transformer/best.pt --split val --output artifacts/transformer_val
python scripts/route1.py evaluate --checkpoint artifacts/transformer/best.pt --split test --output artifacts/transformer_test
python scripts/route1.py infer --checkpoint artifacts/transformer/best.pt --input data/history.npz --output artifacts/inference
```

Inference consumes only `past_positions_m [B,36,3]` and `past_motion [B,36,13]`. The latter contains sin/cos-expanded angles and the other motion channels, before standardization. See [docs/model.md](docs/model.md) for the precise order and coordinate convention. Test data is loaded only when evaluation with `--split test` is explicitly requested.

For resumed training, supply `--resume <run>/last.pt` with the identical config and a new output directory. The checkpoint restores model/optimizer state, epoch, early-stopping state and random-number state.

## Serial training and ablations

Commands without `--run` or `--launch` generate an inspectable plan without training:

```bash
python scripts/route1_serial.py --queue configs/route1_serial_768.json --output artifacts/backbone_queue
python scripts/route1_serial.py --queue configs/route1_serial_768.json --output artifacts/backbone_queue --launch

python scripts/route1_ablation.py --output artifacts/ablation
python scripts/route1_ablation.py --output artifacts/ablation --launch
```

The ablation queue contains a complete-model control and ten interventions, all using the fixed Transformer configuration and an independently seeded common window order. After every group has finished training, evaluate the validation-selected checkpoints:

```bash
python scripts/route1_ablation.py --output artifacts/ablation --evaluate val
python scripts/route1_ablation.py --output artifacts/ablation --evaluate test
python scripts/route1_ablation.py --output artifacts/ablation --summarize
```

The ablation sampler is deliberately independent of model initialization; therefore its complete control is retrained rather than substituted by an earlier checkpoint. Details, the intervention matrix and output files are in [docs/experiments.md](docs/experiments.md).

## Repository layout

```text
configs/                 Portable model, queue and fixed split definitions
src/aviation_tsfm/        Shared NASA cache, metrics and HGKR/KF model
scripts/                 Preprocessing, split generation, train/eval/infer and serial queues
tests/                   Synthetic mechanism, data, checkpoint and queue tests
docs/                    Data, model and experiment protocol
```

The code is released under the [MIT License](LICENSE). Dataset usage remains governed by the dataset provider's terms.
