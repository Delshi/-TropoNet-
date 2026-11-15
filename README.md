# Biomimetic operators in sparse image recognition

Code for *Applicability limits of compartmental processing and reciprocal cooperation in sparse image recognition networks*.

This self-contained package reproduces the article's six architectures, training, test evaluation and metric aggregation. It contains no datasets, trained weights, logs, historical experiments or scripts for generating figures and tables.

## Models and recipe

| Name | Model |
| --- | --- |
| `static` | Sparse ResNet-18 with fixed connectivity |
| `compartment` | Two compartments with shared BatchNorm statistics |
| `cooperation` | Reciprocal channel cooperation with a gradient-selected tree |
| `random_tree` | Cooperation with a random tree |
| `full` | Compartments and gradient-selected cooperation |
| `srigl` | SRigL connectivity adaptation on the same backbone |

`configs/article_100_epochs.json` specifies the common recipe: CIFAR-10, 100 epochs, Adam, batch size 128, target connection density 0.1, stage widths 64/128/256/512. The default seeds are 1?5. Each seed pairs initialization and the image stream across models. SRigL uses this common recipe, rather than its authors' original training schedule.

Sparse layers store active weights and CSR indices; ordinary forward/backward use cuSPARSE, and Adam stores state for active coordinates. SRigL additionally collects inactive-coordinate signals at rewiring events. Activations and BatchNorm are dense; actual support counts are saved in `inventory.json`.

## Environment

The completed study used **64-bit Windows, RTX 5090, Python 3.12.12 and PyTorch 2.11.0+cu130**. Production training requires the Windows CUDA adapter; no separate CUDA Toolkit or compiler is needed.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

The adapter checks library versions. Reuse a matching environment if already installed. Configured ceilings are 20 GiB system memory and 24 GiB GPU memory. CUDA library versions and hardware can affect numerical reproducibility; equal seeds do not guarantee bitwise equality across environments.

## Reproduce

Run from this directory:

```powershell
# Or place cifar-10-binary.tar.gz in data/cifar10/ yourself.
python run.py prepare-data --download

# Inspect settings without loading PyTorch or starting training.
python run.py plan

# Six models, five seeds, sequentially; interrupted runs resume automatically.
python run.py train

# Evaluate validation-selected best and final checkpoints on the official test set.
python run.py evaluate

# Measure ordinary training/inference at batch 128, then inference at batch 1.
# Keep the GPU otherwise idle for these measurements.
python run.py benchmark
python run.py benchmark --batch-size 1 --mode inference

# Save aggregate metric values as JSON, including paired differences across seeds.
python run.py aggregate --output metrics.json
```

The data split is 45,000 training / 5,000 validation images (`split_seed=1729`); the separate official test set contains 10,000 images. Only `evaluate` opens the test set. Best checkpoints are selected by validation accuracy, with validation loss breaking ties.

To run a subset, add e.g. `--seeds 1 --arms compartment` to `train`, `evaluate` or `benchmark`. Use the same `--runs`, `--data` and `--config` paths throughout; `aggregate` takes `--runs` and `--output`. Paths containing spaces must be quoted.

Checkpoints (`last.pt`, `best.pt`) include optimizer, connectivity and RNG state. Resume with unchanged code, configuration and data path; use a new `--runs` directory for a different recipe. Historical delivery-package checkpoints are not resumable under this source release's identity.

Per-step and validation metrics, calibration-drift diagnostics and test predictions are saved locally. `metrics.json` aggregates accuracy/loss, operator diagnostics, paired seed differences, clean retained-trajectory training cost, validation/test time, GPU benchmarks and memory. Benchmark defaults are 20 warm-up and 100 measured iterations; ordinary-step timings exclude SRigL rewiring. Rewiring remains included in training cost. Interrupted/discarded work is excluded from clean training time. Missing measurements remain missing.

## Source and license

`troponet/models.py` and `troponet/calibration.py` define the operators; `troponet/sparse/` implements sparse execution and optimization. `troponet/reference/` supplies shared initialization, data and SRigL policy code required by the models. `troponet/metrics.py` aggregates results. Measurement modules are retained to reproduce the article's cost and calibration-drift results.

MIT License; third-party attributions and the SRigL license are in `THIRD_PARTY_NOTICES.txt` and `licenses/`. The dataset and installed libraries retain their own terms.
