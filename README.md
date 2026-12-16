# DetSeg

projection of detection and segmentation

## CIFAR-10 image export

[`tools/cifar_to_images.py`](tools/cifar_to_images.py) converts the raw pickle
batches into local images without importing PyTorch:

```bash
python tools/cifar_to_images.py \
    --root data/cifar-10 \
    --out data/cifar10_images

# test split only, 4x nearest-neighbor preview images
python tools/cifar_to_images.py --out data/cifar10_preview --splits test --scale 4
```

The output is directly usable with `ImageFolder` and includes a
`labels.csv` mapping every image to its label and original CIFAR filename:

```text
data/cifar10_images/
  labels.csv
  train/00_airplane/<index>.png
  train/01_automobile/<index>.png
  ...
  test/...
```

Use `--format jpg`, `--limit N`, or `--no-labels` to change the output.

## Training template

A config-driven CIFAR-10 classification template lives in
[`engine/`](engine/) with the entry point [`train.py`](train.py).

### Quick start

```bash
python train.py --config configs/cifar.yaml
```

The default configuration trains a small CNN on `data/cifar-10`, validates on
`test_batch`, and writes artifacts under `runs/cifar10/`:

```text
runs/cifar10/
  config.yaml               # resolved config for the run
  metrics.json              # per-epoch metrics and best_top1
  checkpoints/
    last.pt                 # full training state, saved every 25 steps and per epoch
    best.pt                 # selected (EMA) model for the best validation top-1
  swanlab/                  # SwanLab run data / local mirror
```

### Resume

```bash
# latest checkpoint under <output_dir>/checkpoints/last.pt
python train.py --config configs/cifar.yaml --resume

# explicit checkpoint path
python train.py --config configs/cifar.yaml --resume runs/cifar10/checkpoints/last.pt
```

`last.pt` contains model, optimizer, scheduler, GradScaler, EMA, RNG states,
the number of completed batches in the current epoch, and partial epoch
accumulators. A run killed mid-epoch therefore resumes at the next batch with
the same data order, AMP scaler state, and RNG state. Checkpoints and
`metrics.json` are written atomically.

Use `--output-dir` to keep a separate run directory, for example when repeating
the same seed:

```bash
python train.py --config configs/cifar.yaml --output-dir runs/cifar10_repro
```

### What is included

- `CIFAR10Dataset`/`DataLoader` reading the original pickle batches, with
  deterministic per-(seed, epoch, sample) random crop and horizontal flip.
- AdamW/SGD, AMP autocast + `GradScaler` on CUDA, and gradient clipping.
- Linear warmup followed by cosine decay, applied per optimizer step.
- A shadow EMA model; validation uses EMA weights when enabled.
- Full checkpoint save/restore for `--resume`.
- SwanLab logging via `swanlab.init/log/finish`; set `swanlab.mode` to
  `offline`/`local` for local-only runs, or `online` after `swanlab login`.
- A heuristic VRAM estimate:
  `batch_size * resolution^2 * model_coeff`, with an optional AMP factor. This
  is a planning heuristic, not a CUDA allocator measurement.

AMP is enabled on CUDA (`fp16` autocast + `GradScaler`). CPU runs fall back to
FP32 because CPU bfloat16 autocast is much slower in this environment.

### Tests

```bash
pytest -q
```

The test suite includes a tiny synthetic CIFAR run that checks two same-seed
runs are identical, then aborts one run after a checkpoint and checks the
resumed run has the same final metrics and weights.

### Validated results

On this workspace's CPU-only environment (`threads: 4`, 5 epochs):

```text
baseline  runs/cifar10         final val_top1 = 71.03%
repeat    runs/cifar10_repro   final val_top1 = 71.03%  (identical weights)
resume    runs/cifar10_resume  final val_top1 = 71.03%  (killed at step 450, resumed)
```

The killed run was hard-killed mid-epoch; its last durable checkpoint was
step 450, epoch 3, batch 60/195. After `--resume`, all five epoch records and
the final model/EMA weights matched the uninterrupted baseline exactly.
