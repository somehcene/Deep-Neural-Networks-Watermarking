
# Neural Network Watermarking (Black-Box) — CIFAR-10 / VGG16-BN

This repository implements a black-box watermarking pipeline for deep neural networks using a backdoor/trigger-set approach inspired by Adi et al. (USENIX Security 2018). Ownership is verified with query-only access by measuring accuracy on a secret trigger set. The project also evaluates robustness against common removal attempts (fine-tuning and pruning).

## Project Layout

```text
nn-watermarking/
  config/                 # experiment configs (YAML)
    cifar10_vgg_clean.yaml
    cifar10_vgg_wm.yaml
  src/
    main.py               # CLI entry point (train / verify / attacks)
    utils/                # seed, device, IO helpers
    data/                 # CIFAR loader, trigger generation, trigger injection
    models/               # VGG16-BN builder
    train/                # training loop + evaluation
    watermark/            # commitments + trigger-set verification
    attacks/              # pruning + fine-tuning attacks
  outputs/                # checkpoints + runs (gitignored)
  requirements.txt
  .gitignore
  README.md
```

## Requirements

- Python 3.10+ recommended (tested on Windows)
- PyTorch + torchvision
- PyYAML, numpy, tqdm, matplotlib, scikit-learn

## Setup

Create and activate a virtual environment, then install requirements.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage (Commands)

Run commands from the project root.

### 1) Train a clean baseline

```powershell
python -m src.main --mode train --cfg config/cifar10_vgg_clean.yaml
```

Expected outputs:

```text
outputs/runs/cifar10_vgg_clean/best.pt
outputs/runs/cifar10_vgg_clean/last.pt
```

### 2) Embed the watermark (resume from clean checkpoint)

```powershell
python -m src.main --mode train --cfg config/cifar10_vgg_wm.yaml
```

Expected outputs:

```text
outputs/runs/cifar10_vgg_wm/best.pt
outputs/runs/cifar10_vgg_wm/commitments.json
```

### 3) Black-box verification (trigger-set accuracy)

Verify the watermarked model (PASS expected):

```powershell
python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt
```

Control experiment: verify the clean model (FAIL expected):

```powershell
python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_clean/best.pt
```

Verification rule:
- PASS if trigger accuracy ≥ 0.95 on N=100 triggers.

## Robustness Evaluation (Attacks)

### Pruning attack (global unstructured L1)

```powershell
python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.7
python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.8
```

### Fine-tuning (washing) attack

```powershell
python -m src.main --mode finetune_attack --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --epochs 5 --lr 1e-4
```

## Watermark Design (What the Code Does)

- Trigger set: synthetic out-of-distribution images (Gaussian noise) paired with randomly chosen target labels.
- Watermark embedding: fine-tuning on mixed batches of CIFAR-10 + triggers with a combined loss:

```text
L = L_main + alpha * L_trigger
```

- Commitment file: SHA-256 commitments are written for each trigger-label pair to support non-trivial ownership claims.

## Configuration (YAML)

Main watermark knobs in `config/cifar10_vgg_wm.yaml`:

```text
watermark.trigger_count
watermark.trigger_type
watermark.mix_k
watermark.alpha
checkpoint.resume   # path to clean checkpoint
```

## Reproduced Results (example run)

From one run (CIFAR-10 / VGG16-BN):
- Watermarked test accuracy: 0.9031
- Trigger accuracy (watermarked): 1.000 (PASS)
- Trigger accuracy (clean control): 0.040 (FAIL)
- Trigger accuracy after pruning 70% / 80%: 1.000 / 1.000
- Trigger accuracy after fine-tuning attack (5 epochs, 1e-4): 1.000

## Notes

- The `outputs/` folder and checkpoints should be ignored by git (see `.gitignore`).
- If Windows DataLoader multiprocessing causes issues, set `dataset.num_workers: 0` in YAML for stability.

## References

- Y. Adi, C. Baum, M. Cissé, B. Pinkas, J. Keshet. “Turning Your Weakness into a Strength: Watermarking Deep Neural Networks by Backdooring.” USENIX Security, 2018.
- Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh. “Embedding Watermarks into Deep Neural Networks.” ICMR, 2017.

=======
# Neural Network Watermarking (Black-Box) — CIFAR-10 / VGG16-BN

This repository implements a black-box watermarking pipeline for deep neural networks using a backdoor/trigger-set approach inspired by Adi et al. (USENIX Security 2018). Ownership is verified with query-only access by measuring accuracy on a secret trigger set. The project also evaluates robustness against common removal attempts (fine-tuning and pruning).

## Project Layout

```text
nn-watermarking/
  config/                 # experiment configs (YAML)
    cifar10_vgg_clean.yaml
    cifar10_vgg_wm.yaml
  src/
    main.py               # CLI entry point (train / verify / attacks)
    utils/                # seed, device, IO helpers
    data/                 # CIFAR loader, trigger generation, trigger injection
    models/               # VGG16-BN builder
    train/                # training loop + evaluation
    watermark/            # commitments + trigger-set verification
    attacks/              # pruning + fine-tuning attacks
  outputs/                # checkpoints + runs (gitignored)
  requirements.txt
  .gitignore
  README.md
```

## Requirements

- Python 3.10+ recommended (tested on Windows)
- PyTorch + torchvision
- PyYAML, numpy, tqdm, matplotlib, scikit-learn

## Setup

Create and activate a virtual environment, then install requirements.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage (Commands)

Run commands from the project root.

### 1) Train a clean baseline

```powershell
python -m src.main --mode train --cfg config/cifar10_vgg_clean.yaml
```

Expected outputs:

```text
outputs/runs/cifar10_vgg_clean/best.pt
outputs/runs/cifar10_vgg_clean/last.pt
```

### 2) Embed the watermark (resume from clean checkpoint)

```powershell
python -m src.main --mode train --cfg config/cifar10_vgg_wm.yaml
```

Expected outputs:

```text
outputs/runs/cifar10_vgg_wm/best.pt
outputs/runs/cifar10_vgg_wm/commitments.json
```

### 3) Black-box verification (trigger-set accuracy)

Verify the watermarked model (PASS expected):

```powershell
python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt
```

Control experiment: verify the clean model (FAIL expected):

```powershell
python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_clean/best.pt
```

Verification rule:
- PASS if trigger accuracy ≥ 0.95 on N=100 triggers.

## Robustness Evaluation (Attacks)

### Pruning attack (global unstructured L1)

```powershell
python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.7
python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.8
```

### Fine-tuning (washing) attack

```powershell
python -m src.main --mode finetune_attack --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --epochs 5 --lr 1e-4
```

## Watermark Design (What the Code Does)

- Trigger set: synthetic out-of-distribution images (Gaussian noise) paired with randomly chosen target labels.
- Watermark embedding: fine-tuning on mixed batches of CIFAR-10 + triggers with a combined loss:

```text
L = L_main + alpha * L_trigger
```

- Commitment file: SHA-256 commitments are written for each trigger-label pair to support non-trivial ownership claims.

## Configuration (YAML)

Main watermark knobs in `config/cifar10_vgg_wm.yaml`:

```text
watermark.trigger_count
watermark.trigger_type
watermark.mix_k
watermark.alpha
checkpoint.resume   # path to clean checkpoint
```

## Reproduced Results (example run)

From one run (CIFAR-10 / VGG16-BN):
- Watermarked test accuracy: 0.9031
- Trigger accuracy (watermarked): 1.000 (PASS)
- Trigger accuracy (clean control): 0.040 (FAIL)
- Trigger accuracy after pruning 70% / 80%: 1.000 / 1.000
- Trigger accuracy after fine-tuning attack (5 epochs, 1e-4): 1.000

## Notes

- The `outputs/` folder and checkpoints should be ignored by git (see `.gitignore`).
- If Windows DataLoader multiprocessing causes issues, set `dataset.num_workers: 0` in YAML for stability.

## References

- Y. Adi, C. Baum, M. Cissé, B. Pinkas, J. Keshet. “Turning Your Weakness into a Strength: Watermarking Deep Neural Networks by Backdooring.” USENIX Security, 2018.
- Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh. “Embedding Watermarks into Deep Neural Networks.” ICMR, 2017.
