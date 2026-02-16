# Neural Network Watermarking (Black-Box) — CIFAR-10 / VGG16-BN

This repository implements a black-box watermarking pipeline for deep neural networks using a backdoor/trigger-set approach inspired by Adi et al. (USENIX Security 2018). The watermark is verified using query-only access: ownership is proven if the model predicts pre-agreed labels on a secret trigger set with high success rate. The project also includes robustness evaluation against watermark “washing” attacks (fine-tuning) and model pruning.

## Repository Structure

- config/
  - YAML configs for clean training and watermark embedding
- src/
  - data/      CIFAR-10 loading, trigger generation, trigger injection into batches
  - models/    VGG16-BN model definition
  - train/     training loop and evaluation
  - watermark/ commitment + verification utilities
  - attacks/   pruning and fine-tuning attacks
  - main.py    CLI entry point
- outputs/
  - training runs and checkpoints (ignored by default via .gitignore)

## Requirements

- Python 3.10+ recommended (tested on Windows)
- PyTorch + torchvision
- PyYAML, numpy, tqdm, matplotlib, scikit-learn

Install:

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

## Quickstart

All commands are run from the project root.

### 1) Train a clean baseline

python -m src.main --mode train --cfg config/cifar10_vgg_clean.yaml

Outputs:
- outputs/runs/cifar10_vgg_clean/best.pt
- outputs/runs/cifar10_vgg_clean/last.pt

### 2) Embed the watermark (resume from clean checkpoint)

python -m src.main --mode train --cfg config/cifar10_vgg_wm.yaml

Outputs:
- outputs/runs/cifar10_vgg_wm/best.pt
- outputs/runs/cifar10_vgg_wm/commitments.json

### 3) Verify watermark (black-box)

Verify the watermarked model:

python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt

Control experiment (clean model should fail):

python -m src.main --mode verify --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_clean/best.pt

Verification rule:
- PASS if trigger accuracy ≥ 0.95 on N=100 triggers.

## Robustness Evaluation

### Pruning attack

python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.7
python -m src.main --mode prune --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --amount 0.8

### Fine-tuning (washing) attack

python -m src.main --mode finetune_attack --cfg config/cifar10_vgg_wm.yaml --ckpt outputs/runs/cifar10_vgg_wm/best.pt --epochs 5 --lr 1e-4

## Notes on the Watermark

- Trigger set: synthetic out-of-distribution images (Gaussian noise) + randomly chosen target labels.
- Watermark embedding: fine-tune on mixed batches of CIFAR-10 + triggers using a combined loss:
  L = L_main + alpha * L_trigger
- Commitment file: the code writes SHA-256 commitments for trigger-label pairs to support non-trivial ownership claims.

## Configuration

Main watermark controls (in config/cifar10_vgg_wm.yaml):
- watermark.trigger_count
- watermark.trigger_type
- watermark.mix_k
- watermark.alpha
- checkpoint.resume (path to clean baseline checkpoint)

## References

- Y. Adi, C. Baum, M. Cissé, B. Pinkas, J. Keshet. “Turning Your Weakness into a Strength: Watermarking Deep Neural Networks by Backdooring.” USENIX Security, 2018.
- Y. Uchida, Y. Nagai, S. Sakazawa, S. Satoh. “Embedding Watermarks into Deep Neural Networks.” ICMR, 2017.
