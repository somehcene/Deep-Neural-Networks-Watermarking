import os
from copy import deepcopy

import torch
from torch.utils.data import DataLoader
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR

from .utils.io import load_yaml, ensure_dir
from .utils.seed import set_seed
from .utils.device import get_device
from .data.cifar import get_cifar10
from .data.triggers import generate_triggers, random_wrong_labels
from .data.datamix import TriggerInjector
from .models.vgg import build_vgg16_bn
from .train.trainer import train_loop, load_ckpt, evaluate
from .watermark.commit import commit_trigger_set
from .watermark.verify import trigger_accuracy
from .attacks.prune import global_unstructured_prune
from .attacks.finetune import finetune_attack


def _as_float(x, name="value"):
    try:
        return float(x)
    except Exception as e:
        raise ValueError(f"Expected {name} to be numeric, got: {x} ({type(x)})") from e


def run_train(cfg_path: str):
    cfg = load_yaml(cfg_path)
    set_seed(int(cfg["seed"]))
    device = get_device(cfg["device"])

    run_dir = os.path.join(cfg["checkpoint"]["dir"], cfg["run_name"])
    ensure_dir(run_dir)

    # Data
    train_ds = get_cifar10(cfg["dataset"]["data_dir"], train=True)
    test_ds = get_cifar10(cfg["dataset"]["data_dir"], train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["dataset"]["num_workers"]),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"]["num_workers"]),
    )

    # Model
    model = build_vgg16_bn(cfg["model"]["num_classes"]).to(device)

    # Resume? (IMPORTANT: load ONLY model weights, NOT optimizer state)
    resume = cfg.get("checkpoint", {}).get("resume", None)
    if resume:
        if not os.path.exists(resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        load_ckpt(resume, model, optim=None, map_location=device)
        print(f"[resume] loaded model weights from: {resume}")

    # Watermark setup
    trigger_injector = None
    alpha = 1.0
    freeze_features = False

    if cfg.get("watermark", {}).get("enabled", False):
        wm = cfg["watermark"]

        # Safe default: freeze features to prevent catastrophic forgetting
        # You can override in YAML with watermark.freeze_features: false
        freeze_features = bool(wm.get("freeze_features", True))
        if freeze_features:
            for p in model.features.parameters():
                p.requires_grad = False
            print("[wm] features frozen (fine-tuning classifier only)")

        trigger_x = generate_triggers(
            int(wm["trigger_count"]),
            wm["trigger_type"],
            seed=int(cfg["seed"]),
        )
        trigger_y = random_wrong_labels(
            int(wm["trigger_count"]),
            int(cfg["model"]["num_classes"]),
            seed=int(cfg["seed"]) + 1,
        )

        # Commitment (writes commitments.json)
        commit_trigger_set(trigger_x, trigger_y, wm["commit_out"])

        trigger_injector = TriggerInjector(trigger_x, trigger_y, k=int(wm["mix_k"]))
        alpha = _as_float(wm["alpha"], "watermark.alpha")

    # Optimizer (create AFTER freezing so it only sees trainable params)
    lr = _as_float(cfg["optim"]["lr"], "optim.lr")
    momentum = _as_float(cfg["optim"]["momentum"], "optim.momentum")
    weight_decay = _as_float(cfg["optim"]["weight_decay"], "optim.weight_decay")

    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        raise RuntimeError("No trainable parameters found. Did you freeze everything?")

    opt = SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    sch = None
    if cfg["train"].get("scheduler", None) == "multistep":
        milestones = [int(m) for m in cfg["train"]["milestones"]]
        gamma = _as_float(cfg["train"]["gamma"], "train.gamma")
        sch = MultiStepLR(opt, milestones=milestones, gamma=gamma)

    # Train
    best_path = train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        optimizer=opt,
        scheduler=sch,
        device=device,
        epochs=int(cfg["train"]["epochs"]),
        run_dir=run_dir,
        trigger_injector=trigger_injector,
        alpha=alpha,
    )

    # Quick trigger eval
    if cfg.get("watermark", {}).get("enabled", False):
        wm = cfg["watermark"]
        trigger_x = generate_triggers(
            int(wm["trigger_count"]),
            wm["trigger_type"],
            seed=int(cfg["seed"]),
        )
        trigger_y = random_wrong_labels(
            int(wm["trigger_count"]),
            int(cfg["model"]["num_classes"]),
            seed=int(cfg["seed"]) + 1,
        )
        acc = trigger_accuracy(model, trigger_x, trigger_y, device)
        test_acc = evaluate(model, test_loader, device)
        print(f"[wm] test_acc={test_acc:.4f} trigger_acc={acc:.3f}")

    print("Best checkpoint:", best_path)


def run_verify(cfg_path: str, ckpt_path: str):
    cfg = load_yaml(cfg_path)
    device = get_device(cfg["device"])

    model = build_vgg16_bn(cfg["model"]["num_classes"]).to(device)
    load_ckpt(ckpt_path, model, optim=None, map_location=device)

    wm = cfg["watermark"]
    trigger_x = generate_triggers(int(wm["trigger_count"]), wm["trigger_type"], seed=int(cfg["seed"]))
    trigger_y = random_wrong_labels(int(wm["trigger_count"]), int(cfg["model"]["num_classes"]), seed=int(cfg["seed"]) + 1)

    acc = trigger_accuracy(model, trigger_x, trigger_y, device)
    print(f"[VERIFY] Trigger accuracy = {acc:.3f}")
    print("[VERIFY] PASS" if acc >= 0.95 else "[VERIFY] FAIL")


def run_prune(cfg_path: str, ckpt_path: str, amount: float):
    cfg = load_yaml(cfg_path)
    device = get_device(cfg["device"])

    model = build_vgg16_bn(cfg["model"]["num_classes"]).to(device)
    load_ckpt(ckpt_path, model, optim=None, map_location=device)

    global_unstructured_prune(model, amount=amount)
    print(f"Pruned {amount*100:.1f}% weights.")

    wm = cfg["watermark"]
    trigger_x = generate_triggers(int(wm["trigger_count"]), wm["trigger_type"], seed=int(cfg["seed"]))
    trigger_y = random_wrong_labels(int(wm["trigger_count"]), int(cfg["model"]["num_classes"]), seed=int(cfg["seed"]) + 1)

    acc = trigger_accuracy(model, trigger_x, trigger_y, device)
    print(f"[PRUNE VERIFY] Trigger accuracy = {acc:.3f}")


def run_finetune_attack(cfg_path: str, ckpt_path: str, epochs=10, lr=1e-4):
    cfg = load_yaml(cfg_path)
    device = get_device(cfg["device"])

    train_ds = get_cifar10(cfg["dataset"]["data_dir"], train=True)
    test_ds = get_cifar10(cfg["dataset"]["data_dir"], train=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["dataset"]["num_workers"]),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["dataset"]["num_workers"]),
    )

    model = build_vgg16_bn(cfg["model"]["num_classes"]).to(device)
    load_ckpt(ckpt_path, model, optim=None, map_location=device)

    out_dir = os.path.join(cfg["checkpoint"]["dir"], cfg["run_name"] + "_ftattack")
    finetune_attack(model, train_loader, test_loader, device, out_dir, lr=lr, epochs=epochs)

    wm = cfg["watermark"]
    trigger_x = generate_triggers(int(wm["trigger_count"]), wm["trigger_type"], seed=int(cfg["seed"]))
    trigger_y = random_wrong_labels(int(wm["trigger_count"]), int(cfg["model"]["num_classes"]), seed=int(cfg["seed"]) + 1)

    acc = trigger_accuracy(model, trigger_x, trigger_y, device)
    print(f"[FT ATTACK VERIFY] Trigger accuracy = {acc:.3f}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "verify", "prune", "finetune_attack"], required=True)
    p.add_argument("--cfg", required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--amount", type=float, default=0.7)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    args = p.parse_args()

    if args.mode == "train":
        run_train(args.cfg)
    elif args.mode == "verify":
        run_verify(args.cfg, args.ckpt)
    elif args.mode == "prune":
        run_prune(args.cfg, args.ckpt, args.amount)
    elif args.mode == "finetune_attack":
        run_finetune_attack(args.cfg, args.ckpt, epochs=args.epochs, lr=args.lr)
