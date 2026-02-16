import os
import torch
from torch import nn
from tqdm import tqdm
from ..utils.io import ensure_dir

def accuracy_from_logits(logits, y):
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item()

def save_ckpt(path, model, optim, epoch, best_metric):
    torch.save({
        "model": model.state_dict(),
        "optim": optim.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric
    }, path)

def load_ckpt(path, model, optim=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optim is not None and "optim" in ckpt:
        optim.load_state_dict(ckpt["optim"])
    return ckpt

def train_loop(
    model, train_loader, val_loader,
    optimizer, scheduler,
    device, epochs,
    run_dir,
    trigger_injector=None,
    alpha=1.0
):
    ensure_dir(run_dir)
    crit = nn.CrossEntropyLoss()

    best_val = -1.0
    best_path = os.path.join(run_dir, "best.pt")
    last_path = os.path.join(run_dir, "last.pt")

    for epoch in range(1, epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            if trigger_injector is None:
                logits = model(x)
                loss = crit(logits, y)
                if torch.isnan(loss):
                    print("NaN detected — stopping training")
                    return

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                pbar.set_postfix(loss=float(loss.item()), acc=accuracy_from_logits(logits, y))
            else:
                # mix triggers into batch
                mixed_x, mixed_y, tx, ty = trigger_injector.mix(x, y, device=device)
                logits = model(mixed_x)

                # split logits
                logits_main = logits[: len(x)]
                logits_trig = logits[len(x):]

                loss_main = crit(logits_main, y)
                loss_trig = crit(logits_trig, ty)
                loss = loss_main + alpha * loss_trig

                loss.backward()
                optimizer.step()

                pbar.set_postfix(
                    loss=float(loss.item()),
                    acc_main=accuracy_from_logits(logits_main, y),
                    acc_trig=accuracy_from_logits(logits_trig, ty),
                )

        if scheduler is not None:
            scheduler.step()

        val_acc = evaluate(model, val_loader, device)
        if val_acc > best_val:
            best_val = val_acc
            save_ckpt(best_path, model, optimizer, epoch, best_val)
        save_ckpt(last_path, model, optimizer, epoch, best_val)

        print(f"[epoch {epoch}] val_acc={val_acc:.4f} best={best_val:.4f}")

    return best_path

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)
