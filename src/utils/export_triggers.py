import os
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from src.utils.io import load_yaml, ensure_dir
from src.data.triggers import generate_triggers, random_wrong_labels


def save_grid_png(x: torch.Tensor, y: torch.Tensor, out_png: str, n: int = 36):
    """
    x: [N, 3, 32, 32] in [0,1] (your generator already produces displayable tensors)
    y: [N]
    """
    n = min(n, x.shape[0])
    cols = int(n**0.5)
    rows = (n + cols - 1) // cols

    fig = plt.figure(figsize=(cols * 2.0, rows * 2.0))
    for i in range(n):
        ax = plt.subplot(rows, cols, i + 1)
        img = x[i].permute(1, 2, 0).cpu().numpy()
        ax.imshow(img)
        ax.set_title(str(int(y[i])), fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main(cfg_path: str):
    cfg = load_yaml(cfg_path)
    wm = cfg["watermark"]

    out_dir = Path("outputs") / "triggers" / cfg["run_name"]
    ensure_dir(str(out_dir))

    # regenerate deterministically
    trigger_x = generate_triggers(
        wm["trigger_count"],
        wm["trigger_type"],     # "gaussian"
        seed=cfg["seed"]
    )
    trigger_y = random_wrong_labels(
        wm["trigger_count"],
        cfg["model"]["num_classes"],
        seed=cfg["seed"] + 1
    )

    # Save tensors
    out_pt = out_dir / "trigger_set.pt"
    torch.save({"x": trigger_x.cpu(), "y": trigger_y.cpu(), "cfg": cfg}, out_pt)

    # Save a visualization
    out_png = out_dir / "trigger_grid.png"
    save_grid_png(trigger_x, trigger_y, str(out_png), n=min(36, wm["trigger_count"]))

    print("Saved:")
    print(" -", out_pt)
    print(" -", out_png)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cfg", required=True, help="Path to YAML config (watermark config recommended)")
    args = p.parse_args()
    main(args.cfg)
