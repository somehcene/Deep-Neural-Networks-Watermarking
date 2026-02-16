import torch
from torch.utils.data import TensorDataset, DataLoader

@torch.no_grad()
def trigger_accuracy(model, trigger_x, trigger_y, device, batch_size=64):
    model.eval()
    ds = TensorDataset(trigger_x, trigger_y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    correct, total = 0, 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)
