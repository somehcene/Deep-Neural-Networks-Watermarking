import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import MultiStepLR
from ..train.trainer import train_loop

def finetune_attack(model, train_loader, val_loader, device, run_dir,
                    lr=1e-4, epochs=10):
    opt = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sch = MultiStepLR(opt, milestones=[max(1, epochs//2)], gamma=0.2)
    return train_loop(model, train_loader, val_loader, opt, sch, device, epochs, run_dir)
