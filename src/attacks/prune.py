import torch
import torch.nn.utils.prune as prune

def global_unstructured_prune(model, amount: float):
    """
    amount: fraction to prune globally (e.g., 0.7)
    """
    parameters_to_prune = []
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d) or isinstance(module, torch.nn.Linear):
            parameters_to_prune.append((module, "weight"))

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    # make pruning permanent (remove reparametrization)
    for (m, name) in parameters_to_prune:
        prune.remove(m, name)
