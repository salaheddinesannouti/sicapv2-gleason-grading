import torch
from torch import nn

from .train import evaluate


def evaluate_checkpoint(model, test_loader, ckpt_path, device):
    # Restore the weights selected by validation QWK during training.
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Reuse the scoring function with the held-out test loader.
    loss_func = nn.CrossEntropyLoss()
    _, test_acc, test_kappa = evaluate(test_loader, model, loss_func, device)

    return test_acc, test_kappa