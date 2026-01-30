import torch
import torch.nn.functional as F


def compute_smooth_exposure(model, users, all_items, tau, device):
    """
    Computes differentiable exposure for each item by averaging
    softmax-normalized scores across all users.
    """
    exposures = torch.zeros(len(all_items), device=device)

    for u in users:
        u = u.unsqueeze(0)
        scores = model(u, all_items)
        probs = F.softmax(scores / tau, dim=0).squeeze(0)
        exposures += probs

    exposures = exposures / len(users)
    return exposures  # shape [n_items]


def compute_group_exposure(exposure_values, item_groups):
    """
    exposure_values: Tensor [n_items]
    item_groups: Tensor [n_items] with group IDs
    returns: group_exposure [num_groups]
    """
    groups = torch.unique(item_groups)
    group_exposure = []

    for g in groups:
        mask = (item_groups == g)
        if mask.sum() > 0:
            group_exposure.append(exposure_values[mask].mean())
        else:
            group_exposure.append(torch.tensor(0.0, device=exposure_values.device))

    group_exposure = torch.stack(group_exposure)

    # normalize to [0, 1]
    max_val = group_exposure.max().clamp(min=1e-8)
    group_exposure = group_exposure / max_val

    return group_exposure


def producer_fairness_loss(group_exposure):
    """
    group_exposure: Tensor [num_groups]
    returns: scalar fairness loss
    """
    num_groups = group_exposure.size(0)
    loss = 0.0

    for i in range(num_groups):
        for j in range(i + 1, num_groups):
            diff = torch.abs(group_exposure[i] - group_exposure[j])
            loss += diff

    return loss

