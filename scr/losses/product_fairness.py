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

def compute_position_exposure(model, users, all_items, smooth_rank, tau, device):
    n_items = len(all_items)
    exposure = torch.zeros(n_items, device=device)

    for u in users:
        u = u.unsqueeze(0)

        # scores: [n_items]
        scores = model(u, all_items).squeeze(0)

        # FIX: reshape to [1, n_items] for SmoothRank
        scores = scores.unsqueeze(0)

        # Differentiable soft ranks
        soft_ranks = smooth_rank.smooth_rank(scores, tau).squeeze(0)

        # DCG exposure
        dcg = 1.0 / torch.log2(1.0 + soft_ranks)

        exposure += dcg

    exposure /= len(users)
    return exposure



def compute_group_exposure(exposure_values, item_groups):
    """
    exposure_values: Tensor [n_items]
    item_groups: Tensor [n_items] with group IDs
    returns: Tensor [num_groups] with normalized exposure per group
    """
    groups = torch.unique(item_groups)
    group_exposure = []

    for g in groups:
        mask = (item_groups == g)
        if mask.sum() > 0:
            # Paper definition: mean exposure per group
            group_exposure.append(exposure_values[mask].mean())
        else:
            group_exposure.append(torch.tensor(0.0, device=exposure_values.device))

    return torch.stack(group_exposure)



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


