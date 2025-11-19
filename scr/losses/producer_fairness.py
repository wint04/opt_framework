import torch

def producer_exposure_loss(scores, item_group_ids, gains, k=10, tau=1.0, patience=1.0):
    # scores: (batch, n_items)
    # item_group_ids: (n_items,) mapping item->group
    # gains: (batch, n_items) ground-truth relevance to compute target exposure
    exposure_per_user = expected_exposure_from_scores(scores, k=k, tau=tau)  # B x n
    # Aggregate across batch -> total exposure per item
    total_exposure = exposure_per_user.sum(dim=0)  # n_items
    # target exposure proportional to sum of gains (relevance) per item (or group)
    item_relevance = gains.sum(dim=0)  # n_items
    # compute expected target exposure: proportional
    target = item_relevance / (item_relevance.sum().clamp_min(1e-8)) * total_exposure.sum()
    # group-level: sum exposures per group then compute squared error between actual and target per group
    # We'll compute per-group loss:
    groups = torch.unique(item_group_ids)
    loss = 0.0
    for g in groups:
        mask = (item_group_ids == g)
        actual_g = total_exposure[mask].sum()
        target_g = target[mask].sum()
        loss = loss + (actual_g - target_g)**2
    loss = loss / groups.numel()
    return loss
