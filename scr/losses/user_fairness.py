import torch

def compute_group_satisfaction(ndcg_values, user_groups):
    """
    ndcg_values: Tensor [batch_size]
    user_groups: Tensor [batch_size] with group IDs (0..G-1)
    returns: group_satisfaction [num_groups]
    """
    groups = torch.unique(user_groups)
    group_satisfaction = []

    for g in groups:
        mask = (user_groups == g)
        if mask.sum() > 0:
            group_satisfaction.append(ndcg_values[mask].mean())
        else:
            group_satisfaction.append(torch.tensor(0.0, device=ndcg_values.device))

    group_satisfaction = torch.stack(group_satisfaction)

    # normalize to [0, 1] to avoid tiny early values
    max_val = group_satisfaction.max().clamp(min=1e-8)
    group_satisfaction = group_satisfaction / max_val

    return group_satisfaction


# def consumer_fairness_loss(group_satisfaction):
#     """
#     group_satisfaction: Tensor [num_groups]
#     returns: scalar fairness loss
#     """
#     num_groups = group_satisfaction.size(0)
#     loss = 0.0

#     # pairwise squared differences
#     for i in range(num_groups):
#         for j in range(i + 1, num_groups):
#             loss += (group_satisfaction[i] - group_satisfaction[j]) ** 2

#     return loss


def consumer_fairness_loss(group_satisfaction, margin=0.0):
    num_groups = group_satisfaction.size(0)
    loss = 0.0
    for i in range(num_groups):
        for j in range(i + 1, num_groups):
            diff = torch.abs(group_satisfaction[i] - group_satisfaction[j])
            #loss += torch.relu(diff - margin)
            loss += diff
    return loss



