import torch
import numpy as np

def recall_at_k(pred_scores, ground_truth_items, k=10):
    # pred_scores: (n_users, n_items)
    # ground_truth_items: list or tensor of true items for each user
    topk = torch.topk(pred_scores, k=k, dim=1).indices
    hits = (topk == ground_truth_items.unsqueeze(1)).any(dim=1).float()
    return hits.mean().item()

# def ndcg_at_k(pred_scores, ground_truth_items, k=10):
#     topk = torch.topk(pred_scores, k=k, dim=1).indices
#     denom = torch.log2(torch.arange(2, k + 2, device=pred_scores.device).float())
#     ndcgs = []
#     for i, true_item in enumerate(ground_truth_items):
#         idx = (topk[i] == true_item).nonzero(as_tuple=True)[0]
#         if len(idx) > 0:
#             rank = idx[0].item() + 1
#             ndcgs.append(1.0 / torch.log2(torch.tensor(rank + 1.0)))
#         else:
#             ndcgs.append(torch.tensor(0.0))
#     return torch.stack(ndcgs).mean().item()


def ndcg_at_k(scores, true_items, k=10):
    topk = torch.topk(scores, k=k, dim=1).indices
    ndcgs = []

    for i, ti in enumerate(true_items):
        ranks = (topk[i] == ti).nonzero(as_tuple=True)[0]
        if len(ranks) > 0:
            rank = ranks[0].item() + 1
            ndcgs.append(1 / np.log2(rank + 1))
        else:
            ndcgs.append(0)

    return float(np.mean(ndcgs))

