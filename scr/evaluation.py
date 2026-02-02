# import torch
# import numpy as np

# def evaluate_model(model, train_df, test_df, n_items, device="cpu", k=20):
#     model.eval()

#     # User → items
#     train_user_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
#     test_user_items = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

#     #  item popularity filter (≥ 5 interactions)
#     item_popularity = train_df.groupby("item_idx").size()
#     valid_items = set(item_popularity[item_popularity >= 5].index.tolist())

#     users = list(test_user_items.keys())
#     user_tensor = torch.tensor(users, dtype=torch.long, device=device)

#     with torch.no_grad():
#         user_vecs = model.user_emb(user_tensor)
#         all_item_vecs = model.item_emb.weight
#         scores = user_vecs @ all_item_vecs.t()

#     recalls, ndcgs = [], []

#     for i, user in enumerate(users):
#         gt_items = test_user_items[user]

#         #  skip users with no test data
#         if len(gt_items) == 0:
#             continue

#         seen_items = train_user_items.get(user, set())

#         # restrict candidate set
#         candidates = list(valid_items - seen_items)

#         if len(candidates) < k:
#             continue

#         user_scores = scores[i, candidates]

#         topk_idx = torch.topk(user_scores, k=k).indices.cpu().numpy()
#         topk_items = [candidates[j] for j in topk_idx]

#         # Recall@k
#         hits = len(set(topk_items) & gt_items)
#         recalls.append(hits / len(gt_items))

#         # NDCG@k
#         dcg = 0.0
#         for rank, item in enumerate(topk_items):
#             if item in gt_items:
#                 dcg += 1.0 / np.log2(rank + 2)

#         idcg = sum(
#             1.0 / np.log2(i + 2)
#             for i in range(min(len(gt_items), k))
#         )

#         ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

#     #return float(np.mean(recalls)), float(np.mean(ndcgs))
#     return round(float(np.mean(recalls)), 3), round(float(np.mean(ndcgs)), 3)

import torch
import numpy as np
from collections import defaultdict


def compute_recall_at_k(topk_items, gt_items):
    hits = len(set(topk_items) & gt_items)
    return hits / len(gt_items) if len(gt_items) > 0 else 0.0


def compute_ndcg_at_k(topk_items, gt_items):
    dcg = 0.0
    for rank, item in enumerate(topk_items):
        if item in gt_items:
            dcg += 1.0 / np.log2(rank + 2)

    idcg = sum(
        1.0 / np.log2(i + 2)
        for i in range(min(len(gt_items), len(topk_items)))
    )

    return dcg / idcg if idcg > 0 else 0.0


def compute_consumer_fairness_gap(user_ndcgs, user_groups):
    """
    user_ndcgs: dict user_id -> ndcg
    user_groups: dict user_id -> group_id
    """
    group_scores = defaultdict(list)

    for user, ndcg in user_ndcgs.items():
        g = user_groups[user]
        group_scores[g].append(ndcg)

    # Compute average satisfaction per group
    group_means = {
        g: np.mean(scores) if len(scores) > 0 else 0.0
        for g, scores in group_scores.items()
    }

    # Fairness gap = max difference between any two groups
    group_values = list(group_means.values())
    if len(group_values) <= 1:
        return 0.0

    fairness_gap = max(group_values) - min(group_values)
    return float(fairness_gap)


def compute_producer_fairness_gap(item_exposures, item_groups):
    """
    item_exposures: dict item_id -> exposure_value
    item_groups: dict item_id -> group_id
    """
    group_scores = defaultdict(list)

    # Assign each item's exposure to its group
    for item, exposure in item_exposures.items():
        g = item_groups[item]
        group_scores[g].append(exposure)

    # Compute average exposure per group
    group_means = {
        g: np.mean(scores) if len(scores) > 0 else 0.0
        for g, scores in group_scores.items()
    }

    # Fairness gap = max difference between any two groups
    group_values = list(group_means.values())
    if len(group_values) <= 1:
        return 0.0

    fairness_gap = max(group_values) - min(group_values)
    return float(fairness_gap)


    

def evaluate_model(model, train_df, test_df, n_items, user_groups, item_groups,
                   device="cpu", k=20):

    model.eval()

    # User → items
    train_user_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    test_user_items = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    # item popularity filter (≥ 5 interactions)
    item_popularity = train_df.groupby("item_idx").size()
    valid_items = set(item_popularity[item_popularity >= 5].index.tolist())

    users = list(test_user_items.keys())
    user_tensor = torch.tensor(users, dtype=torch.long, device=device)

    # Precompute scores
    with torch.no_grad():
        user_vecs = model.user_emb(user_tensor)
        all_item_vecs = model.item_emb.weight
        scores = user_vecs @ all_item_vecs.t()

    recalls, ndcgs = [], []
    user_ndcg_dict = {}  # needed for consumer fairness

    # ---- Ranking metrics ----
    for i, user in enumerate(users):
        gt_items = test_user_items[user]

        if len(gt_items) == 0:
            continue
        seen_items = train_user_items.get(user, set())
        candidates = list(valid_items - seen_items)
        if len(candidates) < k:
            continue

        user_scores = scores[i, candidates]
        topk_idx = torch.topk(user_scores, k=k).indices.cpu().numpy()
        topk_items = [candidates[j] for j in topk_idx]

        # Compute metrics
        recall = compute_recall_at_k(topk_items, gt_items)
        ndcg = compute_ndcg_at_k(topk_items, gt_items)

        recalls.append(recall)
        ndcgs.append(ndcg)
        user_ndcg_dict[user] = ndcg

    # ---- Consumer Fairness Metric ----
    fairness_gap_user = compute_consumer_fairness_gap(user_ndcg_dict, user_groups)

    # ---- Producer Fairness Metric ----
    with torch.no_grad():
        exposure = torch.zeros(n_items, device=device)

        for i, user in enumerate(users):
            user_scores = scores[i]  # [n_items]

            # ranks: highest score → rank 1
            sorted_idx = torch.argsort(user_scores, descending=True)
            ranks = torch.zeros_like(sorted_idx)
            ranks[sorted_idx] = torch.arange(1, n_items + 1, device=device)

            # DCG exposure
            dcg = 1.0 / torch.log2(1.0 + ranks.float())
            exposure += dcg

        exposure /= len(users)

    # Convert exposure tensor → dict
    item_exposures = {i: float(exposure[i].item()) for i in range(n_items)}

    # Compute normalized group exposure (paper definition)
    group_scores = defaultdict(list)
    for item, exp in item_exposures.items():
        g = item_groups[item]
        group_scores[g].append(exp)

    group_means = {g: np.mean(vals) for g, vals in group_scores.items()}
    fairness_gap_prod = max(group_means.values()) - min(group_means.values())

    return (
        round(float(np.mean(recalls)), 3),
        round(float(np.mean(ndcgs)), 3),
        round(fairness_gap_user, 3),
        round(fairness_gap_prod, 3)
    )



