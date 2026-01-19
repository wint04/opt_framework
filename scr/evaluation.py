import torch
import numpy as np

def evaluate_model(model, train_df, test_df, n_items, device="cpu", k=20):
    model.eval()

    # User → items
    train_user_items = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    test_user_items = test_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    #  item popularity filter (≥ 5 interactions)
    item_popularity = train_df.groupby("item_idx").size()
    valid_items = set(item_popularity[item_popularity >= 5].index.tolist())

    users = list(test_user_items.keys())
    user_tensor = torch.tensor(users, dtype=torch.long, device=device)

    with torch.no_grad():
        user_vecs = model.user_emb(user_tensor)
        all_item_vecs = model.item_emb.weight
        scores = user_vecs @ all_item_vecs.t()

    recalls, ndcgs = [], []

    for i, user in enumerate(users):
        gt_items = test_user_items[user]

        #  skip users with no test data
        if len(gt_items) == 0:
            continue

        seen_items = train_user_items.get(user, set())

        # restrict candidate set
        candidates = list(valid_items - seen_items)

        if len(candidates) < k:
            continue

        user_scores = scores[i, candidates]

        topk_idx = torch.topk(user_scores, k=k).indices.cpu().numpy()
        topk_items = [candidates[j] for j in topk_idx]

        # Recall@k
        hits = len(set(topk_items) & gt_items)
        recalls.append(hits / len(gt_items))

        # NDCG@k
        dcg = 0.0
        for rank, item in enumerate(topk_items):
            if item in gt_items:
                dcg += 1.0 / np.log2(rank + 2)

        idcg = sum(
            1.0 / np.log2(i + 2)
            for i in range(min(len(gt_items), k))
        )

        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(recalls)), float(np.mean(ndcgs))

