import torch 
import torch.nn.functional as F
from losses.smooth_rank import smooth_rank


def smooth_ndcg(model, users, train_df, n_items, device, k=20, tau=0.1):
    """
    Computes differentiable NDCG@K for each user in the batch.
    Uses ALL items (Option A) to avoid dimension mismatch.
    """

    batch_size = users.size(0)

    # ---------------------------------------------------------
    # 1. Compute scores for ALL items
    # ---------------------------------------------------------
    all_items = torch.arange(n_items, device=device).unsqueeze(0).repeat(batch_size, 1)
    scores = model(users.unsqueeze(1).repeat(1, n_items), all_items)  # [B, n_items]

    # ---------------------------------------------------------
    # 2. Smooth ranks
    # ---------------------------------------------------------
    smooth_r = smooth_rank(scores, tau=tau)  # [B, n_items]

    # ---------------------------------------------------------
    # 3. Build relevance matrix (binary)
    # ---------------------------------------------------------
    rel = torch.zeros((batch_size, n_items), device=device)

    # Fill relevance for each user
    for idx, u in enumerate(users.cpu().numpy()):
        interacted = train_df[train_df["user_idx"] == u]["item_idx"].values
        rel[idx, interacted] = 1.0

    # ---------------------------------------------------------
    # 4. Compute DCG using smooth ranks
    # ---------------------------------------------------------
    denom = torch.log2(1.0 + smooth_r + 1e-9)  # [B, n_items]

    print("scores:", scores.shape) 
    print("smooth_r:", smooth_r.shape) 
    print("rel:", rel.shape) 
    print("denom:", denom.shape)
    
    dcg = (rel / denom).topk(k, dim=1).values.sum(dim=1)  # [B]

    # ---------------------------------------------------------
    # 5. Compute ideal DCG (IDCG)
    # ---------------------------------------------------------
    ideal_rel = torch.sort(rel, dim=1, descending=True).values
    ideal_denom = torch.log2(1.0 + torch.arange(1, n_items + 1, device=device))
    idcg = (ideal_rel / ideal_denom).topk(k, dim=1).values.sum(dim=1) + 1e-9

    # ---------------------------------------------------------
    # 6. NDCG
    # ---------------------------------------------------------
    ndcg = dcg / idcg
    return ndcg

