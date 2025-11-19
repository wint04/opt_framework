# fourth loss (eco-score)
import torch

def item_score_loss(item_scores=None, item_embeddings=None):
    # Option A: learnable item_scores tensor (n_items,)
    if item_scores is not None:
        return item_scores.mean()
    # Option B: embedding-norm penalty
    if item_embeddings is not None:
        return (item_embeddings.norm(dim=1) ** 2).mean()
    raise ValueError("Provide item_scores or item_embeddings")
