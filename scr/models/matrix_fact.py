# matrix-factorization backbone
import torch
import torch.nn as nn

class MF(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, 0, 0.01)
        nn.init.normal_(self.item_emb.weight, 0, 0.01)

    def forward(self, user_ids, item_ids):
        u = self.user_emb(user_ids)         # (B, d)
        i = self.item_emb(item_ids)         # (B, d)
        return (u * i).sum(dim=-1)          # (B,) dot product

    def all_scores(self, user_ids):
        # return scores for all items for each user (u @ item_emb.T)
        u = self.user_emb(user_ids)         # (B, d)
        return u @ self.item_emb.weight.T   # (B, n_items)
