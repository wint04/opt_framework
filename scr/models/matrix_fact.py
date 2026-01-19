# matrix-factorization backbone
import torch
import torch.nn as nn

class MF_old(nn.Module):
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
        u = self.user_emb(user_ids)         # (B, d)
        return u @ self.item_emb.weight.T   # (B, n_items)
    
class MF(nn.Module):
    def __init__(self, n_users, n_items, dim=50):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, users, items):
        return (self.user_emb(users) * self.item_emb(items)).sum(dim=1)

