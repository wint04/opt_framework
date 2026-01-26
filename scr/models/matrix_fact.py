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
    
# class MF(nn.Module):
#     def __init__(self, n_users, n_items, dim=50):
#         super().__init__()
#         self.user_emb = nn.Embedding(n_users, dim)
#         self.item_emb = nn.Embedding(n_items, dim)

#         nn.init.xavier_uniform_(self.user_emb.weight)
#         nn.init.xavier_uniform_(self.item_emb.weight)

#     def forward(self, users, items):
#         return (self.user_emb(users) * self.item_emb(items)).sum(dim=1) 

class MF(nn.Module):
    def __init__(self, n_users, n_items, dim=50):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, users, items):
        """
        Handles BOTH:
        - BPR mode: users=[B], items=[B]
        - Full ranking mode: users=[B, n_items], items=[B, n_items]
        """

        user_vecs = self.user_emb(users)   # shape: [B, dim] or [B, n_items, dim]
        item_vecs = self.item_emb(items)   # shape: [B, dim] or [B, n_items, dim]

        # Case 1: BPR training (2D tensors)
        if user_vecs.dim() == 2:
            return (user_vecs * item_vecs).sum(dim=1)

        # Case 2: Full ranking (3D tensors)
        return (user_vecs * item_vecs).sum(dim=2)


