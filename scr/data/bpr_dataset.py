import torch
from torch.utils.data import Dataset
import numpy as np
import random

    
class BPRDataset_old(Dataset):
    def __init__(self, train_df, n_items, n_negatives=5):
        self.train_df = train_df.reset_index(drop=True)
        self.n_items = n_items
        self.n_negatives = n_negatives

        self.user_pos_items = (
            train_df.groupby('user_idx')['item_idx']
                    .apply(set)
                    .to_dict()
        )

    def __len__(self):
        return len(self.train_df)

    def old_getitem__(self, idx):
        row = self.train_df.iloc[idx]
        user = int(row.user_idx)
        pos = int(row.item_idx)

        negs = []
        for _ in range(self.n_negatives):
            while True:
                neg = np.random.randint(0, self.n_items)
                if neg not in self.user_pos_items[user]:
                    negs.append(neg)
                    break

        users = torch.tensor([user] * self.n_negatives, dtype=torch.long)
        pos_items = torch.tensor([pos] * self.n_negatives, dtype=torch.long)
        neg_items = torch.tensor(negs, dtype=torch.long)

        return users, pos_items, neg_items
    
    def __getitem__(self, idx):
        row = self.train_df.iloc[idx]
        user = int(row.user_idx)
        pos = int(row.item_idx)

        while True:
            neg = np.random.randint(0, self.n_items)
            if neg not in self.user_pos_items[user]:
                break

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(neg, dtype=torch.long),
        )
    
class BPRDataset(Dataset):
    def __init__(self, train_df, valid_items):
        self.train_df = train_df.reset_index(drop=True)
        self.valid_items = list(valid_items)

        self.user_pos_items = (
            train_df.groupby('user_idx')['item_idx']
            .apply(set)
            .to_dict()
        )

    def __len__(self):
        return len(self.train_df)

    def __getitem__(self, idx):
        row = self.train_df.iloc[idx]
        user = int(row.user_idx)
        pos = int(row.item_idx)

        while True:
            neg = random.choice(self.valid_items)
            if neg not in self.user_pos_items[user]:
                break

        return user, pos, neg



