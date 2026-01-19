import torch
from torch.utils.data import Dataset
import numpy as np
import random

    
class BPRDataset_veryold(Dataset):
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

class BPRDataset_other(Dataset):
    def __init__(self, train_df, valid_items, n_negatives=1):
        """
        Args:
            train_df: DataFrame with columns ['user_idx', 'item_idx', 'rating']
            valid_items: list or set of item indices to consider as candidates (filtered by popularity)
            n_negatives: number of negatives per positive to sample
        """
        self.train_df = train_df.reset_index(drop=True)
        self.valid_items = np.array(list(valid_items))  # use np array for sampling
        self.n_negatives = n_negatives

        # Map each user to the items they have interacted with
        self.user_pos_items = (
            train_df.groupby('user_idx')['item_idx']
            .apply(set)
            .to_dict()
        )

        # Compute item popularity distribution for negative sampling
        item_counts = train_df['item_idx'].value_counts().reindex(range(max(self.valid_items)+1), fill_value=0).values
        # Restrict counts to valid_items only
        valid_mask = np.zeros_like(item_counts, dtype=bool)
        valid_mask[self.valid_items] = True
        self.popularity_prob = np.zeros_like(item_counts, dtype=float)
        self.popularity_prob[valid_mask] = item_counts[valid_mask]
        self.popularity_prob /= self.popularity_prob.sum()

    def __len__(self):
        return len(self.train_df)

    def __getitem__(self, idx):
        row = self.train_df.iloc[idx]
        user = int(row.user_idx)
        pos = int(row.item_idx)

        negs = []
        for _ in range(self.n_negatives):
            while True:
                # Sample negative according to popularity distribution
                neg = np.random.choice(np.arange(len(self.popularity_prob)), p=self.popularity_prob)
                if neg not in self.user_pos_items[user]:
                    negs.append(neg)
                    break

        # Expand user/pos for multiple negatives
        users = torch.tensor([user] * self.n_negatives, dtype=torch.long)
        pos_items = torch.tensor([pos] * self.n_negatives, dtype=torch.long)
        neg_items = torch.tensor(negs, dtype=torch.long)

        return users, pos_items, neg_items




