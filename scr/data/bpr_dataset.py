import torch
from torch.utils.data import Dataset
import numpy as np

class BPRDataset(Dataset):
    def __init__(self, train_df, n_items):
        self.train_df = train_df.reset_index(drop=True)
        self.n_items = n_items

        # build fast lookup of items each user interacted with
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

        # Sample negative item
        while True:
            neg = np.random.randint(0, self.n_items)
            if neg not in self.user_pos_items[user]:
                break

        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(pos, dtype=torch.long),
            torch.tensor(neg, dtype=torch.long),
        )
