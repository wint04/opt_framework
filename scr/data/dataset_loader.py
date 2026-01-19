import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class TravelDataset_old:
    def __init__(self, path="data/files"):
        self.path = path
        self.load()

    def load(self):
        # Load the three CSV files
        self.users = pd.read_csv(f"{self.path}/users.csv")
        self.locations = pd.read_csv(f"{self.path}/locations.csv")
        self.reviews = pd.read_csv(f"{self.path}/reviews.csv")

        # Convert IDs to zero-indexed IDs for embedding lookup
        self.reviews['user_idx'] = self.reviews['userID'] - 1
        self.reviews['item_idx'] = self.reviews['locationID'] - 1

        self.n_users = self.users['userID'].nunique()
        self.n_items = self.locations['locationID'].nunique()

        # Train/test split per user
        self.train, self.test = self._train_test_split_per_user()

    def _train_test_split_per_user(self):
        train_rows = []
        test_rows = []

        for uid, group in self.reviews.groupby("user_idx"):
            if len(group) < 2:
                continue

            temp_train, temp_test = train_test_split(
                group, test_size=0.2, random_state=42
            )

            train_rows.append(temp_train)
            test_rows.append(temp_test)

        return pd.concat(train_rows), pd.concat(test_rows)

    def get_train_data(self):
        return self.train

    def get_test_data(self):
        return self.test

    def get_counts(self):
        return self.n_users, self.n_items
    
class TravelDataset:
    def __init__(self, path="data/files"):
        self.path = path
        self.load()

    def load(self):
        # Load CSVs
        users = pd.read_csv(f"{self.path}/users.csv")
        locations = pd.read_csv(f"{self.path}/locations.csv")
        reviews = pd.read_csv(f"{self.path}/reviews.csv")

        # Zero-index IDs
        reviews['user_idx'] = reviews['userID'] - 1
        reviews['item_idx'] = reviews['locationID'] - 1

        # ---------- FILTERING (PAPER STEP) ----------
        # Keep users with ≥10 interactions
        user_counts = reviews.groupby('user_idx').size()
        valid_users = user_counts[user_counts >= 10].index
        reviews = reviews[reviews['user_idx'].isin(valid_users)]

        # Keep items with ≥5 interactions
        item_counts = reviews.groupby('item_idx').size()
        valid_items = item_counts[item_counts >= 5].index
        reviews = reviews[reviews['item_idx'].isin(valid_items)]

        # ---------- REINDEX USERS & ITEMS ----------
        user_mapping = {u: i for i, u in enumerate(sorted(reviews['user_idx'].unique()))}
        item_mapping = {i: j for j, i in enumerate(sorted(reviews['item_idx'].unique()))}

        reviews['user_idx'] = reviews['user_idx'].map(user_mapping)
        reviews['item_idx'] = reviews['item_idx'].map(item_mapping)

        self.n_users = len(user_mapping)
        self.n_items = len(item_mapping)

        # ---------- SPLIT PER USER (70/10/20) ----------
        train_rows, val_rows, test_rows = [], [], []

        for uid, group in reviews.groupby("user_idx"):
            group = group.sample(frac=1.0, random_state=42)  # shuffle
            n = len(group)

            n_train = int(0.7 * n)
            n_val = int(0.1 * n)

            train_rows.append(group.iloc[:n_train])
            val_rows.append(group.iloc[n_train:n_train + n_val])
            test_rows.append(group.iloc[n_train + n_val:])

        self.train = pd.concat(train_rows).reset_index(drop=True)
        self.val = pd.concat(val_rows).reset_index(drop=True)
        self.test = pd.concat(test_rows).reset_index(drop=True)

        # Store valid items explicitly (important for BPRDataset)
        self.valid_items = set(self.train['item_idx'].unique())

    def get_train_data(self):
        return self.train

    def get_val_data(self):
        return self.val

    def get_test_data(self):
        return self.test

    def get_counts(self):
        return self.n_users, self.n_items

    def get_valid_items(self):
        return self.valid_items

