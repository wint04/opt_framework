import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class TravelDataset:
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
