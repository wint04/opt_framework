import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

    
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
        self.user_mapping = user_mapping 
        self.item_mapping = item_mapping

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
    
    def get_user_groups_old(self, attribute="userCluster"):
        """
        Returns a dict: user_idx -> group_id
        based on a sensitive attribute in users.csv.
        """

        # Load original users.csv
        users = pd.read_csv(f"{self.path}/users.csv")

        # The dataset reindexed users using user_mapping in load()
        # We need to reconstruct the same mapping here.
        # ---------------------------------------------------------
        # Step 1: Filter users to only those that survived preprocessing
        # ---------------------------------------------------------
        # Keep only users that appear in the final train/val/test splits
        used_user_ids = set(self.train["user_idx"]).union(
                            set(self.val["user_idx"])).union(
                            set(self.test["user_idx"]))

        # users.csv originally had userID starting at 1
        # Convert to zero-based to match reviews before mapping
        users["user_idx"] = users["userID"] - 1

        # Filter to valid users
        users = users[users["user_idx"].isin(used_user_ids)]

        # ---------------------------------------------------------
        # Step 2: Reindex users using the same mapping as in load()
        # ---------------------------------------------------------
        # Build mapping again (same logic as load())
        sorted_ids = sorted(users["user_idx"].unique())
        user_mapping = {u: i for i, u in enumerate(sorted_ids)}

        users["user_idx"] = users["user_idx"].map(user_mapping)

        # ---------------------------------------------------------
        # Step 3: Extract the sensitive attribute
        # ---------------------------------------------------------
        if attribute not in users.columns:
            raise ValueError(f"Attribute '{attribute}' not found in users.csv")

        # Convert categorical attribute to integer group IDs
        users["group_id"] = users[attribute].astype("category").cat.codes

        # ---------------------------------------------------------
        # Step 4: Build final mapping user_idx → group_id
        # ---------------------------------------------------------
        user_groups = dict(zip(users["user_idx"], users["group_id"]))

        return user_groups
    
    def get_user_groups(self, attribute="userCluster"):
        users = pd.read_csv(f"{self.path}/users.csv")

        # Convert to zero-based to match original reviews before mapping
        users["user_idx"] = users["userID"] - 1

        # Keep only users that survived filtering
        users = users[users["user_idx"].isin(self.user_mapping.keys())]

        # Apply EXACT SAME mapping used in load()
        users["user_idx"] = users["user_idx"].map(self.user_mapping)

        # Convert sensitive attribute to group IDs
        users["group_id"] = users[attribute].astype("category").cat.codes

        # Build final mapping
        user_groups = dict(zip(users["user_idx"], users["group_id"]))

        return user_groups
    
    def get_item_groups(self, attribute="itemCluster"):
        """
        Loads item-level sensitive attributes (e.g., producer groups)
        and maps them to the internal item indices used by the model.
        """

        items = pd.read_csv(f"{self.path}/locations.csv")

        # Convert to zero-based to match original reviews before mapping
        items["item_idx"] = items["locationID"] - 1

        # Keep only items that survived filtering
        items = items[items["item_idx"].isin(self.item_mapping.keys())]

        # Apply EXACT SAME mapping used in load()
        items["item_idx"] = items["item_idx"].map(self.item_mapping)

        # Convert sensitive attribute to group IDs
        items["group_id"] = items[attribute].astype("category").cat.codes

        # Build final mapping
        item_groups = dict(zip(items["item_idx"], items["group_id"]))

        return item_groups





