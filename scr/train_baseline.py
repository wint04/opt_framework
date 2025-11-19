import torch
from models.matrix_fact import MF
from losses.bpr import bpr_loss
from evaluation import recall_at_k, ndcg_at_k
from torch.utils.data import DataLoader
from tqdm import tqdm

# example dataset (replace later with MovieLens or travel data)
# class ExampleDataset(torch.utils.data.Dataset):
#     def __init__(self, n_users, n_items, n_interactions):
#         import numpy as np
#         self.user = torch.randint(0, n_users, (n_interactions,))
#         self.item = torch.randint(0, n_items, (n_interactions,))
#         self.n_users = n_users
#         self.n_items = n_items
#     def __len__(self): return len(self.user)
#     def __getitem__(self, idx):
#         u = self.user[idx]
#         pos = self.item[idx]
#         neg = torch.randint(0, self.n_items, (1,)).item()
#         return u, pos, neg

# n_users, n_items = 500, 1000
# train_ds = ExampleDataset(n_users, n_items, 5000)
# train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

# device = 'cuda' if torch.cuda.is_available() else 'cpu'
# model = MF(n_users, n_items, dim=64).to(device)
# opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# for epoch in range(10):
#     total_loss = 0
#     for user, pos, neg in tqdm(train_loader):
#         user, pos, neg = user.to(device), pos.to(device), neg.to(device)
#         opt.zero_grad()
#         pos_scores = model(user, pos)
#         neg_scores = model(user, neg)
#         loss = bpr_loss(pos_scores, neg_scores)
#         loss.backward()
#         opt.step()
#         total_loss += loss.item()
#     print(f"Epoch {epoch+1}, avg loss = {total_loss/len(train_loader):.4f}")

# # evaluation (toy)
# users = torch.arange(0, 10).to(device)
# scores = model.user_emb(users) @ model.item_emb.weight.T
# recall = recall_at_k(scores, train_ds.item, k=10)
# print("Example Recall@10:", recall)


#import torch
#from torch.utils.data import DataLoader
from data.dataset_loader import TravelDataset
from data.bpr_dataset import BPRDataset
#from mf_model import MF
#from evaluate import recall_at_k, ndcg_at_k
import os
import pandas as pd

# Append to / create results table
def save_run_result(run_number, epoch, loss, recall, ndcg, path="data/output/results.csv"):
    run_id = f"{run_number}.{epoch}"

    new_row = {
        "run_id": run_id,
        "run_number": run_number,
        "epoch": epoch,
        "loss": loss,
        "recall10": recall,
        "ndcg10": ndcg
    }

    # File exists → append
    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        # Create fresh table
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

# Read last run number from table
def get_next_run_number(path="data/output/results.csv"):
    if not os.path.isfile(path):
        return 1

    df = pd.read_csv(path)
    if len(df) == 0:
        return 1

    return int(df["run_number"].max()) + 1


def evaluate_model(model, test_df, n_items, device="cpu"):
    model.eval()
    
    users = torch.tensor(test_df['user_idx'].values, dtype=torch.long).to(device)
    true_items = torch.tensor(test_df['item_idx'].values, dtype=torch.long).to(device)

    with torch.no_grad():
        user_vecs = model.user_emb(users)           # (n_users_test, dim)
        all_items = model.item_emb.weight           # (n_items, dim)
        scores = user_vecs @ all_items.t()          # (n_users_test, n_items)

    rec = recall_at_k(scores, true_items, k=10)
    ndcg = ndcg_at_k(scores, true_items, k=10)
    return rec, ndcg


def baseline():
    # -------- LOAD DATA --------
    data = TravelDataset()
    train_df = data.get_train_data()
    test_df = data.get_test_data()
    n_users, n_items = data.get_counts()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------- DATASET & MODEL --------
    dataset = BPRDataset(train_df, n_items)
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    model = MF(n_users, n_items, dim=64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # --- RUN NUMBER ---
    run_number = get_next_run_number()
    print(f"Starting RUN {run_number}")

    # --- EARLY STOPPING SETTINGS ---
    patience = 5
    best_ndcg = -1
    epochs_no_improve = 0
    max_epochs = 50

    # --- TRAINING ---
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0

        for user, pos, neg in loader:
            user = user.to(device)
            pos = pos.to(device)
            neg = neg.to(device)

            opt.zero_grad()
            pos_scores = model(user, pos)
            neg_scores = model(user, neg)

            loss = bpr_loss(pos_scores, neg_scores)
            loss.backward()
            opt.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        # --- EVALUATE ---
        recall, ndcg = evaluate_model(model, test_df, n_items, device)

        # Save to table
        save_run_result(run_number, epoch, avg_loss, recall, ndcg)

        print(f"Epoch {epoch:02d} | Loss={avg_loss:.4f} | Recall@10={recall:.4f} | NDCG@10={ndcg:.4f}")

        # --- EARLY STOPPING ---
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    # --- PRINT FINAL RESULT ---
    print("\n======= FINAL RESULTS =======")
    print(f"Best NDCG@10:   {best_ndcg:.4f}")
    print(f"Best Recall@10: {recall:.4f}")
    print(f"Run number:     {run_number}")


if __name__ == "__main__":
    baseline()
