import torch
import logging
import os
import pandas as pd
import yaml

def params_to_vector(params):
    vecs = []
    for p in params:
        vecs.append(p.grad.detach().view(-1) if p.grad is not None else p.new_zeros(p.numel()))
    return torch.cat(vecs)

def zero_grads(params):
    for p in params:
        if p.grad is not None:
            p.grad.detach_()
            p.grad.zero_()

def get_logger():
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    fh = logging.FileHandler('data/output/logbook.log')
    fh.setLevel(logging.DEBUG)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    fh.setFormatter(formatter)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger

def save_epoch_result(run_number, epoch, loss, recall, ndcg, fairness_gap_user, fairness_gap_prod, path="data/output/results.csv"):
    run_id = f"{run_number}.{epoch}"

    new_row = {
        "run_id": run_id,
        "run_number": run_number,
        "epoch": epoch,
        "loss": loss,
        "recall20": recall,
        "ndcg20": ndcg,
        "fairness_gap_user": fairness_gap_user,
        "fairness_gap_prod": fairness_gap_prod
    }

    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

def save_run_result(run_number, total_epochs, last_loss, recall, ndcg, fairness_gap_user, fairness_gap_prod, path="data/output/end_results.csv"):

    new_row = {
        "run_number": run_number,
        "epochs": total_epochs,
        "loss": last_loss,
        "recall20": recall,
        "ndcg20": ndcg,
        "fairness_gap_user": fairness_gap_user,
        "fairness_gap_prod": fairness_gap_prod
    }

    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

def get_next_run_number(path="data/output/results.csv"):
    if not os.path.isfile(path):
        return 1

    df = pd.read_csv(path)
    if len(df) == 0:
        return 1

    return int(df["run_number"].max()) + 1

def save_dataset_info(
    users_df,
    locations_df,
    reviews_df,
    NUM_USERS,
    NUM_LOCATIONS,
    path="data/output/dataset_info.csv"
):
    dataset_number = get_last_dataset_number() + 1
    # --- Basic counts ---
    users_count = len(users_df)
    locations_count = len(locations_df)
    reviews_count = len(reviews_df)

    # --- Review stats ---
    reviews_per_user = reviews_df.groupby("userID").size()
    reviews_per_item = reviews_df.groupby("locationID").size()

    mean_reviews_user = reviews_per_user.mean()
    min_reviews_user = reviews_per_user.min()

    mean_reviews_item = reviews_per_item.mean()
    min_reviews_item = reviews_per_item.min()

    density = len(reviews_df) / (NUM_USERS * NUM_LOCATIONS)

    # --- Rating distribution ---
    rating_counts = reviews_df["rating"].value_counts().sort_index()
    mean_rating = reviews_df["rating"].mean()
    median_rating = reviews_df["rating"].median()
    std_rating = reviews_df["rating"].std()

    # --- User clusters ---
    user_cluster_counts = users_df["userCluster"].value_counts().sort_index()
    user_cluster_percent = (user_cluster_counts / NUM_USERS * 100).round(2)

    # --- Item clusters ---
    item_cluster_counts = locations_df["itemCluster"].value_counts().sort_index()
    item_cluster_percent = (item_cluster_counts / NUM_LOCATIONS * 100).round(2)

    # --- Popularity ---
    item_popularity = reviews_df.groupby("locationID").size()
    mean_pop = item_popularity.mean()
    median_pop = item_popularity.median()
    std_pop = item_popularity.std()

    # --- Build row for CSV ---
    new_row = {
        "dataset_number": dataset_number,
        "users_count": users_count,
        "locations_count": locations_count,
        "reviews_count": reviews_count,

        "mean_reviews_per_user": mean_reviews_user,
        "min_reviews_per_user": min_reviews_user,
        "mean_reviews_per_item": mean_reviews_item,
        "min_reviews_per_item": min_reviews_item,

        "density_percent": round(density * 100, 2),

        "mean_rating": mean_rating,
        "median_rating": median_rating,
        "std_rating": std_rating,

        "mean_item_popularity": mean_pop,
        "median_item_popularity": median_pop,
        "std_item_popularity": std_pop,

        # Convert distributions to strings so they fit into CSV
        "rating_counts": rating_counts.to_dict(),
        "user_cluster_counts": user_cluster_counts.to_dict(),
        "user_cluster_percent": user_cluster_percent.to_dict(),
        "item_cluster_counts": item_cluster_counts.to_dict(),
        "item_cluster_percent": item_cluster_percent.to_dict(),
    }

    # --- Append or create CSV ---
    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)

    print(f"Dataset info saved to {path}")

def get_last_dataset_number(path="data/output/dataset_info.csv"):
    if not os.path.isfile(path):
        return 1

    df = pd.read_csv(path)
    if len(df) == 0:
        return 1

    return int(df["dataset_number"].max())

def save_run_info(run_number, brp, user_fairness, total_epochs, last_loss, recall, ndcg, fairness_gap_user, fairness_gap_prod, path="data/output/run_info.csv"):

    dataset_number = get_last_dataset_number()

    new_row = {
        "run_number": run_number,
        "dataset_number": dataset_number,
        "brp": brp,
        "user_fairness": user_fairness,
        "epochs": total_epochs,
        "loss": last_loss,
        "recall20": recall,
        "ndcg20": ndcg,
        "fairness_gap_user": fairness_gap_user,
        "fairness_gap_prod": fairness_gap_prod
    }

    if os.path.isfile(path):
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])

    df.to_csv(path, index=False)


def load_config(path="config.yml"): 
    with open(path, "r") as f: 
        return yaml.safe_load(f)
    
def grads_to_vec(grads):
    return torch.cat([g.reshape(-1) for g in grads if g is not None])



