import numpy as np
import random
import os
from collections import defaultdict
import pandas as pd
import utilities

## run with: python -m data.data_generator_cluster

np.random.seed(42)
random.seed(42)

# parameters
NUM_USERS = 500
NUM_LOCATIONS = 750

MIN_REV_PER_USER = 10
MEAN_REV_PER_USER = 100
USER_REVIEW_RANGE = (80, 120)

MIN_REV_PER_ITEM = 5

NUM_USER_CLUSTERS = 5
NUM_ITEM_CLUSTERS = 5

# 1. USERS TABLE 
print("Starting to generate users")
genders = ['M', 'F']
home_cities = [
    'Paris', 'Berlin', 'Rome', 'Madrid', 'Vienna', 'Prague', 'Lisbon', 'Warsaw', 'Copenhagen',
    'Amsterdam', 'Brussels', 'Budapest', 'Oslo', 'Helsinki', 'Dublin', 'Zurich', 'Stockholm',
    'Athens', 'Reykjavik', 'Luxembourg'
]

user_ids = np.arange(1, NUM_USERS + 1)
user_data = {
    'userID': user_ids,
    'gender': np.random.choice(genders, size=NUM_USERS),
    'age': np.random.randint(18, 70, size=NUM_USERS),
    'homeCity': np.random.choice(home_cities, size=NUM_USERS)
}
users_df = pd.DataFrame(user_data)

# ---- User clusters with uneven sizes ----
# Draw cluster proportions from a Dirichlet to get uneven cluster sizes
user_cluster_probs = np.random.dirichlet(alpha=np.ones(NUM_USER_CLUSTERS) * 2.0)
user_clusters = np.random.choice(
    np.arange(NUM_USER_CLUSTERS),
    size=NUM_USERS,
    p=user_cluster_probs
)
users_df['userCluster'] = user_clusters

# 2. LOCATIONS TABLE
print("Starting to generate locations")

locations_df = pd.DataFrame({
    'locationID': np.arange(1, NUM_LOCATIONS + 1),
    'location': [f"Location_{i}" for i in range(1, NUM_LOCATIONS + 1)],
    'genre': np.random.choice(
        ['Beach','Culture','Food','Nature','Party','History',
         'Adventure','Luxury','Budget','Wellness','Shopping','Eco'],
        NUM_LOCATIONS
    ),
    'sustainableScore': np.random.randint(1, 11, NUM_LOCATIONS)
})

# ---- Item clusters with uneven sizes ----
item_cluster_probs = np.random.dirichlet(alpha=np.ones(NUM_ITEM_CLUSTERS) * 2.0)
item_clusters = np.random.choice(
    np.arange(NUM_ITEM_CLUSTERS),
    size=NUM_LOCATIONS,
    p=item_cluster_probs
)
locations_df['itemCluster'] = item_clusters

# ---- Item quality variation ----
# Some items are intrinsically better than others
item_quality = np.random.normal(loc=0.0, scale=1.0, size=NUM_LOCATIONS)

# 3. REVIEWS TABLE
print("Starting to generate reviews")

reviews = []
user_reviews = defaultdict(set)
item_counts = defaultdict(int)

# ---- Soft affinity matrix between user clusters and item clusters ----
# Higher values mean stronger preference; we normalize later for sampling
affinity = np.random.uniform(0.1, 1.0, size=(NUM_USER_CLUSTERS, NUM_ITEM_CLUSTERS))

# ---- Popularity base distribution (Zipf-like) ----
items = np.arange(1, NUM_LOCATIONS + 1)
base_popularity = np.arange(1, NUM_LOCATIONS + 1) ** -1.2
base_popularity = base_popularity / base_popularity.sum()

# We'll maintain a dynamic popularity that starts from base_popularity
popularity = base_popularity.copy()

# ---- Helper: rating generation based on cluster affinity + item quality + noise ----
def generate_rating(user_cluster, item_cluster, item_idx):
    # Normalize affinity to [0, 1] for interpretability
    max_aff = affinity.max()
    min_aff = affinity.min()
    norm_aff = (affinity[user_cluster, item_cluster] - min_aff) / (max_aff - min_aff + 1e-8)

    # Base rating around 3, boosted by affinity and item quality
    # Add Gaussian noise for realism
    base = 3.0
    rating_mean = base + 1.2 * norm_aff + 0.5 * item_quality[item_idx]
    noise = np.random.normal(0.0, 0.7)
    rating = rating_mean + noise

    # Clip to [1, 5] and round to nearest integer
    rating = int(np.clip(np.round(rating), 1, 5))
    return rating

# ---- Phase A: ensure min reviews per item ----
# For each item, sample MIN_REV_PER_ITEM users, biased by user cluster affinity
for item_id in range(1, NUM_LOCATIONS + 1):
    item_idx = item_id - 1
    item_cluster = item_clusters[item_idx]

    # Compute preference weight for each user based on cluster affinity
    user_cluster_for_all = user_clusters
    user_affinity_weights = affinity[user_cluster_for_all, item_cluster]
    user_affinity_weights = user_affinity_weights / user_affinity_weights.sum()

    # Sample users for this item
    chosen_users = np.random.choice(
        user_ids,
        size=MIN_REV_PER_ITEM,
        replace=False,
        p=user_affinity_weights
    )

    for uid in chosen_users:
        uidx = uid - 1
        u_cluster = user_clusters[uidx]
        rating = generate_rating(u_cluster, item_cluster, item_idx)
        reviews.append((uid, item_id, rating))
        user_reviews[uid].add(item_id)
        item_counts[item_id] += 1

# ---- Phase B: user activity variation (log-normal) ----
# Each user gets a target number of reviews, with variability
user_targets = {}
for uid in user_ids:
    # Log-normal around MEAN_REV_PER_USER, then clipped to USER_REVIEW_RANGE
    raw = np.random.lognormal(mean=np.log(MEAN_REV_PER_USER), sigma=0.5)
    target = int(np.clip(raw, USER_REVIEW_RANGE[0], USER_REVIEW_RANGE[1]))
    target = max(target, MIN_REV_PER_USER)
    user_targets[uid] = target

# ---- Phase C: popularity- and affinity-biased filling ----
def sample_item_for_user(u_cluster):
    # For each item, weight = popularity * affinity(user_cluster, item_cluster)
    item_affinity = affinity[u_cluster, item_clusters]  # shape: (NUM_LOCATIONS,)
    weights = popularity * item_affinity
    weights_sum = weights.sum()
    if weights_sum == 0:
        weights = np.ones_like(weights) / len(weights)
    else:
        weights = weights / weights_sum
    return np.random.choice(items, p=weights)

for uid in user_ids:
    uidx = uid - 1
    u_cluster = user_clusters[uidx]

    while len(user_reviews[uid]) < user_targets[uid]:
        item_id = sample_item_for_user(u_cluster)
        if item_id not in user_reviews[uid]:
            item_idx = item_id - 1
            i_cluster = item_clusters[item_idx]
            rating = generate_rating(u_cluster, i_cluster, item_idx)
            reviews.append((uid, item_id, rating))
            user_reviews[uid].add(item_id)
            item_counts[item_id] += 1

            # Reinforce popularity (rich-get-richer)
            popularity[item_idx] += 1e-2  # small increment to keep base shape

reviews_df = pd.DataFrame(reviews, columns=['userID', 'locationID', 'rating'])

# 4. SAVE
save_dir = "data/files"
os.makedirs(save_dir, exist_ok=True)

users_path = os.path.join(save_dir, "users.csv")
locations_path = os.path.join(save_dir, "locations.csv")
reviews_path = os.path.join(save_dir, "reviews.csv")

users_df.to_csv(users_path, index=False)
locations_df.to_csv(locations_path, index=False)
reviews_df.to_csv(reviews_path, index=False)

utilities.save_dataset_info(users_df, locations_df, reviews_df, NUM_USERS, NUM_LOCATIONS)

print(f"Synthetic travel dataset created in '{save_dir}/'")
print(f"users.csv -> {len(users_df)} rows")
print(f"locations.csv -> {len(locations_df)} rows")
print(f"reviews.csv -> {len(reviews_df)} rows")

print("Mean reviews per user:",
      reviews_df.groupby('userID').size().mean())

print("Min reviews per user:",
      reviews_df.groupby('userID').size().min())

print("Mean reviews per item:",
      reviews_df.groupby('locationID').size().mean())

print("Min reviews per item:",
      reviews_df.groupby('locationID').size().min())

density = len(reviews_df) / (NUM_USERS * NUM_LOCATIONS)
print("Density:", round(density * 100, 2), "%")

print("\n--- Rating Distribution ---")
rating_counts = reviews_df['rating'].value_counts().sort_index()
print("Counts per rating:")
print(rating_counts)
print("Mean rating:", reviews_df['rating'].mean())
print("Median rating:", reviews_df['rating'].median())
print("Std rating:", reviews_df['rating'].std())

print("\n--- User Cluster Distribution ---")
user_cluster_counts = users_df['userCluster'].value_counts().sort_index()
print("Users per cluster:")
print(user_cluster_counts)
print("Percentages:")
print((user_cluster_counts / NUM_USERS * 100).round(2))

print("\n--- Item Cluster Distribution ---")
item_cluster_counts = locations_df['itemCluster'].value_counts().sort_index()
print("Items per cluster:")
print(item_cluster_counts)
print("Percentages:")
print((item_cluster_counts / NUM_LOCATIONS * 100).round(2))

print("\n--- Popularity Distribution (Interactions per Item) ---")
item_popularity_counts = reviews_df.groupby('locationID').size()
print("Mean interactions per item:", item_popularity_counts.mean())
print("Median interactions per item:", item_popularity_counts.median())
print("Std interactions per item:", item_popularity_counts.std())

# print("\nTop 10 most popular items:")
# print(item_popularity_counts.sort_values(ascending=False).head(10))

# print("\nBottom 10 least popular items:")
# print(item_popularity_counts.sort_values(ascending=True).head(10))

# # Optional: Gini coefficient for popularity (long-tail measure)
# def gini(array):
#     array = np.array(array, dtype=np.float64)
#     if np.amin(array) < 0:
#         array -= np.amin(array)
#     array += 1e-10
#     array = np.sort(array)
#     index = np.arange(1, array.shape[0] + 1)
#     n = array.shape[0]
#     return (np.sum((2 * index - n - 1) * array)) / (n * np.sum(array))

# print("\nGini coefficient of item popularity (0 = uniform, 1 = extreme inequality):")
# print(round(gini(item_popularity_counts.values), 4))
