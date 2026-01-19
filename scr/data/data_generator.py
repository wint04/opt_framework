import pandas as pd
import numpy as np
import random
import os
from collections import defaultdict


np.random.seed(42)
random.seed(42)

# parameters
# NUM_USERS = 100 ##old
# NUM_LOCATIONS = 300
# MIN_REVIEWS = 50
# MAX_REVIEWS = 100

NUM_USERS = 500 #200 #1000
NUM_LOCATIONS = 750 #375 #1500

MIN_REV_PER_USER = 10
MEAN_REV_PER_USER = 100
USER_REVIEW_RANGE = (80, 120)

MIN_REV_PER_ITEM = 5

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

# 2. LOCATIONS TABLE
print("Starting to generate locations")
european_cities = [
    'Paris', 'Lyon', 'Marseille', 'Bordeaux', 'Nice', 'Toulouse', 'Nantes', 'Lille', 'Strasbourg', 'Montpellier',
    'Berlin', 'Munich', 'Hamburg', 'Cologne', 'Frankfurt', 'Stuttgart', 'Dusseldorf', 'Dresden', 'Leipzig', 'Hanover',
    'Amsterdam', 'Rotterdam', 'The Hague', 'Utrecht', 'Eindhoven',
    'Brussels', 'Antwerp', 'Ghent', 'Bruges', 'Liege',
    'Zurich', 'Geneva', 'Basel', 'Bern', 'Lausanne',
    'Vienna', 'Salzburg', 'Innsbruck', 'Graz', 'Linz',
    'London', 'Manchester', 'Edinburgh', 'Birmingham', 'Glasgow', 'Liverpool', 'Bristol', 'Leeds', 'Cambridge', 'Oxford',
    'Madrid', 'Barcelona', 'Valencia', 'Seville', 'Granada', 'Malaga', 'Bilbao', 'Toledo', 'Zaragoza', 'San Sebastian',
    'Rome', 'Milan', 'Florence', 'Venice', 'Naples', 'Turin', 'Bologna', 'Genoa', 'Verona', 'Palermo',
    'Copenhagen', 'Stockholm', 'Gothenburg', 'Oslo', 'Bergen', 'Helsinki', 'Tampere', 'Reykjavik', 'Aarhus', 'Odense',
    'Warsaw', 'Krakow', 'Wroclaw', 'Gdansk', 'Poznan',
    'Prague', 'Brno', 'Ostrava', 'Budapest', 'Debrecen', 'Szeged',
    'Bucharest', 'Cluj-Napoca', 'Sofia', 'Varna', 'Plovdiv', 'Belgrade', 'Zagreb', 'Sarajevo', 'Ljubljana', 'Tirana',
    'Lisbon', 'Porto', 'Athens', 'Thessaloniki', 'Valletta', 'Luxembourg', 'Monaco', 'San Marino', 'Andorra la Vella', 'Vaduz'
]

locations = []
while len(locations) < NUM_LOCATIONS:
    base_city = random.choice(european_cities)
    suffix = random.choice(['', ' Center', ' Suburb', ' Old Town', ' New District', ' Bay', ' Hills', ' Riverside', ' Downtown', ' Valley'])
    new_name = f"{base_city}{suffix}"
    if new_name not in locations:
        locations.append(new_name)

sustainable_scores = np.random.randint(1, 11, size=NUM_LOCATIONS)

vacation_genres = [
    'Beach', 'Culture', 'Great Food', 'Family Friendly', 'Romantic', 'Party',
    'Adventure', 'Nature', 'Winter Sports', 'Luxury', 'Budget', 'Hiking',
    'History', 'Nightlife', 'Relaxation', 'Shopping', 'Wellness', 'Eco-Tourism'
]

def random_genres():
    n = np.random.randint(1, 4)
    return '|'.join(random.sample(vacation_genres, n))

genres = [random_genres() for _ in range(NUM_LOCATIONS)]

# locations_df = pd.DataFrame({ ##old
#     'locationID': np.arange(1, NUM_LOCATIONS + 1),
#     'location': locations,
#     'genre': genres,
#     'sustainableScore': sustainable_scores
# })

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

# 3. REVIEWS TABLE
print("Starting to generate reviews")
# reviews = [] ##old
# for uid in user_ids:
#     n_reviews = np.random.randint(MIN_REVIEWS, MAX_REVIEWS + 1)
#     reviewed_locations = np.random.choice(np.arange(1, NUM_LOCATIONS + 1), size=n_reviews, replace=False)
#     ratings = np.random.randint(1, 6, size=n_reviews)  # ratings 1–5 like MovieLens
#     for lid, rating in zip(reviewed_locations, ratings):
#         reviews.append((uid, lid, rating))

# reviews_df = pd.DataFrame(reviews, columns=['userID', 'locationID', 'rating'])

reviews = []
user_reviews = defaultdict(set)
item_counts = defaultdict(int)

# ---- Phase A: ensure min reviews per item ----
for item_id in range(1, NUM_LOCATIONS + 1):
    users_for_item = random.sample(range(1, NUM_USERS + 1), MIN_REV_PER_ITEM)
    for uid in users_for_item:
        rating = np.random.randint(1, 6)
        reviews.append((uid, item_id, rating))
        user_reviews[uid].add(item_id)
        item_counts[item_id] += 1

# ---- Phase B: user quotas ----
user_targets = {
    uid: np.random.randint(*USER_REVIEW_RANGE)
    for uid in range(1, NUM_USERS + 1)
}

# ---- Phase C: popularity-biased filling ----
items = np.arange(1, NUM_LOCATIONS + 1)
popularity = np.ones(NUM_LOCATIONS)

def sample_item():
    probs = popularity / popularity.sum()
    return np.random.choice(items, p=probs)

for uid in range(1, NUM_USERS + 1):
    while len(user_reviews[uid]) < user_targets[uid]:
        item_id = sample_item()
        if item_id not in user_reviews[uid]:
            rating = np.random.randint(1, 6)
            reviews.append((uid, item_id, rating))
            user_reviews[uid].add(item_id)
            item_counts[item_id] += 1
            popularity[item_id - 1] += 1  # reinforce popularity

reviews_df = pd.DataFrame(reviews, columns=['userID', 'locationID', 'rating'])

# 4. SAVE
save_dir = "files"
os.makedirs(save_dir, exist_ok=True)

users_path = os.path.join(save_dir, "users.csv")
locations_path = os.path.join(save_dir, "locations.csv")
reviews_path = os.path.join(save_dir, "reviews.csv")

users_df.to_csv(users_path, index=False)
locations_df.to_csv(locations_path, index=False)
reviews_df.to_csv(reviews_path, index=False)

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

