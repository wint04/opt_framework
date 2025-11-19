import pandas as pd
import numpy as np
import random
import os

# reproducibility
np.random.seed(42)
random.seed(42)

# --- PARAMETERS ---
NUM_USERS = 100
NUM_LOCATIONS = 500
MIN_REVIEWS = 20
MAX_REVIEWS = 50

# --- 1. USERS TABLE ---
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

# --- 2. LOCATIONS TABLE ---
european_cities = [
    # Western Europe
    'Paris', 'Lyon', 'Marseille', 'Bordeaux', 'Nice', 'Toulouse', 'Nantes', 'Lille', 'Strasbourg', 'Montpellier',
    'Berlin', 'Munich', 'Hamburg', 'Cologne', 'Frankfurt', 'Stuttgart', 'Dusseldorf', 'Dresden', 'Leipzig', 'Hanover',
    'Amsterdam', 'Rotterdam', 'The Hague', 'Utrecht', 'Eindhoven',
    'Brussels', 'Antwerp', 'Ghent', 'Bruges', 'Liege',
    'Zurich', 'Geneva', 'Basel', 'Bern', 'Lausanne',
    'Vienna', 'Salzburg', 'Innsbruck', 'Graz', 'Linz',
    'London', 'Manchester', 'Edinburgh', 'Birmingham', 'Glasgow', 'Liverpool', 'Bristol', 'Leeds', 'Cambridge', 'Oxford',
    'Madrid', 'Barcelona', 'Valencia', 'Seville', 'Granada', 'Malaga', 'Bilbao', 'Toledo', 'Zaragoza', 'San Sebastian',
    'Rome', 'Milan', 'Florence', 'Venice', 'Naples', 'Turin', 'Bologna', 'Genoa', 'Verona', 'Palermo',
    # Northern Europe
    'Copenhagen', 'Stockholm', 'Gothenburg', 'Oslo', 'Bergen', 'Helsinki', 'Tampere', 'Reykjavik', 'Aarhus', 'Odense',
    # Eastern Europe
    'Warsaw', 'Krakow', 'Wroclaw', 'Gdansk', 'Poznan',
    'Prague', 'Brno', 'Ostrava', 'Budapest', 'Debrecen', 'Szeged',
    'Bucharest', 'Cluj-Napoca', 'Sofia', 'Varna', 'Plovdiv', 'Belgrade', 'Zagreb', 'Sarajevo', 'Ljubljana', 'Tirana',
    # Southern & Other
    'Lisbon', 'Porto', 'Athens', 'Thessaloniki', 'Valletta', 'Luxembourg', 'Monaco', 'San Marino', 'Andorra la Vella', 'Vaduz'
]

# expand to reach 500 unique-ish cities by adding suffixes
locations = []
while len(locations) < NUM_LOCATIONS:
    base_city = random.choice(european_cities)
    suffix = random.choice(['', ' Center', ' Suburb', ' Old Town', ' New District', ' Bay', ' Hills', ' Riverside', ' Downtown', ' Valley'])
    new_name = f"{base_city}{suffix}"
    if new_name not in locations:
        locations.append(new_name)

sustainable_scores = np.random.randint(1, 11, size=NUM_LOCATIONS)

# --- ADD GENRES ---
vacation_genres = [
    'Beach', 'Culture', 'Great Food', 'Family Friendly', 'Romantic', 'Party',
    'Adventure', 'Nature', 'Winter Sports', 'Luxury', 'Budget', 'Hiking',
    'History', 'Nightlife', 'Relaxation', 'Shopping', 'Wellness', 'Eco-Tourism'
]

def random_genres():
    n = np.random.randint(1, 4)  # 1–3 genres per city
    return '|'.join(random.sample(vacation_genres, n))

genres = [random_genres() for _ in range(NUM_LOCATIONS)]

locations_df = pd.DataFrame({
    'locationID': np.arange(1, NUM_LOCATIONS + 1),
    'location': locations,
    'genre': genres,
    'sustainableScore': sustainable_scores
})

# --- 3. REVIEWS TABLE ---
reviews = []
for uid in user_ids:
    n_reviews = np.random.randint(MIN_REVIEWS, MAX_REVIEWS + 1)
    reviewed_locations = np.random.choice(np.arange(1, NUM_LOCATIONS + 1), size=n_reviews, replace=False)
    ratings = np.random.randint(1, 6, size=n_reviews)  # ratings 1–5 like MovieLens
    for lid, rating in zip(reviewed_locations, ratings):
        reviews.append((uid, lid, rating))

reviews_df = pd.DataFrame(reviews, columns=['userID', 'locationID', 'rating'])

# --- SAVE FILES ---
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
