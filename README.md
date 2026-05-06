import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_instagram_dataset(n_real=500, n_fake=500):
    data = []
    
    for _ in range(n_real):
        profile_pic = np.random.choice([1, 1, 1, 1, 0], p=[0.25, 0.25, 0.25, 0.25, 0.0]) if np.random.random() > 0.05 else 0
        profile_pic = 1
        nums_length_username = np.random.randint(3, 20)
        fullname_words = np.random.randint(1, 4)
        nums_length_fullname = np.random.randint(5, 25)
        name_equals_username = 1 if np.random.random() < 0.15 else 0
        description_length = np.random.randint(0, 200)
        external_url = 1 if np.random.random() < 0.4 else 0
        private = 1 if np.random.random() < 0.45 else 0
        num_posts = max(0, int(np.random.exponential(80)))
        num_followers = max(0, int(np.random.exponential(500)))
        num_follows = max(0, int(np.random.exponential(400)))
        
        data.append({
            'profile_pic': 1 if np.random.random() > 0.05 else 0,
            'nums_length_username': nums_length_username,
            'fullname_words': fullname_words,
            'nums_length_fullname': nums_length_fullname,
            'name_equals_username': name_equals_username,
            'description_length': description_length,
            'external_url': external_url,
            'private': private,
            'num_posts': num_posts,
            'num_followers': num_followers,
            'num_follows': num_follows,
            'fake': 0
        })
    
    for _ in range(n_fake):
        data.append({
            'profile_pic': 1 if np.random.random() > 0.55 else 0,
            'nums_length_username': np.random.randint(5, 30),
            'fullname_words': np.random.randint(1, 2),
            'nums_length_fullname': np.random.randint(3, 15),
            'name_equals_username': 1 if np.random.random() < 0.6 else 0,
            'description_length': np.random.randint(0, 50),
            'external_url': 1 if np.random.random() < 0.1 else 0,
            'private': 1 if np.random.random() < 0.15 else 0,
            'num_posts': max(0, int(np.random.exponential(5))),
            'num_followers': max(0, int(np.random.exponential(30))),
            'num_follows': max(0, int(np.random.exponential(800))),
            'fake': 1
        })
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

def generate_facebook_dataset(n_real=400, n_fake=400):
    data = []
    
    for _ in range(n_real):
        data.append({
            'profile_pic': 1 if np.random.random() > 0.08 else 0,
            'num_friends': max(0, int(np.random.normal(350, 200))),
            'num_likes_received': max(0, int(np.random.exponential(150))),
            'num_comments_made': max(0, int(np.random.exponential(80))),
            'num_shares': max(0, int(np.random.exponential(30))),
            'num_groups': max(0, int(np.random.poisson(8))),
            'num_pages_liked': max(0, int(np.random.exponential(50))),
            'account_age_days': max(30, int(np.random.normal(1800, 700))),
            'num_posts': max(0, int(np.random.exponential(60))),
            'has_work_info': 1 if np.random.random() < 0.65 else 0,
            'has_education_info': 1 if np.random.random() < 0.7 else 0,
            'has_location': 1 if np.random.random() < 0.75 else 0,
            'num_photos': max(0, int(np.random.exponential(40))),
            'mutual_friends_avg': max(0, int(np.random.normal(25, 15))),
            'fake': 0
        })
    
    for _ in range(n_fake):
        data.append({
            'profile_pic': 1 if np.random.random() > 0.45 else 0,
            'num_friends': max(0, int(np.random.exponential(50))) if np.random.random() < 0.6 else max(0, int(np.random.normal(2000, 500))),
            'num_likes_received': max(0, int(np.random.exponential(10))),
            'num_comments_made': max(0, int(np.random.exponential(5))),
            'num_shares': max(0, int(np.random.exponential(3))),
            'num_groups': max(0, int(np.random.poisson(1))),
            'num_pages_liked': max(0, int(np.random.exponential(5))),
            'account_age_days': max(1, int(np.random.exponential(90))),
            'num_posts': max(0, int(np.random.exponential(3))),
            'has_work_info': 1 if np.random.random() < 0.15 else 0,
            'has_education_info': 1 if np.random.random() < 0.2 else 0,
            'has_location': 1 if np.random.random() < 0.25 else 0,
            'num_photos': max(0, int(np.random.exponential(3))),
            'mutual_friends_avg': max(0, int(np.random.exponential(3))),
            'fake': 1
        })
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

def generate_google_dataset(n_real=400, n_fake=400):
    data = []
    
    for _ in range(n_real):
        data.append({
            'profile_pic': 1 if np.random.random() > 0.1 else 0,
            'has_bio': 1 if np.random.random() < 0.5 else 0,
            'num_reviews': max(0, int(np.random.exponential(15))),
            'avg_review_length': max(0, int(np.random.normal(120, 60))),
            'num_photos_uploaded': max(0, int(np.random.exponential(8))),
            'local_guide_level': np.random.choice([0, 1, 2, 3, 4, 5, 6, 7, 8], p=[0.3, 0.15, 0.15, 0.1, 0.1, 0.08, 0.05, 0.04, 0.03]),
            'account_age_days': max(30, int(np.random.normal(1500, 600))),
            'review_helpfulness_ratio': round(np.random.beta(3, 2), 3),
            'num_places_visited': max(0, int(np.random.exponential(20))),
            'review_variance': round(abs(np.random.normal(0.8, 0.4)), 3),
            'days_between_reviews_avg': max(1, int(np.random.exponential(30))),
            'fake': 0
        })
    
    for _ in range(n_fake):
        data.append({
            'profile_pic': 1 if np.random.random() > 0.6 else 0,
            'has_bio': 1 if np.random.random() < 0.1 else 0,
            'num_reviews': max(0, int(np.random.exponential(3))) if np.random.random() < 0.5 else max(0, int(np.random.normal(80, 20))),
            'avg_review_length': max(0, int(np.random.exponential(20))),
            'num_photos_uploaded': max(0, int(np.random.exponential(1))),
            'local_guide_level': np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1]),
            'account_age_days': max(1, int(np.random.exponential(60))),
            'review_helpfulness_ratio': round(np.random.beta(1, 5), 3),
            'num_places_visited': max(0, int(np.random.exponential(3))),
            'review_variance': round(abs(np.random.normal(0.2, 0.15)), 3),
            'days_between_reviews_avg': max(0, int(np.random.exponential(3))),
            'fake': 1
        })
    
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    instagram_df = generate_instagram_dataset()
    instagram_df.to_csv("data/instagram_profiles.csv", index=False)
    print(f"Instagram dataset: {len(instagram_df)} profiles ({instagram_df['fake'].sum()} fake, {(instagram_df['fake']==0).sum()} real)")
    
    facebook_df = generate_facebook_dataset()
    facebook_df.to_csv("data/facebook_profiles.csv", index=False)
    print(f"Facebook dataset: {len(facebook_df)} profiles ({facebook_df['fake'].sum()} fake, {(facebook_df['fake']==0).sum()} real)")
    
    google_df = generate_google_dataset()
    google_df.to_csv("data/google_profiles.csv", index=False)
    print(f"Google dataset: {len(google_df)} profiles ({google_df['fake'].sum()} fake, {(google_df['fake']==0).sum()} real)")
    
    print("\nDatasets saved to data/ directory")
