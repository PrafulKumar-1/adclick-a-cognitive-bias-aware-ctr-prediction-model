import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from datetime import datetime, timedelta

# Generate synthetic data
def generate_synthetic_data(n_samples=1000):
    data = {
        'user_id': range(n_samples),
        'ad_id': np.random.randint(100, 200, n_samples),
        'age': np.random.randint(18, 65, n_samples),
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'device': np.random.choice(['Mobile', 'Desktop', 'Tablet'], n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples), # Hour of the day
        'historical_ctr': np.random.rand(n_samples), # User's historical CTR
        'ad_relevance': np.random.rand(n_samples), # Relevance score of the ad
        'click': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # Simulate clicks (80% non-click)
    }
    return pd.DataFrame(data)

# Cognitive Bias Features (Simplified)
def add_cognitive_bias_features(df):
    # Anchoring Bias: Influence of the first ad seen
    df['anchoring_bias'] = df['ad_relevance'] * df['historical_ctr']

    # Recency Bias: Recent ads are more influential
    now = datetime.now()
    df['timestamp'] = [now - timedelta(days=np.random.randint(0, 30)) for _ in range(len(df))]
    df['time_since_last_ad'] = [(now - ts).days for ts in df['timestamp']]
    df['recency_bias'] = np.exp(-df['time_since_last_ad'] / 7) # Exponential decay

    # Bandwagon Effect: Popular ads are more likely to be clicked
    ad_popularity = df['ad_id'].value_counts().to_dict()
    df['ad_popularity'] = df['ad_id'].map(ad_popularity)
    df['bandwagon_effect'] = df['ad_popularity'] / df['ad_popularity'].max()

    df = df.drop(columns=['timestamp'])
    return df

# Data Preprocessing
def preprocess_data(df):
    # One-hot encode categorical features
    df = pd.get_dummies(df, columns=['gender', 'device'])
    return df

# Model Training and Evaluation
def train_and_evaluate_model(df):
    X = df.drop(columns=['click', 'user_id', 'ad_id'])
    y = df['click']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy: {accuracy}")
    print(f"AUC-ROC: {auc_roc}")

# Main function
def main():
    data = generate_synthetic_data()
    data = add_cognitive_bias_features(data)
    data = preprocess_data(data)
    train_and_evaluate_model(data)

if __name__ == "__main__":
    main()