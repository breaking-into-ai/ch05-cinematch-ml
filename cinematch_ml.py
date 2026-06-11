"""Chapter 5 - CineMatch end-to-end ML pipeline. Baseline first, always."""
import argparse, io, urllib.request, zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def load_movielens():
    print("Downloading MovieLens 100K ...")
    with urllib.request.urlopen(ML_URL) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    df = pd.read_csv(z.open("ml-100k/u.data"), sep="\t",
                     names=["user_id", "movie_id", "rating", "timestamp"])
    return df


def load_synthetic(n_users=400, n_movies=300, n_ratings=20000, seed=42):
    rng = np.random.default_rng(seed)
    user_bias = rng.normal(0, 0.5, n_users)
    movie_bias = rng.normal(0, 0.6, n_movies)
    u = rng.integers(0, n_users, n_ratings)
    m = rng.integers(0, n_movies, n_ratings)
    r = np.clip(np.round(3.5 + user_bias[u] + movie_bias[m] + rng.normal(0, 0.7, n_ratings)), 1, 5)
    return pd.DataFrame({"user_id": u, "movie_id": m, "rating": r}).drop_duplicates(["user_id", "movie_id"])


def create_features(ratings_df, stats_source=None):
    """Engineer features. stats_source lets test features use TRAIN statistics only (no leakage)."""
    src = stats_source if stats_source is not None else ratings_df
    user_stats = src.groupby("user_id").agg(
        user_avg_rating=("rating", "mean"),
        user_rating_count=("rating", "count"),
        user_rating_std=("rating", "std"),
    )
    movie_stats = src.groupby("movie_id").agg(
        movie_avg_rating=("rating", "mean"),
        movie_rating_count=("rating", "count"),
        movie_rating_std=("rating", "std"),
    )
    df = ratings_df.merge(user_stats, on="user_id", how="left")
    df = df.merge(movie_stats, on="movie_id", how="left")
    df["user_movie_bias"] = df.user_avg_rating - df.movie_avg_rating
    df["user_vs_global"] = df.user_avg_rating - src.rating.mean()
    feature_cols = ["user_avg_rating", "user_rating_count", "user_rating_std",
                    "movie_avg_rating", "movie_rating_count", "movie_rating_std",
                    "user_movie_bias", "user_vs_global"]
    return df, feature_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movielens", action="store_true", help="download and use MovieLens 100K")
    args = ap.parse_args()
    ratings = load_movielens() if args.movielens else load_synthetic()
    print(f"Ratings: {len(ratings):,} | Users: {ratings.user_id.nunique():,} | Movies: {ratings.movie_id.nunique():,}")

    # Split FIRST - all statistics below come from training data only
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)

    # ---- Baseline: global mean + user bias + movie bias (zero ML) ----
    global_mean = train.rating.mean()
    movie_means = train.groupby("movie_id").rating.mean()
    user_means = train.groupby("user_id").rating.mean()

    def baseline_predict(user_id, movie_id):
        user_bias = user_means.get(user_id, global_mean) - global_mean
        movie_bias = movie_means.get(movie_id, global_mean) - global_mean
        return np.clip(global_mean + user_bias + movie_bias, 1, 5)

    baseline_preds = test.apply(lambda r: baseline_predict(r.user_id, r.movie_id), axis=1)
    baseline_mae = mean_absolute_error(test.rating, baseline_preds)
    print(f"\nBaseline (no ML) MAE: {baseline_mae:.4f}")

    # ---- Features + model comparison (cross-validated on train only) ----
    df, feature_cols = create_features(train)
    X_train, y_train = df[feature_cols].fillna(0).values, df.rating.values
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (regularized)": Ridge(alpha=1.0),
        "KNN (k=20)": KNeighborsRegressor(n_neighbors=20),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    }
    print(f"\n{'Model':<25} {'CV MAE':>10} {'Std':>8}")
    print("-" * 45)
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
        print(f"{name:<25} {-scores.mean():>10.4f} {scores.std():>8.4f}")

    # ---- Final evaluation: test features from TRAIN statistics only ----
    best = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    best.fit(X_train, y_train)
    test_df, _ = create_features(test, stats_source=train)
    test_preds = np.clip(best.predict(test_df[feature_cols].fillna(0).values), 1, 5)
    test_mae = mean_absolute_error(test_df.rating.values, test_preds)
    print(f"\nFinal Test MAE: {test_mae:.4f} (baseline was {baseline_mae:.4f})")

    print("\nFeature importances:")
    for name, imp in sorted(zip(feature_cols, best.feature_importances_), key=lambda x: -x[1]):
        print(f"  {name:<22} {imp:.3f} {'#' * int(imp * 50)}")


if __name__ == "__main__":
    main()
