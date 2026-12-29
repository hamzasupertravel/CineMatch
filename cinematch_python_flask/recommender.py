"""
Simple AI Recommendation Engine (recommender.py)
Uses 3 easy algorithms:
  1. Linear Regression     (Supervised ML)
  2. K-Means Clustering    (Unsupervised ML)
  3. Simple Neural Network (Deep Learning - PyTorch)
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression


class SimpleMovieNN(nn.Module):
    """Tiny neural network: 6 inputs -> 6 hidden neurons -> 1 match score (0 to 1)."""

    def __init__(self, input_size: int = 6):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 6),
            nn.ReLU(),
            nn.Linear(6, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.network(x)


class SimpleMovieRecommender:
    def __init__(self, csv_path: str = "data/movies.csv"):
        self.df = pd.read_csv(csv_path)
        self.all_genres = sorted(
            {g for gs in self.df["genres"] for g in str(gs).split("|") if g}
        )
        self.cluster_labels = self._fit_kmeans(k=4)
        self.liked_ids: set[int] = set()
        self.disliked_ids: set[int] = set()

    def _build_features(self) -> np.ndarray:
        """Turn each movie into 6 simple numbers between 0 and 1."""
        liked_genres = {}
        for mid in self.liked_ids:
            row = self.df[self.df["id"] == mid]
            if not row.empty:
                for g in str(row.iloc[0]["genres"]).split("|"):
                    liked_genres[g] = liked_genres.get(g, 0) + 1

        rows = []
        for _, m in self.df.iterrows():
            year_num = int(str(m["year"])[:4])
            year_norm = np.clip((year_num - 1955) / 70.0, 0, 1)
            runtime_norm = np.clip(float(m["runtime_min"]) / 240.0, 0, 1)
            rating_norm = np.clip((float(m["avg_rating"]) - 8.0) / 1.6, 0, 1)
            is_bollywood = 1.0 if m["region"] == "Bollywood" else 0.0
            is_series = 1.0 if m["media_type"] == "Series" else 0.0

            if self.liked_ids:
                gs = str(m["genres"]).split("|")
                hits = sum(liked_genres.get(g, 0) for g in gs)
                genre_match = np.clip(hits / (len(self.liked_ids) * 1.5), 0, 1)
            else:
                genre_match = rating_norm * 0.7

            rows.append([year_norm, runtime_norm, rating_norm, is_bollywood, is_series, genre_match])
        return np.array(rows, dtype=np.float32)

    def _build_targets(self) -> np.ndarray:
        """Expected rating out of 10 (uses IMDb rating, boosted if liked)."""
        targets = []
        for _, m in self.df.iterrows():
            mid = int(m["id"])
            if mid in self.liked_ids:
                targets.append(9.6)
            elif mid in self.disliked_ids:
                targets.append(3.0)
            else:
                targets.append(float(m["avg_rating"]))
        return np.array(targets, dtype=np.float32)

    # 1. UNSUPERVISED ML: K-Means Clustering (groups similar movies into 4 groups)
    def _fit_kmeans(self, k: int = 4) -> list[int]:
        vectors = []
        for _, m in self.df.iterrows():
            genres = set(str(m["genres"]).split("|"))
            vec = [1.0 if g in genres else 0.0 for g in self.all_genres]
            vec.append(0.55 if m["region"] == "Bollywood" else 0.0)
            vec.append(0.55 if m["media_type"] == "Series" else 0.0)
            vectors.append(vec)
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        return kmeans.fit_predict(np.array(vectors)).tolist()

    # 2. SUPERVISED ML: Linear Regression (predicts score out of 10)
    def _run_linear_regression(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        model = LinearRegression()
        model.fit(X, y)
        return np.clip(model.predict(X), 1.0, 10.0)

    # 3. DEEP LEARNING: Simple Neural Network (predicts match 0% to 100%)
    def _run_neural_network(self, X: np.ndarray, y: np.ndarray, epochs: int = 25) -> np.ndarray:
        torch.manual_seed(42)
        model = SimpleMovieNN(input_size=X.shape[1])
        loss_fn = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        x_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor((y / 10.0).reshape(-1, 1), dtype=torch.float32)

        for _ in range(epochs):
            optimizer.zero_grad()
            loss = loss_fn(model(x_tensor), y_tensor)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            return model(x_tensor).squeeze(-1).numpy()

    def recommend(self, top_k: int = 10) -> list[dict]:
        X = self._build_features()
        y = self._build_targets()

        linear_scores = self._run_linear_regression(X, y) / 10.0
        neural_scores = self._run_neural_network(X, y)

        liked_clusters = {
            self.cluster_labels[idx]
            for idx, m in self.df.iterrows()
            if int(m["id"]) in self.liked_ids
        }

        results = []
        for idx, m in self.df.iterrows():
            mid = int(m["id"])
            if mid in self.disliked_ids:
                continue
            cid = self.cluster_labels[idx]
            kmeans_score = 0.9 if (cid in liked_clusters) else 0.5
            final_score = (linear_scores[idx] + kmeans_score + neural_scores[idx]) / 3.0

            results.append({
                **m.to_dict(),
                "cluster": int(cid),
                "linear_score": round(float(linear_scores[idx]) * 10, 2),
                "kmeans_score": round(float(kmeans_score) * 100, 1),
                "neural_score": round(float(neural_scores[idx]) * 100, 1),
                "final_score": round(float(final_score) * 100, 1),
            })

        results.sort(key=lambda item: item["final_score"], reverse=True)
        return results[:top_k]

    def similar_to(self, movie_id: int, top_k: int = 6) -> list[dict]:
        matches = self.df[self.df["id"] == movie_id]
        if matches.empty:
            return []
        target_cluster = self.cluster_labels[int(matches.index[0])]
        return [
            {**m.to_dict(), "cluster": int(target_cluster)}
            for idx, m in self.df.iterrows()
            if int(m["id"]) != movie_id and self.cluster_labels[idx] == target_cluster
        ][:top_k]
