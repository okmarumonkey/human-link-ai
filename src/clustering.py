from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans


def cluster_embeddings(
    embedding_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
):
    """Cluster embedding vectors with KMeans."""
    feature_columns = [col for col in embedding_df.columns if col.startswith("dim_")]
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(embedding_df[feature_columns])
    cluster_df = embedding_df[["user_id"]].copy()
    cluster_df["cluster"] = labels
    return cluster_df, model
