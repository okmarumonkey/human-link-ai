from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def _pair_scores(user_a: pd.Series, user_b: pd.Series) -> tuple[float, float]:
    """Calculate pairwise similarity support and complementary skill score."""
    eng_business_bonus = (
        (user_a["skill_engineering"] * user_b["skill_business"])
        + (user_b["skill_engineering"] * user_a["skill_business"])
    ) / 50.0
    mission_balance_bonus = 1.0 - (
        abs(
            (user_a["mission_social"] + user_b["mission_social"])
            - (user_a["mission_profit"] + user_b["mission_profit"])
        )
        / 10.0
    )
    complementarity = (
        0.60 * eng_business_bonus
        + 0.40 * mission_balance_bonus
    )
    return eng_business_bonus, float(np.clip(complementarity, 0.0, 1.0))


def build_user_graph(
    users_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    standardized_features: np.ndarray,
    top_k: int = 5,
) -> tuple[nx.Graph, pd.DataFrame]:
    """Build a weighted user graph using similarity and complementarity."""
    similarity_matrix = cosine_similarity(standardized_features)
    similarity_scaled = (similarity_matrix + 1.0) / 2.0

    score_records = []
    for left_idx, right_idx in itertools.combinations(range(len(users_df)), 2):
        user_a = users_df.iloc[left_idx]
        user_b = users_df.iloc[right_idx]
        _, complementarity = _pair_scores(user_a, user_b)
        similarity = float(similarity_scaled[left_idx, right_idx])
        combined_score = 0.65 * similarity + 0.35 * complementarity
        score_records.append(
            {
                "source": user_a["user_id"],
                "target": user_b["user_id"],
                "similarity": similarity,
                "complementarity": complementarity,
                "combined_score": combined_score,
            }
        )

    score_df = pd.DataFrame(score_records)
    graph = nx.Graph()

    for _, row in users_df.iterrows():
        graph.add_node(
            row["user_id"],
            name=row["name"],
            **feature_df.loc[row.name].to_dict(),
        )

    for user_id in users_df["user_id"]:
        user_edges = score_df[
            (score_df["source"] == user_id) | (score_df["target"] == user_id)
        ].sort_values("combined_score", ascending=False)
        for _, edge in user_edges.head(top_k).iterrows():
            if graph.has_edge(edge["source"], edge["target"]):
                continue
            graph.add_edge(
                edge["source"],
                edge["target"],
                weight=edge["combined_score"],
                similarity=edge["similarity"],
                complementarity=edge["complementarity"],
            )

    return graph, score_df
