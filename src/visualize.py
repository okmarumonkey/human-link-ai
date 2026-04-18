from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP


def _normalize_projection(coords: np.ndarray) -> np.ndarray:
    """Center and scale 2D coordinates so points do not stick to plot edges."""
    centered = coords - coords.mean(axis=0, keepdims=True)
    span = np.ptp(centered, axis=0)
    span[span == 0] = 1.0
    scaled = centered / span
    return scaled * 2.2


def _compute_axis_range(values: pd.Series, padding_ratio: float = 0.18) -> list[float]:
    """Compute padded axis bounds for a cleaner Plotly layout."""
    min_value = float(values.min())
    max_value = float(values.max())
    span = max(max_value - min_value, 1e-6)
    padding = span * padding_ratio
    return [min_value - padding, max_value + padding]


def project_embeddings(embedding_df: pd.DataFrame, method: str = "pca", graph: nx.Graph | None = None) -> pd.DataFrame:
    """Project embeddings to 2D for plotting."""
    if method == "spring":
        if graph is None:
            raise ValueError("graph is required when method='spring'")
        ordered_nodes = embedding_df["user_id"].tolist()
        spring_pos = nx.spring_layout(graph, seed=42, weight="weight", k=0.9)
        coords = np.array([spring_pos[user_id] for user_id in ordered_nodes], dtype=float)
    else:
        feature_columns = [col for col in embedding_df.columns if col.startswith("dim_")]
        features = embedding_df[feature_columns]

        if method == "tsne":
            projector = TSNE(
                n_components=2,
                random_state=42,
                init="pca",
                learning_rate="auto",
                perplexity=10,
            )
        elif method == "umap":
            projector = UMAP(n_components=2, random_state=42, n_neighbors=8, min_dist=0.35)
        else:
            projector = PCA(n_components=2, random_state=42)

        coords = projector.fit_transform(features)
    normalized_coords = _normalize_projection(coords)
    projection_df = embedding_df[["user_id"]].copy()
    projection_df["x"] = normalized_coords[:, 0]
    projection_df["y"] = normalized_coords[:, 1]
    return projection_df


def create_graph_figure(
    graph: nx.Graph,
    projection_df: pd.DataFrame,
    users_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    team_assignments: dict[str, dict],
):
    """Create an interactive graph visualization using embedding-based positions."""
    merged_df = projection_df.merge(users_df[["user_id", "name"]], on="user_id").merge(
        cluster_df, on="user_id", how="left"
    )
    positions = {
        row["user_id"]: (row["x"], row["y"])
        for _, row in merged_df.iterrows()
    }

    edge_x = []
    edge_y = []
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={"width": 1, "color": "rgba(140, 140, 140, 0.35)"},
        hoverinfo="skip",
        showlegend=False,
    )

    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    node_labels = []

    for _, row in merged_df.iterrows():
        user_id = row["user_id"]
        x, y = positions[user_id]
        assignment = team_assignments.get(
            user_id,
            {"team_name": "未割当", "team_color": "#7f7f7f", "team_role": "-"},
        )
        attrs = graph.nodes[user_id]
        node_x.append(x)
        node_y.append(y)
        node_colors.append(assignment["team_color"])
        node_labels.append(row["name"])
        node_text.append(
            "<br>".join(
                [
                    f"name: {row['name']}",
                    f"user_id: {user_id}",
                    f"team: {assignment['team_name']}",
                    f"recommended role: {assignment['team_role']}",
                    f"cluster: {int(row['cluster'])}",
                    f"engineering: {attrs.get('skill_engineering', '-')}",
                    f"business: {attrs.get('skill_business', '-')}",
                    f"leadership: {attrs.get('leadership', '-')}",
                    f"communication: {attrs.get('communication', '-')}",
                    f"mission_social: {attrs.get('mission_social', '-')}",
                    f"mission_profit: {attrs.get('mission_profit', '-')}",
                ]
            )
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        hoverinfo="text",
        hovertext=node_text,
        marker={
            "size": 18,
            "color": node_colors,
            "line": {"width": 1.5, "color": "#ffffff"},
        },
        showlegend=False,
    )

    legend_traces = []
    seen_teams = set()
    for assignment in team_assignments.values():
        if assignment["team_name"] in seen_teams:
            continue
        seen_teams.add(assignment["team_name"])
        legend_traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 12, "color": assignment["team_color"]},
                name=assignment["team_name"],
            )
        )

    if "未割当" not in seen_teams and len(team_assignments) < len(graph.nodes()):
        legend_traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 12, "color": "#7f7f7f"},
                name="未割当",
            )
        )

    fig = go.Figure(data=[edge_trace, node_trace, *legend_traces])
    fig.update_layout(
        title="User Relationship Graph",
        xaxis_title="Projection X",
        yaxis_title="Projection Y",
        template="plotly_white",
        hovermode="closest",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    fig.update_xaxes(range=_compute_axis_range(merged_df["x"]))
    fig.update_yaxes(range=_compute_axis_range(merged_df["y"]))
    return fig


def create_cluster_figure(
    projection_df: pd.DataFrame,
    users_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    team_assignments: dict[str, dict],
):
    """Create an interactive cluster scatter plot."""
    merged_df = projection_df.merge(users_df[["user_id", "name"]], on="user_id").merge(
        cluster_df, on="user_id", how="left"
    )
    hover_text = []
    colors = []
    for _, row in merged_df.iterrows():
        assignment = team_assignments.get(
            row["user_id"],
            {"team_name": "未割当", "team_color": "#7f7f7f", "team_role": "-"},
        )
        colors.append(assignment["team_color"])
        hover_text.append(
            "<br>".join(
                [
                    f"name: {row['name']}",
                    f"user_id: {row['user_id']}",
                    f"cluster: {int(row['cluster'])}",
                    f"team: {assignment['team_name']}",
                    f"recommended role: {assignment['team_role']}",
                ]
            )
        )

    fig = go.Figure(
        data=[
            go.Scatter(
                x=merged_df["x"],
                y=merged_df["y"],
                mode="markers+text",
                text=merged_df["name"],
                textposition="top center",
                hoverinfo="text",
                hovertext=hover_text,
                marker={
                    "size": 16,
                    "color": colors,
                    "line": {"width": 1.2, "color": "#ffffff"},
                },
                showlegend=False,
            )
        ]
    )
    fig.update_layout(
        title="Embedding Clusters",
        xaxis_title="Projection X",
        yaxis_title="Projection Y",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    fig.update_xaxes(range=_compute_axis_range(merged_df["x"]))
    fig.update_yaxes(range=_compute_axis_range(merged_df["y"]))
    return fig


def create_team_reason_figure(teams: list[dict]):
    """Create a stacked bar chart showing weighted score contributions by team."""
    label_map = {
        "embedding_similarity": "埋め込み類似度",
        "eng_business_fit": "技術 x ビジネス",
        "mission_improvement": "ミッションバランス",
        "leadership_balance_fit": "リーダーシップ",
        "communication_balance_fit": "コミュニケーション",
    }
    team_names = [team["team_name"] for team in teams]
    component_keys = list(label_map.keys())

    traces = []
    for component_key in component_keys:
        traces.append(
            go.Bar(
                x=team_names,
                y=[
                    team["score_breakdown"]["average_weighted"].get(component_key, 0.0)
                    for team in teams
                ],
                name=label_map[component_key],
                hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>",
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Team Recommendation Reason Breakdown",
        barmode="stack",
        xaxis_title="Team",
        yaxis_title="Average Weighted Contribution",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend_title="要素",
    )
    return fig
