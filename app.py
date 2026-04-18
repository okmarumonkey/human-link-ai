from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from clustering import cluster_embeddings
from embedding import generate_embeddings
from graph_builder import build_user_graph
from preprocess import FEATURE_COLUMNS, load_users, prepare_features
from recommender import DEFAULT_SCORE_WEIGHTS, recommend_teams
from visualize import create_graph_figure, create_team_reason_figure, project_embeddings


TEAM_COLORS = [
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#17becf",
    "#8c564b",
    "#e377c2",
]


def build_team_assignment(teams):
    """Map each user to a team label and display color."""
    assignments = {}
    for idx, team in enumerate(teams):
        color = TEAM_COLORS[idx % len(TEAM_COLORS)]
        for member in team["members"]:
            assignments[member["user_id"]] = {
                "team_name": team["team_name"],
                "team_color": color,
                "team_role": member["role"],
            }
    return assignments


def build_team_member_details(team: dict, users_df):
    """Create a detailed member table for a recommended team."""
    member_df = pd.DataFrame(team["members"])
    detail_df = member_df.merge(users_df, on=["user_id", "name"], how="left")
    detail_df["mission_balance"] = detail_df["mission_social"] - detail_df["mission_profit"]
    preferred_columns = [
        "user_id",
        "name",
        "role",
        "skill_engineering",
        "skill_business",
        "leadership",
        "communication",
        "mission_social",
        "mission_profit",
        "mission_balance",
    ]
    return detail_df[preferred_columns]


def build_score_weights_from_ui() -> dict[str, float]:
    """Read team recommendation weights from the sidebar."""
    st.subheader("推薦ルール重み")
    return {
        "embedding_similarity": st.slider(
            "埋め込み類似度", 0.0, 1.0, float(DEFAULT_SCORE_WEIGHTS["embedding_similarity"]), 0.05
        ),
        "eng_business_fit": st.slider(
            "技術 x ビジネス", 0.0, 1.0, float(DEFAULT_SCORE_WEIGHTS["eng_business_fit"]), 0.05
        ),
        "mission_improvement": st.slider(
            "ミッションバランス", 0.0, 1.0, float(DEFAULT_SCORE_WEIGHTS["mission_improvement"]), 0.05
        ),
        "leadership_balance_fit": st.slider(
            "リーダーシップ", 0.0, 1.0, float(DEFAULT_SCORE_WEIGHTS["leadership_balance_fit"]), 0.05
        ),
        "communication_balance_fit": st.slider(
            "コミュニケーション", 0.0, 1.0, float(DEFAULT_SCORE_WEIGHTS["communication_balance_fit"]), 0.05
        ),
    }


st.set_page_config(page_title="Human Link AI", layout="wide")


@st.cache_data(show_spinner=False)
def run_pipeline(
    data_path: str,
    top_k: int,
    embedding_dim: int,
    walk_length: int,
    num_walks: int,
    n_clusters: int,
    projection_method: str,
    graph_layout_mode: str,
    run_id: int,
):
    users_df = load_users(data_path)
    feature_df, standardized_features, _ = prepare_features(users_df, FEATURE_COLUMNS)
    graph, score_df = build_user_graph(users_df, feature_df, standardized_features, top_k=top_k)
    embedding_df = generate_embeddings(
        graph,
        dimensions=embedding_dim,
        walk_length=walk_length,
        num_walks=num_walks,
    )
    cluster_df, _ = cluster_embeddings(embedding_df, n_clusters=n_clusters)
    projection_df = project_embeddings(embedding_df, method=projection_method)
    graph_projection_df = (
        projection_df
        if graph_layout_mode == "embedding"
        else project_embeddings(embedding_df, method="spring", graph=graph)
    )
    teams = recommend_teams(users_df, embedding_df, cluster_df, team_size=4, team_count=3)
    return (
        users_df,
        feature_df,
        score_df,
        graph,
        embedding_df,
        cluster_df,
        projection_df,
        graph_projection_df,
        teams,
        run_id,
    )


def main():
    st.title("Human Link AI")

    if "run_id" not in st.session_state:
        st.session_state.run_id = 0

    with st.sidebar:
        st.header("パラメータ")
        top_k = st.slider("グラフ接続数 (top_k)", 3, 8, 5)
        embedding_dim = st.selectbox("Embedding 次元", [8, 16, 24, 32], index=1)
        walk_length = st.slider("Walk Length", 10, 40, 20)
        num_walks = st.slider("Number of Walks", 20, 120, 60)
        n_clusters = st.slider("クラスタ数", 2, 6, 4)
        team_size = st.slider("チーム人数", 3, 5, 4)
        team_count = st.slider("チーム候補数", 2, 6, 3)
        projection_method = st.radio("2 次元投影", ["pca", "tsne", "umap"], horizontal=True)
        graph_layout_mode = st.radio(
            "グラフ配置",
            ["spring", "embedding"],
            format_func=lambda value: "spring layout" if value == "spring" else "embedding layout",
            horizontal=True,
        )
        score_weights = build_score_weights_from_ui()

        if st.button("再計算", use_container_width=True):
            st.session_state.run_id += 1

    data_path = str(ROOT_DIR / "data" / "sample_users.csv")
    (
        users_df,
        feature_df,
        score_df,
        graph,
        embedding_df,
        cluster_df,
        projection_df,
        graph_projection_df,
        teams,
        _,
    ) = run_pipeline(
        data_path=data_path,
        top_k=top_k,
        embedding_dim=embedding_dim,
        walk_length=walk_length,
        num_walks=num_walks,
        n_clusters=n_clusters,
        projection_method=projection_method,
        graph_layout_mode=graph_layout_mode,
        run_id=st.session_state.run_id,
    )

    teams = recommend_teams(
        users_df,
        embedding_df,
        cluster_df,
        team_size=team_size,
        team_count=team_count,
        score_weights=score_weights,
    )
    team_assignments = build_team_assignment(teams)

    tab_users, tab_graph, tab_teams = st.tabs(
        ["ユーザー一覧","グラフ可視化", "推薦チーム"]
    )

    with tab_users:
        st.subheader("サンプルユーザー")
        st.dataframe(users_df, use_container_width=True)
        st.subheader("標準化対象の特徴量")
        st.dataframe(feature_df, use_container_width=True)

    with tab_teams:
        st.subheader("推薦チーム")
        st.caption("推薦スコア重みは正規化して内部計算しています。")
        for team in teams:
            st.markdown(f"### {team['team_name']}")
            for member in team["members"]:
                st.markdown(f"- {member['name']}（{member['role']}）")
            # st.caption(f"理由: {team['reason']}")
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("平均リーダーシップ", f"{team['avg_leadership']:.2f}")
            metric_col2.metric("平均コミュニケーション", f"{team['avg_communication']:.2f}")
            metric_col3.metric("ミッション差", f"{team['mission_gap']:.2f}")

            detail_df = build_team_member_details(team, users_df)
            st.dataframe(detail_df, use_container_width=True)
        st.write("現在の重み")
        st.json(teams[0]["score_weights"] if teams else DEFAULT_SCORE_WEIGHTS)

    with tab_graph:
        st.subheader("人物グラフ")
        graph_fig = create_graph_figure(
            graph,
            graph_projection_df,
            users_df,
            cluster_df,
            team_assignments,
        )
        st.plotly_chart(graph_fig, use_container_width=True)
        st.subheader("上位スコア関係")
        st.dataframe(
            score_df.sort_values("combined_score", ascending=False).head(20),
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
