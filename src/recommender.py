from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


ROLE_COLUMNS = {
    "技術": "skill_engineering",
    "ビジネス": "skill_business",
    "リーダー": "leadership",
    "調整": "communication",
}

DEFAULT_SCORE_WEIGHTS = {
    "embedding_similarity": 0.25,
    "eng_business_fit": 0.30,
    "mission_improvement": 0.15,
    "leadership_balance_fit": 0.15,
    "communication_balance_fit": 0.15,
}


def _single_balance_fit(
    candidate: pd.Series,
    team_df: pd.DataFrame,
    feature_name: str,
    target_value: float,
) -> float:
    """Reward candidates that move a team average toward a global target."""
    next_team_df = pd.concat([team_df, candidate.to_frame().T], ignore_index=True)
    current_gap = abs(team_df[feature_name].mean() - target_value)
    next_gap = abs(next_team_df[feature_name].mean() - target_value)
    return max(0.0, (current_gap - next_gap + 5.0) / 5.0)


def _assign_team_roles(team_df: pd.DataFrame) -> dict[str, str]:
    """Assign exactly one leader per team and balance the remaining roles."""
    role_labels = list(ROLE_COLUMNS.keys())
    score_df = team_df[["user_id"]].copy()

    for role_label, column in ROLE_COLUMNS.items():
        role_values = team_df[column].astype(float)
        min_value = float(role_values.min())
        max_value = float(role_values.max())
        if max_value > min_value:
            normalized = (role_values - min_value) / (max_value - min_value)
        else:
            normalized = pd.Series([0.5] * len(team_df), index=team_df.index, dtype=float)
        score_df[role_label] = normalized.to_numpy()

    leader_idx = int(score_df["リーダー"].astype(float).idxmax())
    remaining_indices = [idx for idx in range(len(team_df)) if idx != leader_idx]
    non_leader_roles = [role for role in role_labels if role != "リーダー"]

    best_assignment = {leader_idx: "リーダー"}
    best_objective = None

    for assignment in itertools.product(non_leader_roles, repeat=len(remaining_indices)):
        distinct_roles = len(set(assignment))
        duplicate_penalty = len(remaining_indices) - distinct_roles
        score_sum = float(score_df.loc[leader_idx, "リーダー"])
        score_sum += sum(
            float(score_df.loc[idx, role])
            for idx, role in zip(remaining_indices, assignment)
        )
        objective = (distinct_roles * 100.0) + score_sum - (duplicate_penalty * 0.5)
        if best_objective is None or objective > best_objective:
            best_objective = objective
            best_assignment = {leader_idx: "リーダー"}
            best_assignment.update(
                {idx: role for idx, role in zip(remaining_indices, assignment)}
            )

    return {
        team_df.iloc[idx]["user_id"]: role
        for idx, role in best_assignment.items()
    }


def _team_mission_gap(team_df: pd.DataFrame) -> float:
    return float(abs(team_df["mission_social"].mean() - team_df["mission_profit"].mean()))


def _candidate_score(
    candidate: pd.Series,
    team_df: pd.DataFrame,
    embedding_similarity: float,
    score_weights: dict[str, float],
    target_leadership: float,
    target_communication: float,
) -> tuple[float, dict[str, float], dict[str, float]]:
    team_eng = team_df["skill_engineering"].mean()
    team_bus = team_df["skill_business"].mean()

    eng_business_fit = (
        (team_eng / 5.0) * (candidate["skill_business"] / 5.0)
        + (team_bus / 5.0) * (candidate["skill_engineering"] / 5.0)
    ) / 2.0

    current_gap = _team_mission_gap(team_df)
    next_gap = _team_mission_gap(pd.concat([team_df, candidate.to_frame().T], ignore_index=True))
    mission_improvement = max(0.0, (current_gap - next_gap + 5.0) / 5.0)
    leadership_balance_fit = _single_balance_fit(
        candidate=candidate,
        team_df=team_df,
        feature_name="leadership",
        target_value=target_leadership,
    )
    communication_balance_fit = _single_balance_fit(
        candidate=candidate,
        team_df=team_df,
        feature_name="communication",
        target_value=target_communication,
    )

    raw_components = {
        "embedding_similarity": embedding_similarity,
        "eng_business_fit": eng_business_fit,
        "mission_improvement": mission_improvement,
        "leadership_balance_fit": leadership_balance_fit,
        "communication_balance_fit": communication_balance_fit,
    }
    weighted_components = {
        key: score_weights[key] * value for key, value in raw_components.items()
    }
    return sum(weighted_components.values()), raw_components, weighted_components


def normalize_score_weights(score_weights: dict[str, float] | None = None) -> dict[str, float]:
    """Normalize UI or custom weights to sum to 1.0."""
    weights = DEFAULT_SCORE_WEIGHTS.copy()
    if score_weights:
        weights.update(score_weights)

    total = sum(max(0.0, float(value)) for value in weights.values())
    if total <= 0:
        return DEFAULT_SCORE_WEIGHTS.copy()

    return {key: max(0.0, float(value)) / total for key, value in weights.items()}


def _build_reason(team_df: pd.DataFrame) -> str:
    avg_eng = team_df["skill_engineering"].mean()
    avg_bus = team_df["skill_business"].mean()
    avg_comm = team_df["communication"].mean()
    avg_lead = team_df["leadership"].mean()

    reasons = []
    if avg_eng >= 3.0 and avg_bus >= 3.0:
        reasons.append("技術と事業の補完性が高い")
    if avg_comm >= 3.5:
        reasons.append("チーム内の調整力が高い")
    if avg_lead >= 3.5:
        reasons.append("推進役となるリーダー候補を含む")
    if _team_mission_gap(team_df) <= 1.0:
        reasons.append("社会性と収益性のバランスが良い")
    return "・".join(reasons[:3]) or "スキルと価値観のバランスが良い"


def _select_team_seeds(merged_df: pd.DataFrame, team_count: int) -> pd.DataFrame:
    """Pick one strong leadership seed for each team."""
    ranked = merged_df.sort_values(
        ["leadership", "communication", "skill_engineering", "skill_business"],
        ascending=False,
    ).reset_index(drop=True)
    strong_leaders = ranked[ranked["leadership"] >= 4].copy()
    seeds = strong_leaders.head(team_count).copy()

    if len(seeds) < team_count:
        existing_ids = set(seeds["user_id"].tolist())
        fallback = ranked[~ranked["user_id"].isin(existing_ids)].head(team_count - len(seeds))
        seeds = pd.concat([seeds, fallback], ignore_index=True)

    return seeds.head(team_count).reset_index(drop=True)


def recommend_teams(
    users_df: pd.DataFrame,
    embedding_df: pd.DataFrame,
    cluster_df: pd.DataFrame,
    team_size: int = 4,
    team_count: int = 3,
    score_weights: dict[str, float] | None = None,
) -> list[dict]:
    """Create team candidates with leadership and complementarity constraints."""
    team_size = int(np.clip(team_size, 3, 5))
    team_count = max(1, min(int(team_count), len(users_df)))
    normalized_score_weights = normalize_score_weights(score_weights)
    merged_df = (
        users_df.merge(embedding_df, on="user_id", how="left")
        .merge(cluster_df, on="user_id", how="left")
        .copy()
    )
    embedding_columns = [col for col in embedding_df.columns if col.startswith("dim_")]
    sim_matrix = cosine_similarity(merged_df[embedding_columns])
    id_to_idx = {user_id: idx for idx, user_id in enumerate(merged_df["user_id"])}

    max_full_teams = max(1, len(merged_df) // team_size)
    requested_team_count = min(team_count, max_full_teams)
    leaders = _select_team_seeds(merged_df, requested_team_count)
    target_leadership = float(merged_df["leadership"].mean())
    target_communication = float(merged_df["communication"].mean())

    used_user_ids: set[str] = set()
    teams = []
    team_labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    for team_index, (_, leader) in enumerate(leaders.iterrows()):
        if leader["user_id"] in used_user_ids:
            remaining_pool = merged_df[~merged_df["user_id"].isin(used_user_ids)].copy()
            if remaining_pool.empty:
                break
            leader = remaining_pool.sort_values(
                ["leadership", "communication", "skill_engineering", "skill_business"],
                ascending=False,
            ).iloc[0]

        team_members = [leader]
        used_user_ids.add(leader["user_id"])
        team_score_breakdown = []

        while len(team_members) < team_size:
            current_team_df = pd.DataFrame(team_members)
            current_ids = {member["user_id"] for member in team_members}

            candidates = merged_df[
                ~merged_df["user_id"].isin(used_user_ids | current_ids)
            ].copy()
            if candidates.empty:
                break

            scores = []
            team_indices = [id_to_idx[user_id] for user_id in current_ids]
            for _, candidate in candidates.iterrows():
                candidate_idx = id_to_idx[candidate["user_id"]]
                embedding_similarity = float(sim_matrix[candidate_idx, team_indices].mean())
                total_score, raw_components, weighted_components = _candidate_score(
                    candidate=candidate,
                    team_df=current_team_df,
                    embedding_similarity=embedding_similarity,
                    score_weights=normalized_score_weights,
                    target_leadership=target_leadership,
                    target_communication=target_communication,
                )
                scores.append(
                    {
                        "selection_score": total_score,
                        "raw_components": raw_components,
                        "weighted_components": weighted_components,
                    }
                )

            candidates["selection_score"] = [score["selection_score"] for score in scores]
            candidates["raw_components"] = [score["raw_components"] for score in scores]
            candidates["weighted_components"] = [score["weighted_components"] for score in scores]
            best_candidate = candidates.sort_values("selection_score", ascending=False).iloc[0]
            team_members.append(best_candidate)
            used_user_ids.add(best_candidate["user_id"])
            team_score_breakdown.append(
                {
                    "selected_user_id": best_candidate["user_id"],
                    "selected_name": best_candidate["name"],
                    "selection_score": float(best_candidate["selection_score"]),
                    "raw_components": best_candidate["raw_components"],
                    "weighted_components": best_candidate["weighted_components"],
                }
            )

        team_df = pd.DataFrame(team_members).reset_index(drop=True)
        team_roles = _assign_team_roles(team_df)
        team_name = f"Team {team_labels[team_index]}" if team_index < len(team_labels) else f"Team {team_index + 1}"
        component_keys = list(DEFAULT_SCORE_WEIGHTS.keys())
        avg_weighted_breakdown = {
            key: float(
                np.mean(
                    [
                        member_breakdown["weighted_components"][key]
                        for member_breakdown in team_score_breakdown
                    ]
                )
            )
            if team_score_breakdown
            else 0.0
            for key in component_keys
        }
        avg_raw_breakdown = {
            key: float(
                np.mean(
                    [
                        member_breakdown["raw_components"][key]
                        for member_breakdown in team_score_breakdown
                    ]
                )
            )
            if team_score_breakdown
            else 0.0
            for key in component_keys
        }
        teams.append(
            {
                "team_name": team_name,
                "members": [
                    {
                        "user_id": row["user_id"],
                        "name": row["name"],
                        "role": team_roles[row["user_id"]],
                    }
                    for _, row in team_df.iterrows()
                ],
                "reason": _build_reason(team_df),
                "avg_leadership": float(team_df["leadership"].mean()),
                "avg_communication": float(team_df["communication"].mean()),
                "mission_gap": _team_mission_gap(team_df),
                "score_weights": normalized_score_weights,
                "score_breakdown": {
                    "average_weighted": avg_weighted_breakdown,
                    "average_raw": avg_raw_breakdown,
                    "member_selections": team_score_breakdown,
                },
            }
        )

    return teams
