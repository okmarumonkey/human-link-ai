from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "skill_engineering",
    "skill_business",
    "leadership",
    "communication",
    "mission_social",
    "mission_profit",
]


def load_users(csv_path: str) -> pd.DataFrame:
    """Load user master data from CSV."""
    return pd.read_csv(csv_path)


def prepare_features(
    users_df: pd.DataFrame,
    feature_columns: Iterable[str],
):
    """Extract and standardize numeric features used in the graph pipeline."""
    feature_df = users_df[list(feature_columns)].copy()
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(feature_df)
    return feature_df, standardized_features, scaler
