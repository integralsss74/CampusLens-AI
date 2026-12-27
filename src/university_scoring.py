"""Weighted scoring engine for private Indian university market intelligence."""

from __future__ import annotations

import pandas as pd

# Exact weights summing to 100 points
WEIGHTS = {
    "score_ai_programmes": 25,       # AI & technology academic programmes
    "score_digital_infra": 20,       # Digital infrastructure & tech adoption
    "score_student_scale": 20,       # Student population & institutional scale
    "score_ai_research": 15,         # AI research & innovation ecosystem
    "score_industry_collab": 10,     # Industry collaboration
    "score_accreditation": 10,       # Institutional quality & accreditation
}


def score_and_rank_universities(df: pd.DataFrame) -> pd.DataFrame:
    """Validate weights, compute total weighted score (0-100), and assign ranks.

    Missing or unverified attributes are assigned conservative partial/zero
    scores by the dataset rather than fabricated figures. These scores represent
    *estimated product suitability for CampusLens AI*, not official rankings.
    """
    result = df.copy()
    score_cols = list(WEIGHTS.keys())
    for col in score_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0).clip(0, WEIGHTS[col])

    result["total_score"] = result[score_cols].sum(axis=1).round(1)
    result = result.sort_values(by=["total_score", "university_name"], ascending=[False, True]).reset_index(drop=True)
    result["rank"] = result.index + 1
    return result
