from collections import Counter
from functools import lru_cache
from statistics import mean
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from config import MODEL_PATH

BusinessTravel = Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
Department = Literal["Human Resources", "Research & Development", "Sales"]
EducationField = Literal[
    "Human Resources", "Life Sciences", "Marketing", "Medical", "Other", "Technical Degree"
]
JobRole = Literal[
    "Healthcare Representative",
    "Human Resources",
    "Laboratory Technician",
    "Manager",
    "Manufacturing Director",
    "Research Director",
    "Research Scientist",
    "Sales Executive",
    "Sales Representative",
]


class AttritionProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    BusinessTravel: BusinessTravel
    Department: Department
    DistanceFromHome: int = Field(ge=1, le=29)
    Education: int = Field(ge=1, le=5)
    EducationField: EducationField
    JobLevel: int = Field(ge=1, le=5)
    JobRole: JobRole
    MonthlyIncome: int = Field(ge=1, le=100_000)
    NumCompaniesWorked: int = Field(ge=0, le=20)
    PercentSalaryHike: int = Field(ge=0, le=100)
    StockOptionLevel: int = Field(ge=0, le=4)
    TotalWorkingYears: int = Field(ge=0, le=60)
    TrainingTimesLastYear: int = Field(ge=0, le=20)
    YearsAtCompany: int = Field(ge=0, le=60)
    YearsSinceLastPromotion: int = Field(ge=0, le=60)
    YearsWithCurrManager: int = Field(ge=0, le=60)
    JobInvolvement: int = Field(ge=1, le=4)
    PerformanceRating: int = Field(ge=1, le=5)
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    JobSatisfaction: int = Field(ge=1, le=4)
    WorkLifeBalance: int = Field(ge=1, le=4)
    AvgWorkHours: float = Field(ge=0, le=24)


BUSINESS_TRAVEL_CODES = {
    "Non-Travel": 0,
    "Travel_Rarely": 1,
    "Travel_Frequently": 2,
}


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {"model", "features", "threshold"} <= bundle.keys():
        raise ValueError("The selected model file has an unsupported format")
    return bundle


def predict(profile: AttritionProfile) -> dict[str, object]:
    bundle = load_model_bundle()
    feature_names = bundle["features"]
    values = profile.model_dump()
    values["BusinessTravel"] = BUSINESS_TRAVEL_CODES[values["BusinessTravel"]]
    features = pd.DataFrame([{name: values[name] for name in feature_names}])
    probability = float(bundle["model"].predict_proba(features)[0, 1])
    threshold = float(bundle["threshold"])
    if probability >= threshold:
        band = "above_model_alert_threshold"
    elif probability >= threshold / 2:
        band = "near_model_alert_threshold"
    else:
        band = "below_model_alert_threshold"

    metrics = bundle.get("performance_test", {})
    return {
        "probability": round(probability, 3),
        "model_threshold": round(threshold, 3),
        "scenario_band": band,
        "model": bundle.get("model_name", "Selected attrition model"),
        "test_metrics": {
            "average_precision": metrics.get("AP"),
            "roc_auc": metrics.get("AUC ROC"),
            "brier_score": metrics.get("Brier"),
        },
        "scenario_only": True,
        "notice": (
            "This is an experimental scenario estimate from one generated-year dataset, "
            "not a finding about a real employee. It must not be used to rank, discipline, "
            "hire, promote, or terminate anyone. Discuss aggregate patterns with HR and "
            "validate any intervention with people and additional evidence."
        ),
    }


def summarize_cohort(profiles: list[AttritionProfile]) -> dict[str, object]:
    if not profiles:
        raise ValueError("At least one profile is required")

    bundle = load_model_bundle()
    feature_names = bundle["features"]
    rows = []
    for profile in profiles:
        values = profile.model_dump()
        values["BusinessTravel"] = BUSINESS_TRAVEL_CODES[values["BusinessTravel"]]
        rows.append({name: values[name] for name in feature_names})

    probabilities = bundle["model"].predict_proba(pd.DataFrame(rows))[:, 1]
    threshold = float(bundle["threshold"])
    bands = Counter(
        "above_model_alert_threshold"
        if probability >= threshold
        else "near_model_alert_threshold"
        if probability >= threshold / 2
        else "below_model_alert_threshold"
        for probability in probabilities
    )
    return {
        "cohort_size": len(profiles),
        "average_probability": round(float(mean(probabilities)), 3),
        "model_threshold": round(threshold, 3),
        "scenario_bands": {
            "above_model_alert_threshold": bands["above_model_alert_threshold"],
            "near_model_alert_threshold": bands["near_model_alert_threshold"],
            "below_model_alert_threshold": bands["below_model_alert_threshold"],
        },
        "model": bundle.get("model_name", "Selected attrition model"),
    }
