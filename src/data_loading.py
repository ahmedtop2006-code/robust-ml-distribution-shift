"""Load the ACSIncome dataset (Ding et al., 2021) through the folktables package.

The filter and target definition below reproduce the documented ACSIncome task
explicitly, so every step is visible and can be explained:

    * people older than 16 (AGEP > 16)
    * personal income above $100 (PINCP > 100)
    * worked at least 1 hour per week (WKHP > 0)
    * positive person weight (PWGTP >= 1)
    * target = 1 if PINCP > 50,000 else 0

Two metadata columns are kept next to the features but are NOT model inputs:
    * SERIALNO - household identifier, used to check for (and avoid) household leakage
    * PWGTP    - survey person weight, kept only to document the unweighted-sample limitation
"""

from pathlib import Path

import pandas as pd

# The 10 ACSIncome features, as defined by folktables.
FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]

TARGET = "target"
METADATA = ["SERIALNO", "PWGTP"]
INCOME_THRESHOLD = 50_000

# Feature types. Most ACS variables are stored as integers, but the integers are
# CODES, not quantities. Treating them as numbers would be a methodological error.
FEATURE_GROUPS = {
    "numerical": ["AGEP", "WKHP"],           # real quantities: age in years, hours per week
    "ordinal": ["SCHL"],                     # ordered education levels (codes 1-24)
    "categorical": ["COW", "MAR", "OCCP", "POBP", "RELP", "SEX", "RAC1P"],  # unordered codes
}

# Sensitive attributes: whether they are model inputs is an open decision (see docs/decisions_log.md).
SENSITIVE = ["SEX", "RAC1P"]

FEATURE_DESCRIPTIONS = {
    "AGEP": "Age (years)",
    "COW": "Class of worker (e.g., private, government, self-employed)",
    "SCHL": "Educational attainment (ordered codes)",
    "MAR": "Marital status",
    "OCCP": "Occupation code",
    "POBP": "Place of birth (US state or country code)",
    "RELP": "Relationship to the household reference person",
    "WKHP": "Usual hours worked per week in the past 12 months",
    "SEX": "Sex (as recorded in the survey)",
    "RAC1P": "Recoded race",
}


def apply_acs_income_filter(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented ACSIncome population filter."""
    mask = (
        (raw["AGEP"] > 16)
        & (raw["PINCP"] > 100)
        & (raw["WKHP"] > 0)
        & (raw["PWGTP"] >= 1)
    )
    return raw.loc[mask].copy()


def build_task_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Return one DataFrame with features, binary target and metadata columns."""
    filtered = apply_acs_income_filter(raw)
    df = filtered[FEATURES].copy()
    df[TARGET] = (filtered["PINCP"] > INCOME_THRESHOLD).astype(int)
    for col in METADATA:
        df[col] = filtered[col].values
    return df.reset_index(drop=True)


def load_acs_income(state: str = "CA", year: str = "2018", root_dir: str = "data/raw",
                    download: bool = True) -> pd.DataFrame:
    """Download (if needed) and load ACSIncome for one state and survey year."""
    from folktables import ACSDataSource  # imported here so the module imports without folktables

    Path(root_dir).mkdir(parents=True, exist_ok=True)
    source = ACSDataSource(survey_year=str(year), horizon="1-Year", survey="person", root_dir=root_dir)
    raw = source.get_data(states=[state], download=download)
    return build_task_frame(raw)
