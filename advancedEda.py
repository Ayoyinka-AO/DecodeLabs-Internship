import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


def clean_and_engineer_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Transforms raw, chaotic data into a clean dataset for ML.

    Handles imputation, outlier removal, and feature engineering.
    """
    df = df_raw.copy()

    # ---------------------------------------------------------
    # 1. MISSING DATA IMPUTATION
    # ---------------------------------------------------------

    # Mean imputation for normally distributed continuous variables
    if "age" in df.columns:
        df["age"] = df["age"].fillna(df["age"].mean())

    # Median imputation for skewed continuous variables
    if "income" in df.columns:
        df["income"] = df["income"].fillna(df["income"].median())

    # Mode imputation for categorical variables
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Advanced KNN Imputation for complex numerical relationships
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        imputer = KNNImputer(n_neighbors=5)
        df[numerical_cols] = imputer.fit_transform(df[numerical_cols])

    # ---------------------------------------------------------
    # 2. OUTLIER DETECTION & NEUTRALIZATION
    # ---------------------------------------------------------

    # Method A: Interquartile Range (IQR) for skewed data (e.g., Income)
    if "income" in df.columns:
        q1 = df["income"].quantile(0.25)
        q3 = df["income"].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        # Cap outliers to protect data volume instead of dropping
        df["income"] = np.clip(df["income"], lower_bound, upper_bound)

    # Method B: Z-Score for normally distributed data (e.g., Age)
    if "age" in df.columns:
        age_mean = df["age"].mean()
        age_std = df["age"].std()
        # Cap data outside 3 standard deviations
        df["age"] = np.where(
            df["age"] > age_mean + 3 * age_std, age_mean + 3 * age_std, df["age"]
        )
        df["age"] = np.where(
            df["age"] < age_mean - 3 * age_std, age_mean - 3 * age_std, df["age"]
        )

    # ---------------------------------------------------------
    # 3. FEATURE ENGINEERING (3 New Predictive Features)
    # ---------------------------------------------------------

    # Feature 1: Interaction Feature (Financial health indicator)
    if "income" in df.columns and "debt" in df.columns:
        # Add small epsilon to prevent division by zero
        df["debt_to_income_ratio"] = df["debt"] / (df["income"] + 1e-5)

    # Feature 2: Binning / Categorical Transformation
    if "age" in df.columns:
        bins = [0, 25, 45, 65, 100]
        labels = ["Young", "Middle", "Senior", "Elderly"]
        df["age_group"] = pd.cut(
            df["age"], bins=bins, labels=labels, include_lowest=True
        )

    # Feature 3: Date/Time Component Extraction
    if "signup_date" in df.columns:
        df["signup_date"] = pd.to_datetime(df["signup_date"])
        df["signup_year"] = df["signup_date"].dt.year
        df["signup_month"] = df["signup_date"].dt.month
        df["is_weekend_signup"] = (
            df["signup_date"].dt.dayofweek >= 5
        ).astype(int)

    return df


# ---------------------------------------------------------
# EXAMPLE USAGE WITH DUMMY CHAOTIC DATA
# ---------------------------------------------------------
if __name__ == "__main__":
    # Create a messy sample dataset
    raw_data = {
        "age": [23, 45, np.nan, 31, 150, 22],  # Contains NaN and extreme outlier (150)
        "income": [
            50000,
            60000,
            120000,
            np.nan,
            1000000,
            45000,
        ],  # Contains NaN and extreme outlier (1M)
        "debt":[10000, 20000, np.nan, 15000, 50000, 8000],  # Fixed missing values list
        "signup_date": [
            "2025-01-12",
            "2025-03-15",
            "2025-06-20",
            "2025-07-19",
            "2025-08-01",
            "2025-09-05",
        ],
        "city": ["NY", np.nan, "LA", "NY", "SF", "LA"],  # Missing categorical
    }

    df_raw = pd.DataFrame(raw_data)
    print("--- Raw Chaotic Data ---")
    print(df_raw)

    print("\n--- Cleaned & Engineered Data ---")
    df_clean = clean_and_engineer_data(df_raw)
    print(df_clean.to_string())
