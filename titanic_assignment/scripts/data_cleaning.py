"""
Data Cleaning Script for Titanic Dataset
Handles missing values, outliers, and data consistency.
Outputs: train_cleaned.csv
"""

import pandas as pd
import numpy as np
import os


def load_data(filepath):
    """Load the raw training data."""
    df = pd.read_csv(filepath)
    print(f"Loaded dataset with shape: {df.shape}")
    print(f"\nColumn dtypes:\n{df.dtypes}")
    return df


def inspect_missing(df):
    """Identify and report missing values in all columns."""
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': missing_pct.round(2)
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(
        'Missing %', ascending=False
    )
    print("\n--- Missing Value Report ---")
    if len(missing_df) > 0:
        print(missing_df)
    else:
        print("No missing values found.")
    return missing_df


def handle_missing_values(df):
    """
    Handle missing values with the following strategy:
    - Age: impute with median (robust to outliers)
    - Embarked: impute with mode (only 2 missing)
    - Cabin: too many missing (~77%), extract Deck then drop Cabin
    - Fare: impute with median if any missing
    """
    df = df.copy()

    # Age: impute with median grouped by Pclass (passengers in different
    # classes have different age distributions)
    age_medians = df.groupby('Pclass')['Age'].median()
    for pclass in age_medians.index:
        mask = (df['Age'].isnull()) & (df['Pclass'] == pclass)
        df.loc[mask, 'Age'] = age_medians[pclass]
    print(f"Age: imputed {df['Age'].isnull().sum()} remaining nulls with class-based median")

    # Create indicator for missing Age (might be informative)
    df['Age_Missing'] = df['Age'].isnull().astype(int)

    # Embarked: impute with mode
    embarked_mode = df['Embarked'].mode()[0]
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)
    print(f"Embarked: imputed with mode '{embarked_mode}'")

    # Fare: impute with median if missing
    if df['Fare'].isnull().sum() > 0:
        fare_median = df['Fare'].median()
        df['Fare'] = df['Fare'].fillna(fare_median)
        print(f"Fare: imputed with median {fare_median:.2f}")

    # Cabin: extract Deck letter before dropping
    df['Deck'] = df['Cabin'].apply(lambda x: str(x)[0] if pd.notna(x) else 'Unknown')
    df.drop(columns=['Cabin'], inplace=True)
    print("Cabin: extracted Deck letter, then dropped Cabin column (77% missing)")

    return df


def handle_outliers(df):
    """
    Detect and cap outliers in numerical columns (Fare, Age) using IQR method.
    """
    df = df.copy()

    for col in ['Fare', 'Age']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers_count = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"{col}: capped {outliers_count} outliers (range: [{lower:.2f}, {upper:.2f}])")

    return df


def check_consistency(df):
    """
    Fix data inconsistencies:
    - Verify Sex values are only male/female
    - Remove duplicate rows
    """
    df = df.copy()

    # Check Sex column consistency
    unique_sex = df['Sex'].unique()
    print(f"\nSex unique values: {unique_sex}")
    df['Sex'] = df['Sex'].str.lower().str.strip()
    assert set(df['Sex'].unique()).issubset({'male', 'female'}), "Unexpected Sex values!"
    print("Sex column: verified consistent (male/female only)")

    # Check for duplicates
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        df.drop_duplicates(inplace=True)
        print(f"Removed {dup_count} duplicate rows")
    else:
        print(f"No duplicate rows found")

    return df


def clean_data(input_path, output_path):
    """Main cleaning pipeline."""
    print("=" * 50)
    print("TITANIC DATA CLEANING PIPELINE")
    print("=" * 50)

    # Load
    df = load_data(input_path)

    # Inspect missing values
    inspect_missing(df)

    # Handle missing values
    df = handle_missing_values(df)

    # Handle outliers
    print("\n--- Outlier Handling ---")
    df = handle_outliers(df)

    # Check consistency
    print("\n--- Data Consistency ---")
    df = check_consistency(df)

    # Final check
    print("\n--- Final Missing Value Check ---")
    inspect_missing(df)

    # Save
    df.to_csv(output_path, index=False)
    print(f"\nCleaned data saved to: {output_path}")
    print(f"Final shape: {df.shape}")

    return df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, 'data', 'train.csv')
    output_path = os.path.join(base_dir, 'data', 'train_cleaned.csv')
    clean_data(input_path, output_path)
