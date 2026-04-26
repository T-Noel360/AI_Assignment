"""
Feature Engineering Script for Titanic Dataset
Creates derived features, encodes categoricals, and applies transformations.
"""

import pandas as pd
import numpy as np
import os


def create_derived_features(df):
    """
    Create new features from existing columns:
    - FamilySize, IsAlone, Title, Deck, AgeGroup, FarePerPerson
    """
    df = df.copy()

    # FamilySize = SibSp + Parch + 1
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    print(f"FamilySize: created (range {df['FamilySize'].min()}-{df['FamilySize'].max()})")

    # IsAlone = 1 if FamilySize == 1 else 0
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    print(f"IsAlone: {df['IsAlone'].sum()} passengers traveling alone "
          f"({df['IsAlone'].mean()*100:.1f}%)")

    # Title extraction from Name
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    # Group rare titles
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Countess': 'Rare', 'Ms': 'Miss', 'Lady': 'Rare',
        'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare', 'Mme': 'Mrs',
        'Capt': 'Rare', 'Sir': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping).fillna('Rare')
    print(f"Title: extracted and grouped into {df['Title'].nunique()} categories")
    print(f"  Distribution: {dict(df['Title'].value_counts())}")

    # Age groups
    bins = [0, 12, 18, 35, 60, 100]
    labels = ['Child', 'Teen', 'Adult', 'MiddleAge', 'Senior']
    df['AgeGroup'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)
    print(f"AgeGroup: categorized into {labels}")

    # Fare per person
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    print(f"FarePerPerson: created (mean {df['FarePerPerson'].mean():.2f})")

    return df


def encode_categoricals(df):
    """
    Encode categorical features:
    - One-hot encode: Sex, Embarked, Title, Deck, AgeGroup
    - Pclass kept as ordinal (1=highest, 3=lowest)
    """
    df = df.copy()

    # One-hot encode nominal features
    nominal_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'AgeGroup']
    existing_cols = [c for c in nominal_cols if c in df.columns]

    df = pd.get_dummies(df, columns=existing_cols, drop_first=True, dtype=int)
    print(f"One-hot encoded: {existing_cols}")
    print(f"Pclass: kept as ordinal (1=first class, 2=second, 3=third)")

    return df


def create_interaction_features(df):
    """
    Create interaction features for additional insight.
    """
    df = df.copy()

    # Pclass x Fare interaction
    df['Pclass_Fare'] = df['Pclass'] * df['Fare']
    print("Pclass_Fare: Pclass * Fare interaction created")

    return df


def apply_transformations(df):
    """
    Apply log transformation to skewed features and scale numerical features.
    """
    df = df.copy()

    # Log transform Fare (right-skewed)
    df['Fare_Log'] = np.log1p(df['Fare'])
    print(f"Fare_Log: log-transformed Fare (skew before: {df['Fare'].skew():.2f}, "
          f"after: {df['Fare_Log'].skew():.2f})")

    # Log transform FarePerPerson
    df['FarePerPerson_Log'] = np.log1p(df['FarePerPerson'])
    print(f"FarePerPerson_Log: log-transformed FarePerPerson")

    return df


def engineer_features(input_path, output_path):
    """Main feature engineering pipeline."""
    print("=" * 50)
    print("TITANIC FEATURE ENGINEERING PIPELINE")
    print("=" * 50)

    df = pd.read_csv(input_path)
    print(f"Loaded cleaned data: {df.shape}")

    # Create derived features
    print("\n--- Derived Features ---")
    df = create_derived_features(df)

    # Create interaction features
    print("\n--- Interaction Features ---")
    df = create_interaction_features(df)

    # Apply transformations
    print("\n--- Feature Transformations ---")
    df = apply_transformations(df)

    # Encode categoricals
    print("\n--- Categorical Encoding ---")
    df = encode_categoricals(df)

    # Drop columns not useful for modeling
    drop_cols = ['Name', 'Ticket', 'PassengerId']
    existing_drop = [c for c in drop_cols if c in df.columns]
    df.drop(columns=existing_drop, inplace=True)
    print(f"\nDropped non-useful columns: {existing_drop}")

    # Save
    df.to_csv(output_path, index=False)
    print(f"\nEngineered data saved to: {output_path}")
    print(f"Final shape: {df.shape}")
    print(f"Final columns ({len(df.columns)}): {list(df.columns)}")

    return df


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, 'data', 'train_cleaned.csv')
    output_path = os.path.join(base_dir, 'data', 'train_engineered.csv')
    engineer_features(input_path, output_path)
