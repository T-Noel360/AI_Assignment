"""
Feature Selection Script for Titanic Dataset
Uses correlation analysis and tree-based feature importance to select the best features.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import os


def correlation_analysis(df, target='Survived', threshold=0.90):
    """
    Remove highly correlated features (above threshold).
    Also show correlation with target variable.
    """
    print("--- Correlation Analysis ---")

    # Correlation with target
    numeric_df = df.select_dtypes(include=[np.number])
    if target in numeric_df.columns:
        target_corr = numeric_df.corr()[target].drop(target).sort_values(
            key=abs, ascending=False
        )
        print(f"\nTop features correlated with {target}:")
        for feat, corr in target_corr.head(15).items():
            print(f"  {feat:30s}: {corr:+.4f}")

    # Find highly correlated feature pairs
    corr_matrix = numeric_df.drop(columns=[target], errors='ignore').corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        if high_corr:
            to_drop.add(col)
            print(f"\n  Highly correlated pair: {col} <-> {high_corr} (r > {threshold})")

    if to_drop:
        print(f"\nDropping highly correlated features: {to_drop}")
        df = df.drop(columns=list(to_drop))
    else:
        print(f"\nNo feature pairs with correlation > {threshold}")

    return df, to_drop


def feature_importance_analysis(df, target='Survived'):
    """
    Use Random Forest to rank feature importance.
    """
    print("\n--- Feature Importance (Random Forest) ---")

    X = df.drop(columns=[target]).select_dtypes(include=[np.number])
    y = df[target]

    # Handle any remaining NaN
    X = X.fillna(0)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)

    print("\nFeature importance ranking:")
    for i, (_, row) in enumerate(importance_df.iterrows(), 1):
        bar = '#' * int(row['Importance'] * 100)
        print(f"  {i:2d}. {row['Feature']:30s}: {row['Importance']:.4f} {bar}")

    # Cross-validation score with all features
    scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
    print(f"\nRandom Forest CV Accuracy (all features): {scores.mean():.4f} (+/- {scores.std():.4f})")

    return importance_df, rf


def select_features(df, importance_df, target='Survived', min_importance=0.01):
    """
    Select features above the minimum importance threshold.
    """
    print(f"\n--- Feature Selection (threshold: {min_importance}) ---")

    selected = importance_df[importance_df['Importance'] >= min_importance]['Feature'].tolist()
    dropped = importance_df[importance_df['Importance'] < min_importance]['Feature'].tolist()

    print(f"\nSelected features ({len(selected)}):")
    for f in selected:
        imp = importance_df[importance_df['Feature'] == f]['Importance'].values[0]
        print(f"  KEEP  {f:30s} (importance: {imp:.4f})")

    print(f"\nDropped features ({len(dropped)}):")
    for f in dropped:
        imp = importance_df[importance_df['Feature'] == f]['Importance'].values[0]
        print(f"  DROP  {f:30s} (importance: {imp:.4f})")

    # Validate with cross-validation using only selected features
    X_selected = df[selected].fillna(0)
    y = df[target]
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    scores = cross_val_score(rf, X_selected, y, cv=5, scoring='accuracy')
    print(f"\nRandom Forest CV Accuracy (selected features): {scores.mean():.4f} (+/- {scores.std():.4f})")

    return selected, dropped


def run_feature_selection(input_path, output_path):
    """Main feature selection pipeline."""
    print("=" * 50)
    print("TITANIC FEATURE SELECTION PIPELINE")
    print("=" * 50)

    df = pd.read_csv(input_path)
    print(f"Loaded engineered data: {df.shape}")

    # Correlation analysis
    df, corr_dropped = correlation_analysis(df)

    # Feature importance
    importance_df, rf = feature_importance_analysis(df)

    # Select features
    selected, dropped = select_features(df, importance_df)

    # Save final dataset with selected features + target
    final_cols = selected + ['Survived']
    df_final = df[final_cols]
    df_final.to_csv(output_path, index=False)
    print(f"\nFinal dataset saved to: {output_path}")
    print(f"Final shape: {df_final.shape}")

    return df_final, selected


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_path = os.path.join(base_dir, 'data', 'train_engineered.csv')
    output_path = os.path.join(base_dir, 'data', 'train_final.csv')
    run_feature_selection(input_path, output_path)
