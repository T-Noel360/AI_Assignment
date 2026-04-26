# Titanic Dataset Analysis: Feature Engineering & Selection

## Overview
This project analyzes the Titanic dataset from Kaggle, performing data cleaning, feature engineering, and feature selection to build a predictive model for passenger survival.

## Dataset
- **Source:** [Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
- **Files:** `data/train.csv` (891 rows, 12 columns), `data/test.csv` (418 rows)

## Project Structure
```
titanic_assignment/
├── data/
│   ├── train.csv              # Raw training data
│   ├── test.csv               # Raw test data
│   ├── train_cleaned.csv      # After data cleaning
│   ├── train_engineered.csv   # After feature engineering
│   └── train_final.csv        # After feature selection
├── notebooks/
│   └── Titanic_Feature_Engineering.ipynb  # Full analysis notebook
├── scripts/
│   ├── data_cleaning.py       # Cleaning pipeline
│   ├── feature_engineering.py # Feature creation pipeline
│   └── feature_selection.py   # Feature selection pipeline
├── README.md
└── requirements.txt
```

## How to Run

### Option 1: Jupyter Notebook (recommended)
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb
```

### Option 2: Run scripts individually
```bash
pip install -r requirements.txt
python scripts/data_cleaning.py
python scripts/feature_engineering.py
python scripts/feature_selection.py
```

## Approach

### Part 1: Data Cleaning
- **Age** (20% missing): Imputed with median grouped by Pclass
- **Embarked** (0.2% missing): Imputed with mode ('S')
- **Cabin** (77% missing): Extracted Deck letter, then dropped column
- **Outliers**: Capped Age and Fare using IQR method
- **Consistency**: Verified Sex values, checked for duplicates

### Part 2: Features Engineered
| Feature | Formula | Rationale |
|---------|---------|-----------|
| FamilySize | SibSp + Parch + 1 | Total family group size |
| IsAlone | 1 if FamilySize == 1 | Solo travelers had different survival |
| Title | Extracted from Name | Social status indicator |
| Deck | First letter of Cabin | Ship location |
| AgeGroup | Binned Age into Child/Teen/Adult/MiddleAge/Senior | Children prioritized in evacuation |
| FarePerPerson | Fare / FamilySize | Normalized fare |
| Pclass_Fare | Pclass * Fare | Class-price interaction |
| Fare_Log | log(Fare + 1) | Reduces skewness |

### Part 3: Feature Selection
- Correlation analysis removed redundant features (r > 0.9)
- Random Forest feature importance ranked all features
- 17 features selected (importance >= 1%)
- Cross-validated accuracy: ~81%

## Key Findings
1. **Gender** was the strongest survival predictor (women survived at much higher rates)
2. **Age** matters significantly (children were prioritized)
3. **Socioeconomic status** (Pclass, Fare) strongly influenced survival
4. **Family size** shows non-linear relationship: medium families survived best
5. **Title extraction** from names captures social status effectively
