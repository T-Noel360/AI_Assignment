# International Football Results Analysis (1872-2024)

## Overview
This project analyzes the International Football Results dataset from Kaggle, covering matches from 1872 to 2024. The analysis explores match statistics, goal patterns, home advantage, and team performance rankings.

## Dataset
- **Source:** [Kaggle - International Football Results from 1872 to 2024](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017)
- **File:** `data/results.csv`
- **Columns:** date, home_team, away_team, home_score, away_score, tournament, city, country, neutral

## Project Structure
```
football_analysis/
├── data/
│   └── results.csv          (downloaded via script)
├── notebooks/
│   └── Football_Analysis.ipynb
├── download_data.py
├── README.md
└── requirements.txt
```

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the dataset:
   ```bash
   python download_data.py
   ```
3. Open the notebook:
   ```bash
   jupyter notebook notebooks/Football_Analysis.ipynb
   ```
4. Run all cells in order (Kernel > Restart & Run All).

## Analysis Sections
1. **Basic Exploration** - Dataset size, date range, unique teams, most frequent home team
2. **Goals Analysis** - Average goals, highest scoring match, home vs away goals, most common scoreline
3. **Match Results** - Home win percentages, home advantage analysis, most successful countries
4. **Visualizations** - Histogram of goals, match outcome bar chart, top 10 teams by wins

## Key Findings
- The dataset contains 49,000+ international matches spanning over 150 years
- Home teams win significantly more often than away teams, confirming home advantage
- Home teams also score more goals on average than away teams
- Brazil ranks among the most successful international teams historically
