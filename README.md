# Olist E-Commerce Revenue, Trend & Cohort Retention Analysis

Python and Pandas analysis of the Brazilian E-Commerce (Olist) dataset covering data preparation, monthly revenue and order trends by state and category, and repeat purchase / cohort retention.

## What This Project Covers
1. **Data Preparation (`01_prepare_data.py`):** Filters to delivered orders, aggregates payments at the order level before joining to avoid duplicates, and prepares clean order and item datasets.
2. **Monthly Trends (`02_monthly_trends.py`):** Tracks monthly item revenue, freight, GMV, and distinct order counts across states and categories, flagging incomplete boundary months so trends are read cleanly across **Jan 2017 – Aug 2018**.
3. **Cohort Retention (`03_cohort_retention.py`):** Measures overall repeat purchase rate (3.00% across 93,358 `customer_unique_id`s), monthly retention, and 90-day / 180-day repeat rates while accounting for right-censored recent cohorts.

## How to Run Locally
1. Download the 9 Olist CSV files from Kaggle and place them in your local working folder (ignored by Git via `.gitignore`).
2. Activate your virtual environment (`source venv/bin/activate`) and ensure `pandas`, `numpy`, `matplotlib`, `seaborn`, and `plotly` are installed.
3. Run `python 01_prepare_data.py`, `python 02_monthly_trends.py`, and `python 03_cohort_retention.py`.
