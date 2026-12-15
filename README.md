# Residential Property Price Prediction & Analytics

**QM 389 — Individual Analytics Final Project**  
Purdue University | Mitch Daniels School of Business  
**Author:** Yash Utturkar | December 2026

## Project Overview
This project develops an interactive predictive analytics application to identify the residential property characteristics most strongly associated with sale prices in Ames, Iowa.

The application supports real estate agents, buyers, and investors through data-driven property valuation and interpretable predictive insights.

## Research Question
Which residential property characteristics have the strongest associations with sale prices?

## Analytical Methodology
- Problem–Data–Insights–Deployment (PDID) Framework
- Exploratory data analysis and data preparation
- Linear Regression and Random Forest Regression
- Five-fold cross-validation and hyperparameter tuning
- Permutation feature importance
- Model performance evaluation using MAE, RMSE, and R²

## Application Features
- **Property Price Estimator:** Generate predicted residential sale prices.
- **Property Value Drivers:** Identify influential property characteristics.
- **Market Exploration:** Explore historical housing trends and relationships.
- **Model Performance:** Evaluate predictive accuracy and model limitations.

## Dataset
The Ames Housing dataset contains 1,460 residential property sales recorded between 2006 and 2010.

[Original Kaggle Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

## Technologies
Python, pandas, NumPy, scikit-learn, Streamlit, and GitHub.

## Running Locally
Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Limitations
The application is based on historical data from a single housing market. Predictions should support decision-making rather than replace professional property appraisals. Feature importance reflects predictive associations, not causal relationships.

## Deployment
Streamlit Community Cloud — application URL pending deployment.
