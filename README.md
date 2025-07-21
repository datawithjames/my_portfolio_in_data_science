# Car Price Prediction

This project uses various machine learning regression models to predict car prices based on multiple features.

## Dataset

- Source: `CarPrice_Assignment.csv`

## Features Used

- horsepower, fueltype, doornumber, carbody, drivewheel, enginelocation, wheelbase, carlength, carwidth, carheight, enginetype, cylindernumber, enginesize, fuelsystem, peakrpm

## Models Evaluated

- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet
- Decision Tree
- Random Forest
- Support Vector Regression
- K-Nearest Neighbors
- XGBoost
- LightGBM
- CatBoost

## Evaluation Metrics

- Mean Squared Error (MSE)
- R² Score

## Setup

1. Install requirements:
    ```
    pip install -r requirements.txt
    ```

2. Run the script:
    ```
    python car_price_prediction.py
    ```

---

## Output Sample

| Model            | MSE     | R² Score |
|------------------|---------|----------|
| RandomForest     | 12345.6 | 0.9123   |
| LinearRegression | 14567.8 | 0.8811   |
| ...              | ...     | ...      |

---