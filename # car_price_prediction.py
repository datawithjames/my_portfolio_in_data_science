# car_price_prediction.py

# STEP 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# STEP 2: Load Dataset
df = pd.read_csv("CarPrice_Assignment.csv")

# STEP 3: Feature Selection
X = df[['horsepower','fueltype','doornumber','carbody','drivewheel','enginelocation',
        'wheelbase','carlength','carwidth','carheight','enginetype','cylindernumber',
        'enginesize','fuelsystem','peakrpm']]
X.columns = X.columns.str.strip()
y = df['price']

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

# STEP 4: Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# STEP 5: Define Models
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "ElasticNet": ElasticNet(),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor(),
    "SVR": SVR(),
    "KNeighbors": KNeighborsRegressor(),
    "XGBoost": XGBRegressor(verbosity=0),
    "LightGBM": LGBMRegressor(),
    "CatBoost": CatBoostRegressor(verbose=0)
}

# STEP 6: Train, Predict, Evaluate
results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results.append((name, round(mse, 2), round(r2, 4)))

# STEP 7: Display Results
results_df = pd.DataFrame(results, columns=['Model', 'MSE', 'R² Score'])
print(results_df)

