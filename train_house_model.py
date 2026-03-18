import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train():
    df = pd.read_csv('Dataset/House_price.csv')

    # Drop identifier column if present
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])

    if 'Price' not in df.columns:
        raise ValueError("Expected target column 'Price' in House_price.csv")

    X = df.drop(columns=['Price'])
    y = pd.to_numeric(df['Price'], errors='coerce')

    numeric_features = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt']
    numeric_features = [c for c in numeric_features if c in X.columns]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop'
    )

    model = Ridge(alpha=1.0, random_state=42)
    pipeline = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])
    pipeline.fit(X_train, y_train)

    # Evaluate
    pred_test = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, pred_test)
    # Some sklearn builds don't support squared=; compute RMSE manually for compatibility
    rmse = float(np.sqrt(mean_squared_error(y_test, pred_test)))
    r2 = r2_score(y_test, pred_test)
    print(f"House model — Test MAE: {mae:.2f}")
    print(f"House model — Test RMSE: {rmse:.2f}")
    print(f"House model — Test R2: {r2:.4f}")

    raw_feature_names = list(X.columns)
    X_train_raw = X_train.to_numpy()
    X_test_raw = X_test.to_numpy()
    y_test_arr = y_test.to_numpy()

    try:
        processed_feature_names = pipeline.named_steps['preprocess'].get_feature_names_out().tolist()
    except Exception:
        processed_feature_names = None

    artifacts = {
        'pipeline': pipeline,
        'raw_feature_names': raw_feature_names,
        'processed_feature_names': processed_feature_names,
        'X_train_raw': X_train_raw,
        'X_test_raw': X_test_raw,
        'y_test': y_test_arr
    }

    with open('models/house_model.pkl', 'wb') as f:
        pickle.dump(artifacts, f)

    print("House model artifacts saved to models/house_model.pkl")


if __name__ == "__main__":
    print("Starting house price model training...")
    train()

