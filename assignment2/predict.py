import sys
import argparse
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import pickle
import joblib
import warnings
warnings.filterwarnings('ignore')


def load_saved_model(model_path='best_xgboost_model.pkl', scaler_path='scaler.pkl'):
    """
    Load saved model and scaler
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler


def predict_with_saved_model(new_data, model_path='best_xgboost_model.pkl', scaler_path='scaler.pkl'):
    """
    Make predictions using the saved model
    
    Parameters:
    -----------
    new_data : new data to make predictions on
    model_path : path to saved model
    scaler_path : path to saved scaler
    
    Returns:
    --------
    predictions : model predictions
    """
    # Load model and scaler
    model, scaler = load_saved_model(model_path, scaler_path)
    
    # Normalize new data
    new_data_norm = scaler.transform(new_data)
    
    # Make predictions
    predictions = model.predict(new_data_norm)
    
    # For classification, you might also want probabilities
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(new_data_norm)
        return predictions, probabilities
    
    return predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A program to demonstrate argparse.")

    parser.add_argument("data", type=str, help="Dataset")
    parser.add_argument("--model_path", type=str, default='best_xgboost_model.pkl')
    parser.add_argument("--scaler_path", type=str, default='scaler.pkl')

    args = parser.parse_args()

    data = pd.read_csv(args.data)
    if len(data.columns) == 54:
        data, target = data.iloc[:, :-1], data.iloc[:, -1]

    predictions = predict_with_saved_model(data, args.model_path, args.scaler_path)
    
    if len(data.columns) == 54:
        test_mse = mean_squared_error(target, predictions)
        test_r2 = r2_score(target, predictions)
        print(f"\nTesting MSE: {test_mse:.4f}")
        print(f"Testing R²: {test_r2:.4f}")
    else:
        print('Dataset dosen\'t have target column')
        print('Predictions:', predictions)

        with open('predictions.txt', 'w') as file:
            for item in predictions:
                # Write each item followed by a newline character
                file.write(f"{item}\n")