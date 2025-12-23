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

# 1. LOAD AND PREPARE DATA
# Replace with your actual data loading code
def load_data():
    """
    Load your dataset here.
    Replace this function with your actual data loading code.
    """
    # Example: Load from CSV
    data = pd.read_csv('train.csv')
    
    return data.iloc[:, :-1], data.iloc[:, -1]

# 2. NORMALIZE DATA (0 to 1)
def normalize_data(X_train, X_test):
    """
    Normalize features to range [0, 1] using MinMaxScaler
    
    Parameters:
    -----------
    X_train : array-like, training features
    X_test : array-like, testing features
    
    Returns:
    --------
    X_train_norm : normalized training features
    X_test_norm : normalized testing features
    scaler : fitted scaler object for future use
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Fit on training data and transform both train and test
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)
    
    print(f"Normalization complete:")
    print(f"  Training shape: {X_train_norm.shape}")
    print(f"  Testing shape: {X_test_norm.shape}")
    print(f"  Features scaled to range [0, 1]")
    
    return X_train_norm, X_test_norm, scaler

# 3. FINE-TUNE XGBOOST PARAMETERS
def tune_xgboost(X_train, y_train):
    """
    Fine-tune XGBoost hyperparameters using GridSearchCV or RandomizedSearchCV
    
    Parameters:
    -----------
    X_train : training features
    y_train : training labels
    
    Returns:
    --------
    best_model : best XGBoost model
    best_params : best hyperparameters found
    """
    
    # Base model
    model = xgb.XGBRegressor(random_state=42, verbosity=0)
    scoring = 'r2'
    
    # Define parameter grid for tuning
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.1, 1],
        'reg_lambda': [1, 1.5, 2]
    }
    
    print("Starting hyperparameter tuning...")
    
    # Use RandomizedSearchCV for faster search (or GridSearchCV for exhaustive search)
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=50,  # Number of parameter settings sampled
        scoring=scoring,
        cv=5,
        verbose=1,
        n_jobs=-1,
        random_state=42
    )
    
    # Perform the search
    search.fit(X_train, y_train)
    
    print(f"\nBest parameters found: {search.best_params_}")
    print(f"Best cross-validation score: {search.best_score_:.4f}")
    
    return search.best_estimator_, search.best_params_

# 4. EVALUATE MODEL
def evaluate_model(model, X_train, y_train, X_test, y_test):
    """
    Evaluate the trained model
    
    Parameters:
    -----------
    model : trained XGBoost model
    X_train, y_train : training data
    X_test, y_test : testing data
    """
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
            
    # Training metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Training R²: {train_r2:.4f}")
    
    # Testing metrics
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    print(f"\nTesting MSE: {test_mse:.4f}")
    print(f"Testing R²: {test_r2:.4f}")

# 5. SAVE THE MODEL AND SCALER
def save_model(model, scaler, model_path='best_xgboost_model.pkl', scaler_path='scaler.pkl'):
    """
    Save the trained model and scaler for future use
    
    Parameters:
    -----------
    model : trained XGBoost model
    scaler : fitted MinMaxScaler
    model_path : path to save the model
    scaler_path : path to save the scaler
    """
    
    # Save model using pickle
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    # Save scaler
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    # Alternative: using joblib (often better for large numpy arrays)
    # joblib.dump(model, model_path)
    # joblib.dump(scaler, scaler_path)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")

# 6. LOAD SAVED MODEL
def load_saved_model(model_path='best_xgboost_model.pkl', scaler_path='scaler.pkl'):
    """
    Load saved model and scaler
    """
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    return model, scaler

# 7. PREDICTION FUNCTION (for future use)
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
    # Run the complete pipeline
    """
    Main execution pipeline
    """
    print("="*50)
    print("XGBOOST MODEL TRAINING PIPELINE")
    print("="*50)
    
    # Step 1: Load data
    print("\n1. Loading data...")
    X, y = load_data()
    print(f"   Data loaded: X shape = {X.shape}, y shape = {y.shape}")
    
    
    # Step 2: Split data
    print("\n2. Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Testing set: {X_test.shape[0]} samples")
    
    # Step 3: Normalize data
    print("\n3. Normalizing data (0 to 1)...")
    X_train_norm, X_test_norm, scaler = normalize_data(X_train, X_test)
    
    # Step 4: Fine-tune and train XGBoost
    print("\n4. Training and fine-tuning XGBoost model...")
    best_model, best_params = tune_xgboost(X_train_norm, y_train)
    
    # Step 5: Evaluate model
    print("\n5. Evaluating model performance...")
    evaluate_model(best_model, X_train_norm, y_train, X_test_norm, y_test)
    
    # Step 6: Save the best model
    print("\n6. Saving the best model...")
    save_model(best_model, scaler)
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    # Example of how to use the saved model for new predictions
    print("\n" + "="*50)
    print("EXAMPLE: MAKING NEW PREDICTIONS")
    print("="*50)
    
    # Create some example new data
    example_new_data = np.random.randn(5, X_train.shape[1])
    print(f"Example new data shape: {example_new_data.shape}")
    
    # Make predictions
    predictions = predict_with_saved_model(example_new_data)
    print(f"Predictions for new data: {predictions}")