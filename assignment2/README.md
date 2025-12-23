Best parameters found: {'subsample': 0.9, 'reg_lambda': 1, 'reg_alpha': 0.1, 'n_estimators': 300, 'max_depth': 7, 'learning_rate': 0.1, 'gamma': 0, 'colsample_bytree': 1.0}
Best cross-validation score: 1.0000

5. Evaluating model performance...

==================================================
MODEL EVALUATION
==================================================
Training MSE: 0.0001
Training R²: 1.0000

Testing MSE: 0.0002
Testing R²: 1.0000

6. Saving the best model...

Model saved to: best_xgboost_model.pkl
Scaler saved to: scaler.pkl

==================================================
PIPELINE COMPLETED SUCCESSFULLY!
==================================================

==================================================
EXAMPLE: MAKING NEW PREDICTIONS
==================================================
Example new data shape: (5, 53)
Predictions for new data: [1.027038   0.4514201  0.05274915 2.0123305  1.7043593 ]