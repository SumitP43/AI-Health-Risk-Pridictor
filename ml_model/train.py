import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.datasets import load_iris

# Load dataset
# Replace this with your actual dataset loading method
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning for RandomForest
rf = RandomForestClassifier()
param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5],
}
grid_rf = GridSearchCV(estimator=rf, param_grid=param_grid_rf, cv=3, scoring='accuracy')
grid_rf.fit(X_train, y_train)

# Evaluating RandomForest
y_pred_rf = grid_rf.predict(X_test)
print("Random Forest Classifier:")
print(classification_report(y_test, y_pred_rf))
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf)}")

# Hyperparameter tuning for XGBoost
xgboost = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
param_grid_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2]
}
grid_xgb = GridSearchCV(estimator=xgboost, param_grid=param_grid_xgb, cv=3, scoring='accuracy')
grid_xgb.fit(X_train, y_train)

# Evaluating XGBoost
y_pred_xgb = grid_xgb.predict(X_test)
print("XGBoost Classifier:")
print(classification_report(y_test, y_pred_xgb))
print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb)}")

# Feature importance visualization
plt.figure(figsize=(12, 6))
sns.barplot(x=grid_rf.best_estimator_.feature_importances_, y=X.columns)
plt.title('Feature Importance - Random Forest')
plt.show()

# Saving the models
joblib.dump(grid_rf.best_estimator_, 'random_forest_model.joblib')
joblib.dump(grid_xgb.best_estimator_, 'xgboost_model.joblib')

print("Models saved successfully.")