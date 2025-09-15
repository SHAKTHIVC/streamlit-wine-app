# wine_train.py
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import pickle

# Load Wine dataset
wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA()),
    ('clf', RandomForestClassifier(random_state=42))
])

# Hyperparameters for GridSearch
param_grid = {
    'pca__n_components': [2, 5, 10],
    'clf__n_estimators': [50, 100],
    'clf__max_depth': [3, 5, None]
}

# GridSearchCV
grid = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1)
grid.fit(X_train, y_train)

# Best parameters & accuracy
print("Best Parameters:", grid.best_params_)
y_pred = grid.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))

# Save trained pipeline
with open('wine_pipeline.pkl', 'wb') as f:
    pickle.dump(grid.best_estimator_, f)

print("Pipeline saved as wine_pipeline.pkl")
