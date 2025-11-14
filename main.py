"""
NBA Rookie Career Length Prediction
Project 
"""

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.impute import SimpleImputer
import time
import os
import warnings
import sys

# Completely suppress ALL warnings - this is stronger than warnings.filterwarnings("ignore")
# Redirect stdout during imports
original_stdout = sys.stdout
sys.stdout = open(os.devnull, 'w')

# Silence all warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

# Create directories for outputs
os.makedirs('results', exist_ok=True)
os.makedirs('results/figures', exist_ok=True)

# Set random seed for reproducibility
np.random.seed(42)

# Set styling for better visualizations
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12

# Restore stdout
sys.stdout = original_stdout

# Start timing
start_time = time.time()

# Load the dataset
data = pd.read_csv('nba.csv')

# Data Preprocessing Functions
def preprocess_data(data, add_features=True, normalize=True):
    """
    Preprocess the data for model training.
    """
    # Create a copy to avoid modifying the original dataframe
    df = data.copy()
    
    # Fill missing values
    if '3P%' in df.columns and df['3P%'].isnull().sum() > 0:
        # For players who didn't attempt 3-pointers, set their 3P% to the median
        mask = df['3PA'] == 0
        df.loc[mask, '3P%'] = df.loc[~mask, '3P%'].median()
        
        # For remaining NaN values, use simple imputation
        imputer = SimpleImputer(strategy='median')
        df['3P%'] = imputer.fit_transform(df[['3P%']])
    
    # Feature engineering
    if add_features:
        # Efficiency metrics
        df['PTS_per_MIN'] = df['PPT'] / df['MIN']  # Points per minute
        df['FG_Ratio'] = df['FGM'] / df['FGA']     # Alternative to FG%
        df['Usage'] = (df['FGA'] + 0.44 * df['FTA'] + df['TOV']) / df['MIN']  # Usage rate approximation
        df['AST_to_TOV'] = df['AST'] / (df['TOV'] + 0.1)  # Assist-to-turnover ratio (avoid division by zero)
        df['STL_BLK_per_MIN'] = (df['STL'] + df['BLK']) / df['MIN']  # Defensive stats per minute
    
    # Remove name column for machine learning
    X = df.drop(['Name', 'TAR'], axis=1)
    y = df['TAR']
    
    # Train-test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Normalize features
    if normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X.columns

# Function to evaluate a model
def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """
    Train and evaluate a model.
    """
    # Suppress output during fitting
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate F1 score
    f1 = f1_score(y_test, y_pred)
    
    # Restore stdout
    sys.stdout = original_stdout
    
    print(f"{model_name}: F1 Score = {f1:.4f}")
    
    return f1, model

# Function to perform grid search for hyperparameter tuning
def grid_search_model(model, param_grid, X_train, y_train, model_name, cv=10):
    """
    Perform grid search for hyperparameter tuning.
    """
    # Suppress output during grid search
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    # Restore stdout
    sys.stdout = original_stdout
    
    print(f"{model_name} Best parameters: {grid_search.best_params_}")
    print(f"{model_name} Best F1 score (CV): {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

# Function to visualize model comparison
def visualize_model_comparison(models_dict):
    """
    Create and save a visualization comparing model performances.
    """
    # Convert to DataFrame and sort
    model_df = pd.DataFrame(list(models_dict.items()), columns=['Model', 'F1 Score'])
    model_df = model_df.sort_values('F1 Score', ascending=False)
    
    # Plot model comparison
    plt.figure(figsize=(14, 8))
    bars = sns.barplot(x='F1 Score', y='Model', hue='Model', data=model_df, palette='viridis', legend=False)
    
    # Add value labels to the bars
    for i, bar in enumerate(bars.patches):
        plt.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2, 
                f'{bar.get_width():.4f}', ha='left', va='center')
    
    plt.title('Model Comparison by F1 Score', fontsize=16)
    plt.xlabel('F1 Score', fontsize=14)
    plt.ylabel('Model', fontsize=14)
    plt.tight_layout()
    plt.savefig('results/figures/model_comparison.png', dpi=300, bbox_inches='tight')

# --- Main execution ---
print("NBA ROOKIE CAREER LENGTH PREDICTION")

# 1. Prepare data with original features (no normalization)
X_train_orig, X_test_orig, y_train, y_test, feature_names = preprocess_data(
    data, add_features=False, normalize=False
)

# 2. Prepare data with original features (with normalization)
X_train_norm, X_test_norm, _, _, _ = preprocess_data(
    data, add_features=False, normalize=True
)

# 3. Prepare data with additional features (with normalization)
X_train_feat, X_test_feat, _, _, feat_names = preprocess_data(
    data, add_features=True, normalize=True
)

# Dictionary to store model F1 scores
models_f1 = {}

# --- Model 1: K-Nearest Neighbors ---
print("\nMODEL 1: K-NEAREST NEIGHBORS")

# KNN without normalization
knn_base = KNeighborsClassifier(n_neighbors=5)
knn_f1_base, _ = evaluate_model(knn_base, X_train_orig, X_test_orig, y_train, y_test, "KNN (without normalization)")
models_f1["KNN (without normalization)"] = knn_f1_base

# KNN with normalization
knn_norm = KNeighborsClassifier(n_neighbors=5)
knn_f1_norm, _ = evaluate_model(knn_norm, X_train_norm, X_test_norm, y_train, y_test, "KNN (with normalization)")
models_f1["KNN (with normalization)"] = knn_f1_norm

# Grid search for KNN
knn_param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 13, 15],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}

knn_best = grid_search_model(
    KNeighborsClassifier(),
    knn_param_grid,
    X_train_norm,
    y_train,
    "KNN"
)

knn_f1_best, _ = evaluate_model(knn_best, X_train_norm, X_test_norm, y_train, y_test, "KNN (best parameters)")
models_f1["KNN (best parameters)"] = knn_f1_best

# --- Model 2: Random Forest ---
print("\nMODEL 2: RANDOM FOREST")

# Basic Random Forest
rf_base = RandomForestClassifier(random_state=42)
rf_f1_base, _ = evaluate_model(rf_base, X_train_orig, X_test_orig, y_train, y_test, "Random Forest (basic)")
models_f1["Random Forest (basic)"] = rf_f1_base

# Random Forest with additional features
rf_feat = RandomForestClassifier(random_state=42)
rf_f1_feat, rf_model = evaluate_model(rf_feat, X_train_feat, X_test_feat, y_train, y_test, "Random Forest (with additional features)")
models_f1["Random Forest (with additional features)"] = rf_f1_feat

# Grid search for Random Forest
rf_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

rf_best = grid_search_model(
    RandomForestClassifier(random_state=42),
    rf_param_grid,
    X_train_feat,
    y_train,
    "Random Forest"
)

rf_f1_best, rf_best_model = evaluate_model(rf_best, X_train_feat, X_test_feat, y_train, y_test, "Random Forest (best parameters)")
models_f1["Random Forest (best parameters)"] = rf_f1_best

# --- Model 3: Logistic Regression ---
print("\nMODEL 3: LOGISTIC REGRESSION")

# Test different regularization penalties
penalties = [None, 'l1', 'l2', 'elasticnet']
lr_results = {}

for penalty in penalties:
    # Some solvers are required for specific penalties
    if penalty is None:
        solver = 'newton-cg'
    elif penalty == 'l1':
        solver = 'liblinear'
    elif penalty == 'elasticnet':
        solver = 'saga'
    else:
        solver = 'lbfgs'
        
    C_value = 1.0  # Default regularization strength
    
    # For elasticnet, we need an l1_ratio
    if penalty == 'elasticnet':
        lr = LogisticRegression(penalty=penalty, solver=solver, C=C_value, l1_ratio=0.5, random_state=42, max_iter=1000)
    elif penalty is None:
        lr = LogisticRegression(penalty=penalty, solver=solver, random_state=42, max_iter=1000)
    else:
        lr = LogisticRegression(penalty=penalty, solver=solver, C=C_value, random_state=42, max_iter=1000)
    
    # Train and evaluate the model
    f1, model = evaluate_model(lr, X_train_norm, X_test_norm, y_train, y_test, f"Logistic Regression (penalty='{penalty}')")
    lr_results[penalty] = (f1, model)
    models_f1[f"Logistic Regression (penalty='{penalty}')"] = f1

# Find the best penalty
best_penalty = max(lr_results.items(), key=lambda x: x[1][0])[0]
best_lr_f1, best_lr_model = lr_results[best_penalty]

print(f"\nBest Logistic Regression penalty: '{best_penalty}' with F1 score: {best_lr_f1:.4f}")

# Grid search for Logistic Regression with the best penalty
if best_penalty is None:
    lr_param_grid = {
        'solver': ['newton-cg', 'lbfgs', 'sag']
    }
    lr_base = LogisticRegression(penalty=best_penalty, random_state=42, max_iter=1000)
elif best_penalty == 'elasticnet':
    lr_param_grid = {
        'C': [0.1, 1.0, 10.0],
        'l1_ratio': [0.2, 0.5, 0.8]
    }
    lr_base = LogisticRegression(penalty=best_penalty, solver='saga', random_state=42, max_iter=1000)
else:
    lr_param_grid = {
        'C': [0.1, 0.5, 1.0, 5.0, 10.0]
    }
    solver = 'liblinear' if best_penalty == 'l1' else 'lbfgs'
    lr_base = LogisticRegression(penalty=best_penalty, solver=solver, random_state=42, max_iter=1000)

lr_best = grid_search_model(
    lr_base,
    lr_param_grid,
    X_train_norm,
    y_train,
    f"Logistic Regression (penalty='{best_penalty}')"
)

lr_f1_best, lr_best_model = evaluate_model(lr_best, X_train_norm, X_test_norm, y_train, y_test, "Logistic Regression (best parameters)")
models_f1["Logistic Regression (best parameters)"] = lr_f1_best

# --- Model 4: Neural Network ---
print("\nMODEL 4: NEURAL NETWORK")

# Basic neural network
mlp_base = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)
mlp_f1_base, _ = evaluate_model(mlp_base, X_train_norm, X_test_norm, y_train, y_test, "Neural Network (basic)")
models_f1["Neural Network (basic)"] = mlp_f1_base

# Neural network with additional features
mlp_feat = MLPClassifier(hidden_layer_sizes=(100,), max_iter=1000, random_state=42)
mlp_f1_feat, _ = evaluate_model(mlp_feat, X_train_feat, X_test_feat, y_train, y_test, "Neural Network (with additional features)")
models_f1["Neural Network (with additional features)"] = mlp_f1_feat

# Grid search for Neural Network
mlp_param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
    'activation': ['relu', 'tanh'],
    'alpha': [0.0001, 0.001, 0.01],
    'learning_rate': ['constant', 'adaptive']
}

mlp_best = grid_search_model(
    MLPClassifier(max_iter=1000, random_state=42),
    mlp_param_grid,
    X_train_norm,
    y_train,
    "Neural Network"
)

mlp_f1_best, mlp_best_model = evaluate_model(mlp_best, X_train_norm, X_test_norm, y_train, y_test, "Neural Network (best parameters)")
models_f1["Neural Network (best parameters)"] = mlp_f1_best

# Visualize model comparison
visualize_model_comparison(models_f1)

# --- Model Comparison ---
print("\nMODEL COMPARISON")

# Sort models by F1 score
sorted_models = sorted(models_f1.items(), key=lambda x: x[1], reverse=True)

print("\nModels ranked by F1 score:")
for i, (model_name, f1) in enumerate(sorted_models):
    print(f"{i+1}. {model_name}: {f1:.4f}")

# Summary of key findings
print("\nSUMMARY OF FINDINGS")

# Best model
best_model_name, best_f1 = sorted_models[0]
print(f"\nBest performing model: {best_model_name} with F1 score of {best_f1:.4f}")

# Effect of normalization on KNN
norm_effect = knn_f1_norm - knn_f1_base
print(f"\nEffect of normalization on KNN: {norm_effect:.4f} ({'+' if norm_effect > 0 else ''}{norm_effect*100:.2f}%)")

# Effect of additional features
print(f"\nEffect of additional features:")
print(f"Random Forest: {rf_f1_feat - rf_f1_base:.4f} ({'+' if rf_f1_feat > rf_f1_base else ''}{(rf_f1_feat - rf_f1_base)*100:.2f}%)")
print(f"Neural Network: {mlp_f1_feat - mlp_f1_base:.4f} ({'+' if mlp_f1_feat > mlp_f1_base else ''}{(mlp_f1_feat - mlp_f1_base)*100:.2f}%)")

# End timing
end_time = time.time()
print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")