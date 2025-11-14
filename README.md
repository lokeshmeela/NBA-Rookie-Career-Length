# NBA Rookie Career Length Prediction
**Project**: Predicting NBA Rookie Career Longevity (>5 years)  
**Author**: Sai Lokesh Meela

## 📋 Project Overview

This project builds a classification system to predict whether an NBA rookie will have a career longer than 5 years based on their rookie season statistics.

Multiple machine learning models are trained and compared using F1 score as the evaluation metric. The workflow includes preprocessing, feature engineering, normalization, hyperparameter tuning (via GridSearchCV), and visual analysis.

## 📁 Files

- `main.py` – Main script for data preprocessing, model training, evaluation, and visualization.
- `nba.csv` – Input dataset (must be placed in the same directory as `main.py`).
- `results/` – Output directory for storing results and plots.
  - `figures/model_comparison.png` – Bar chart comparing F1 scores of different models.

## 🧠 Models Used

1. **K-Nearest Neighbors (KNN)**  
   - Tested with and without normalization  
   - Hyperparameters tuned: `n_neighbors`, `weights`, `metric`

2. **Random Forest**  
   - Basic and with engineered features  
   - Hyperparameters tuned: `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`

3. **Logistic Regression**  
   - Tested with different penalties: `None`, `l1`, `l2`, `elasticnet`  
   - Hyperparameter grid search on best penalty

4. **Neural Network (MLPClassifier)**  
   - Basic and with engineered features  
   - Hyperparameters tuned: `hidden_layer_sizes`, `activation`, `alpha`, `learning_rate`

## 🧪 Key Features Engineered

- `PTS_per_MIN` – Points per minute  
- `FG_Ratio` – Field goal ratio  
- `Usage` – Usage rate approximation  
- `AST_to_TOV` – Assist-to-turnover ratio  
- `STL_BLK_per_MIN` – Defensive stats per minute

## 📊 Evaluation Metric

- **F1 Score**  
Chosen for its balance between precision and recall, suitable for imbalanced datasets.

## 🖼️ Visualization

A bar chart of model F1 scores is saved to `results/figures/model_comparison.png`.

## 🚀 How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

2. Ensure `nba.csv` is in the same directory.

3. Run the script:
   ```bash
   python main.py
   ```

4. Outputs and plots will be saved in the `results/` folder.

## 📝 Summary

- Random Forest with engineered features and tuned parameters had the best performance.
- Normalization notably improved KNN performance.
- Feature engineering boosted performance of tree-based and neural network models.

## ⏱️ Runtime

Execution time is printed at the end of the script.
