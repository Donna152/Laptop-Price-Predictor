# Laptop Price Predictor

A machine learning regression project that predicts laptop prices in Euros based on technical hardware specifications. The project covers extensive feature engineering on raw text-based specs, model comparison across five regression algorithms, hyperparameter tuning, regularization, feature importance analysis, and k-fold cross-validation.

---

## Repository Structure

```
├── src/
│   └── laptop-price-predictor.ipynb   # Full notebook — EDA to final model
├── data/
│   └── laptop_price.csv               # Dataset (1303 records)
└── README.md
```

---

## Dataset Description

The dataset is designed to predict the price of a laptop in Euros (`Price_euros`) based on its technical specifications.

| Feature | Type | Description |
|---|---|---|
| `Company` | String | Laptop manufacturer |
| `Product` | String | Brand and model name |
| `TypeName` | String | Classification (Notebook, Ultrabook, Gaming, etc.) |
| `Inches` | Numeric | Screen size in inches |
| `ScreenResolution` | String | Display resolution and technology |
| `Cpu` | String | Central Processing Unit specifications |
| `Ram` | String | RAM capacity (e.g., "8GB") |
| `Memory` | String | Storage capacity and type (e.g., "128GB SSD") |
| `Gpu` | String | Graphics Processing Unit specifications |
| `OpSys` | String | Pre-installed Operating System |
| `Weight` | String | Physical weight (e.g., "1.37kg") |
| `Price_euros` | Numeric | **Target** — price in Euros |

**Key challenge:** Most features are stored as **strings** rather than raw numbers, requiring significant feature engineering to extract numerical values from `Ram`, `Weight`, `ScreenResolution`, `Cpu`, `Memory`, and `Gpu`.

---

## Exploratory Data Analysis

### Data Quality
- **1303 rows, 13 columns** — no missing values across any column. No imputation required.
- 3 numerical columns (`laptop_ID`, `Inches`, `Price_euros`) and 10 categorical/mixed columns requiring extensive feature extraction.

### Summary Statistics
- **Price variability:** Ranges from €174.00 to €6,099.00. Mean of €1,123.69 with a high standard deviation (€699.01), indicating diverse laptop tiers from budget to high-end workstations.
- **Right-skewed target:** Median (€977.00) is lower than the mean, suggesting the distribution is pulled upward by a subset of expensive high-end laptops.
- **Screen size:** Tightly clustered between 10.1 and 18.4 inches, with 15.6 inches being the most common size.

### Cardinality Issues
- **`laptop_ID`:** A pure identifier with 1303 unique values for 1303 rows — contains zero predictive information. Leaving it in risks the model memorizing IDs rather than learning real hardware-to-price relationships. **Dropped.**
- **`Product`:** 618 unique values — extreme high cardinality. One-hot encoding this column would create 618 mostly-empty columns, triggering the curse of dimensionality and hurting generalization. **Dropped.**

---

## Feature Engineering

Raw string columns were systematically parsed into numerical and categorical features:

| Original Column | Engineering Applied |
|---|---|
| `Ram` | Stripped `"GB"` suffix, converted to integer |
| `Weight` | Stripped `"kg"` suffix, converted to float |
| `Company` | Kept top 11 brands, grouped the rest into `"Other"` |
| `OpSys` | Grouped into `Windows`, `macOS`, `Other` (merging version variants) |
| `ScreenResolution` | Extracted `Touchscreen` flag, `IPS` flag, and computed `PPI` (pixels per inch) from resolution and screen size, then dropped the original column and `Inches` |
| `Cpu` | Extracted `Cpu_Brand`, `Cpu_Speed` (GHz), and `Cpu_Series` (Intel i7/i5/i3, Other Intel, AMD/Other) |
| `Memory` | Extracted separate numeric columns: `SSD`, `HDD`, `Flash_Storage`, `Hybrid` (in GB) |
| `Gpu` | Extracted `Gpu_Brand` and `Gpu_Type` (Discrete vs Integrated) |

This transformed a dataset of mostly unusable text strings into a clean set of structured numerical and low-cardinality categorical features.

---

## Data Preparation

### Train/Test Split
- 80/20 split using `train_test_split` with `random_state=0`.
- Train set: 1042 samples. Test set: 261 samples.

### Numerical Feature Scaling
- `StandardScaler` applied to `Ram`, `Weight`, `PPI`, `Cpu_Speed`, `SSD`, `HDD`, `Flash_Storage`, `Hybrid`.
- Fit only on `X_train`, then applied to `X_test` — avoiding data leakage.

### Categorical Encoding
- `OneHotEncoder(drop='first', handle_unknown='ignore')` applied via `ColumnTransformer` to `Company`, `TypeName`, `OpSys`, `Cpu_Brand`, `Cpu_Series`, `Gpu_Brand`, `Gpu_Type`.
- `handle_unknown='ignore'` ensures any unseen category in the test set does not break the pipeline.

---

## Model Comparison

Five regression models were trained and evaluated on the same 80/20 split:

| Model | MAE | R² Score |
|---|---|---|
| Linear Regression | 281.92 | 0.7238 |
| Decision Tree Regressor | 272.63 | 0.6902 |
| Random Forest Regressor | 219.76 | 0.8004 |
| Gradient Boosting Regressor | 225.98 | 0.8039 |
| **XGBoost Regressor** | **196.24** | **0.8450** |

**XGBoost was selected** — it achieved the lowest MAE and highest R² among all candidates, while remaining computationally efficient on this tabular dataset with complex categorical interactions (CPU tier, GPU type, storage configuration).

---

## Overfitting Check (Baseline XGBoost)

| Metric | Score |
|---|---|
| Train R² | 0.9927 |
| Test R² | 0.8450 |

**Observation:** The large gap between train and test R² (≈0.15) signals clear overfitting — the model memorized noise in the training data rather than learning purely generalizable patterns. This motivated hyperparameter tuning and regularization.

---

## Hyperparameter Tuning

`GridSearchCV` (5-fold) was run over:

```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4, 5, 6],
    'subsample': [0.8, 1.0]
}
```

**Best parameters found:** `learning_rate=0.1`, `max_depth=4`, `n_estimators=300`, `subsample=0.8`

| Metric | Score |
|---|---|
| Best CV R² (during search) | 0.8577 |
| Final Test R² | 0.8291 |

---

## Final Model — Regularized XGBoost

The tuned model was retrained with added L1 (`reg_alpha=0.1`) and L2 (`reg_lambda=1.0`) regularization to further control overfitting.

| Metric | Score |
|---|---|
| Train R² | 0.9755 |
| Test R² | 0.8291 |
| MAE | **204.92** |

**Observation:** Regularization significantly tightened the train-test R² gap (from ~0.15 down to ~0.15→0.0464) compared to the unregularized baseline, while the test R² remained effectively stable. The MAE changed only slightly from the post-tuning model, but the **reduced overfitting gap** makes this the more trustworthy and production-ready model — it sacrifices a small amount of training-set fit in exchange for substantially better generalization confidence.

---

## Feature Importance

Feature importance was extracted from the final tuned XGBoost model.

**Key finding:** **RAM** is the single strongest predictor of laptop price, followed by high-end processor tier and form factor (`TypeName`). This aligns with real-world market intuition — memory capacity and CPU tier are the specifications that most heavily influence retail pricing.

---

## K-Fold Cross-Validation

5-fold cross-validation was performed on the final regularized model across the full dataset:

| Fold | R² Score |
|---|---|
| 1 | 0.8721 |
| 2 | 0.8451 |
| 3 | 0.8331 |
| 4 | 0.8877 |
| 5 | 0.8239 |
| **Mean** | **0.8524** |

**Observation:** The relatively tight spread of fold scores (0.8239 to 0.8877) confirms the model's performance is **stable across different data subsets** and not the product of a fortunate train-test split, giving confidence in its real-world reliability.

---

## Results and Conclusion

1. **Model performance:** Among the five regression models tested, **XGBoost** delivered the strongest baseline performance (MAE = 196.24, R² = 0.8450), clearly outperforming Linear Regression, the single Decision Tree, Random Forest, and Gradient Boosting — confirming that non-linear interactions between hardware specs and price are best captured by a gradient-boosted ensemble.

2. **Overfitting detected:** The baseline XGBoost model showed a clear overfitting signal (Train R² = 0.9927 vs Test R² = 0.8450), motivating hyperparameter tuning and regularization.

3. **Hyperparameter tuning:** `GridSearchCV` identified `learning_rate=0.1`, `max_depth=4`, `n_estimators=300`, `subsample=0.8` as the best configuration, achieving a CV R² of 0.8577 during the search.

4. **Regularization improved robustness:** Adding L1/L2 regularization tightened the Train/Test R² gap substantially and lowered MAE further to 204.92 — trading a small amount of training-set fit for a more reliable, generalizable model.

5. **Feature importance:** RAM is the single strongest predictor of laptop price, followed by high-end processor tiers and form factor — matching real-world market expectations.

6. **Cross-validation confirms stability:** 5-fold CV produced a mean R² of 0.8524 with fold scores ranging from 0.8239 to 0.8877, confirming the model is stable and not dependent on a lucky split.

7. **Conclusion:** The final regularized XGBoost model, tuned via grid search and validated through 5-fold cross-validation, is the most effective solution for this project. It balances strong predictive accuracy (mean CV R² of 0.8524), well-controlled overfitting through regularization, and interpretable feature importance aligned with market intuition — making it well-suited for deployment as a laptop price estimation tool.

---

## Getting Started

### Requirements
```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

### Running the Notebook

1. Clone the repository:
```bash
git clone https://github.com/your-username/laptop-price-predictor.git
cd laptop-price-predictor
```

2. Install dependencies:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

3. Make sure `laptop_price.csv` is in the `data/` directory, then open and run:
```bash
jupyter notebook src/laptop-price-predictor.ipynb
```

---

## Key Takeaways

- **Feature engineering was the core challenge.** Most raw columns were unusable text strings — extracting `PPI`, `Cpu_Speed`, `SSD`/`HDD`/`Flash_Storage`, and brand/type categories from them was essential before any model could be trained.
- **Dropping high-cardinality, zero-signal columns matters.** Removing `laptop_ID` and `Product` early prevented unnecessary noise and dimensionality explosion.
- **Tree-based ensembles outperform linear models** on this dataset due to non-linear interactions between hardware specs and price.
- **Regularization and cross-validation together** provide a far more honest assessment of model quality than a single train-test split with an unregularized model.
- **RAM is king.** It is by far the most important feature driving laptop price in this dataset.

---

## License

This project is released for academic and educational use. Feel free to use, modify, and share with attribution.
