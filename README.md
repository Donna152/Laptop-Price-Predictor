# 💻 Laptop Price Predictor

A machine learning web app that predicts laptop prices (in Euros) based on brand, specs (RAM, CPU, GPU, storage, display), and other configuration details. Built with scikit-learn and deployed as an interactive Streamlit app.

**🔗 Live Demo:** [donna7-laptop-price-predictor.streamlit.app](https://donna7-house-price-predictor.streamlit.app)


---

## 📌 Overview

This project builds a regression pipeline that estimates a laptop's market price from its technical specifications. Raw spec strings (screen resolution, memory, CPU, weight) are parsed into structured numerical and categorical features, twelve different regression algorithms are trained and compared, and the best-performing model is fine-tuned with hyperparameter search before being bundled into a deployable pipeline.

## ✨ Features

- 💻 Select the brand, laptop type, RAM, weight, touchscreen/IPS display, screen resolution, screen size, CPU, GPU brand, storage configuration, and operating system
- 💰 Get an instant estimated price in Euros
- 📊 Final model selected after comparing 12 regression algorithms, then tuned with `GridSearchCV`
- 🔗 End-to-end scikit-learn `Pipeline` (encoding + model) for consistent predictions

## 🖼️ Screenshots

Screenshots of the app in action are available in the [`Results`](./Results) folder.

## 🧠 How It Works

### 1. Dataset

The project uses **`laptop_price.csv`** (in the [`dataset`](./dataset) folder) — a collection of **1,303 laptop listings** with the following raw columns:

| Column | Description |
|---|---|
| `Price_euros` | **(Target)** Market value of the laptop in Euros |
| `Company` | Manufacturer/brand |
| `Product` | Specific model name |
| `TypeName` | Category/form factor (Ultrabook, Notebook, Gaming, etc.) |
| `Inches` | Screen size in inches |
| `ScreenResolution` | Display resolution and panel technology |
| `Cpu` | Processor brand, model, and clock speed |
| `Ram` | Installed RAM |
| `Memory` | Storage configuration (HDD/SSD/Hybrid/Flash, single or dual) |
| `Gpu` | Graphics card brand and model |
| `OpSys` | Operating system |
| `Weight` | Laptop weight |

### 2. Data Cleaning

- Dropped the `laptop_ID` index column
- `Ram` — stripped the `"GB"` suffix and cast to integer
- `Weight` — stripped the `"kg"` suffix and cast to float
- Checked and confirmed no duplicate rows and no missing values

### 3. Exploratory Data Analysis (EDA)

- Visualized the distribution of `Price_euros` and screen size (`Inches`)
- Compared average price by `Company` and `TypeName` via bar plots
- Examined the relationship between screen size and price via scatter plot

### 4. Feature Engineering

Several raw text fields were parsed into structured, model-ready features:

- **`Touchscreen`** and **`Ips`** — binary flags extracted from `ScreenResolution` by checking for `"Touchscreen"` / `"IPS"` substrings
- **`ppi` (pixels per inch)** — screen resolution (`X_res`, `Y_res`) was parsed out of `ScreenResolution`, then combined with `Inches` using the standard PPI formula: `sqrt(X_res² + Y_res²) / Inches`. This single density metric captures resolution and screen size together and correlates more strongly with price than either raw component, so `ScreenResolution`, `Inches`, `X_res`, and `Y_res` were dropped afterward
- **`Cpu_Brand`** — the CPU string was reduced to its first 3 words, then bucketed into `Intel Core i7`, `Intel Core i5`, `Intel Core i3`, `Other Intel Processor`, or `AMD Processor`
- **`Memory` → storage features** — the messy `Memory` column (e.g. `"256GB SSD +  1TB HDD"`) was parsed into up to two storage "layers," each flagged for HDD/SSD/Hybrid/Flash Storage type and capacity; capacities were then aggregated into total `HDD`, `SSD`, `Hybrid`, and `Flash_Storage` columns (`Hybrid` and `Flash_Storage` were later dropped — negligible correlation with price)
- **`Gpu_Brand`** — extracted from the first word of the `Gpu` string; the small number of ARM-based GPU listings were dropped as an edge case
- **`OS`** — the many `OpSys` values were bucketed into `Windows`, `Mac`, or `Others/No OS/Linux`
- **`Product`** was dropped (too high-cardinality / redundant with `Company` + `TypeName` + specs)
- The **target variable** was **log-transformed** (`np.log(Price_euros)`) to correct its right-skewed distribution and stabilize variance before training

### 5. Feature Encoding

Categorical features (`Company`, `TypeName`, `Cpu_Brand`, `Gpu_Brand`, `OS`) are transformed using **One-Hot Encoding** (`OneHotEncoder`, dropping the first category to avoid multicollinearity) via a `ColumnTransformer`; remaining numerical features pass through unchanged.

### 6. Model Selection

Twelve regression algorithms were trained (each wrapped in an identical encoding pipeline) and compared on **R²** and **MAE** (on the log-transformed target):

| Model | R² Score | MAE |
|---|---|---|
| Linear Regression | 0.8023 | 0.2123 |
| Ridge Regression | 0.8085 | 0.2095 |
| Lasso Regression | 0.8024 | 0.2124 |
| KNN | 0.7945 | 0.2006 |
| Decision Tree | 0.8185 | 0.1959 |
| SVM (RBF) | 0.5481 | 0.3272 |
| **Random Forest** | **0.8842** | **0.1618** |
| Extra Trees | 0.8851 | 0.1618 |
| AdaBoost | 0.7807 | 0.2398 |
| Gradient Boosting | 0.8763 | 0.1607 |
| XGBoost | 0.8750 | 0.1612 |
| Voting Regressor (RF + GBDT + XGB) | 0.8866 | 0.1594 |
| Stacking Regressor (RF + GBDT + XGB → Ridge) | 0.8764 | 0.1668 |

While the Voting Regressor scored marginally higher, **Random Forest was selected as the final model** — it delivers virtually identical accuracy to the more complex ensembles while offering faster inference, simpler deployment, and a lighter architecture for the web app.

### 7. Hyperparameter Tuning

A `GridSearchCV` (5-fold CV, scoring on R²) was run over the Random Forest's `n_estimators`, `max_samples`, `max_features`, and `max_depth`. The best configuration (`n_estimators=300`, `max_depth=15`, `max_features=0.6`, `max_samples=0.6`) improved performance to:

- **Tuned R² score: 0.8911**
- **Tuned MAE: 0.1575**

### 8. Deployment Preparation

The final tuned pipeline and processed dataset are serialized with `pickle`:

| File | Contents |
|---|---|
| `pipe.pkl` | Full trained pipeline (One-Hot Encoding + tuned Random Forest model) |
| `df.pkl` | Processed laptop dataframe, used to populate dropdown/input options (brands, CPU types, GPU brands, etc.) in the app |

The Streamlit app loads both files at startup — `df.pkl` to populate the input fields, and `pipe.pkl` to make predictions (remembering that the model predicts the **log** of price, so its output must be exponentiated back with `np.exp()` to get the final Euro price).

## 🛠️ Tech Stack

- **Python**
- **pandas / numpy** — data cleaning and feature engineering
- **scikit-learn** — `OneHotEncoder`, `ColumnTransformer`, `Pipeline`, `GridSearchCV`, and a wide range of regressors (Linear, Ridge, Lasso, KNN, Decision Tree, SVM, Random Forest, Extra Trees, AdaBoost, Gradient Boosting, Voting, Stacking)
- **xgboost** — gradient boosting classifier evaluated during model selection
- **matplotlib / seaborn** — exploratory data analysis
- **Streamlit** — web app frontend
- **pickle** — model/data serialization

## 📁 Project Structure

```
laptop-price-predictor/
├── app.py                          # Streamlit frontend
├── laptop_price_predictor.ipynb    # Data cleaning, EDA, feature engineering & model-building notebook
├── pipe.pkl                        # Serialized trained pipeline (encoder + tuned Random Forest model)
├── df.pkl                          # Serialized processed laptop dataframe (for input options)
├── dataset/                        # Raw dataset (laptop_price.csv)
├── Results/                        # Screenshots of app results
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Donna152/laptop-price-predictor.git
   cd laptop-price-predictor
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Make sure `pipe.pkl` and `df.pkl` are present in the project root. If not, run through `laptop_price_predictor.ipynb` to regenerate them from `dataset/laptop_price.csv`.

4. Run the app locally:
   ```bash
   streamlit run app.py
   ```

5. Open the URL shown in your terminal (typically `http://localhost:8501`).

## 🌐 Deployment

This app is built to be deployed on **Streamlit Community Cloud**.

To deploy your own copy:
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your GitHub account.
3. Select the repository, branch, and `app.py` as the entry point.
4. Deploy — Streamlit Cloud will install dependencies from `requirements.txt` automatically.

## 📓 Notebook

`laptop_price_predictor.ipynb` contains the full, step-by-step pipeline used to build this system:
- Dataset loading and exploration
- Data cleaning (`Ram`/`Weight` unit stripping, duplicate/null checks)
- Exploratory data analysis (price distributions, brand/type comparisons, screen size relationships)
- Feature engineering (`Touchscreen`, `Ips`, `ppi`, `Cpu_Brand`, storage layer parsing, `Gpu_Brand`, `OS` bucketing, log-transforming the target)
- Feature/target split and train-test split
- One-Hot Encoding setup with `ColumnTransformer`
- Training and comparison of 12 regression algorithms (including Voting and Stacking ensembles)
- Hyperparameter tuning of the selected Random Forest model with `GridSearchCV`
- Serialization of the final `pipe.pkl` and `df.pkl` used by the Streamlit app

## 🔮 Possible Improvements

- Explore additional ensemble stacking configurations, since Voting Regressor edged out the tuned Random Forest slightly
- Engineer more granular CPU/GPU tier features (e.g. generation, VRAM) for finer-grained price sensitivity
- Add confidence intervals or prediction ranges alongside the point estimate
- Expand the dataset with more recent laptop models and price points

## 📄 License

This project is intended for educational and portfolio purposes. The dataset used is the [Laptop Price Dataset](https://www.kaggle.com/datasets/muhammetvarl/laptop-price), publicly available on Kaggle.
