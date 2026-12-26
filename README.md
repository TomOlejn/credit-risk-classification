# Credit Risk Classification

A modular machine learning pipeline in Python that predicts loan default risk (`loan_status`) using the Credit Risk Dataset. The project compares multiple classifiers with systematic hyperparameter tuning and evaluates the winning model on a held-out test set.

## Project Structure

```text
├── data_load.py       # DataLoading class, filtering, train/val/test split & OneHotEncoder
├── model.py           # BaseModel, DecisionTreeModel, LogisticRegressionModel, RandomForestModel, ModelRating
├── main.py            # Entry point that runs all models and evaluates the leader on X_test
└── requirements.txt   # Python dependencies
```

## Preprocessing & Split
* Filters invalid employment lengths (`person_emp_length <= person_age`).
* Splits data into **60% train / 20% validation / 20% test** (`random_state=42`).
* Encodes categorical features with `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` via `ColumnTransformer`.
* `LogisticRegressionModel` additionally wraps `SimpleImputer(strategy="median")` and `StandardScaler()` in a `Pipeline` to handle missing values and feature scaling.

## Results

Models were tuned and compared on the validation set (`X_val`), with **Random Forest** selected as the leader and evaluated once on the unseen test set (`X_test`).

| Model | Split | AUC | Accuracy | Best Parameters |
| :--- | :--- | :---: | :---: | :--- |
| Decision Tree | Validation | 0.9159 | 0.9247 | `max_depth=9, max_leaf_nodes=109, min_samples_leaf=38` |
| Logistic Regression | Validation | 0.8785 | 0.8184 | `C=100, class_weight='balanced'` |
| **Random Forest** | **Validation** | **0.9361** | **0.9337** | `n_estimators=200, max_depth=16, min_samples_leaf=2` |
| **Random Forest** | **Test** | **0.9311** | **0.9355** | `n_estimators=200, max_depth=16, min_samples_leaf=2` |

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place `credit_risk_dataset.csv` inside the `data/` folder.
3. Run the pipeline:
   ```bash
   python main.py
   ```