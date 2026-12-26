import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path

class DataLoading:

    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)

    def load(self, filename="credit_risk_dataset.csv"):
        return pd.read_csv(self.data_dir / filename)

def load_and_split_data(df, target_col="loan_status", test_size=0.2, val_size=0.25, random_state=42):
    
    df = df[df["person_emp_length"] <= df["person_age"]].reset_index(drop=True)

    df_full_train, df_test = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    df_train, df_val = train_test_split(
        df_full_train, test_size=val_size, random_state=random_state
    )

    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    y_train = df_train.pop(target_col).values
    y_val = df_val.pop(target_col).values
    y_test = df_test.pop(target_col).values

    cat_cols = df_train.select_dtypes(include=["string"]).columns.tolist()
    num_cols = df_train.select_dtypes(include=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    X_train = preprocessor.fit_transform(df_train)
    X_val = preprocessor.transform(df_val)
    X_test = preprocessor.transform(df_test)

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor