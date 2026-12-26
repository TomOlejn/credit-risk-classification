import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score

path = "C:\Projekt\CreditRiskDataset\data\credit_risk_dataset.csv"
df = pd.read_csv(path)


df = df[df["person_emp_length"] <= df["person_age"]].reset_index(drop=True)



df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

y_train = df_train["loan_status"].values
y_val = df_val["loan_status"].values
y_test = df_test["loan_status"].values

del df_train["loan_status"]
del df_val["loan_status"]
del df_test["loan_status"]



cat_cols = df_train.select_dtypes(include=['string']).columns.tolist()
num_cols = df_train.select_dtypes(include=['number']).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
)

X_train = preprocessor.fit_transform(df_train)
X_val = preprocessor.transform(df_val)
X_test = preprocessor.transform(df_test)

dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)



optimal_max_depth={}

for depth in range(1, 15):
    tree = DecisionTreeClassifier(max_depth=depth)
    tree.fit(X_train, y_train)
    tree_pred = tree.predict_proba(X_val)[:,1]
    auc = roc_auc_score(y_val, tree_pred)

    optimal_max_depth[depth] = auc
optimal_max_depth = sorted(optimal_max_depth.items(), key=lambda item: item[1], reverse=True)[:1]

optimal_max_leaf_nodes = {}

for node in range(90, 120, 1):
    tree = DecisionTreeClassifier(max_leaf_nodes=node)
    tree.fit(X_train, y_train)

    tree_pred = tree.predict_proba(X_val)[:,1]
    auc = roc_auc_score(y_val, tree_pred)

    optimal_max_leaf_nodes[node] = auc
    #optimal_max_leaf_nodes[node] = auc
    #print(f"{node}: {auc}")
optimal_max_leaf_nodes = sorted(optimal_max_leaf_nodes.items(), key=lambda item: item[1], reverse=True)[:1]


optimal_min_samples_leaf = {}

for leaf in range(1, 50, 1):
    tree = DecisionTreeClassifier(min_samples_leaf=leaf)
    tree.fit(X_train, y_train)

    tree_pred = tree.predict_proba(X_val)[:,1]
    auc = roc_auc_score(y_val, tree_pred)

    optimal_min_samples_leaf[leaf] = auc
    #optimal_min_samples_leaf[node] = auc
    #print(f"{node}: {auc}")
optimal_min_samples_leaf = sorted(optimal_min_samples_leaf.items(), key=lambda item: item[1], reverse=True)[:1]


optimal_max_depth = dict(optimal_max_depth)
optimal_max_leaf_nodes = dict(optimal_max_leaf_nodes)
optimal_min_samples_leaf = dict(optimal_min_samples_leaf)

params = {
    "max_depth": list(optimal_max_depth)[0],
    "max_leaf_nodes": list(optimal_max_leaf_nodes)[0],
    "min_samples_leaf": list(optimal_min_samples_leaf)[0]
}


opt_model = DecisionTreeClassifier(**params)

opt_model.fit(X_train, y_train)
opt_model_pred = opt_model.predict_proba(X_val)[:,1]
auc = roc_auc_score(y_val, opt_model_pred)

results = pd.DataFrame({
    'Predicted percentage': (opt_model_pred * 100),
    'Prediction': (opt_model_pred >= 0.5).astype(int),
    'Actual': y_val
    }
)
results["Correct"] = results['Prediction'] == results["Actual"]

print(results)
print(f"Mean: {results["Correct"].mean()}")
print(f"Sum Predictions: {(results["Prediction"] == 1).sum()}")
print(f"Sum Actual: {(results["Actual"] == 1).sum()}")