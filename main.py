from data_load import DataLoading, load_and_split_data
from model import DecisionTreeModel, LogisticRegressionModel, RandomForestModel, ModelRating

df = DataLoading(data_dir=r"C:\Projekt\CreditRiskDataset\data").load()
X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = load_and_split_data(df)

models = {
    "Decision Tree": DecisionTreeModel(),
    "Logistic Regression": LogisticRegressionModel(),
    "Random Forest": RandomForestModel()
}

rating = ModelRating(models)
best_name, best_model = rating.run(X_train, y_train, X_val, y_val)

#Final test
test_auc, test_results = best_model.evaluate(X_test, y_test)
best_model.report(f"{best_name} (TEST)", test_auc, test_results)

test_results.to_csv("test_results.csv", index=False)