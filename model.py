import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

class BaseModel:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.model = None
        self.params = {}

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def evaluate(self, X, y, threshold=0.5):
        probs = self.model.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, probs)

        results = pd.DataFrame(
            {
                "Predicted percentage": (probs * 100).round(2),
                "Prediction": (probs >= threshold).astype(int),
                "Actual": y,
            }
        )
        results["Correct"] = results["Prediction"] == results["Actual"]
        return auc, results

    def report(self, name, auc, results):
        print(f"\n=== {name} ===")
        print(f"Best params: {self.params}")
        print(f"AUC: {auc:.4f}")
        print(f"Accuracy: {results['Correct'].mean():.4f}")
        print(f"Sum of Predicted 1: {(results['Prediction'] == 1).sum()}")
        print(f"Sum of Actual 1: {(results['Actual'] == 1).sum()}")


class DecisionTreeModel(BaseModel):
    def tune(self, X_train, y_train, X_val, y_val):
        optimal_max_depth = {}

        for depth in range(1, 15):
            tree = DecisionTreeClassifier(max_depth=depth)
            tree.fit(X_train, y_train)
            tree_pred = tree.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, tree_pred)

            optimal_max_depth[depth] = auc
        optimal_max_depth = sorted(optimal_max_depth.items(), key=lambda item: item[1], reverse=True)[:1]

        optimal_max_leaf_nodes = {}

        for node in range(90, 120, 1):
            tree = DecisionTreeClassifier(max_leaf_nodes=node)
            tree.fit(X_train, y_train)

            tree_pred = tree.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, tree_pred)

            optimal_max_leaf_nodes[node] = auc
        optimal_max_leaf_nodes = sorted(optimal_max_leaf_nodes.items(), key=lambda item: item[1], reverse=True)[:1]

        optimal_min_samples_leaf = {}

        for leaf in range(1, 50, 1):
            tree = DecisionTreeClassifier(min_samples_leaf=leaf)
            tree.fit(X_train, y_train)

            tree_pred = tree.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, tree_pred)

            optimal_min_samples_leaf[leaf] = auc
        optimal_min_samples_leaf = sorted(optimal_min_samples_leaf.items(), key=lambda item: item[1], reverse=True)[:1]

        optimal_max_depth = dict(optimal_max_depth)
        optimal_max_leaf_nodes = dict(optimal_max_leaf_nodes)
        optimal_min_samples_leaf = dict(optimal_min_samples_leaf)

        self.params = {
            "max_depth": list(optimal_max_depth)[0],
            "max_leaf_nodes": list(optimal_max_leaf_nodes)[0],
            "min_samples_leaf": list(optimal_min_samples_leaf)[0],
        }

        self.model = DecisionTreeClassifier(**self.params)
        return self.params


class LogisticRegressionModel(BaseModel):
    def _build_pipeline(self, **params):
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=self.random_state, **params)),
            ]
        )

    def tune(self, X_train, y_train, X_val, y_val):
        optimal_C = {}
        for c in [0.001, 0.01, 0.1, 1, 10, 100]:
            model = self._build_pipeline(C=c)
            model.fit(X_train, y_train)
            preds = model.predict_proba(X_val)[:, 1]
            optimal_C[c] = roc_auc_score(y_val, preds)
        best_C = max(optimal_C, key=optimal_C.get)

        optimal_class_weight = {}
        for cw in [None, "balanced"]:
            model = self._build_pipeline(C=best_C, class_weight=cw)
            model.fit(X_train, y_train)
            preds = model.predict_proba(X_val)[:, 1]
            optimal_class_weight[cw] = roc_auc_score(y_val, preds)
        best_cw = max(optimal_class_weight, key=optimal_class_weight.get)

        self.params = {
            "C": best_C,
            "class_weight": best_cw,
        }

        self.model = self._build_pipeline(**self.params)
        return self.params


class RandomForestModel(BaseModel):
    def tune(self, X_train, y_train, X_val, y_val):
        optimal_n_estimators = {}
        for n in [50, 100, 150, 200]:
            rf = RandomForestClassifier(
                n_estimators=n, random_state=self.random_state, n_jobs=-1
            )
            rf.fit(X_train, y_train)
            preds = rf.predict_proba(X_val)[:, 1]
            optimal_n_estimators[n] = roc_auc_score(y_val, preds)
        best_n = max(optimal_n_estimators, key=optimal_n_estimators.get)

        optimal_max_depth = {}
        for depth in [None, 8, 12, 16, 20]:
            rf = RandomForestClassifier(
                n_estimators=best_n,
                max_depth=depth,
                random_state=self.random_state,
                n_jobs=-1,
            )
            rf.fit(X_train, y_train)
            preds = rf.predict_proba(X_val)[:, 1]
            optimal_max_depth[depth] = roc_auc_score(y_val, preds)
        best_depth = max(optimal_max_depth, key=optimal_max_depth.get)

        optimal_min_samples_leaf = {}
        for leaf in [1, 2, 5, 10]:
            rf = RandomForestClassifier(
                n_estimators=best_n,
                max_depth=best_depth,
                min_samples_leaf=leaf,
                random_state=self.random_state,
                n_jobs=-1,
            )
            rf.fit(X_train, y_train)
            preds = rf.predict_proba(X_val)[:, 1]
            optimal_min_samples_leaf[leaf] = roc_auc_score(y_val, preds)
        best_leaf = max(optimal_min_samples_leaf, key=optimal_min_samples_leaf.get)

        self.params = {
            "n_estimators": best_n,
            "max_depth": best_depth,
            "min_samples_leaf": best_leaf,
        }

        self.model = RandomForestClassifier(
            **self.params, random_state=self.random_state, n_jobs=-1
        )
        return self.params


class ModelRating:
    def __init__(self, models):
        self.models = models
        self.best_name = None
        self.best_model = None
        self.best_auc = -1

    def run(self, X_train, y_train, X_val, y_val):
        for name, m in self.models.items():
            m.tune(X_train, y_train, X_val, y_val)
            m.fit(X_train, y_train)
            auc, results = m.evaluate(X_val, y_val)
            m.report(name, auc, results)

            if auc > self.best_auc:
                self.best_auc = auc
                self.best_name = name
                self.best_model = m

        print(f"\n>>> Leader: {self.best_name} (AUC: {self.best_auc:.4f})")
        return self.best_name, self.best_model