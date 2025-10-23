import mlflow
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)

with mlflow.start_run():
    model = RandomForestClassifier(n_estimators=10)
    model.fit(Xtr, ytr)
    preds = model.predict(Xte)
    acc = accuracy_score(yte, preds)

mlflow.log_param('n_estimators', 10)
mlflow.log_metric('accuracy', acc)
mlflow.sklearn.log_model(model, 'rf_model')

print(acc)