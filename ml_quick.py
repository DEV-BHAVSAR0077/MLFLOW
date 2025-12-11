# mlflow_quick.py
import mlflow
import mlflow.sklearn
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# set experiment (creates it in tracking store)
mlflow.set_experiment("mlflow_quick_example")

# enable autolog (optional)
mlflow.sklearn.autolog()

X, y = datasets.load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with mlflow.start_run():
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    preds = lr.predict(X_test)
    acc = accuracy_score(y_test, preds)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(lr, "iris_model")
    print("Logged run with accuracy:", acc)
