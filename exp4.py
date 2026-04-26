import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score,recall_score,f1_score,precision_score,confusion_matrix,classification_report

X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()
y_test = pd.read_csv("y_test.csv").values.ravel()

models = {
    "Logistic Regression" : LogisticRegression(max_iter=1000),
    "Random Forest ":RandomForestClassifier(),
    "Descision Tree ":DecisionTreeClassifier()
}

for name,model in models.items():

    print("\nName :",model)
    model.fit(X_train,y_train)

    y_pred = model.predict(X_test)

    print("Accuracy : ",accuracy_score(y_test,y_pred))
    print("Recall Score :",recall_score(y_test,y_pred,average='weighted'))
    print("Precision : ",precision_score(y_test,y_pred,average='weighted'))
    print("F1 score: ",f1_score(y_test,y_pred,average="weighted"))

    print("Confusion matrix")
    print(confusion_matrix(y_test,y_pred))

    print("Classification report")
    print(classification_report(y_test,y_pred))

    sample = X_test.iloc[0:1]
    prediction = model.predict(sample)
    print("Sample Prediction : ",prediction[0])
