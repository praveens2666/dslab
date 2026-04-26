import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

X_train = pd.read_csv("X_train_stud.csv")
X_test = pd.read_csv("X_test_stud.csv")
y_train = pd.read_csv("y_train_stud.csv").values.ravel()
y_test = pd.read_csv("y_test_stud.csv").values.ravel()

models = {
    "Linear regression" : LinearRegression(),
    "Decision Tree":DecisionTreeRegressor(),
    "Random Forest":RandomForestRegressor(random_state=42)
}

for name,model in models.items():
    print("\nMode name : ",name)

    model.fit(X_train,y_train)
    y_pred = model.predict(X_test)

    print("MAE : ",mean_absolute_error(y_test,y_pred))
    print("Mean squared error : ",mean_squared_error(y_test,y_pred))
    print("r2 Score : ",r2_score(y_test,y_pred))

    sample = X_test.iloc[0:1]
    prediction = model.predict(sample)
    print("Sample Prediction : ",prediction[0])

poly = PolynomialFeatures(degree=2)

X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly,y_train)

poly_y_pred = poly_model.predict(X_test_poly)

print("\nMAE : ",mean_absolute_error(y_test,poly_y_pred))
print("Mean squared error : ",mean_squared_error(y_test,poly_y_pred))
print("r2 Score : ",r2_score(y_test,poly_y_pred))

sample_poly = poly.transform(sample)
poly_prediction = poly_model.predict(sample_poly)
print("Polynomial regression : ",poly_prediction[0])