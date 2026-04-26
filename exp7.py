import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

df = pd.read_csv("Walmart.csv")

if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"],errors="coerce")
    df = df.sort_values("Date")
    df.set_index("Date",inplace=True)
    print("Using date")
else:
    print("Using range as date")

num_cols = df.select_dtypes(include="number").columns
data = df["Weekly_Sales"]

print(data.shape)

if not isinstance(data.index,pd.DatetimeIndex):
    data.index = range(len(data))


plt.plot(data)
plt.title("time series data")
plt.show()

train_size = int(len(data)*0.8)
train = data[:train_size]
test = data[train_size:]

arima = ARIMA(train,order=(1,1,1))
model_fit = arima.fit()

print("Summary : ")
print(model_fit.summary())

model_forecast = model_fit.forecast(steps=len(test))

plt.figure(figsize=(10,5))

plt.plot(test, label="Actual", marker='o')
plt.plot(model_forecast, label="Predicted", linestyle='--')

plt.legend()
plt.title("ARIMA Forecast vs Actual")
plt.show()