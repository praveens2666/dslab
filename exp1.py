import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("Titanic-Dataset.csv")

num_df = df.select_dtypes(include=np.number)

print("Numerical columns : ",num_df.columns.tolist())

for col in num_df.columns:

    print("\ncolumn : ",col)

    col_data = num_df[col].dropna()

    mean = col_data.mean()
    med = col_data.median()
    mode = col_data.mode()[0] if not col_data.mode().empty else "No Mode"
    print("\nCentral Tendancy : ")
    print("Mean : ",mean)
    print("Median: ",med)
    print("Mode : ",mode)

    var = col_data.var()
    std = col_data.std()
    iqr = col_data.quantile(0.75) - col_data.quantile(0.25)
    range = col_data.max()-col_data.min()
    print("\nDispersion : ")
    print("Range : ",range)
    print("Variance :",var)
    print("Standard Deviation :",std)
    print("Inter Quartile Range :",iqr)

    skew = stats.skew(col_data)
    kurt = stats.kurtosis(col_data)

    if(skew > 0):
        print("Positively skewed")
    elif(skew < 0):
        print("Negatively skewed")
    else:
        print("Symmetric")
    
    if(kurt > 0):
        print("LeptoKurtic (Peak Values and presence of outliers)")
    elif(kurt < 0):
        print("Platykurtic (Flat)")
    else:
        print("MesoKurtic (normal bell shaped)")
