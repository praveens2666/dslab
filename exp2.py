import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler

# 1. Load data

df = pd.read_csv("Titanic-Dataset.csv")

print("Shape : ",df.shape)

print(df.head())

bool_cols = df.select_dtypes(include="bool").columns
df[bool_cols] = df[bool_cols].astype(int)

# 2. EDA

print("Missing values : ",df.isnull().sum())

if "Survived" in df.columns:
    print("Class Distribution : ")
    print(df["Survived"].value_counts())

print(df.describe())

df.hist(figsize=(10,6))
plt.suptitle("Histogram")
plt.show()

plt.figure(figsize=(10,6))
sns.boxplot(data=df)
plt.xticks(rotation=45)
plt.title("Box plot")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True),cmap="coolwarm")
plt.title("Heat map")
plt.show()

# 3. preprocessing

# 3.1 Remove useless columns

for col in df.columns:
    if "id" in col.lower() or df[col].nunique() == len(df):
        df.drop(columns=[col],inplace=True)

# 3.2 Split features and target

target_col = "Survived" if "Survived" in df.columns else df.columns[-1]
X = df.drop(target_col,axis=1)
Y = df[target_col]

# 3.3 Train and test split

X_train,X_test,y_train,y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# 3.4 handle missing values

num_cols = X_train.select_dtypes(include=np.number).columns
cat_cols = X_train.select_dtypes(exclude=np.number).columns

numimputer = SimpleImputer(strategy="median")
X_train[num_cols] = numimputer.fit_transform(X_train[num_cols])
X_test[num_cols] = numimputer.transform(X_test[num_cols])

if len(cat_cols) > 0:
    catimputer = SimpleImputer(strategy="most_frequent")
    X_train[cat_cols] = catimputer.fit_transform(X_train[cat_cols])
    X_test[cat_cols] = catimputer.transform(X_test[cat_cols])

# 3.5 encoding

X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

X_train,X_test = X_train.align(X_test,join="left",axis=1,fill_value=0)

# 3.6 class imbalance

if y_train.value_counts().max() > 2 * y_train.value_counts().min():
    print("Handling class imbalance")
    over = RandomOverSampler()
    X_train,y_train = over.fit_resample(X_train,y_train)

# 3.7 Normaliztion / Scaling

scaler = StandardScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns = X_test.columns
)

# 3.8 save the dataset

X_train.to_csv("X_train.csv",index=False)
X_test.to_csv("X_test.csv",index=False)
y_train.to_csv("y_train.csv",index=False)
y_test.to_csv("y_test.csv",index=False)
print("Dataset is saved and preprocessed successfully")

full_x = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)
full_y = pd.concat([y_train, y_test], axis=0).reset_index(drop=True)

final_df = pd.DataFrame(full_x)
final_df["label"] = full_y.values

final_df.to_csv("final_preprocessed_data.csv",index=False)
print("Final Preprocessed dataset is saved")