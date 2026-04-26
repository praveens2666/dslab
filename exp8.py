import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,recall_score,f1_score,precision_score
import numpy as np
import cv2
import os

data=[]
labels=[]

root="Dataset"

for label,folders in enumerate(["Cat","Dog"]):
    for file in os.listdir(os.path.join(root,folders)):
        img_path = os.path.join(root,folders,file)

        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img,(64,64))
            img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            img = img/255.0
            data.append(img.flatten())
            labels.append(label)

X = np.array(data)
y = np.array(labels)

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

model = SVC(kernel="rbf")
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

print("Accuracy : ",accuracy_score(y_test,y_pred))
print("Recall : ",recall_score(y_test,y_pred,average="weighted"))
print("Precision : ",precision_score(y_test,y_pred,average="weighted"))
print("F1 Score : ",f1_score(y_test,y_pred,average="weighted"))


# -------------------------------
# 7. USER INPUT PREDICTION
# ------------------------------

img_path = input("Enter the path of the image : ")

img = cv2.imread(img_path)

if img is None:
    print("Invalid path")
else:
    img = cv2.resize(img,(64,64))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img/255.0
    img_flat = img.flatten().reshape(1,-1)
    prediction = model.predict(img_flat)

    class_labels=["Cat","Dog"]
    print("Prediction : ",class_labels[prediction[0]])