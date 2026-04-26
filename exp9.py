import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score,classification_report

df = pd.read_csv("train.csv")

df = df[['text','sentiment']]

df = df.dropna()

X = df['text']
y = df['sentiment']

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42
)

tfidf = TfidfVectorizer(stop_words="english")
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf,y_train)

y_pred = model.predict(X_test_tfidf)

print("Accuracy : ",accuracy_score(y_test,y_pred))
print("Classification Report : ")
print(classification_report(y_test,y_pred))

test_input = input("Enter the sentence: ")

sample = tfidf.transform([test_input])
pred = model.predict(sample)

print("Prediction : ",pred[0])