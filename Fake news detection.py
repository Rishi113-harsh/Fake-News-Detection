import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
import re
import string
from colorama import Fore, Style, init
data_fake = pd.read_csv('Fake.csv')
data_true = pd.read_csv('True.csv')
data_fake.head()
print(Fore.RED +"These are the total number of rows and columns present in the fake dataset."+ Style.RESET_ALL)
print(data_fake.head)
data_true.head()
print(Fore.MAGENTA +"These are the total number of rows and columns present in the true dataset."+ Style.RESET_ALL)
print(data_true.head)
data_fake["class"] = 0
data_true["class"] = 1
data_fake.shape,data_true.shape
data_fake_manual_testing = data_fake.tail(10)
for i in range(23480,23470,-1):
    data_fake.drop([i], axis=0, inplace=True)
    data_true_manual_testing = data_true.tail(10)
for i in range(21416,21406,-1):
    data_true.drop([i], axis=0, inplace=True)
data_fake.shape, data_true.shape
data_fake_manual_testing.loc[:, 'class'] = 0
data_true_manual_testing.loc[:, 'class'] = 1
print(Fore.RED + "10 rows and 5 columns of fake dataset:",Style.RESET_ALL)
print(data_fake_manual_testing.head(10))
print(Fore.MAGENTA + "10 rows and 5 columns of true dataset:",Style.RESET_ALL)
print(data_true_manual_testing.head(10))
data_merge = pd.concat([data_fake,data_true], axis=0)
data_merge.head(10)
data_merge.columns
data = data_merge.drop(['title','subject','date'],axis=1)
data.isnull().sum()
data = data.sample(frac=1)
print("Index: Original:\n ",data.head())
data.reset_index(inplace=True)
data.drop(['index'], axis=1, inplace=True)
data.columns
print("Index: New:\n ",data.head())
def wordopt(text):
    text = text.lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub('\n', ' ', text)
    text = re.sub('\w*\d\w*', '', text)
    text = re.sub(' +', ' ', text)
    return text
data['text']= data['text'].apply(wordopt)
x = data['text']
y = data['class']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)
from sklearn.feature_extraction.text import TfidfVectorizer
vectorization = TfidfVectorizer()
x_train_vectorized = vectorization.fit_transform(x_train)
x_test_vectorized = vectorization.transform(x_test)
from sklearn.linear_model import LogisticRegression
LR = LogisticRegression()
LR.fit(x_train_vectorized, y_train)
pred_lr = LR.predict(x_test_vectorized)
print("Logistic regression accuracy score and performance metrics are:\n")
print("accuracy score:",LR.score(x_test_vectorized, y_test))
print("performance metrics:\n" ,classification_report(y_test, pred_lr))
from sklearn.tree import DecisionTreeClassifier
DT = DecisionTreeClassifier()
DT.fit(x_train_vectorized, y_train)
pred_dt = DT.predict(x_test_vectorized)
print("Decision Tree accuracy score and performance metrics are:\n")
print("accuracy score:",DT.score(x_test_vectorized, y_test))
print("performance metrics:\n" ,classification_report(y_test, pred_dt))
from sklearn.ensemble import GradientBoostingClassifier
GB=GradientBoostingClassifier(random_state = 0)
GB.fit(x_train_vectorized, y_train)
pred_gb = GB.predict(x_test_vectorized)
print("Gradient Boosting accuracy score and performance metrics are:\n")
print("accuracy score:",GB.score(x_test_vectorized, y_test))
print("performance metrics:\n" ,classification_report(y_test, pred_gb))
from sklearn.ensemble import RandomForestClassifier
RF=RandomForestClassifier(random_state=0)
RF.fit(x_train_vectorized, y_train)
pred_rf = RF.predict(x_test_vectorized)
print("Random Forest accuracy score and performance metrics are:\n")
print("accuracy score:",RF.score(x_test_vectorized, y_test))
print("performance metrics:\n" ,classification_report(y_test, pred_rf))
def output_lable(n):
    if n == 0:
        return "Fake News"
    elif n == 1:
        return "Not A Fake News"
def manual_testing(news):
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    new_xv_test = vectorization.transform(new_x_test)
    pred_LR = LR.predict(new_xv_test)
    pred_DT = DT.predict(new_xv_test)
    pred_GB = GB.predict(new_xv_test)
    pred_RF = RF.predict(new_xv_test)
    return print("\n\nLR Prediction: {} \nDT Prediction: {} \nGB Prediction: {} \nRF Prediction: {}".format(
            output_lable(pred_LR[0]),
            output_lable(pred_DT[0]),
            output_lable(pred_GB[0]),
            output_lable(pred_RF[0]))
        )
news = str(input())
manual_testing(news)

















