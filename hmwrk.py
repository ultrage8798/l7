from sklearn import datasets
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("heart.csv")

print(data.head())
print(data.info())

x = data[["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"]]
y = data["target"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2, random_state =50)

from sklearn import svm
classifier = svm.SVC(kernel = "linear")
classifier.fit(x_train,y_train)
y_predict = classifier.predict(x_test)

from sklearn.metrics import accuracy_score, confusion_matrix
accuracy = accuracy_score(y_test,y_predict)
accuracy=accuracy*100
print(accuracy)

matrix = confusion_matrix(y_test,y_predict)
sns.heatmap(matrix, annot = True, fmt = "d")

plt.title("Heart")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
