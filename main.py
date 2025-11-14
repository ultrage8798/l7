#svm;support vector machine

from sklearn import datasets
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

cancer_dict = datasets.load_breast_cancer()

data = pd.DataFrame(cancer_dict.data)
data.columns = cancer_dict.feature_names
data["isCancer"] = cancer_dict.target

print(data.head())
print(data.info())

y = data["isCancer"]
data.drop("isCancer", axis = 1)
x = data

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

plt.title("Cancer Dataset")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()