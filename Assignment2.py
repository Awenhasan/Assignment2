# Detection of Breast cancer using the Wisconsin (Diagnostic) Data Set
# Required pip's : pip3 install matplotlib (Python 3 version of pip), pip install pandas, pip install seaborn
# and pip install sklearn.

# The following libraries were used for this project, please ensure that you have imported/installed them
# before running the code.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import unittest

# To open the data document that has comma-separated values I used ".csv"
# Using Panda to read the data in data frame format


def read_csv_file(filename):
    df = pd.read_csv(filename)
    return df

# Evaluating data for Benign and Malignant samples.


class Diagnosis:
    def __init__(self, df):
        if not isinstance(df, pd.DataFrame):  # Testing for type error to ensure that the data used is in data frame
            raise TypeError("It's not data frame")  # type error will be raised if input is not in data frame
        self.df = df
        self.split_BM()

    def split_BM(self):
        self.B = self.df[self.df.diagnosis == 'B']
        self.M = self.df[self.df.diagnosis == 'M']

    def show(self):
        print("Benign Samples: {}, \n Malignant Samples: {}".format(self.B, self.M))


if __name__ == "__main__":
    df = pd.read_csv("data.csv")

    # To confirm the number of columns and rows the following code was used:
    print(" The number of samples used in this project with number of columns :", df.shape)
    print()

    # There appears to be an empty data column with no value /missing values which I removed from the data using:
    df_drop = df.dropna(axis=1)
    print(df_drop.shape)
    df = df_drop

    # Overall Malignant and benign diagnosis count
    print("Count of Benign or Malignant is:")
    print(df['diagnosis'].value_counts())

    # Count plot to visualise data.
    sns.set(style="darkgrid")
    sns.countplot(df['diagnosis'], label='count')

    print()
    # Viewing Malignant and Benign samples independently in separate tables using the Diagnosis class.
    Malignancy_inst = Diagnosis(df)
    Malignancy_inst.show()

    # Encoding categorical data values using LabelEncoder and sklearn library to prepare data for machine learning.
    # to proceed with the following steps

    labelEncoder_value = LabelEncoder()
    df.iloc[:, 1] = labelEncoder_value.fit_transform(df.iloc[:, 1].values)
    print(df.iloc[:, 1])

    # Malignant samples are represented by the value of 1 and Benign samples are represented by value of 0.

    # Creating a pair plot to visualise and compare the samples.
    # Benign cells shown in Blue and malignant cells shown in Orange.
    sns.pairplot(df.iloc[:, 1:6], hue="diagnosis")
    plt.show()

    # Check for correlation
    print("Checking for correlation of sample characteristics")
    Get_correlation = df.iloc[:, 1: 12].corr()
    print(Get_correlation)

    # Creating Heatmap
    plt.figure(figsize=(10, 10))  # To change figure size
    sns.heatmap(df.iloc[:, 1: 12].corr(), annot=True)
    plt.show()

# Detection of cancer cells using a model
# Splitting the data set into independent (X) and dependent (Y) data set:

X = df.iloc[:, 2:31].values  # ".values" used to get data as array, gives information on features if patient has cancer
Y = df.iloc[:, 1].values  # identifies if patient has cancer or not

# "type()" can be used to ensure that data is of array type and changed from panda data frame as its essential
# for following steps:
print(type(X))
print(type(Y))

print()

# Split data into 80%training and 20% testing

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.20, random_state=0)

# Scaling the data (Feature Scaling)

Standard_Scaler = StandardScaler()  # variable was set to StandardScaler
X_train = Standard_Scaler.fit_transform(X_train)  # transform features
X_test = Standard_Scaler.fit_transform(X_test)  # transform independent data


# Create a function for models to detect cancer:

def models(X_train, Y_train):
    from sklearn.linear_model import LogisticRegression  # using logistic regression
    log = LogisticRegression(random_state=0)
    log.fit(X_train, Y_train)

    # followed by decision tree
    from sklearn.tree import DecisionTreeClassifier
    tree = DecisionTreeClassifier(criterion="entropy", random_state=0)
    tree.fit(X_train, Y_train)

    # Random Forest Classifier
    from sklearn.ensemble import RandomForestClassifier
    forest = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
    forest.fit(X_train, Y_train)

    # print Model accuracy using scoring
    print("[0] Logistic Regression Training Accuracy", log.score(X_train, Y_train))
    print("[1] Decision Tree Classifier Training Accuracy", tree.score(X_train, Y_train))
    print("[2] Random Forest Classifier Training Accuracy", forest.score(X_train, Y_train))

    return log, tree, forest


# Getting all models
print("Testing Models")
Get_models = models(X_train, Y_train)

print()

# Testing model accuracy on data using confusion matrix

for i in range(len(Get_models)):
    print("Get_model", i)

    confusion_m = confusion_matrix(Y_test, Get_models[i].predict(X_test))
    True_negative = confusion_m[0][0]
    True_positive = confusion_m[1][1]
    False_negative = confusion_m[1][0]
    False_positive = confusion_m[0][1]

    print(confusion_m)
    print("Testing Accuracy =",
          (True_positive + True_negative) / (True_positive + True_negative + False_negative + False_positive))
    print()

# Returns true positive ,false positive,True negative and True positive value of each model
# Model 0 shows logistic regression at 95%
# Decision Tree classifier 93.7% accuracy on testing data
# Random Forest classifier shows 96.5% accuracy on testing the data which is the highest accuracy rate.

# Alternative way of getting matrix of models

for i in range(len(Get_models)):
    print("Get_model", i)
    print(classification_report(Y_test, Get_models[0].predict(X_test)))
    print(accuracy_score(Y_test, Get_models[0].predict(X_test)))

print()
# Decision tree classifier works best in terms of accuracy, but didnt do well in training
# Random forest classifier worked best in general

# Getting prediction of Random Forest Classifier
predicted_value = Get_models[2].predict(X_test)
print('Predicted Value using Random Forest Classifier:')
print(predicted_value)
print()
print(Y_test)

# observed error in model , it had 2 instanced where patient had cancer and said it didnt
print()
predicted_value = Get_models[1].predict(X_test)
print('Predicted Value using Decision Tree Classifier :')
print(predicted_value)
print()
print(Y_test)

# Cross-validation to check for accuracy of data using 5 folds check for this import functions usage.

from sklearn.neighbors import KNeighborsClassifier

clf = KNeighborsClassifier()
from sklearn.model_selection import cross_val_score
print(cross_val_score(clf, X, Y, cv=5))



