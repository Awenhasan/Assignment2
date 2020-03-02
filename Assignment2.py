# Detection of Breast cancer using the Wisconsin (Diagnostic) Data Set #changes edits making changes 

# The following libraries were used for this project: keep all imports at the top!!!

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statistics
from sklearn.preprocessing import LabelEncoder
from sklearn import preprocessing


# To open the data document that has comma-separated values I used ".csv"
# Using Panda to read the data in data frame format

def read_csv_file(filename):
    df = pd.read_csv(filename)
    return df

# check count of rows and columns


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

# print(Malignancy_inst.B)
# print(Malignancy_inst.M)


# Overall Malignant and benign diagnosis count

print("Count of Benign or Malignant is:")
#print(df['diagnosis'].value_counts())

print()

# how to create a count plot!
# sns.set(style="darkgrid")
# sns.countplot(df['diagnosis'], label='count')

# check data types:
#print(df.dtypes)

print()

#########

if __name__ == "__main__":
    df = pd.read_csv("data.csv")

    # To confirm the number of columns and rows the following code was used:
    print(" The number of samples used in this project with number of columns :", df.shape)
    print()

    print(df.head(10))

    # In panda the ".describe" can be used to gain insight into the data
    print(df.describe())

    print()

    # To ensure that there is no column with no data the "is na" function was used.
    print(df.isna().sum())

    print()
    # There appears to be an empty data column with no value /missing values which I removed from the data using:
    df_drop = df.dropna(axis=1)

    print(df_drop.shape)
    df = df_drop

    Malignancy_inst = Diagnosis(df)
    Malignancy_inst.show()


# encode categorical data values
# LabelEncoder library used and "sklearn.preprocessing" was used to import LabelEncoder
# to proceed with the following steps

labelencoder_value = LabelEncoder()
df.iloc[:, 1] = labelencoder_value.fit_transform(df.iloc[:, 1].values)
print(df.iloc[:, 1])

# print(labelencoder_value.fit_transform(df.iloc[:,1].values))

# M represented by value of 1 and B is represented by value of 0
print()
print()

# pairplot
sns.pairplot(df.iloc[:, 1:6], hue="diagnosis")
# plt.show()


# Benign cells shown in Blue (represented by 0) and malignant cells shown in Orange (represenred by 1)
#########TEST ####

sns.set(rc={"figure.figsize": (12, 10)})
cancer_plot = sns.violinplot(x="diagnosis", y="radius_mean", data=df, inner=None)
cancer_plot = sns.swarmplot(x="diagnosis", y="radius_mean", data=df, color="white", edgecolor="gray")
# plt.show()


sns.swarmplot(x="diagnosis", y="radius_mean", data=df)
# plt.show()

sns.boxplot(x="diagnosis", y="radius_mean", data=df)
# plt.show()

#############
print("7 rows ")
print(df_drop.head(8))

# Check for correlation

Get_correlation = df.iloc[:, 1: 12].corr()
# print(Get_correlation)

# create heatmap
plt.figure(figsize=(10, 10))  # To change figure size
sns.heatmap(df.iloc[:, 1: 12].corr(), annot=True)  # True statement shows correlation number associated to each cells
# if ",fmt = ".0%" added to above plot the % number shows
# plt.show()


# heatmap text
y1 = df["diagnosis"]
x1 = df[["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
         "smoothness_mean", "compactness_mean", "concavity_mean", "concave points_mean",
         "symmetry_mean", "fractal_dimension_mean", "radius_se", "texture_se", "perimeter_se",
         "area_se", "smoothness_se", "compactness_se", "concavity_se", "concave points_se", "symmetry_se",
         "fractal_dimension_se", "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
         "compactness_worst", "concavity_worst", "concave points_worst", "symmetry_worst", "fractal_dimension_worst"]]
# correlation map to find irrelevant attributes to show values of correlation coefficient between -1 to 1
f, ax = plt.subplots(figsize=(18, 18))
sns.heatmap(x1.corr(), annot=True, linewidths=.5, fmt=".1f", ax=ax)
# plt.show()

# considering a threshold of 0.90, the following attirbutes can be idenified:
correlation_plot = x1[["radius_mean", "perimeter_mean", "area_mean", "radius_worst", "perimeter_worst"]]

# Detection of cancer cells using a model
# Split the data set into independent (X) and dependent (Y) data set


X = df.iloc[:, 2:31].values  # ".values" used to get data as array, gives information on features if patient has cancer
Y = df.iloc[:, 1].values  # identifies if patient has cancer or not

# "type()" can be used to ensure that data is of array type and changed from panda data frame as its essential
# for following steps:
print(type(X))
print(type(Y))

print()
print()

# Split data into 75%training and 25% testing
from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.25, random_state=0)

# Scaling the data (Feature Scaling)
from sklearn.preprocessing import StandardScaler

Standard_Scaler = StandardScaler()  # variable was set to StandardScaler
X_train = Standard_Scaler.fit_transform(X_train)  # transform features
X_test = Standard_Scaler.fit_transform(X_test)  # transform independent data


# Creat a fucntion for models to detect cancer:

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
print()
# Testing model accuracy on data using confusion matrix

from sklearn.metrics import confusion_matrix

for i in range(len(Get_models)):
    print("Get_model", i)

    confusion_m = confusion_matrix(Y_test, Get_models[i].predict(X_test))
    True_positive = confusion_m[0][0]
    True_negative = confusion_m[1][1]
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
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score

for i in range(len(Get_models)):
    print("Get_model", i)
    print(classification_report(Y_test, Get_models[0].predict(X_test)))
    print(accuracy_score(Y_test, Get_models[0].predict(X_test)))

print()
print()
# Decision tree classifier works best in terms of accuracy, but didnt do well in training
# Random forest classifier worked best in general

# Getting prediction of Random Forest Classifier
predicted_value = Get_models[2].predict(X_test)
print("Predicted Value:")
print(predicted_value)
print()
print(Y_test)

# observed error in model , it had 2 instanced where patient had cancer and said it didnt
# variables useful for classifier
# cross validation
print()
print()

from sklearn.model_selection import KFold

kf = KFold(n_splits=3)

for train_index, test_index in kf.split([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]):
    print(train_index, test_index)


def get_score(Get_models, X_train, X_test, Y_train, Y_test):
    Get_models.fit(X_train, Y_train)
    return Get_models.score(X_test, Y_test)


from sklearn.model_selection import StratifiedKFold

folds = StratifiedKFold(n_splits=3)
scores_1 = []
