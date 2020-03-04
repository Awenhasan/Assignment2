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

print("in data")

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

# print(Malignancy_inst.B)
# print(Malignancy_inst.M)


def main():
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


if __name__ == '__main__':
    main()



