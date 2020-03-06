# An approach to machine learning for cancer prediction!

# The following libraries were used for this project, please ensure that you have imported/installed them
# before running the code.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# To open the data document which has comma-separated values I used ".csv"
# Using Panda to read the data in data frame format
# The read csv file function is intended to be used when this script is imported to the Machine learning script.


def read_csv_file(filename):
    cancer_data = pd.read_csv(filename)
    return cancer_data

# Evaluating data for Benign and Malignant samples.


class Diagnosis:
    def __init__(self, cancer_data):
        if not isinstance(cancer_data, pd.DataFrame):  # Testing for TypeError to ensure data used is in data frame
            raise TypeError("It's not data frame")  # type error will be raised if input is not in data frame
        self.cancer_data = cancer_data
        self.split_BM()

    def split_BM(self):
        self.B = self.cancer_data[self.cancer_data.diagnosis == 'B']
        self.M = self.cancer_data[self.cancer_data.diagnosis == 'M']

    def show(self):
        print("Benign Samples: {}, \n Malignant Samples: {}".format(self.B, self.M))


def main():
    cancer_data = pd.read_csv("data.csv")

    # To confirm the number of columns and rows the following code was used:
    print(" The number of samples used in this project with number of columns :", cancer_data.shape)
    print()

    # There appears to be an empty data column with no value /missing values which I removed from the data using:
    print("Dropping one column from 33 to 32 columns")
    cancer_data_drop = cancer_data.dropna(axis=1)
    print(cancer_data_drop.shape)
    cancer_data = cancer_data_drop
    print()

    # Overall Malignant and benign diagnosis count
    print("Count of Benign or Malignant is:")
    print(cancer_data['diagnosis'].value_counts())

    # Count plot to visualise data.
    sns.set(style="darkgrid")
    sns.countplot(cancer_data['diagnosis'], label='count')
    print()

    # Viewing Malignant and Benign samples independently in separate tables using the Diagnosis class.
    malignancy_inst = Diagnosis(cancer_data)
    malignancy_inst.show()

    # Encoding categorical data values using LabelEncoder and sklearn library to prepare data for machine learning.
    # to proceed with the following steps

    print("Transforming Benign into 0 and Malignant into value of 1:")
    label_encoder_value = LabelEncoder()
    cancer_data.iloc[:, 1] = label_encoder_value.fit_transform(cancer_data.iloc[:, 1].values)
    print(cancer_data.iloc[:, 1])

    # Malignant samples are represented by the value of 1 and Benign samples are represented by value of 0.
    print()

    # Creating a pair plot to visualise and compare the samples based on characteristics.
    # Benign cells shown in Blue and malignant cells shown in Orange.
    sns.pairplot(cancer_data.iloc[:, 1:5], hue="diagnosis")
    plt.show()

    # Check for correlation
    print("Checking for correlation of sample characteristics")
    get_correlation = cancer_data.iloc[:, 1: 12].corr()
    print(get_correlation)

    # Creating Heatmap
    plt.figure(figsize=(8, 7))  # To change figure size
    sns.heatmap(cancer_data.iloc[:, 1: 12].corr(), annot=True)
    plt.show()
    print()

# changes made

if __name__ == '__main__':
    main()



