Awen Hasan 
Student ID : 150618913 
Advanced Programming for Biologists

# An approach to machine learning for cancer prediction!

The aim of this study is to use breast cancer data set (obtained from UCI Machine Learning Repository) to generate a machine learning script using Python program, the purpose of this application is to predict the presence of Benign or Malignant neoplasms based on data obtained from Fine Needle Aspiration biopsy tests. Which is one of the most common types of cancer in women worldwide, with up to 55,200 new cases each year in UK, equating to 150 cases per day (2015-17, based on cancer research UK figures). Hence early diagnosis is crucial to improve survival and prognosis outcomes. 

This application was made  by following coding concepts that were taught during the module and online resources and text-books that are shown in the reference section. 

**Local Drive Git Directory :**  **Assignment2** which contains all the files used in during this mini-project. 

**Git-Hub Directory** https://github.com/Awenhasan/Assignment2.git
user name: Awenhasan
user.email : awen94@hotmail.co.uk

## The following Libraries and import packages are required to run the application:

**Required pip's :** 
 - **pip3 install matplotlib** (Python 3 version of pip) 
 - **pip install pandas**
 - **pip install seaborn**
 - **pip install sklearn**
 

import libraries:

 - **import matplotlib.pyplot as plt**   
 - **import pandas as pd**   
 - **importseaborn as sns**   
 - **from sklearn.preprocessing import LabelEncoder**
 - **from sklearn.preprocessing import LabelEncoder**  
 - **from sklearn.metrics import classification_report**  
 - **from sklearn.metrics import accuracy_score**  
 - **from sklearn.metrics import confusion_matrix**  
 - **from sklearn.model_selection import train_test_split**  
 - **from sklearn.preprocessing import StandardScaler**  
 - **from sklearn.neighbors import KNeighborsClassifier**  
 - **from sklearn.model_selection import cross_val_score**  
 - **from sklearn.linear_model import LogisticRegression**  
 - **from sklearn.tree import DecisionTreeClassifier**  
 - **from sklearn.ensemble import RandomForestClassifier**

## Loading the data for Analysis: 

The first step was to import the data from the UCI machine learning repository , this is a link to were the raw data can be found: (https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)) 

For the purpose of this assignment the data can be found within the submitted assignment file saved as **"data.csv"** due to the data being comma separated values, pandas library is used to save the data as data-frame to transform the file content to a more ideal format to handle when using python, and stored into a variable **"Cancer_data"** this can be found in the **"DataAnalysis"** python script.


## Data Analysis in Python:

To access the data and separated into **Benign (B**) and **(Malignant)** subgroups Class method was used create two tables to gain an insight into patient records based on the diagnosis attribute. 

| sample ID  |Diagnosis  |
|--|--|
| 8510426 | B |
|  8510653| B |
|8510824|B|
|  854941| B |

Then a "main" function was defined to store all the required outputs and variables needed to run this script to make the code transferable an easy to import into other files. 

After interrogating the data I found that there was an empty empty column within the data, which was removed by using ".dropna" as it allows removal of missing values, as its important to clean and prepare data well before stepping into next parts of the code. 

A count was performed to identify the number of Benign and Malignant samples within the data set: 
| B |357  |
|--|--|
|  **M**| **212** |

This is also shown in a count plot (figure 1) using seaborn- library. please refer to the python script to view this, it was achieved by using:

    sns.set(style="darkgrid")
    sns.countplot(cancer_data['diagnosis'], label='count')

The diagnosis entry were recorded using **B** and **M** labels for Benign or Malignant neoplasms, to prepare the data for machine learning I used **Label Encoder** which is widely used in machine learning studies to transform **B** into **0** and **M** into value of **1** .

The following codes were used to do so, then it was stored into data-frame:

    label_encoder_value = LabelEncoder()
    cancer_data.iloc[:, 1] =
    label_encoder_value.fit_transform
    (cancer_data.iloc[:, 1].values)  
    print(cancer_data.iloc[:, 1])


## Getting correlation between sample groups:

The data was examined python is a useful tool as it allows rapid detection of large data set based on given requirements of clinically meaningful characteristics. Followed by creating a heat -map to view factors that has an impact on diagnosis , which shows that radius mean has a likely influence on the malignant neoplasm group. 

**This was achieved by using :**
Cancer_data stored in a variable , the "iloc[ ]", this allows accessing specific columns within the data from followed by the ".corr" and performs and analysis of the diagnosis 0 being no correlation to cancerous neoplasm to 1 being a neoplasm. 

**Correlation Heatmap:**


    plt.figure(figsize=(8, 7))  # To change figure size  
    sns.heatmap(cancer_data.iloc[:, 1: 12].corr(),
    annot=True) 
    plt.show()

## Testing Machine Learning Models on PyCharm: 
To proceed to the second part of this study please open the Machine Learning script that is provided in the assignment file saved as **"MLModels"**.

The first step was to import the "**DataAnalysis** module followed by importing the **"read_csv_file"** and **"Main"** function which allows access to functions and variables that are set in the previous script, this is a useful method to keep code script tidy. 

## Data prepration: 

The data set was split into two subgroups **"cancer_diagnosis"** variable contained the diagnosis of neoplasms while **"diagnostic_features"** variable was used to represent all the identified features per sample except for the diagnosis column. Using ".iloc" and ".values". (please refer to script )



# Splitting the data into 80% Training and 20% Testing: 

The following section was carried out using methods that are introduced in the **Hands-On Machine Learning with Scikit-Learn and TensorFlow: Concepts, Tools, and Techniques to Build Intelligent Systems**.

I decided to split the data into 80% training and 20% testing as a larger training set allows for more accuracy. 

To split the data a "train test split" function was used which is obtained from the "**sklearn.model_selection**"which is a great library for machine learning. Followed by scaling the data to ensure that all the data is on a similar standard measured scale and uniformly set to a value range. 

**The following code was used to split the data for the previously set dependent and independent variables :**

    diagnostic_features_train, diagnostic_features_test, 
    cancer_diagnosis_train, cancer_diagnosis_test =
    train_test_split\  
    (diagnostic_features, cancer_diagnosis,
    test_size=0.20, random_state=0)

## Creating a function to host 3 models to test their suitability for cancer detection: 

The **"diagnostic_features_train"** and **" cancer_diagnosis_train"** variables were used to create a function, that will test the ability of 3 different models for cancer detection using an accuracy score measure, the same random state was used across all models. 
|Model|Training Accuracy Score:  |
|--|--|
| **Logistic Regression** | 0.9912087912087912 |
|**Decision Tree Classifier** | 1.0 |
|**Random Forest Classifier**|0.9978021978021978|

**Logistic Regression :** Is a predictive analysis algorithm that uses the concept of probability, it's useful to describe relationship between one dependent variable and one or more independent variable. 

**Decision Tree Classifier :** It creates classification or regression models in a tree form, by subcategorising the data into smaller fractions. 

**Random Forest Classifier :** This method entails formation of a range of decision trees from randomly selected subsets of the given training set. 



## Building confusion matrix :
The concept of [confusion matrix](https://en.wikipedia.org/wiki/Confusion_matrix) is commonly used for statistical classification to visualise the performance of an algorithm to detect the performance of each model and rate of accurate diagnosis compared to misdiagnosis. 

**The Logistic Regression matrix showed:**
| 66 | 1 |
|--|--|
| **3** |**44**  |
True positive of 66 being probability of detection and True negative value of 44. 

While the Random Forest Classifier showed: 

|67| 0  |
|--|--|
| **3** | **44** |


Based on the confusion matrix it can be seen that the Random Forest classifier performs better compared to the other 2 methods used. 
## Cancer prediction using top 2 models:

Based on the confusion matrix score I decided to use the Decision Tree Classifier (accuracy score of 96.4%) and the Random Forest Classifier to test the patient data. 

Although these two models performed well on the accuracy test and the confusion matrix but they still appear to midiagnose a few of the Malignant samples as Benign, hence there is need for extra work and investigation on alternative models that could be used to perform better, this could also be due to the sample size. 

Across validation test was performed at 10k folds to iterate through the data set at different fold points which can be either the test set or the training set allowing a more accurate estimate of model performance and eliminating biases. 

**The following code was used for cross validation using the sklearn.neighbors library :**

    clf = KNeighborsClassifier()  
    print(cross_val_score(clf, diagnostic_features,
    cancer_diagnosis, cv=10))
The results showed a range of validation scores that require further work and improvement: 

    [0.9122807  0.87719298 0.89473684 0.96491228 
    0.94736842 0.92982456
    0.96491228 0.92982456 0.9122807  0.96428571]


## Version Control:
Version control was performed using Git and its command line on the Terminal to keep a version of the code scripts as it progressed to keep a backup, also a copy of each of the files were pushed to an online Repository on Git Hub.



## Future work:

This was an exciting opportunity to apply learned knowledge onto code writing and machine learning. This application is a work in progress and requires use of more machine learning models and algorithms that could identify a more precise diagnosis. As I noticed both models that I used to perform a prediction test against the actual data appeared to have mislabeled the samples on several occasions. 



## Work pipeline:


Project work flow which entails Data Analysis and Machine learning:

```mermaid
graph LR
A[Cancer Data --] -- Script --> B((Analysis--))
A --> C(Machine Learning-- )
B --> D{Cancer Prediction-- -}
C --> D
```


## References: 

 The Breast Cancer dataset can be found at the UCI Machine Learning repository at: https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)
 
Cancer Research UK, URL: [https://www.cancerresearchuk.org/health-professional/cancer-statistics/statistics-by-cancer-type/breast-cancer#heading-Zero] Accessed : March -2020. 

Mark Lutz, (2013). Learning Python. 5th edition. Canada : O'REILLY.  Chapter 25. Advanced Modules. p 773 - 780 , and pages 807 - 820.

Online tutorial series used : 
Author : [Tech With Tim](https://www.youtube.com/channel/UC4JX40jDee_tINbkjycV4Sg)
Video Title: # Python Machine Learning Tutorial #2 - Linear Regression p.1
URL : https://www.youtube.com/watch?v=45ryDIPHdGg
Accessed : March - 2020.
