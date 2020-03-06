from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from DataAnalysis import read_csv_file
import DataAnalysis

# The above last import is inplace if user wishes to run the full application
# from this module followed by uncommenting Data Analysis main provided bellow.

# DataAnalysis.main() -> uncomment if you wish to run the whole application from this script, as the Machine learning
# script function is dependent on the Data Analysis.

# Detection of cancer cells using sklearn for a model based approach

cancer_data = read_csv_file('data.csv')

# Encoding categorical data values using LabelEncoder from sklearn library to prepare the data for machine learning.
label_encoder_value = LabelEncoder()
cancer_data.iloc[:, 1] = label_encoder_value.fit_transform(cancer_data.iloc[:, 1].values)
print(cancer_data.iloc[:, 1])

# Splitting the data set into independent and dependent data set which contains diagnosis features and labels:
diagnostic_features = cancer_data.iloc[:, 2:31].values
cancer_diagnosis = cancer_data.iloc[:, 1].values  # Identifies patient's neoplasm type

# Split data into 80%training and 20% testing

diagnostic_features_train, diagnostic_features_test, cancer_diagnosis_train, cancer_diagnosis_test = train_test_split\
    (diagnostic_features, cancer_diagnosis, test_size=0.20, random_state=0)

# Scaling the data based on feature Scales to a similar standard to enhance accuracy

Standard_scaler = StandardScaler()  # variable was set to StandardScaler
diagnostic_features_train = Standard_scaler.fit_transform(diagnostic_features_train)  # transform features
diagnostic_features_test = Standard_scaler.fit_transform(diagnostic_features_test)  # transform independent data

# Create a function for models to detect cancer:


def models(diagnostic_features_train,cancer_diagnosis_train):
    # using logistic regression
    logreg = LogisticRegression(random_state=0)
    logreg.fit(diagnostic_features_train, cancer_diagnosis_train)

    # followed by decision tree
    tree = DecisionTreeClassifier(criterion="entropy", random_state=0)
    tree.fit(diagnostic_features_train, cancer_diagnosis_train)

    # Random Forest Classifier
    forest = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
    forest.fit(diagnostic_features_train, cancer_diagnosis_train)

    print("Model Training Accuracy using scoring system")
    print("[0] Logistic Regression Score:", logreg.score(diagnostic_features_train, cancer_diagnosis_train))
    print("[1] Decision Tree Classifier Score:", tree.score(diagnostic_features_train, cancer_diagnosis_train))
    print("[2] Random Forest Classifier Score:", forest.score(diagnostic_features_train, cancer_diagnosis_train))

    return logreg, tree, forest


def main():
    print("Testing Model Accuracy Score")
    get_models = models(diagnostic_features_train, cancer_diagnosis_train)

    print()

    # Building a confusion matrix to test model accuracy
    for i in range(len(get_models)):
        print("Get_model", i)
        confusion_m = confusion_matrix(cancer_diagnosis_test, get_models[i].predict(diagnostic_features_test))
        true_negative = confusion_m[0][0]
        true_positive = confusion_m[1][1]
        false_negative = confusion_m[1][0]
        false_positive = confusion_m[0][1]

        print(confusion_m)
        print()
        print("Testing Accuracy =",
              (true_positive + true_negative) / (true_positive + true_negative + false_negative + false_positive))
        print()

    # Returns true positive ,false positive,True negative and True positive value of each model

    # Alternative way of getting matrix of models is to use the classification report approach:

    for j in range(len(get_models)):
        print("Get_model", j)
        print(classification_report(cancer_diagnosis_test, get_models[0].predict(diagnostic_features_test)))
        print(accuracy_score(cancer_diagnosis_test, get_models[0].predict(diagnostic_features_test)))
        print()

    # Decision tree classifier works best in terms of accuracy, but didn't do well in training
    # Random forest classifier worked best in general

    # Getting prediction of Random Forest Classifier
    predicted_value = get_models[2].predict(diagnostic_features_test)
    print('Predicted Value using Random Forest Classifier:')
    print(predicted_value)
    print()
    print(cancer_diagnosis_test)

    # observed error in model , it had 2 instances where patient had cancer and it misdiagnosed the patient.

    # Getting prediction using Decision Tree Classifier
    print()
    predicted_value = get_models[1].predict(diagnostic_features_test)
    print('Predicted Value using Decision Tree Classifier :')
    print(predicted_value)
    print()
    print(cancer_diagnosis_test)

    # Cross-validation to check for accuracy of data using 10 folds check for this import functions usage.
    print()
    print("Kross Validation Test")
    clf = KNeighborsClassifier()
    print(cross_val_score(clf, diagnostic_features, cancer_diagnosis, cv=10))


if __name__ == '__main__':
    main()
