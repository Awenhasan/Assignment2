import DataAnalysis
import MLModels

# To test the usability of the two scripts that consist of the Data Analysis and Machine learning Aspect of the study
# I imported the main functions from both files to test their applicability: both scripts worked successfully.

# This Main module function performs data Analysis on the cancer sample records based on diagnosis and their features
DataAnalysis.main()

# This Module performs the Machine Learning and diagnosis prediction tasks.
MLModels.main()

# Using "Main method" allows access to all the funcations and variables of the imported script,
# that are listed within main.
print()
# This is an example of applicability of functions imported from a script that are within the Main method module
print("Printing cancer diagnosis converted values from MLModels script:", "\n", MLModels.cancer_diagnosis)
print("Diagnosis training data set:", "\n", MLModels.cancer_diagnosis_train)
