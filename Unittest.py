import DataAnalysis
import MLModels
import unittest

# Performing Unittest on suitable functions within both scripts to test its portability.
DataAnalysis.main()

MLModels.main()

# Testing The Diagnosis class function, this is a small unittest example to test the script functions, due to the
# nature of my project I found it difficult to apply unittest to some of the functions:


class TestDiagnosis(unittest.TestCase):

    # To ensure that empty columns are not used
    def test_Diagnosis(self):
        result = DataAnalysis.Diagnosis
        self.assertIsNotNone(result)  # This was tested using ,isNone to validate the accuracy, it returned error.

    def test_split_BM(self):
        result = DataAnalysis.Diagnosis
        self.assertTrue(result, "M")

    def test_split_BM2(self):
        result = DataAnalysis.Diagnosis
        self.assertTrue(result, "B")

    def test_models(self):
        result = MLModels.diagnostic_features
        self.assertNotEqual(result, "M")  # The feature qualities should be in numeric form


if __name__ == "__main__":
    unittest.main()
