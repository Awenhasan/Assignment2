
import unittest

import Assignment2

Assignment2.main()

from Assignment2 import Diagnosis
Diagnosis.split_BM()


class TestDiagnosis(unittest.TestCase):
    def test_diagnosis_reject_if_not_B(self):

        # Assume
        self.df = 'reject if its not data frame'
        Diagnosis_split = Diagnosis.split_BM()

        # Action
        result = Diagnosis_split.self.df(self.df)

        # Assert
        self.assertFalse(result)
