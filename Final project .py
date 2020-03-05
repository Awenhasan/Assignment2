
import unittest

import Assignment2

Assignment2.main()

from Assignment2 import Diagnosis
Diagnosis.split_BM()


class TestDiagnosis(unittest.TestCase):
    def test_diagnosis(self):
        result = Assignment2.Diagnosis.split_BM()
        self.assertFalse(result)


        # # Assume

        #
        # # Action

        #
        # # Assert

