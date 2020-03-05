
import unittest

import DataAnalysis

DataAnalysis.main()



from DataAnalysis import Diagnosis
Diagnosis.split_BM()


class TestDiagnosis(unittest.TestCase):
    def test_diagnosis(self):
        result = DataAnalysis.Diagnosis.split_BM()
        self.assertFalse(result)


        # # Assume

        #
        # # Action

        #
        # # Assert

