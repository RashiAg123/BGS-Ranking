import unittest
from bgs.final_evaluation import evaluate_three,outcome
class FinalEvaluationTests(unittest.TestCase):
    def test_gain_harm_and_source(self):
        labels={'a':0,'b':1}
        r=evaluate_three(['a','b'],['b','a'],['b','a'],labels,'Rs')
        self.assertGreater(r['gains']['Rf'],0)
        self.assertEqual(r['gains']['Rs'],r['gains']['Rf'])
        r=evaluate_three(['b','a'],['a','b'],['b','a'],labels,'Rb')
        self.assertEqual(r['harm'],{'Rs':1,'Rf':0})
        self.assertEqual(r['outcomes']['Rf'],'neutral')
    def test_missing_and_wrong_source(self):
        with self.assertRaises(ValueError):evaluate_three(['a'],['b'],['a'],{'a':1},'Rb')
        with self.assertRaises(ValueError):evaluate_three(['a','b'],['b','a'],['b','a'],{'a':1,'b':0},'Rb')
        self.assertEqual(outcome(-1e-13),'neutral')
