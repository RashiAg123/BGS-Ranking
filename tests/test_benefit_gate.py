import unittest
from copy import deepcopy
from bgs.benefit_gate_development import select_ranking,gate_batch
class GateTests(unittest.TestCase):
    def setUp(self):
        self.rb=[{'candidate_item_id':'a','score':0.7},{'candidate_item_id':'b','score':0.2}]
        self.rs=[{'candidate_item_id':'b','score':0.8},{'candidate_item_id':'a','score':0.4}]
    def test_whole_rankings_and_strict_boundary(self):
        originals=deepcopy((self.rb,self.rs))
        for p,expected in [(0,self.rb),(0.5,self.rb),(0.50001,self.rs),(1,self.rs)]:
            result=select_ranking('i','u',self.rb,self.rs,p)
            self.assertEqual(result['final_candidate_ranking'],expected)
            self.assertEqual(result['selected_ranking'],'Rs' if p>0.5 else 'Rb')
        self.assertEqual((self.rb,self.rs),originals)
    def test_invalid_probabilities_and_thresholds(self):
        for value in [float('nan'),float('inf'),-0.1,1.1,None,True]:
            with self.assertRaises(ValueError): select_ranking('i','u',self.rb,self.rs,value)
            with self.assertRaises(ValueError): select_ranking('i','u',self.rb,self.rs,0.2,value)
    def test_alignment_duplicates_and_copy(self):
        with self.assertRaises(ValueError): select_ranking('i','u',self.rb,self.rs[:1],0.8)
        with self.assertRaises(ValueError): select_ranking('i','u',self.rb,self.rb*2,0.8)
        result=select_ranking('i','u',self.rb,self.rs,0.8)
        result['final_candidate_ranking'][0]['score']=99
        self.assertEqual(self.rs[0]['score'],0.8)
        r=dict(instance_id='i',user_id='u',rb=self.rb,rs=self.rs,probability=0.9)
        with self.assertRaises(ValueError): gate_batch([r,r])
        self.assertEqual(len(gate_batch([r])),1)
