import unittest
import numpy as np
from bgs.benefit_predictor_development import ALLOWED,indexed,split
class PredictorTests(unittest.TestCase):
    def test_user_separation(self):
        X=np.arange(40).reshape(20,2); y=np.tile([0,1],10); groups=np.repeat(np.arange(10),2)
        a,b=split(X,y,groups)
        self.assertFalse(set(groups[a]) & set(groups[b]))
        self.assertFalse(set(a)&set(b))
    def test_schema_and_duplicate_rejection(self):
        self.assertFalse(set(ALLOWED)&{'gain_at_10','benefit','harm','outcome','user_id','instance_id'})
        with self.assertRaises(ValueError): indexed([{'instance_id':'a'},{'instance_id':'a'}])
