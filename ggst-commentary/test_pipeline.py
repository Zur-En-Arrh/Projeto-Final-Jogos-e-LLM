import unittest
from common import load_data,encode_example,pad_records
from compare import metrics

class ToyTokenizer:
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        return [1,2,3] if add_generation_prompt else [1,2,3,4,5,6]

class Tests(unittest.TestCase):
    def test_data(self):
        tr,va,te,_=load_data()
        self.assertEqual((len(tr),len(va),len(te)),(938,95,200))
    def test_mask(self):
        f=encode_example(ToyTokenizer(),[{"role":"user","content":"x"},{"role":"assistant","content":"y"}],8)
        self.assertEqual(f["labels"],[-100,-100,-100,4,5,6])
        with self.assertRaises(ValueError):encode_example(ToyTokenizer(),[{},{}],5)
    def test_pad(self):
        out=pad_records([{"input_ids":[1,2],"attention_mask":[1,1],"labels":[-100,2]},
                         {"input_ids":[3],"attention_mask":[1],"labels":[3]}],0)
        self.assertEqual(out["labels"],[[-100,2],[3,-100]])
        self.assertEqual(out["attention_mask"],[[1,1],[1,0]])
    def test_metrics(self):
        r=metrics([{"commentary":"SILENCE","seconds":0.2},{"commentary":"Possible 5K input.","seconds":0.1}],
                  [{"category":"silence"},{"category":"action"}])
        self.assertEqual(r["silence_precision_pct_vs_category_proxy"],100)
        self.assertEqual(r["silence_recall_pct_vs_category_proxy"],100)
        self.assertEqual(r["risk_term_count_non_silent"],0)
if __name__=="__main__":unittest.main()
