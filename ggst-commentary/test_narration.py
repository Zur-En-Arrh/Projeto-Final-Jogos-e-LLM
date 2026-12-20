import tempfile,unittest
from pathlib import Path
from narrate_match import ROOT,KB,preprocess,make_record,export_timed,srt_time
from format_windows import render

class TestNarration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks,cls.windows,cls.report=preprocess(ROOT/"example/match_019_ragna-sol_metadados.json",None,KB)
    def test_capture(self):
        self.assertEqual(self.report["capture_id"],"cap_0ad43acf8f9b61f25461")
        self.assertEqual((self.report["rows_processed"],self.report["windows"],self.report["selected_by_relevance"]),(23362,38,30))
        self.assertTrue(all(self.report["knowledge_available"].values()))
        self.assertTrue(all(a["focus_s"][1]<=b["focus_s"][0] for a,b in zip(self.windows,self.windows[1:])))
    def test_gate(self):
        low=next(w for w in self.windows if not w["narrate"])
        def no_call(_):self.fail("gate should skip model")
        self.assertEqual(make_record(low,render(low),"relevant",no_call)["status"],"gated")
        self.assertEqual(make_record(low,render(low),"model",lambda _:("SILENCE",0.01,2))["status"],"model_silence")
    def test_subtitles(self):
        w=next(w for w in self.windows if w["narrate"])
        r=make_record(w,render(w),"relevant",lambda _:("Possible attack input.",0.01,4))
        self.assertEqual(r["status"],"narrated")
        s=make_record(w,render(w),"model",lambda _:("SILENCE",0.01,2))
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);stats=export_timed([r,s],out)
            self.assertEqual(stats["subtitle_cues"],1)
            self.assertIn("Possible attack input.",(out/"narration.srt").read_text())
            self.assertNotIn("SILENCE",(out/"narration.srt").read_text())
            self.assertEqual(srt_time(3723004),"01:02:03,004")
    def test_flag_does_not_rewrite(self):
        w=self.windows[0]
        r=make_record(w,render(w),"model",lambda _:("A combo lands!",0.01,4))
        self.assertIn("risk_term",r["flags"])
        self.assertEqual(r["raw_commentary"],"A combo lands!")
if __name__=="__main__":unittest.main()
