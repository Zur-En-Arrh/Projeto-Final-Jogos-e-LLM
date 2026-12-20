import json,tempfile,unittest
from pathlib import Path
import numpy as np
from process_telemetry import Knowledge, flip, state_series, make_windows

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        p=Path(self.tmp.name)/"test.json"
        p.write_text(json.dumps({"character":"Sol Badguy","moves":[
          {"name":"Gun Flame","input":"236P","category":"special"},
          {"name":"Gun Flame (Feint)","input":"214P","category":"special"},
          {"name":"2P","input":"2P","category":"normal"},
          {"name":"5P","input":"5P","category":"normal"},
          {"name":"Charge","input":"[4]6S","category":"special"},
          {"name":"j.P","input":"j.P","category":"normal"}]}))
        self.k=Knowledge(p)
    def tearDown(self): self.tmp.cleanup()
    def test_mirror(self):
        self.assertEqual(flip("236"),"214")
        self.assertEqual(flip(flip("123456789")),"123456789")
    def test_motion_ambiguity(self):
        hits=self.k.match("Sol Badguy","P",[("2",0,.1),("3",.1,.2),("6",.2,.25)],.25)
        m={x["name"] for x in hits if x["pattern"]=="motion_pattern"}
        self.assertEqual(m,{"Gun Flame","Gun Flame (Feint)"})
    def test_diagonal_down_normal(self):
        hits=self.k.match("Sol Badguy","P",[("1",0,.2)],.2)
        self.assertTrue(any(x["name"]=="2P" and x["pattern"]=="down_component" for x in hits))
    def test_no_old_motion(self):
        hits=self.k.match("Sol Badguy","P",[("2",0,.1),("3",.1,.2),("6",.2,1.5)],1.5)
        self.assertFalse(any(x["pattern"]=="motion_pattern" for x in hits))
    def test_charge(self):
        h=self.k.match("Sol Badguy","S",[("4",0,.65),("6",.65,.7)],.7)
        self.assertTrue(any(x["pattern"]=="charge_pattern" for x in h))
    def test_unknown_character(self):
        self.assertEqual(self.k.match("Ragna","P",[("5",0,.1)],.1),[])
    def test_health_unknown_no_damage(self):
        t=np.arange(0,1.2,.05); raw=np.array(["full"]*6+["unknown"]*6+["low"]*len(t[12:]))
        changes=state_series(t,raw,raw!="unknown",t,.1)
        self.assertIn(("full","unknown"),[(b,c) for _,b,c in changes])
        self.assertIn(("unknown","low"),[(b,c) for _,b,c in changes])
        self.assertNotIn(("full","low"),[(b,c) for _,b,c in changes])
    def test_transient_health_rejected(self):
        t=np.arange(0,1,.05); raw=np.array(["full"]*len(t));raw[8:10]="low"
        changes=state_series(t,raw,np.ones(len(t),bool),t,.15)
        self.assertNotIn("low",[new for _,old,new in changes])
    def test_windows_no_duplicate_focus(self):
        events=[{"timestamp_s":t,"type":"rc_input","event_id":str(i),"player":"p1"} for i,t in enumerate([0.,2.5,4.8,5.,7.9])]
        block={"block":0,"round_label":1,"start":0.,"end":8.,"events":events,"states":{"p1":[],"p2":[]}}
        ws=list(make_windows([block],{"p1":"Sol","p2":"Leo"},"sample",False,"train",{"p1":True,"p2":True}))
        ids=[i for w in ws for i in w["new_event_ids"]]
        self.assertEqual(ids,[str(i) for i in range(5)])
        self.assertTrue(any(w["context_events"] for w in ws[1:]))

class RagnaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Knowledge(Path(__file__).parent/"knowledge"/"ggst_rag_complete.zip")
    def match(self,button,directions):
        hist=[(d,i*.07,(i+1)*.07) for i,d in enumerate(directions)]
        return self.k.match("Ragna",button,hist,hist[-1][2])
    def test_ragna_compiled_records(self):
        self.assertEqual(len(self.k.compiled_moves["ragna"]),32)
        self.assertEqual(len(self.k.patterns["ragna"]),40)
    def test_heading_normalized(self):
        self.assertIn("5P",{m["name"] for m in self.match("P","5")})
        self.assertIn("j.K",{m["name"] for m in self.match("K","5")})
        self.assertFalse(any(x[3]["name"]=="HEADING" for x in self.k.patterns["ragna"]))
    def test_hells_fang_mirrored(self):
        for seq in ("214","236"):
            self.assertTrue(any(m["name"]=="Hell's Fang" and m["pattern"]=="motion_pattern" for m in self.match("P",seq)))
    def test_inferno_divider(self):
        for button in ("S","H"):
            self.assertTrue(any(m["name"]=="Inferno Divider" and m["pattern"]=="motion_pattern" for m in self.match(button,"623")))
    def test_same_input_state_ambiguity(self):
        motion=[m for m in self.match("H","632146") if m["pattern"]=="motion_pattern"]
        self.assertEqual({m["name"] for m in motion},{"Blood Kain IDEA","Devoured by Darkness"})
        self.assertTrue(any("Blood Kain state unverified" in m["requirements"] for m in motion if m["name"]=="Devoured by Darkness"))
    def test_followup_not_guessed(self):
        blocked={"Follow-Up Attack (Hell's Fang)","Rising Kick","Uppercut","Axe Kick","Follow-up Attack (Nightmare Edge)","Black Onslaught"}
        for button in ("S","H"):
            self.assertFalse(blocked & {m["name"] for m in self.match(button,"5")})
    def test_double_tap(self):
        self.assertTrue(any(m["name"]=="Not Over Yet" and m["pattern"]=="motion_pattern" for m in self.match("S","252")))
    def test_alternative_shortcut_ambiguous(self):
        names={m["name"] for m in self.match("S","5")}
        self.assertTrue({"Dead Spike","c.S","f.S"}<=names)

if __name__=="__main__":unittest.main()
