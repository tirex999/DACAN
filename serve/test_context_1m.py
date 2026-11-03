import copy
import tempfile
import unittest
from pathlib import Path
from serve import runconfig

class Context1MTests(unittest.TestCase):
    def config(self):
        return {"exe":"no-engine-needed", "args":["--max-context","524288","--prefill","16384"], "parallel":0, "sampling":{"seed":7}}

    def test_one_million_changes_only_the_context(self):
        cfg=self.config(); original=copy.deepcopy(cfg)
        changed,keys=runconfig.apply(cfg,{"max_context":1048576})
        expected=copy.deepcopy(cfg);expected["args"][1]="1048576"
        self.assertEqual(changed,expected)
        self.assertEqual(keys,["max_context"])
        self.assertEqual(cfg,original)

    def test_saved_one_million_is_offered_and_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"config.json";cfg,_=runconfig.apply(self.config(),{"max_context":1048576})
            path.write_text("{}")
            runconfig.save(path,cfg)
            restored=runconfig.load(path)
            row=next(k for k in runconfig.view(restored,path)["keys"] if k["key"]=="max_context")
            self.assertEqual(row["value"],1048576)
            self.assertIn(1048576,row["choices"])
            self.assertEqual(row["max"],1048576)

    def test_invalid_context_cannot_partly_change_other_settings(self):
        for value in [True,4095,1048577]:
            with self.subTest(value=value):
                cfg=self.config();original=copy.deepcopy(cfg)
                with self.assertRaises(ValueError):runconfig.apply(cfg,{"sampling.temperature":0.3,"max_context":value})
                self.assertEqual(cfg,original)

    def test_unchanged_one_million_needs_no_restart(self):
        cfg,_=runconfig.apply(self.config(),{"max_context":1048576})
        same,keys=runconfig.apply(cfg,{"max_context":1048576})
        self.assertEqual(same,cfg)
        self.assertEqual(keys,[])

if __name__=="__main__":unittest.main()
