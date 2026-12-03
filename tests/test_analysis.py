"""Checks of data preparation and framing seed definitions."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "analysis" / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

prepare = module("prepare", "prepare_data.py")

class PreparationTests(unittest.TestCase):
    def test_nonfinite_inputs_and_constant_scaling(self):
        for values in [[1,np.nan],[1,np.inf]]:
            with self.assertRaises(ValueError):
                prepare.minmax(pd.Series(values))
        result, _ = prepare.minmax(pd.Series([4,4]))
        self.assertTrue(result.eq(0).all())

    def test_identifiers_download_order_unicode_and_profiles(self):
        rows = [dict(id=str(1900000000000000000+i), author_id=str(1800000000000000000+i),
                     text=f"Tekst {i} #\u017c\u00f3\u0142\u0107 @\u0105test",
                     text_cleaned=f"Tekst {i}", downloaded_at="2025-01-01", retweet_count=i,
                     reply_count=i*i, like_count=3*i, quote_count=i%2,
                     impression_count=i*10, Fear=.2, Anger=.3) for i in range(7)]
        snapshot = dict(rows[0], downloaded_at="2025-01-03", like_count=99)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            pd.DataFrame([snapshot]+rows).to_csv(target/"tweets.csv", index=False)
            profiles = {r["author_id"]:{"data":{"public_metrics":{"followers_count":100}}}
                        for r in rows[:-1]}
            (target/"profiles.json").write_text(json.dumps(profiles), encoding="utf-8")
            project_root = prepare.ROOT
            prepare.ROOT = target
            try:
                prepare.prepare(target/"tweets.csv", target/"profiles.json")
            finally:
                prepare.ROOT = project_root
            actual = pd.read_csv(target/"data/prepared.csv", dtype={"id":"string","author_id":"string"})
            self.assertEqual(len(actual), 6)
            self.assertEqual(actual.loc[actual.id.eq(rows[0]["id"]), "like_count"].iloc[0],99)
            self.assertTrue(actual.hashtag_count.eq(1).all())
            self.assertTrue(actual.mention_count.eq(1).all())
            self.assertTrue(np.isfinite(actual.PCA1).all())

    def test_seed_definitions(self):
        seeds = json.loads((ROOT/"frame_seeds.json").read_text(encoding="utf-8"))
        self.assertEqual({key:len(value) for key,value in seeds.items()},
                         {"hero":9,"victim":9,"threat":12})
        self.assertTrue(all("?" not in x for values in seeds.values() for x in values))

if __name__ == "__main__":
    unittest.main()
