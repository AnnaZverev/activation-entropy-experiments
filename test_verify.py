"""Offline regression tests. Run with python -S -m unittest test_verify."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import verify as v
from check_sources import check as check_source


class Checks(unittest.TestCase):
    def setUp(self):
        self.ds = "cifar10"
        self.folder = v.ROOT / "results" / self.ds
        self.info = v.load(self.folder / "summary.json")
        self.main = v.rows(self.folder / "main_runs.csv")
        self.labels = v.check_inputs(self.ds, self.folder, self.info)

    def test_published_results(self):
        with redirect_stdout(io.StringIO()):
            v.check()

    def test_wrong_dataset_split(self):
        data = v.load(self.folder / "clip_specs.json")
        data["eval"][0][0] = data["train"][0][0]
        with patch.object(v, "load", return_value=data), self.assertRaisesRegex(ValueError, "pool"):
            v.check_inputs(self.ds, self.folder, self.info)

    def test_duplicate_run(self):
        self.main[-1] = self.main[0]
        with self.assertRaisesRegex(ValueError, "main runs"):
            v.check_main(self.ds, self.folder, self.info, self.main, self.labels)

    def test_wrong_bound(self):
        self.info["band_bits"] = 0.72135
        with self.assertRaisesRegex(ValueError, "bound"):
            v.check_main(self.ds, self.folder, self.info, self.main, self.labels)

    def test_wrong_share_in_both_summaries(self):
        self.main[0]["share_inside_interval"] = "0.5"
        run = self.info["cuts"]["mnv2_b3"]["runs"]["lstm/random"]
        run["inside"][0] = 0.5
        run["inside_mean"] = 2.5 / 3
        with self.assertRaisesRegex(ValueError, ": share"):
            v.check_main(self.ds, self.folder, self.info, self.main, self.labels)

    def test_wrong_auc_csv(self):
        self.main[0]["auc"] = "0.125"
        with self.assertRaisesRegex(ValueError, ": auc"):
            v.check_main(self.ds, self.folder, self.info, self.main, self.labels)

    def test_wrong_scale_reference(self):
        data = v.rows(self.folder / "scale_runs.csv")
        main = {(x["cut"], x["kind"], x["state"], x["seed"]): x for x in self.main}
        next(x for x in data if float(x["c"]) == 1)["auc"] = "0.125"
        with self.assertRaisesRegex(ValueError, "c=1 mismatch"):
            v.check_scale(self.ds, self.info, data, main)

    def test_different_output_and_download(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            generated = {"test.csv": "a,b\n1,2\n"}
            v.check_outputs(folder, generated, write=True)
            source = folder / "test.csv"
            digest = v.sha(source)
            check_source(source, digest, 8)
            source.write_bytes(b"a,b\n1,3\n")
            with self.assertRaisesRegex(ValueError, "different file"):
                v.check_outputs(folder, generated, write=False)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check_source(source, digest, 8)


if __name__ == "__main__":
    unittest.main()
