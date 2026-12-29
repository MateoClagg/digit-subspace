import unittest
import json
import subprocess
from pathlib import Path
import numpy as np
from train import fit, softmax, project


class ModelTests(unittest.TestCase):
    def test_shift(self):
        np.testing.assert_allclose(softmax(np.array([[10000, 10000]])), [[.5, .5]])

    def test_reconstruction(self):
        x = np.random.default_rng(8).normal(size=(16, 5))
        center, basis, variance = project(x)
        np.testing.assert_allclose((x-center) @ basis @ basis.T + center, x)
        self.assertAlmostEqual(variance[-1], 1)

    def test_separation(self):
        w = fit(np.array([[-1], [1]]), np.array([3, 9]))
        np.testing.assert_array_equal((np.array([[1,-1],[1,1]]) @ w).argmax(1), [3,9])

    def test_javascript_parity(self):
        page = Path("docs/index.html").read_text(encoding="utf8")
        data = json.loads(page.split("const data=")[1].split(";")[0])
        js = "function predict" + page.split("function predict")[1].split("function render")[0]
        js += """
const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(data.models.map(m=>data.examples.map(x=>predict(x,m)))));
"""
        actual = json.loads(subprocess.check_output(["node", "-e", js], input=json.dumps(data), text=True))
        features = (np.array(data["examples"]) - data["mean"]) @ data["basis"]
        for m, predictions in zip(data["models"], actual, strict=True):
            w = np.array(m["w"])
            expected = softmax(features[:, :m["k"]] @ w[1:] + w[0])
            np.testing.assert_allclose(predictions, expected, atol=1e-12, rtol=0)
