import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = (ROOT / "pages" / "catalog.html").read_text(encoding="utf-8")


def plot_fn() -> str:
    m = re.search(r"function renderLinePlot\(.*?\n}\n", CATALOG, re.S)
    assert m, "renderLinePlot not found"
    return m.group(0)


def run_plot(points, opts):
    js = plot_fn() + f"\nprocess.stdout.write(renderLinePlot({json.dumps(points)}, 'x', 'y', 'X', 'Y', null, null, {json.dumps(opts)}));"
    return subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout


def pole_curve():
    # alpha(x) with a pole at x = 780 and a gentle background
    pts = []
    for i in range(400):
        x = 700 + i * 0.5
        d = x - 780.0
        pts.append({"x": x, "y": None if abs(d) < 1e-9 else 300 + 50 / d * 100})
    return pts


@unittest.skipUnless(shutil.which("node"), "node not installed")
class PlotTest(unittest.TestCase):
    def test_clipped_curve_stays_inside_plot(self):
        svg = run_plot(pole_curve(), {"yClip": "auto", "height": 320})
        self.assertIn('viewBox="0 0 480 320"', svg)
        path = re.search(r'<path d="([^"]+)" fill="none" stroke="var\(--accent\)"', svg).group(1)
        ys = [float(v) for v in re.findall(r"[ML][\d.]+,(-?[\d.]+)", path)]
        self.assertTrue(all(18 - 0.01 <= y <= 320 - 32 + 0.01 for y in ys), (min(ys), max(ys)))

    def test_path_breaks_across_pole(self):
        svg = run_plot(pole_curve(), {"yClip": "auto"})
        path = re.search(r'<path d="([^"]+)" fill="none" stroke="var\(--accent\)"', svg).group(1)
        self.assertGreaterEqual(path.count("M"), 2)

    def test_markers_drawn(self):
        svg = run_plot(pole_curve(), {"yClip": "auto", "markers": [{"x": 790.03, "label": "tune-out"}]})
        self.assertIn('class="plot-marker"', svg)
        self.assertIn("tune-out", svg)

    def test_x_range_labelled(self):
        svg = run_plot([{"x": 500, "y": 1}, {"x": 1600, "y": 4}], {})
        self.assertIn(">500</text>", svg)
        self.assertIn(">1600</text>", svg)

    def test_default_call_unchanged_height(self):
        svg = run_plot([{"x": 1, "y": 1}, {"x": 2, "y": 4}], {})
        self.assertIn('viewBox="0 0 480 210"', svg)


if __name__ == "__main__":
    unittest.main()
