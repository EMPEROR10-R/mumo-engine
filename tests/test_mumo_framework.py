import contextlib
import http.client
import importlib.util
import io
import json
import math
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import urlopen

import mumo
from mumo.cli import create_server
from mumo.connectors import check_ram_guard, connect_data
from mumo_framework import (
    MumoEngine,
    analyze_all,
    analyze_dataset,
    boundary_matrix,
    calculate_boundary_metrics_parallel,
    calculate_gma,
    calculate_gma_k,
    calculate_mbv,
    calculate_p_gma,
    calculate_p_gmcsi,
    calculate_p_mpd,
    calculate_p_mpu,
    cumulative_exposure,
    matrix_multiply,
    risk_acceleration,
    risk_velocity,
)


class ParametricFormulaTests(unittest.TestCase):
    def test_primary_formulas_and_nonparametric_gma(self):
        data = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(calculate_p_mpu(data, k=1, alpha=0.5), 3.0)
        self.assertEqual(calculate_p_mpd(data, k=1, alpha=0.5), 2.0)
        self.assertEqual(calculate_p_gma(data, k=1, alpha=0.5, beta=0.25), 2.5)
        self.assertEqual(calculate_mbv(data, k=1, alpha=0.5), 1.0)
        self.assertEqual(calculate_gma_k(data, k=1), 2.5)
        self.assertEqual(calculate_gma(data, k=1), 2.5)

    def test_heap_route_matches_sorted_reference(self):
        data = [float((index * 37) % 103) for index in range(3000)]
        ordered = sorted(data)
        k = 17
        alpha = 0.63
        top = math.fsum(ordered[-k:]) / k
        top_rest = math.fsum(ordered[:-k]) / (len(data) - k)
        bottom = math.fsum(ordered[:k]) / k
        bottom_rest = math.fsum(ordered[k:]) / (len(data) - k)
        self.assertAlmostEqual(
            calculate_p_mpu(data, k, alpha), alpha * top + (1 - alpha) * top_rest
        )
        self.assertAlmostEqual(
            calculate_p_mpd(data, k, alpha),
            alpha * bottom + (1 - alpha) * bottom_rest,
        )

    def test_analysis_routes_large_streams_through_heap_baselines(self):
        data = (float((index * 19) % 71) for index in range(2100))
        result = analyze_dataset(data, k=13, alpha=0.4)
        self.assertEqual(result.routing, "heap")

    def test_unsized_generator_is_consumed_once_for_blended_baseline(self):
        consumed = []

        def values():
            for value in [1.0, 2.0, 3.0, 4.0]:
                consumed.append(value)
                yield value

        self.assertEqual(calculate_p_gma(values(), k=1, alpha=0.5), 2.5)
        self.assertEqual(consumed, [1.0, 2.0, 3.0, 4.0])

    def test_analysis_comparison_alerts_and_parameter_overrides(self):
        result = analyze_dataset(
            [0.0, 0.0, 0.0, 0.0, 100.0],
            k=1,
            alpha=0.5,
            beta=0.25,
            gamma=0.75,
            compare_standard=True,
        )
        self.assertEqual((result.k, result.alpha, result.beta, result.gamma), (1, 0.5, 0.25, 0.75))
        self.assertEqual(result.standard_metrics["mean"], 20.0)
        self.assertEqual(result.standard_metrics["median"], 0.0)
        self.assertIn("median", result.blind_spot_alerts[0])
        self.assertEqual(result.routing, "sorted")

    def test_legacy_formulas_are_not_executable_public_api(self):
        for name in ("calculate_ma",):
            self.assertFalse(hasattr(MumoEngine, name))

    def test_corridor_and_core_spread_diagnostics(self):
        result = analyze_all([0.0, 1.0, 2.0, 3.0, 10.0], k=1, alpha=0.8)
        diagnostics = result.diagnostics
        self.assertEqual(diagnostics["MI"], result.metrics["MI"])
        self.assertEqual(result.metrics["MI"], calculate_mbv([0.0, 1.0, 2.0, 3.0, 10.0], 1, 0.5))
        self.assertEqual(result.metrics["CSI"], calculate_p_gmcsi([0.0, 1.0, 2.0, 3.0, 10.0], 1, 0.5))
        self.assertEqual(
            diagnostics["core_spreads"]["MPU_minus_CSI"],
            result.metrics["P-MPU"] - result.metrics["CSI"],
        )
        self.assertEqual(
            diagnostics["core_spreads"]["CSI_minus_MPD"],
            result.metrics["CSI"] - result.metrics["P-MPD"],
        )
        self.assertTrue(result.explanations)
        self.assertTrue(diagnostics["MI_vs_MBV"]["deprecated"])
        self.assertIn("corridor", diagnostics)
        self.assertIn("asymmetry", diagnostics)

    def test_v1_api_and_welford_standard_deviation(self):
        data = [1_000_000_000_000.0, 1_000_000_000_001.0, 1_000_000_000_002.0]
        result = analyze_dataset(data, k=1, compare_standard=True)
        self.assertEqual(result.standard_metrics["mean"], 1_000_000_000_001.0)
        self.assertAlmostEqual(result.standard_metrics["standard_deviation"], math.sqrt(2.0 / 3.0))
        self.assertTrue(callable(MumoEngine.calculate_maei))
        self.assertTrue(callable(MumoEngine.calculate_mpu))
        self.assertTrue(callable(MumoEngine.calculate_mpd))
        self.assertTrue(callable(MumoEngine.calculate_gma))

    def test_parallel_chunk_merge_matches_single_stream(self):
        data = [float((index * 17) % 101) for index in range(5000)]
        chunks = (data[index : index + 113] for index in range(0, len(data), 113))
        parallel = calculate_boundary_metrics_parallel(chunks, k=19, alpha=0.65)
        self.assertAlmostEqual(parallel["P-MPU"], calculate_p_mpu(data, 19, 0.65))
        self.assertAlmostEqual(parallel["P-MPD"], calculate_p_mpd(data, 19, 0.65))
        self.assertAlmostEqual(parallel["MBV"], calculate_mbv(data, 19, 0.65))

    def test_connect_data_streams_csv_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prices.csv"
            path.write_text("price,name\n1.5,a\n2.5,b\n", encoding="utf-8")
            self.assertEqual(list(connect_data(path, column="price", chunk_size=1)), ["1.5", "2.5"])

    def test_connect_data_supports_tsv_jsonl_text_and_sqlite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tsv = root / "items.tsv"
            tsv.write_text("value\tlabel\n2\tb\n3\tc\n", encoding="utf-8")
            self.assertEqual(list(connect_data(tsv, column="value")), ["2", "3"])
            jsonl = root / "items.jsonl"
            jsonl.write_text('{"value":4}\n{"value":5}\n', encoding="utf-8")
            self.assertEqual(list(connect_data(jsonl, column="value")), [4, 5])
            text = root / "items.txt"
            text.write_text("6, 7\n8\n", encoding="utf-8")
            self.assertEqual(list(connect_data(text)), ["6", "7", "8"])
            database = root / "items.sqlite"
            connection = sqlite3.connect(database)
            connection.execute("CREATE TABLE signals (value REAL)")
            connection.executemany("INSERT INTO signals VALUES (?)", [(9.0,), (10.0,)])
            connection.commit()
            self.assertEqual(
                list(connect_data(database, column="value", chunk_size=1)),
                [9.0, 10.0],
            )
            cursor = connection.execute("SELECT value FROM signals")
            self.assertEqual(list(connect_data(cursor, column="value", chunk_size=1)), [9.0, 10.0])
            connection.close()

    def test_public_guide_and_sample_datasets(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            guide_text = mumo.guide(topic="enterprise")
            formula_text = mumo.list_formulas()
        self.assertIn("from mumo import analyze_dataset", guide_text)
        self.assertIn("[fast]", guide_text)
        self.assertIn("MPU - CSI", formula_text)
        self.assertIn("Mumo Index (MI)", formula_text)
        for kind in ("noisy_finance", "iot_spikes", "skewed_sales"):
            self.assertEqual(len(mumo.sample_data(kind, rows=9)), 9)
            self.assertEqual(mumo.sample_data(kind, rows=9), mumo.sample_data(kind, rows=9))

    def test_analysis_reporting_has_reproducibility_stamp(self):
        result = analyze_all([1.0, 2.0, 3.0, 4.0, 10.0], k=1)
        payload = json.loads(result.to_json())
        self.assertEqual(payload["audit_stamp"]["row_count"], "5")
        self.assertEqual(len(payload["audit_stamp"]["data_sha256"]), 64)
        self.assertEqual(payload["parameters"]["p"], 2.0 * payload["parameters"]["alpha"])
        self.assertIn("MAEI", payload["calculation_steps"])
        self.assertIn("MCHI", payload["calculation_steps"])
        self.assertIn("p=", result.executive_summary())
        self.assertIn("[", result.executive_summary())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.html"
            self.assertEqual(result.to_html_report(str(path)), str(path))
            self.assertIn("Blind-Spot check", path.read_text(encoding="utf-8"))
            self.assertIn("Deprecated Mumo Index (MI) alias", path.read_text(encoding="utf-8"))
            self.assertIn("Formula parameters", path.read_text(encoding="utf-8"))
            self.assertIn("Calculation steps", path.read_text(encoding="utf-8"))

    def test_advisor_interpretation_covers_domains(self):
        result = analyze_all([1.0, 2.0, 3.0, 4.0, 10.0], k=1)
        for domain in ("general", "finance", "iot_device", "manufacturing", "research"):
            self.assertIn("corridor", mumo.interpret(result, domain))

    def test_cli_json_and_local_http_service(self):
        command = [
            sys.executable,
            "-m",
            "mumo.cli",
            "analyze",
            "--data",
            "1, 2, 3, 4, 10",
            "--json",
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertIn('"MI_vs_MBV"', completed.stdout)
        self.assertIn('"corridor"', completed.stdout)

        server = create_server("127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            with urlopen("http://{}:{}/health".format(host, port), timeout=3) as response:
                self.assertEqual(json.loads(response.read())["status"], "ok")
            connection = http.client.HTTPConnection(host, port, timeout=3)
            body = json.dumps({"data": [1, 2, 3, 4, 10]}).encode("utf-8")
            connection.request(
                "POST",
                "/analyze",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn("core_spreads", response.read().decode("utf-8"))
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_optional_modules_are_not_imported_by_core_api(self):
        command = [
            sys.executable,
            "-c",
            "import sys, mumo; assert not any(name in sys.modules for name in "
            "('numpy', 'numba', 'matplotlib', 'pandas', 'pyarrow', 'openpyxl', 'reportlab'))",
        ]
        subprocess.run(command, check=True)

    def test_missing_optional_extras_fail_with_install_guidance(self):
        if importlib.util.find_spec("numpy") is None:
            with self.assertRaisesRegex(ImportError, r"mumo-engine\[fast\]"):
                calculate_p_mpu([1.0, 2.0, 3.0], 1, fast=True)
        if importlib.util.find_spec("matplotlib") is None:
            with self.assertRaisesRegex(ImportError, r"mumo-engine\[plot\]"):
                mumo.plot_analysis(analyze_all([1.0, 2.0, 3.0], k=1))
        if importlib.util.find_spec("openpyxl") is None:
            with self.assertRaisesRegex(ImportError, r"mumo-engine\[export\]"):
                mumo.to_excel(analyze_all([1.0, 2.0, 3.0], k=1), "unused.xlsx")
        if importlib.util.find_spec("pandas") is None:
            with tempfile.TemporaryDirectory() as directory:
                excel = Path(directory) / "missing.xlsx"
                with self.assertRaisesRegex(ImportError, r"mumo-engine\[data\]"):
                    list(connect_data(excel))

    def test_ram_guard_warns_when_budget_is_exceeded(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.txt"
            path.write_text("1 2 3", encoding="utf-8")
            with self.assertWarns(RuntimeWarning):
                result = check_ram_guard(path, safety_fraction=0.0)
            self.assertTrue(result["streaming"])


class ExtensionTests(unittest.TestCase):
    def test_calculus_and_matrix_extensions(self):
        self.assertEqual(risk_velocity([1.0, 3.0, 7.0]), [2.0, 4.0])
        self.assertEqual(risk_acceleration([1.0, 3.0, 7.0]), [2.0])
        self.assertEqual(cumulative_exposure([5.0, 5.0], [2.0, 4.0]), 2.0)
        self.assertEqual(boundary_matrix([[1.0, 2.0, 3.0]], k=1, alpha=0.5)[0][0:2], (2.25, 1.75))
        self.assertEqual(matrix_multiply([[1.0, 2.0]], [[3.0], [4.0]]), [[11.0]])


if __name__ == "__main__":
    unittest.main()
