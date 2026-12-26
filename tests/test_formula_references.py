import json
import math
import sqlite3
import warnings
from fractions import Fraction
from types import SimpleNamespace

import pytest

import mumo
import mumo_framework as mf
from mumo.cli import main as cli_main
from mumo_compare import load_data
from mumo_gui import MumoCalculator

DATA = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
VERSION_2_DATA = [1, 3, 4, 5, 6, 7, 7, 8, 9, 9, 9, 9, 18, 19]


def assert_fraction(actual, expected):
    assert Fraction(actual).limit_denominator() == expected


@pytest.mark.parametrize(
    "call,expected",
    [
        (lambda: mf.calculate_mbts(DATA), Fraction(3)),
        (lambda: mf.calculate_gma_k(DATA, 2), Fraction(3)),
        (lambda: mf.calculate_p_mpu(DATA, 2, 0.5), Fraction(15, 4)),
        (lambda: mf.calculate_p_mpd(DATA, 2, 0.5), Fraction(9, 4)),
        (lambda: mf.calculate_p_gma(DATA, 2, 0.5, 0.25), Fraction(3)),
        (lambda: mf.calculate_mbv(DATA, 2, 0.5), Fraction(3, 2)),
        (lambda: mf.calculate_p_mbts(DATA, 2, 0.5), Fraction(11, 4)),
        (lambda: mf.calculate_p_gmcsi(DATA, 2, 0.5), Fraction(3)),
        (lambda: mf.calculate_maei(DATA, 2, 0.5, 0.25, 0.75), Fraction(3)),
        (lambda: mf.calculate_mchi(DATA, 2, 0.5, 0.75), Fraction(45, 16)),
        (lambda: mf.corridor_ratio(DATA, 2, 0.5), Fraction(1, 4)),
        (lambda: mf.asymmetry_index(DATA, 2, 0.5), Fraction(0)),
        (lambda: mf.alpha_floor(7, 2), Fraction(2, 7)),
    ],
)
def test_formula_exact_fraction_reference(call, expected):
    assert_fraction(call(), expected)


def test_autotune_exact_fraction_reference():
    parameters = mf.autotune_parameters(DATA)
    assert_fraction(parameters.k, Fraction(1))
    assert_fraction(parameters.alpha, Fraction(6, 7))
    assert_fraction(parameters.beta, Fraction(1, 2))
    assert_fraction(parameters.gamma, Fraction(5, 6))


def test_version_2_expected_values():
    data = VERSION_2_DATA
    assert mf.calculate_mpu(data, 1) == pytest.approx(13.1538, abs=1e-4)
    assert mf.calculate_mpd(data, 1) == pytest.approx(4.8462, abs=1e-4)
    assert mf.calculate_gma(data, 1) == pytest.approx(9.0)
    assert mf.calculate_mpu(data, 3) == pytest.approx(10.7576, abs=1e-4)
    assert mf.calculate_mpd(data, 3) == pytest.approx(6.1515, abs=1e-4)
    assert mf.calculate_gma(data, 3) == pytest.approx(8.4545, abs=1e-4)
    assert mf.calculate_p_mpu(data, 3, 0.5) == pytest.approx(10.7576, abs=1e-4)
    assert mf.calculate_p_mpd(data, 3, 0.5) == pytest.approx(6.1515, abs=1e-4)
    assert mf.calculate_p_gma(data, 3, 0.5) == pytest.approx(8.4545, abs=1e-4)
    assert mf.calculate_mbv(data, 3, 0.5) == pytest.approx(4.6061, abs=1e-4)
    assert mf.calculate_p_gmcsi(data, 3, 0.5) == pytest.approx(7.9697, abs=1e-4)
    assert mf.calculate_maei(data, 3, 0.5, gamma=0.5) == pytest.approx(8.2121, abs=1e-4)
    assert mf.calculate_p_mbts(data, 3, 0.5) == pytest.approx(6.9167, abs=1e-4)
    assert mf.calculate_mchi(data, 3, 0.5, gamma=0.5) == pytest.approx(7.4432, abs=1e-4)
    assert mf.calculate_mbts(data) == pytest.approx(8.4167, abs=1e-4)
    assert mf.calculate_p_mpu(data, 3, 0.8) == pytest.approx(13.5030, abs=1e-4)


def test_beta_is_accepted_and_warned_only_when_passed():
    data = VERSION_2_DATA
    with pytest.warns(DeprecationWarning, match="beta"):
        mf.calculate_p_gma(data, 3, 0.5, beta=0.25)
    with pytest.warns(DeprecationWarning, match="beta"):
        mf.calculate_maei(data, 3, 0.5, beta=0.25, gamma=0.5)
    with pytest.warns(DeprecationWarning, match="beta"):
        mf.analyze_dataset(data, k=3, alpha=0.5, beta=0.25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mf.calculate_p_gma(data, 3, 0.5)
        mf.calculate_maei(data, 3, 0.5, gamma=0.5)
        mf.analyze_dataset(data, k=3, alpha=0.5)


def formula_calls(data):
    return [
        lambda: mf.calculate_mbts(data),
        lambda: mf.calculate_gma_k(data, 1),
        lambda: mf.calculate_p_mpu(data, 1, 0.5),
        lambda: mf.calculate_p_mpd(data, 1, 0.5),
        lambda: mf.calculate_p_gma(data, 1, 0.5, 0.5),
        lambda: mf.calculate_mbv(data, 1, 0.5),
        lambda: mf.calculate_p_mbts(data, 1, 0.5),
        lambda: mf.calculate_p_gmcsi(data, 1, 0.5),
        lambda: mf.calculate_maei(data, 1, 0.5, 0.5, 0.5),
        lambda: mf.calculate_mchi(data, 1, 0.5, 0.5),
        lambda: mf.corridor_ratio(data, 1, 0.5),
        lambda: mf.asymmetry_index(data, 1, 0.5),
    ]


def test_empty_inputs_raise_clear_errors():
    for call in formula_calls([]):
        with pytest.raises((TypeError, ValueError)):
            call()


@pytest.mark.parametrize("bad", [math.nan, "1", None])
def test_nan_text_and_missing_values_are_rejected(bad):
    for call in formula_calls([1.0, 2.0, bad]):
        with pytest.raises((TypeError, ValueError)):
            call()


def test_tiny_inputs_are_finite():
    tiny = [5e-324, 1e-323, 1.5e-323, 2e-323, 2.5e-323]
    for call in formula_calls(tiny):
        assert math.isfinite(call())


def test_constant_inputs_preserve_constant_results():
    expected = [3.5, 7.0, 7.0, 7.0, 7.0, 0.0, 3.5, 7.0, 7.0, 5.25, 0.0, 0.0]
    for call, result in zip(formula_calls([7.0] * 5), expected):
        assert call() == result


def test_huge_inputs_do_not_overflow():
    huge = [1e308] * 5
    for call in formula_calls(huge):
        assert math.isfinite(call())


def test_mixed_huge_inputs_do_not_raise_overflow():
    huge = [1e308, -1e308, 1e308, 1e308, 1e308]
    for call in formula_calls(huge):
        result = call()
        assert math.isfinite(result) or math.isinf(result)


def test_two_values_with_derived_k_have_clear_error():
    with pytest.raises(ValueError, match="k=None requires at least three"):
        mf.calculate_p_mpu([1.0, 2.0])


def test_compare_load_data_gaps(tmp_path):
    semicolon = tmp_path / "values.csv"
    semicolon.write_text("value;name\n1;a\n2;b\n", encoding="utf-8")
    assert load_data(semicolon, column="value") == ([1.0, 2.0], 0)

    header_only = tmp_path / "header.csv"
    header_only.write_text("value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no data rows"):
        load_data(header_only, column="value")

    bad_column = tmp_path / "bad.csv"
    bad_column.write_text("value\n1\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column index 3"):
        load_data(bad_column, column=3)

    missing = tmp_path / "missing.csv"
    missing.write_text("value;other\n1;\n2;3\n", encoding="utf-8")
    assert load_data(missing, column="other") == ([3.0], 1)

    with pytest.raises(TypeError, match="real numbers"):
        load_data(["1", "2"])
    with pytest.raises(TypeError, match="real numbers"):
        load_data([True, False])


def test_compare_load_data_supported_sources(tmp_path):
    json_path = tmp_path / "values.json"
    json_path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    assert load_data(json_path) == ([1.0, 2.0, 3.0], 0)

    database = tmp_path / "values.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE values_table (value REAL)")
    connection.executemany("INSERT INTO values_table VALUES (?)", [(4.0,), (5.0,)])
    connection.commit()
    connection.close()
    assert load_data(database, column="value") == ([4.0, 5.0], 0)

    numpy = pytest.importorskip("numpy")
    assert load_data(numpy.array([6.0, 7.0])) == ([6.0, 7.0], 0)

    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"value": [8.0, 9.0]})
    assert load_data(frame, column="value") == ([8.0, 9.0], 0)

    pytest.importorskip("openpyxl")
    from openpyxl import Workbook

    excel = tmp_path / "values.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["value"])
    sheet.append([10.0])
    sheet.append([11.0])
    workbook.save(excel)
    assert load_data(excel, column="value") == ([10.0, 11.0], 0)


def test_compare_and_report_are_exposed(capsys):
    assert mumo.compare([1, 2, 3])["n"] == 3
    assert "3 values" in mumo.report([1, 2, 3])
    assert cli_main(["compare", "--data", "1,2,3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 3
    assert cli_main(["report", "--data", "1,2,3"]) == 0
    assert "3 values" in capsys.readouterr().out


def test_compare_stability_and_new_formula_parameters():
    data = VERSION_2_DATA
    output = mumo.compare(
        data,
        k=3,
        alpha=0.5,
        gamma=0.5,
        stability=True,
        bootstrap_samples=5,
        seed=1729,
    )
    assert output["p"] == 1.0
    assert output["formula_parameters"]["P-MPU"]["p"] == 1.0
    assert output["rows"][0]["mumo"]["P-GMCSI"] == pytest.approx(7.9697, abs=1e-4)
    assert output["rows"][0]["differences"]["P-GMCSI - mean"] == pytest.approx(
        7.96969696969697 - 8.142857142857142
    )
    assert output["stability"]["bootstrap_samples"] == 5
    assert output["stability"]["seed"] == 1729
    assert output["stability"]["comparisons"]
    assert any(
        "lower bootstrap variability" in item["bootstrap_evidence"]
        or "higher bootstrap variability" in item["bootstrap_evidence"]
        for item in output["stability"]["comparisons"]
    )
    assert "fewer than 20 values" in " ".join(output["plain_summary"])


def test_gui_auto_state_disables_sliders_at_startup():
    calculator = MumoCalculator.__new__(MumoCalculator)
    calculator.auto_derived = SimpleNamespace(get=lambda: True)
    states = []
    calculator._parameter_scales = [
        SimpleNamespace(configure=lambda **kwargs: states.append(kwargs["state"]))
    ]
    calculator._set_parameter_state()
    assert states == ["disabled"]
