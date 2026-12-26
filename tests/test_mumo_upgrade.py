import http.client
import math
import random
import threading
from types import SimpleNamespace

import pytest

import mumo.cli as cli
import mumo_framework as mf
from mumo.cli import create_server


@pytest.mark.parametrize(
    "data,k,alpha,name,expected",
    [
        ([1,2,3,4],1,0.5,"P-MPU",3.0),
        ([1,2,3,4],1,0.5,"P-MPD",2.0),
        ([1,2,3,4],1,0.5,"P-GMA",2.5),
        ([1,2,3,4],1,0.5,"MBV",1.0),
        ([10,12,14,16,30],1,0.6,"P-MPU",23.2),
        ([10,12,14,16,30],1,0.6,"P-MPD",13.2),
        ([10,12,14,16,30],1,0.6,"MBV",10.0),
        ([10,12,14,16,30],1,0.6,"P-GMCSI",15.2),
        ([1,2,3,10],1,0.5,"P-GMCSI",3.5),
        ([-10,-3,-2,-1],1,0.5,"P-GMCSI",-3.5),
    ],
)
def test_exact_fixtures(data,k,alpha,name,expected):
    if name == "P-GMA":
        actual = mf.calculate_p_gma(data,k,alpha,beta=0.25)
    else:
        actual = getattr(mf, "calculate_" + name.lower().replace("-","_"))(data,k,alpha)
    assert actual == pytest.approx(expected,abs=1e-9)


def test_mumo_index_and_csi_use_basic_formulas():
    data = [10, 12, 14, 16, 30]
    result = mf.analyze_all(data, k=1, alpha=0.6)
    assert result.metrics["MI"] == pytest.approx(mf.calculate_mbv(data, 1, 0.5))
    assert result.metrics["MI"] != result.metrics["MBV"]
    assert result.metrics["CSI"] == pytest.approx(
        mf.calculate_p_gmcsi(data, 1, 0.5)
    )
    assert result.metrics["CSI"] != result.metrics["P-GMCSI"]


def test_mbv_admissibility_and_corridor_diagnostics():
    data = list(range(1,101))
    with pytest.warns(mf.CorridorInversionWarning):
        mbv = mf.calculate_mbv(data,25,0.1)
    assert mbv == pytest.approx(-15.0)
    assert mf.alpha_floor(100,25) == 0.25
    with pytest.raises(ValueError, match="Inverted corridor"):
        mf.calculate_mbv(data,25,0.1,strict=True)
    assert mf.calculate_mbv(data,25,0.25) == pytest.approx(0.0)
    assert mf.calculate_mbv(data,25,0.5) == pytest.approx(25.0)


def test_heap_mirror_and_pmbts():
    upper = [1e18,1.0,2.0,3.0,4.0,5.0]
    assert mf.calculate_p_mpu(upper,1,0.0) == pytest.approx(3.0)
    assert mf.calculate_p_mpu((value for value in upper),1,0.0) == pytest.approx(3.0)
    lower = [-1e18,1.0,2.0,3.0,4.0,5.0]
    assert mf.calculate_p_mpd(lower,1,0.0) == pytest.approx(3.0)
    assert mf.calculate_p_mpd((value for value in lower),1,0.0) == pytest.approx(3.0)
    assert mf.calculate_p_mbts([0,5,8,9,10],1,0.5) == pytest.approx(mf.calculate_mbts([0,5,8,9,10]))


def test_parallel_chunks_may_be_smaller_than_k():
    result = mf.calculate_boundary_metrics_parallel(
        [[1, 2], [3, 4, 5, 6]],
        k=2,
        alpha=0.5,
    )
    assert result == pytest.approx({"P-MPU": 4.0, "P-MPD": 3.0, "MBV": 1.0})


def test_huge_unsized_data_does_not_overflow():
    result = mf.calculate_p_mpu((1e308 for _ in range(2100)), k=1, alpha=0.5)
    assert result == 1e308

    parallel = mf.calculate_boundary_metrics_parallel(
        [[1e308] * 2, [1e308] * 4],
        k=2,
        alpha=0.5,
    )
    assert parallel == pytest.approx(
        {"P-MPU": 1e308, "P-MPD": 1e308, "MBV": 0.0}
    )


def test_alpha_prompt_retries_and_accepts_enter(monkeypatch, capsys):
    responses = iter(["2", "bad", "0.7"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))
    assert mf._prompt_alpha() == 0.7
    assert "Please try again" in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", lambda _prompt: "")
    assert mf._prompt_alpha() is None


def test_cli_alpha_prompt_only_in_interactive_text_mode(monkeypatch, capsys):
    monkeypatch.setattr(
        cli.sys,
        "stdin",
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "0.7")
    assert cli.main(["analyze", "--data", "1,2,3,4,5"]) == 0
    output = capsys.readouterr().out
    assert "alpha=0.7" in output
    assert "p=1.4" in output

    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(
        AssertionError("--alpha must not prompt")
    ))
    assert cli.main([
        "analyze", "--data", "1,2,3,4,5", "--alpha", "0.6"
    ]) == 0

    monkeypatch.setattr("builtins.input", lambda _prompt: (_ for _ in ()).throw(
        AssertionError("JSON mode must not prompt")
    ))
    assert cli.main([
        "analyze", "--data", "1,2,3,4,5", "--json"
    ]) == 0

    monkeypatch.setattr(
        cli.sys,
        "stdin",
        SimpleNamespace(isatty=lambda: False),
    )
    assert cli.main(["analyze", "--data", "1,2,3,4,5"]) == 0


def test_framework_main_prompts_alpha_and_shows_p(monkeypatch, capsys):
    responses = iter([
        "1,2,3,4,5",
        "",
        "1",
        "",
        "0.5",
        "0.5",
        "n",
    ])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(responses))
    assert mf.main() == 0
    output = capsys.readouterr().out
    assert "alpha=" in output
    assert "p=" in output


def test_autotune_exact_and_deprecated_baseline():
    p = mf.autotune_parameters([20,21,22,23,100])
    assert (p.k,p.alpha,p.beta,p.gamma) == pytest.approx((1,0.61,0.785,0.5125),abs=1e-9)
    p = mf.autotune_parameters([10,12,14,16,30])
    assert (p.k,p.alpha,p.beta,p.gamma) == pytest.approx((1,0.68,0.68,0.6),abs=1e-9)
    p = mf.autotune_parameters([1,2,3])
    assert (p.k,p.alpha,p.beta,p.gamma) == pytest.approx((1,2/3,0.5,0.5),abs=1e-9)
    p = mf.autotune_parameters([7]*5)
    assert (p.k,p.alpha,p.beta,p.gamma) == pytest.approx((1,0.6,0.5,0.5),abs=1e-9)
    with pytest.warns(DeprecationWarning):
        mf.autotune_parameters([1,2,3],mbv_baseline=10)


def test_blind_spot_alerts_and_traffic_light():
    r = mf.analyze_dataset([0,0,0,0,100],k=1,alpha=0.5,compare_standard=True)
    assert len(r.blind_spot_alerts) == 1
    assert "median" in r.blind_spot_alerts[0]
    assert r.executive_summary().startswith("[RED]")


def test_exposure_piecewise_integrals():
    assert mf.shortfall_exposure([5,5],[2,6],[0,1]) == pytest.approx(1.125)
    assert mf.cumulative_exposure([5,5],[2,6],[0,1]) == pytest.approx(1.0)
    assert mf.shortfall_exposure([5,5],[2,4]) == pytest.approx(2.0)
    assert mf.excess_exposure([1,1],[0,2],[0,1]) == pytest.approx(0.25)


def test_shift_and_asymmetry_invariance():
    data=[0,1,2,3,10]
    left=mf.analyze_dataset(data,k=1,alpha=0.8)
    right=mf.analyze_dataset([value+100 for value in data],k=1,alpha=0.8)
    assert left.metrics["MBV"] == pytest.approx(right.metrics["MBV"])
    assert left.diagnostics["corridor"]["corridor_ratio"] == pytest.approx(right.diagnostics["corridor"]["corridor_ratio"])
    assert left.diagnostics["asymmetry"]["index"] == pytest.approx(right.diagnostics["asymmetry"]["index"])
    assert right.metrics["P-GMCSI"] - left.metrics["P-GMCSI"] == pytest.approx(100.0)


def test_parallel_and_rolling_match():
    rng=random.Random(1234)
    data=[rng.uniform(-100,100) for _ in range(300)]
    chunks=[data[i:i+37] for i in range(0,len(data),37)]
    single={"P-MPU":mf.calculate_p_mpu(data,5,0.65),"P-MPD":mf.calculate_p_mpd(data,5,0.65)}
    for executor in ("serial","thread","process"):
        parallel=mf.calculate_boundary_metrics_parallel(chunks,5,0.65,executor=executor)
        assert parallel["P-MPU"] == pytest.approx(single["P-MPU"],abs=1e-9)
        assert parallel["P-MPD"] == pytest.approx(single["P-MPD"],abs=1e-9)
    rolling=mf.RollingMumo(window=30,k=3,alpha=0.65)
    for index,value in enumerate(data):
        result=rolling.update(value)
        if result is not None:
            batch=data[index-29:index+1]
            assert result["P-MPU"] == pytest.approx(mf.calculate_p_mpu(batch,3,0.65),abs=1e-9)


@pytest.mark.parametrize("bad", [[],[1.0], [math.nan], [math.inf], [True], ["1"], [b"1"]])
def test_core_error_values(bad):
    with pytest.raises((TypeError,ValueError)):
        mf._SortedData(bad)


def test_http_limits_and_version():
    server=create_server("127.0.0.1",0,max_body=100)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        host,port=server.server_address
        connection=http.client.HTTPConnection(host,port,timeout=3)
        nan_body=b'{"data":[NaN]}'
        connection.request("POST","/analyze",body=nan_body,headers={"Content-Type":"application/json","Content-Length":str(len(nan_body))})
        response=connection.getresponse()
        assert response.status == 400
        connection.close()

        connection=http.client.HTTPConnection(host,port,timeout=3)
        body=b'{"data":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40]}'
        connection.request("POST","/analyze",body=body,headers={"Content-Type":"application/json"})
        response=connection.getresponse()
        assert response.status == 413
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
