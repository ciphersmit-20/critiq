"""Parser tests against 20-line fixtures with hand-computed expected outputs."""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from critiq.parsers import AlibabaParser, FIUParser, MSRParser, ParseAbortError, ParseOptions, make_parser
from critiq.schema import EVENT_COLUMNS, check_event_table

CASES = [
    ("msr", MSRParser, "msr_sample.csv", "msr_expected.csv"),
    ("fiu", FIUParser, "fiu_sample.blkparse", "fiu_expected.csv"),
    ("alibaba", AlibabaParser, "alibaba_sample.csv", "alibaba_expected.csv"),
]


def _read(path: Path) -> pd.DataFrame:
    table = pq.read_table(path)
    check_event_table(table)
    return table.to_pandas()


@pytest.mark.parametrize("dataset, cls, sample, expected", CASES)
def test_matches_hand_computed_output(dataset, cls, sample, expected, fixtures_dir, tmp_path) -> None:
    res = cls(ParseOptions()).parse(fixtures_dir / sample, tmp_path)
    got = _read(res.events_path)
    exp = pd.read_csv(fixtures_dir / expected)

    assert list(got.columns) == list(EVENT_COLUMNS)
    assert len(got) == 20 and res.rows_valid == 20 and res.rows_malformed == 0
    for col in exp.columns:
        np.testing.assert_array_equal(got[col].to_numpy(), exp[col].to_numpy(), err_msg=col)
    assert (got["dataset"] == dataset).all()
    assert (got["trace_name"] == Path(sample).stem).all()
    if "resp_us" not in exp.columns:
        assert got["resp_us"].isna().all()
    if "proc_name" not in exp.columns:
        assert (got["proc_name"] == "").all()
    assert res.globally_sorted
    assert res.inchunk_disorder_rows == 1  # each fixture has one swapped line


@pytest.mark.parametrize("dataset, cls, sample, expected", CASES)
def test_small_chunks_give_same_rows(dataset, cls, sample, expected, fixtures_dir, tmp_path) -> None:
    big = cls(ParseOptions()).parse(fixtures_dir / sample, tmp_path / "big")
    small = cls(ParseOptions(chunk_rows=3)).parse(fixtures_dir / sample, tmp_path / "small")
    pd.testing.assert_frame_equal(_read(big.events_path), _read(small.events_path))
    assert small.globally_sorted
    assert small.inchunk_disorder_rows + small.boundary_disorder_rows == 1


@pytest.mark.parametrize("dataset, cls, sample, expected", CASES)
def test_rerun_is_byte_identical(dataset, cls, sample, expected, fixtures_dir, tmp_path) -> None:
    a = cls(ParseOptions()).parse(fixtures_dir / sample, tmp_path / "a")
    b = cls(ParseOptions()).parse(fixtures_dir / sample, tmp_path / "b")
    for pa_, pb_ in [(a.events_path, b.events_path), (a.actor_map_path, b.actor_map_path), (a.meta_path, b.meta_path)]:
        assert pa_.read_bytes() == pb_.read_bytes(), pa_.name


def test_actor_map_and_meta(fixtures_dir, tmp_path) -> None:
    res = MSRParser().parse(fixtures_dir / "msr_sample.csv", tmp_path)
    amap = pd.read_csv(res.actor_map_path)
    assert list(amap["actor_key"]) == ["web_0", "prxy_1"]
    assert list(amap["request_count"]) == [11, 9]
    assert list(amap["read_count"]) == [9, 3]
    assert amap.loc[0, "first_ts_us"] == 0 and amap.loc[1, "last_ts_us"] == 19000
    meta = json.loads(res.meta_path.read_text(encoding="utf-8"))
    assert meta["base_ts_us_abs"] == 12816637200000000
    assert meta["base_time_utc"].startswith("2007-02-22")
    assert meta["globally_sorted"] is True


def test_gzip_input(fixtures_dir, tmp_path) -> None:
    gz = tmp_path / "msr_sample.csv.gz"
    with gzip.open(gz, "wb") as fh:
        fh.write((fixtures_dir / "msr_sample.csv").read_bytes())
    res = MSRParser().parse(gz, tmp_path / "out")
    assert res.trace_name == "msr_sample" and res.rows_valid == 20


def _msr_lines(n: int) -> list[str]:
    t0 = 128166372000000000
    return [f"{t0 + i * 10000},web,0,Read,{i * 4096},4096,1000\n" for i in range(n)]


def test_abort_on_5_percent_corruption(tmp_path) -> None:
    lines = _msr_lines(100)
    for i in (5, 25, 45, 65, 85):
        lines[i] = "garbage,line\n"
    src = tmp_path / "bad.csv"
    src.write_text("".join(lines), encoding="utf-8")
    with pytest.raises(ParseAbortError) as ei:
        MSRParser().parse(src, tmp_path / "out")
    assert ei.value.report["rows_malformed"] == 5
    assert ei.value.report["malformed_fraction"] == pytest.approx(0.05)
    assert not list((tmp_path / "out").glob("*.parquet*")), "partial output must be removed"


def test_malformed_rows_counted_by_reason(tmp_path) -> None:
    lines = _msr_lines(1000)
    lines[10] = "128166372000100000,web,0,Read,0,4096\n"                  # missing field
    lines[20] = "128166372000200000,web,0,Read,0,4096,10,extra\n"          # extra field
    lines[30] = "128166372000300000,web,0,Trim,0,4096,10\n"                # bad op
    lines[40] = "128166372000400000,web,0,Read,0,0,10\n"                   # size 0
    lines[50] = "-5,web,0,Read,0,4096,10\n"                                # negative time
    lines[60] = "12816637200x,web,0,Read,0,4096,10\n"                      # bad number
    lines[70] = "128166372000700000,web,0,Read,0,4096,10,a,b,c\n"          # many extra fields
    lines.insert(80, "\n")                                                 # blank line: not malformed
    src = tmp_path / "mixed.csv"
    src.write_text("".join(lines), encoding="utf-8")
    opts = ParseOptions(max_malformed_fraction=0.01)
    res = MSRParser(opts).parse(src, tmp_path / "out")
    assert res.malformed_by_reason == {
        "bad_number": 1, "bad_op": 1, "extra_fields": 2, "missing_fields": 1,
        "negative_time": 1, "nonpositive_size": 1,
    }
    assert res.rows_total == 1000 and res.rows_valid == 993 and res.blank_lines == 1


def test_disorder_beyond_one_chunk_is_reported(tmp_path) -> None:
    lines = _msr_lines(12)
    lines.append(lines.pop(2))  # row 2 now arrives last, 3+ chunks late
    src = tmp_path / "late.csv"
    src.write_text("".join(lines), encoding="utf-8")
    res = MSRParser(ParseOptions(chunk_rows=3)).parse(src, tmp_path / "out")
    assert res.unrepaired_disorder_rows == 1 and not res.globally_sorted
    ok = MSRParser(ParseOptions(chunk_rows=100)).parse(src, tmp_path / "out2")
    assert ok.globally_sorted
    assert _read(ok.events_path)["offset_bytes"].tolist() == [i * 4096 for i in range(12)]


def test_rebase_when_earliest_row_comes_late(tmp_path) -> None:
    lines = _msr_lines(9)
    first = lines.pop(0)
    lines.append(first)  # earliest timestamp arrives in the last chunk
    src = tmp_path / "early_late.csv"
    src.write_text("".join(lines), encoding="utf-8")
    res = MSRParser(ParseOptions(chunk_rows=3)).parse(src, tmp_path / "out")
    t = pq.read_table(res.events_path).to_pandas()
    assert t["ts_us"].min() == 0
    assert res.base_ts_us_abs == 12816637200000000
    amap = pd.read_csv(res.actor_map_path)
    assert amap.loc[0, "first_ts_us"] == 0


def test_alibaba_subsetting(fixtures_dir, tmp_path) -> None:
    res = AlibabaParser(ParseOptions(max_devices=2)).parse(fixtures_dir / "alibaba_sample.csv", tmp_path / "dev")
    got = _read(res.events_path)
    assert set(got["actor_key"]) == {"vol:17", "vol:3"}
    assert res.rows_filtered == 6 and res.rows_valid == 14

    res = AlibabaParser(ParseOptions(time_window_s=(0.002, 0.005))).parse(
        fixtures_dir / "alibaba_sample.csv", tmp_path / "win"
    )
    got = _read(res.events_path)
    # rows with 2000 <= t < 5000 us: 2000, 2500, 3000, 3500, 4000, 4500 -> rebased to start at 0
    assert got["ts_us"].tolist() == [0, 500, 1000, 1500, 2000, 2500]
    assert res.base_ts_us_abs == 1577808000002000


def test_alibaba_timestamp_units(fixtures_dir, tmp_path) -> None:
    src = tmp_path / "ns.csv"
    src.write_text("1,R,0,4096,1000000\n1,R,4096,4096,3500000\n", encoding="utf-8")
    res = AlibabaParser(timestamp_unit="ns").parse(src, tmp_path / "out")
    assert _read(res.events_path)["ts_us"].tolist() == [0, 2500]
    with pytest.raises(ValueError):
        AlibabaParser(timestamp_unit="minutes")


def test_make_parser_rejects_subsetting_for_msr(cfg) -> None:
    with pytest.raises(ValueError):
        make_parser("msr", cfg, max_devices=3)
    assert isinstance(make_parser("alibaba", cfg, max_devices=3), AlibabaParser)


def test_cli_parse_end_to_end(fixtures_dir, tmp_path, capsys) -> None:
    import yaml

    from critiq.cli import main
    from critiq.config import DEFAULT_CONFIG_PATH

    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    for k in data["paths"]:
        data["paths"][k] = str(tmp_path / data["paths"][k])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    raw = tmp_path / "data" / "raw" / "msr"
    raw.mkdir(parents=True)
    shutil.copy(fixtures_dir / "msr_sample.csv", raw / "web_0.csv")

    assert main(["--config", str(cfg_path), "data", "check"]) == 0
    assert main(["--config", str(cfg_path), "parse", "--dataset", "msr"]) == 0
    out = capsys.readouterr().out
    assert "web_0" in out and "1 trace(s) parsed" in out
    assert (tmp_path / "data" / "processed" / "msr" / "web_0.parquet").is_file()
