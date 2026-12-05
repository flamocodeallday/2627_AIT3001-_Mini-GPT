"""Unit tests for sampling diversity and n-gram repetition metrics."""

from __future__ import annotations

import csv
import json
import sys
import unicodedata
from pathlib import Path

import pytest

from scripts import eval_sampling
from src.data.bpe import CustomBPE
from src.eval.sampling_metrics import (
    distinct_n,
    evaluate_sampling_records,
    extract_generated_text,
    extract_ngrams,
    format_sampling_markdown,
    infer_strategy_name,
    load_generation_records,
    repetition_rate_n,
    score_generation,
    strip_prompt_prefix,
    tokenize_units,
    write_sampling_csv,
)


def test_distinct_and_repetition_exact_math() -> None:
    rep_units = tokenize_units("a a a a a", unit="word")
    assert rep_units == ["a", "a", "a", "a", "a"]
    assert distinct_n(rep_units, 1) == pytest.approx(0.2)
    assert distinct_n(rep_units, 2) == pytest.approx(0.25)
    assert repetition_rate_n(rep_units, 2) == pytest.approx(0.75)

    unique_units = tokenize_units("Hà Nội là thủ đô", unit="word")
    assert unique_units == ["hà", "nội", "là", "thủ", "đô"]
    assert distinct_n(unique_units, 1) == pytest.approx(1.0)
    assert distinct_n(unique_units, 2) == pytest.approx(1.0)
    assert repetition_rate_n(unique_units, 2) == pytest.approx(0.0)

    punct_units = tokenize_units("Hà Nội . . . .", unit="word")
    assert punct_units == ["hà", "nội", ".", ".", ".", "."]
    assert distinct_n(punct_units, 2) == pytest.approx(3 / 5)
    assert repetition_rate_n(punct_units, 2) == pytest.approx(2 / 5)


def test_short_empty_and_invalid_n_edge_cases() -> None:
    assert distinct_n([], 1) == 0.0
    assert repetition_rate_n([], 2) == 0.0
    assert distinct_n(["chào"], 2) == 0.0
    assert repetition_rate_n(["chào"], 2) == 0.0

    with pytest.raises(ValueError, match="n must be >= 1"):
        extract_ngrams(["a", "b"], 0)
    with pytest.raises(ValueError, match="n must be >= 1"):
        distinct_n(["a", "b"], -1)
    with pytest.raises(ValueError, match="Unsupported unit"):
        tokenize_units("xin chào", unit="chars")
    with pytest.raises(ValueError, match="tokenizer must be provided"):
        tokenize_units("xin chào", unit="token")


def test_strip_prompt_prefix_and_extract_generated_text() -> None:
    prompt_nfc = "Việt Nam là một quốc gia"
    prompt_nfd = unicodedata.normalize("NFD", prompt_nfc)
    full = prompt_nfc + " nằm ở khu vực Đông Nam Á."
    assert strip_prompt_prefix(full, prompt_nfd) == " nằm ở khu vực Đông Nam Á."

    assert extract_generated_text(
        {
            "prompt": prompt_nfc,
            "generated_text": " chỉ lấy phần này",
            "full_text": "không lấy phần này",
        }
    ) == " chỉ lấy phần này"

    assert extract_generated_text({"prompt": prompt_nfd, "full_text": full}) == (
        " nằm ở khu vực Đông Nam Á."
    )

    with pytest.raises(ValueError, match="Generation record must contain"):
        extract_generated_text({"prompt": "xin chào"})
    with pytest.raises(TypeError, match="must be a string"):
        extract_generated_text({"generated_text": 123})


def test_infer_strategy_name() -> None:
    assert infer_strategy_name({"strategy": "top_p=0.9"}) == "top_p=0.9"
    assert infer_strategy_name({"decoding": "beam"}) == "beam"
    assert infer_strategy_name({"temperature": 0.0}) == "greedy"
    assert infer_strategy_name({"do_sample": False}) == "greedy"
    assert infer_strategy_name({"temperature": 0.8, "top_k": 40, "top_p": 0.95}) == (
        "T=0.8_k=40_p=0.95"
    )
    assert infer_strategy_name({}) == "default"


def test_load_generation_records_all_formats(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "samples.jsonl"
    jsonl_path.write_text(
        json.dumps({"prompt": "Hà Nội", "generated_text": " là thủ đô"})
        + "\n\n"
        + json.dumps({"strategy": "custom", "generated_text": " có hồ Gươm"})
        + "\n",
        encoding="utf-8",
    )
    jsonl_records = load_generation_records(jsonl_path, default_strategy="greedy")
    assert len(jsonl_records) == 2
    assert jsonl_records[0]["strategy"] == "greedy"
    assert jsonl_records[1]["strategy"] == "custom"

    list_path = tmp_path / "list.json"
    list_path.write_text(
        json.dumps([{"generated_text": "văn bản 1"}, "văn bản 2"]),
        encoding="utf-8",
    )
    list_records = load_generation_records(list_path, default_strategy="temp0.8")
    assert [r["generated_text"] for r in list_records] == ["văn bản 1", "văn bản 2"]
    assert all(r["strategy"] == "temp0.8" for r in list_records)

    wrapped_path = tmp_path / "wrapped.json"
    wrapped_path.write_text(
        json.dumps({"samples": [{"strategy": "top_k", "completion": "tiếp theo"}]}),
        encoding="utf-8",
    )
    wrapped = load_generation_records(wrapped_path)
    assert len(wrapped) == 1
    assert wrapped[0]["strategy"] == "top_k"

    grouped_path = tmp_path / "grouped.json"
    grouped_path.write_text(
        json.dumps(
            {
                "greedy": [{"generated_text": "lặp lặp lặp lặp"}],
                "top_p": [{"generated_text": "đa dạng hơn nhiều"}],
            }
        ),
        encoding="utf-8",
    )
    grouped = load_generation_records(grouped_path)
    assert [r["strategy"] for r in grouped] == ["greedy", "top_p"]


def test_evaluate_sampling_records_compares_greedy_vs_top_p_and_no_cross_boundary() -> None:
    records = [
        {
            "strategy": "greedy",
            "prompt": "Việt Nam là",
            "full_text": "Việt Nam là một quốc gia một quốc gia một quốc gia một quốc gia",
        },
        {
            "strategy": "greedy",
            "generated_text": "hệ thống mạng hệ thống mạng hệ thống mạng",
        },
        {
            "strategy": "top_p",
            "prompt": "Việt Nam là",
            "full_text": "Việt Nam là dải đất hình chữ S giàu truyền thống văn hóa lâu đời",
        },
        {
            "strategy": "top_p",
            "generated_text": "trí tuệ nhân tạo hỗ trợ nhiều tác vụ xử lý ngôn ngữ tự nhiên",
        },
    ]

    report = evaluate_sampling_records(records, include_per_sample=True)
    assert report["n_total_samples"] == 4
    assert len(report["per_sample"]) == 4

    by_strat = {row["strategy"]: row for row in report["strategies"]}
    assert by_strat["greedy"]["mean_rep_2"] > by_strat["top_p"]["mean_rep_2"]
    assert by_strat["greedy"]["mean_rep_3"] > by_strat["top_p"]["mean_rep_3"]
    assert by_strat["top_p"]["corpus_distinct_2"] > by_strat["greedy"]["corpus_distinct_2"]
    assert by_strat["top_p"]["mean_distinct_1"] > by_strat["greedy"]["mean_distinct_1"]

    # Boundary test: two short disjoint samples sharing boundary word must NOT leak bigrams across samples.
    boundary_report = evaluate_sampling_records(
        [
            {"strategy": "s", "generated_text": "một hai"},
            {"strategy": "s", "generated_text": "hai ba"},
        ],
        distinct_ns=(2,),
        rep_ns=(2,),
    )
    assert boundary_report["strategies"][0]["corpus_distinct_2"] == pytest.approx(1.0)
    assert boundary_report["strategies"][0]["mean_rep_2"] == pytest.approx(0.0)


def test_token_unit_with_custom_bpe() -> None:
    tok = CustomBPE()
    tok.train(
        [
            "Việt Nam là quốc gia ở Đông Nam Á.",
            "Hà Nội là thủ đô của Việt Nam.",
            "Mô hình ngôn ngữ học từ dữ liệu tiếng Việt.",
        ]
        * 5,
        vocab_size=300,
    )
    scores = score_generation("Việt Nam Việt Nam", unit="token", tokenizer=tok)
    assert scores["n_units"] > 0
    assert 0.0 <= scores["distinct_1"] <= 1.0
    assert 0.0 <= scores["rep_2"] <= 1.0


def test_eval_sampling_cli_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    greedy_file = tmp_path / "greedy.jsonl"
    greedy_file.write_text(
        json.dumps({"generated_text": "lặp đi lặp lại lặp đi lặp lại"}) + "\n",
        encoding="utf-8",
    )
    top_p_file = tmp_path / "top_p.jsonl"
    top_p_file.write_text(
        json.dumps({"generated_text": "văn bản tiếng Việt phong phú và tự nhiên hơn"}) + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "out" / "sampling.json"
    out_csv = tmp_path / "out" / "sampling.csv"
    out_md = tmp_path / "out" / "sampling.md"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts.eval_sampling",
            "--input",
            str(greedy_file),
            str(top_p_file),
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
            "--out-md",
            str(out_md),
            "--include-per-sample",
        ],
    )
    eval_sampling.main()

    captured = capsys.readouterr()
    assert "`greedy`" in captured.out
    assert "`top_p`" in captured.out
    assert out_json.exists()
    assert out_csv.exists()
    assert out_md.exists()

    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_json["n_total_samples"] == 2
    assert len(parsed_json["per_sample"]) == 2
    assert len(parsed_json["strategies"]) == 2

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert [r["strategy"] for r in csv_rows] == ["greedy", "top_p"]

    md_text = format_sampling_markdown(parsed_json)
    assert "Mean Rep-2" in md_text
    assert write_sampling_csv(parsed_json, tmp_path / "extra.csv").exists()
