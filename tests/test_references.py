"""Uji modul verifikasi referensi (F7) dengan rekaman Crossref palsu: tanpa jaringan."""

from __future__ import annotations

from pathlib import Path

import pytest

from floodnet_seg.paper.references import (
    JOURNAL_TYPE,
    ReferenceError,
    check_rules,
    format_authors,
    format_ieee,
    load_entries,
    load_paper_config,
    record_from_crossref,
    title_matches,
)

ROOT = Path(__file__).resolve().parents[1]


def _msg(year: int, type_: str = JOURNAL_TYPE, n_authors: int = 2, page: str | None = "89644-89654") -> dict:
    return {
        "DOI": "10.1/X", "type": type_, "title": ["A Title &amp; More"], "container-title": ["IEEE Access"],
        "volume": "9", "issue": "1", "page": page, "published-print": {"date-parts": [[year, 6]]},
        "issued": {"date-parts": [[year]]},
        "author": [{"given": "Liang-Chieh", "family": f"Chen{i}"} for i in range(n_authors)],
    }


def test_ieee_journal_format() -> None:
    rec = record_from_crossref("k", _msg(2021))
    text = format_ieee(rec, max_before_et_al=6)
    assert text == ("L.-C. Chen0 and L.-C. Chen1, “A Title & More,” _IEEE Access_, vol. 9, no. 1, "
                    "pp. 89644–89654, Jun. 2021, doi: 10.1/x.")


def test_ieee_article_number_and_et_al() -> None:
    rec = record_from_crossref("k", _msg(2024, n_authors=7, page="2208"))
    text = format_ieee(rec, max_before_et_al=6)
    assert text.startswith("L.-C. Chen0 et al.,") and "Art. no. 2208" in text


def test_format_authors_three() -> None:
    assert format_authors((("Kaiming", "He"), ("X", "Zhang"), ("Sultan Daud", "Khan")), 6) == \
        "K. He, X. Zhang, and S. D. Khan"


def test_rules_count_recent_journals_against_all_entries() -> None:
    cfg = load_paper_config(ROOT / "configs", ROOT)
    recs = [record_from_crossref(f"j{i}", _msg(2024)) for i in range(7)]
    recs += [record_from_crossref("old", _msg(2015)), record_from_crossref("conf", _msg(2024, "proceedings-article"))]
    rc = check_rules(recs, cfg)
    assert (rc.total, rc.journal, rc.recent_journal) == (9, 8, 7)
    assert not rc.passed  # 9 < min_count
    recent_line = rc.lines[2]
    assert recent_line[1] == "7/9 = 78%" and recent_line[2]


def test_title_match_ignores_case_and_punctuation() -> None:
    assert title_matches("U-Net: Convolutional Networks", "U-net — convolutional networks")
    assert not title_matches("U-Net", "DeepLab")


def test_entries_require_claim_and_title(tmp_path: Path) -> None:
    f = tmp_path / "r.yaml"
    f.write_text("a:\n  doi: 10.1/x\n  section: '1'\n  claim: c\n  checked: abstrak\n", encoding="utf-8")
    with pytest.raises(ReferenceError, match="title"):
        load_entries(f)
    f.write_text("a:\n  doi: 10.1/x\n  title: t\n  section: '1'\n  checked: abstrak\n", encoding="utf-8")
    with pytest.raises(ReferenceError, match="claim"):
        load_entries(f)


def test_curated_list_is_valid() -> None:
    cfg = load_paper_config(ROOT / "configs", ROOT)
    entries = load_entries(cfg.list_path)
    assert len(entries) >= cfg.min_count
    assert all("TODO" not in e.claim and e.section != "?" for e in entries)
