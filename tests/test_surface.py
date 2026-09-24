"""Rendering the migration template. No database."""
import re

import pytest

from kita_search import Surface, pick_mode, render


def s(**kw):
    base = dict(schema="app", table="notes", doc_expr="title || ' ' || coalesce(body, '')")
    base.update(kw)
    return Surface(**base)


def test_render_fills_every_placeholder():
    sql = render(s(dim=768, name="notes"))
    assert not re.search(r"\{\{[A-Z_]+\}\}", sql)
    assert "vector(768)" in sql
    assert "app.notes_hybrid_search" in sql and "app.notes_hybrid_similar" in sql
    assert "pg_notify('kita_search_notes'" in sql
    assert "length(v_q) < 80" in sql


def test_name_defaults_to_table():
    assert s().surface_name == "notes"
    assert s(name="kb").search_fn == "app.kb_hybrid_search"
    assert s().channel == "kita_search_notes"


@pytest.mark.parametrize("field,value", [
    ("schema", "App"), ("table", "notes; drop table x"), ("id_col", "id--"),
    ("doc_col", "1doc"), ("ts_config", "english'"), ("name", "a" * 60),
])
def test_bad_identifiers_rejected(field, value):
    with pytest.raises(ValueError):
        render(s(**{field: value}))


def test_bad_values_rejected():
    with pytest.raises(ValueError):
        render(s(doc_expr="title); drop table notes; --"))
    with pytest.raises(ValueError):
        render(s(dim=0))
    with pytest.raises(ValueError):
        render(s(id_type="text); drop"))


def test_unknown_placeholder_is_caught():
    with pytest.raises(ValueError, match="unfilled"):
        render(s(), template="SELECT {{NOPE}}")


def test_pick_mode_matches_sql_rule():
    assert pick_mode("oauth expiry") == "phrase"
    assert pick_mode("x" * 80) == "document"
    assert pick_mode("  " + "x" * 79 + "  ") == "phrase"
    assert pick_mode("short", "document") == "document"
    with pytest.raises(ValueError):
        pick_mode("q", "fuzzy")


def test_multiline_doc_expr_never_lands_in_a_comment():
    from kita_search.surface import TEMPLATE
    for line in TEMPLATE.read_text().splitlines():
        if line.lstrip().startswith("--"):
            assert "{{DOC_EXPR}}" not in line, line
