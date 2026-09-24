"""A search surface: one table with hybrid search, and its migration.

The migration is a template (sql/hybrid_search.template.sql). render()
fills its {{PLACEHOLDERS}} after checking each one, so a typo fails here
and not halfway through a migration.
"""
import re
from dataclasses import dataclass
from pathlib import Path

# sql/ sits at the repo root; an installed wheel carries it inside the package.
_HERE = Path(__file__).resolve().parent
SQL_DIR = next((d for d in (_HERE / "sql", _HERE.parent.parent / "sql") if d.is_dir()), _HERE / "sql")
TEMPLATE = SQL_DIR / "hybrid_search.template.sql"
EXTENSIONS = SQL_DIR / "00_extensions.sql"

_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_TYPE = re.compile(r"^[a-z][a-z0-9 _]{0,40}$")
_PLACEHOLDER = re.compile(r"\{\{[A-Z_]+\}\}")


@dataclass(frozen=True)
class Surface:
    schema: str
    table: str
    doc_expr: str
    id_col: str = "id"
    id_type: str = "bigint"
    doc_col: str = "search_doc"
    ts_config: str = "english"
    dim: int = 768
    name: str = ""
    phrase_max_chars: int = 80

    @property
    def surface_name(self) -> str:
        return self.name or self.table

    @property
    def channel(self) -> str:
        return f"kita_search_{self.surface_name}"

    @property
    def search_fn(self) -> str:
        return f"{self.schema}.{self.surface_name}_hybrid_search"

    @property
    def similar_fn(self) -> str:
        return f"{self.schema}.{self.surface_name}_hybrid_similar"

    @property
    def qualified_table(self) -> str:
        return f"{self.schema}.{self.table}"

    def validate(self) -> None:
        for label, value in (("schema", self.schema), ("table", self.table), ("id_col", self.id_col),
                             ("doc_col", self.doc_col), ("ts_config", self.ts_config),
                             ("name", self.surface_name)):
            if not _IDENT.match(value):
                raise ValueError(f"{label} must be a lowercase SQL identifier, got {value!r}")
        if len(self.channel) > 63:
            raise ValueError(f"name too long: channel {self.channel!r} exceeds 63 chars")
        if not _TYPE.match(self.id_type):
            raise ValueError(f"id_type must be a plain type name, got {self.id_type!r}")
        if not 1 <= int(self.dim) <= 16000:
            raise ValueError(f"dim must be 1..16000, got {self.dim}")
        if not 1 <= int(self.phrase_max_chars) <= 10000:
            raise ValueError("phrase_max_chars must be 1..10000")
        if not self.doc_expr.strip() or ";" in self.doc_expr:
            raise ValueError("doc_expr must be one SQL expression (no semicolons)")


def render(surface: Surface, template: str = None) -> str:
    """Return the migration SQL for this surface."""
    surface.validate()
    sql = template if template is not None else TEMPLATE.read_text()
    values = {
        "SCHEMA": surface.schema,
        "TABLE": surface.table,
        "ID_COL": surface.id_col,
        "ID_TYPE": surface.id_type,
        "DOC_COL": surface.doc_col,
        "DOC_EXPR": surface.doc_expr.strip(),
        "TS_CONFIG": surface.ts_config,
        "DIM": str(int(surface.dim)),
        "NAME": surface.surface_name,
        "PHRASE_MAX_CHARS": str(int(surface.phrase_max_chars)),
    }
    for key, value in values.items():
        sql = sql.replace("{{" + key + "}}", value)
    left = _PLACEHOLDER.findall(sql)
    if left:
        raise ValueError(f"unfilled placeholders: {sorted(set(left))}")
    return sql
