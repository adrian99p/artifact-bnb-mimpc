"""Tables of the paper as aligned plain text in results/tables."""

from pathlib import Path

TABLES = Path(__file__).resolve().parents[3] / "results" / "tables"


def save(title: str, header: list[str], rows: list[list], filename: str) -> None:
    """Write the table under its title, the first column left-aligned and the others right-aligned."""
    cells = [header, *([str(value) for value in row] for row in rows)]
    widths = [max(len(row[k]) for row in cells) for k in range(len(header))]
    lines = ["  ".join(value.ljust(w) if k == 0 else value.rjust(w) for k, (value, w) in enumerate(zip(row, widths)))
             for row in cells]
    lines.insert(1, "-" * len(lines[0]))
    path = TABLES / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([title, "", *lines]) + "\n")
    print(f"Saved {path}")
