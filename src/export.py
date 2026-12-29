"""
Scrittura di tabelle su file Excel, comune agli script che salvano risultati.
"""
import os
from dataclasses import dataclass

from openpyxl import Workbook
from openpyxl.utils import get_column_letter

from trainer import CHECKPOINT_DIR

EXCEL_SUFFIX = ".xlsx"

# spazio aggiunto alla cella piu' lunga di una colonna, in caratteri
EXCEL_COLUMN_PADDING = 2


@dataclass
class Table:
    """Tabella da esportare: name e' il nome del foglio Excel."""
    name: str
    header: tuple[str, ...]
    rows: list[tuple[str, ...]]


def build_export_path(file_name: str) -> str:
    """Percorso di un file esportato dentro CHECKPOINT_DIR, ad esempio "grid_RANDOM.xlsx" -> checkpoints/grid_RANDOM.xlsx."""
    return os.path.join(CHECKPOINT_DIR, file_name)


def write_excel(path: str, tables: list[Table]) -> None:
    """Scrive le tabelle in un file Excel, un foglio per tabella nell'ordine di tables, creando la cartella se manca.
    Ogni colonna e' larga quanto la sua cella piu' lunga."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    workbook = Workbook()
    # il foglio vuoto creato da Workbook() non serve: ogni tabella ha il suo
    empty_sheet = workbook.active
    if empty_sheet is None:
        raise RuntimeError("il Workbook appena creato dovrebbe avere un foglio iniziale, ma non ne ha nessuno")
    workbook.remove(empty_sheet)
    for table in tables:
        sheet = workbook.create_sheet(title=table.name)
        sheet.append(table.header)
        for row in table.rows:
            sheet.append(row)
        for column_index, column_header in enumerate(table.header, start=1):
            width = len(column_header)
            for row in table.rows:
                width = max(width, len(row[column_index - 1]))
            sheet.column_dimensions[get_column_letter(column_index)].width = width + EXCEL_COLUMN_PADDING
    workbook.save(path)
    print(f"tabelle salvate in {os.path.basename(path)}")
