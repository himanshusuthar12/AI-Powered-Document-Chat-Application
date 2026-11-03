from pathlib import Path

from docx import Document as WordDocument
from openpyxl import load_workbook
from pypdf import PdfReader
from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.models import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xlsm"}


def extract_text(path: Path) -> str:
    extension = path.suffix.lower()
    if extension == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if extension == ".docx":
        document = WordDocument(path)
        return "\n".join([paragraph.text for paragraph in document.paragraphs] + [
            " | ".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        ])
    if extension in {".xlsx", ".xlsm"}:
        workbook = load_workbook(path, read_only=True, data_only=True)
        return "\n".join(
            f"[{sheet.title}] " + " | ".join(str(value) for row in sheet.iter_rows(values_only=True)
                                                  if any(value is not None for value in row)
                                                  for value in row if value is not None)
            for sheet in workbook.worksheets
        )
    raise ValueError("Unsupported file format")


def split_document(document: Document, text: str) -> list[LangChainDocument]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=160)
    return splitter.create_documents(
        [text],
        metadatas=[{"document_id": str(document.id), "filename": document.filename}],
    )
