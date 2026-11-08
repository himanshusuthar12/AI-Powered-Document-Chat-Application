"""Safe document extraction and chunk persistence."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from docx import Document as WordDocument
from langchain_core.documents import Document as LangChainDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pypdf import PdfReader
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.models import Document, DocumentChunk

SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xlsm": "application/vnd.ms-excel.sheet.macroEnabled.12",
}
SUPPORTED_EXTENSIONS_LIST = sorted(SUPPORTED_EXTENSIONS)
_ZIP_REQUIRED_PARTS = {
    ".docx": "word/document.xml",
    ".xlsx": "xl/workbook.xml",
    ".xlsm": "xl/workbook.xml",
}
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x1f\x7f]")


class DocumentProcessingError(ValueError):
    """A user-safe document processing failure."""


@dataclass(frozen=True)
class ExtractedSection:
    text: str
    page_number: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class ChunkData:
    content: str
    chunk_index: int
    page_number: int | None = None
    section: str | None = None


def clean_filename(filename: str | None) -> str:
    name = Path(filename or "document").name
    name = _CONTROL_CHARACTERS.sub("", name).strip()
    return (name or "document")[:255]


def validate_upload(filename: str, content: bytes) -> str:
    """Validate extension, magic bytes and OOXML package shape."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type. Allowed formats: {', '.join(SUPPORTED_EXTENSIONS_LIST)}"
        )
    if not content:
        raise DocumentProcessingError("The uploaded file is empty")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise DocumentProcessingError(
            f"File exceeds the {settings.max_upload_mb} MB limit"
        )

    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise DocumentProcessingError("The file is not a valid PDF document")
        return SUPPORTED_EXTENSIONS[extension]

    if not content.startswith(b"PK\x03\x04"):
        raise DocumentProcessingError("The file is not a valid Office document")
    required_part = _ZIP_REQUIRED_PARTS[extension]
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = set(archive.namelist())
            if required_part not in names or "[Content_Types].xml" not in names:
                raise DocumentProcessingError(
                    "The file does not match its declared Office format"
                )
            if len(names) > 20_000:
                raise DocumentProcessingError(
                    "The document contains too many internal files"
                )
    except zipfile.BadZipFile as exc:
        raise DocumentProcessingError(
            "The file is not a valid Office document"
        ) from exc
    return SUPPORTED_EXTENSIONS[extension]


def _enforce_character_limit(total: int) -> None:
    if total > settings.max_extracted_characters:
        raise DocumentProcessingError(
            "The document contains more text than the configured extraction limit"
        )


def extract_sections(path: Path) -> list[ExtractedSection]:
    extension = path.suffix.lower()
    if extension == ".pdf":
        return _extract_pdf(path)
    if extension == ".docx":
        return _extract_docx(path)
    if extension in {".xlsx", ".xlsm"}:
        return _extract_excel(path)
    raise DocumentProcessingError("Unsupported file format")


def _extract_pdf(path: Path) -> list[ExtractedSection]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise DocumentProcessingError("Password-protected PDFs cannot be processed")
        sections: list[ExtractedSection] = []
        total = 0
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                total += len(text)
                _enforce_character_limit(total)
                sections.append(ExtractedSection(text=text, page_number=index))
        if not sections:
            raise DocumentProcessingError(
                "No readable text was found. Scanned PDFs require OCR before upload"
            )
        return sections
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("The PDF could not be read") from exc


def _extract_docx(path: Path) -> list[ExtractedSection]:
    try:
        document = WordDocument(path)
        parts: list[str] = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        text = "\n".join(parts).strip()
        _enforce_character_limit(len(text))
        if not text:
            raise DocumentProcessingError(
                "No readable text was found in the Word document"
            )
        return [ExtractedSection(text=text, section="Document body")]
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("The Word document could not be read") from exc


def _extract_excel(path: Path) -> list[ExtractedSection]:
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        sections: list[ExtractedSection] = []
        total = 0
        try:
            for sheet in workbook.worksheets:
                rows: list[str] = []
                for row in sheet.iter_rows(values_only=True):
                    values = [
                        str(value).strip()
                        for value in row
                        if value is not None and str(value).strip()
                    ]
                    if values:
                        rows.append(" | ".join(values))
                        total += sum(len(value) for value in values)
                        _enforce_character_limit(total)
                if rows:
                    sections.append(
                        ExtractedSection(
                            text="\n".join(rows), section=f"Sheet: {sheet.title}"
                        )
                    )
        finally:
            workbook.close()
        if not sections:
            raise DocumentProcessingError(
                "No readable values were found in the spreadsheet"
            )
        return sections
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentProcessingError("The spreadsheet could not be read") from exc


def split_sections(sections: list[ExtractedSection]) -> list[ChunkData]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks: list[ChunkData] = []
    seen: set[str] = set()
    for section in sections:
        for piece in splitter.split_text(section.text):
            content = piece.strip()
            if not content or content in seen:
                continue
            seen.add(content)
            chunks.append(
                ChunkData(
                    content=content,
                    chunk_index=len(chunks),
                    page_number=section.page_number,
                    section=section.section,
                )
            )
    if not chunks:
        raise DocumentProcessingError("No readable text was found in the document")
    return chunks


def process_document(path: Path) -> list[ChunkData]:
    return split_sections(extract_sections(path))


def replace_document_chunks(
    db: Session, document: Document, chunks: list[ChunkData]
) -> None:
    db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))
    for chunk in chunks:
        db.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                section=chunk.section,
            )
        )
    document.chunk_count = len(chunks)
    db.flush()


def ensure_document_chunks(db: Session, document: Document) -> list[DocumentChunk]:
    """Backfill chunks for documents created before durable chunk storage."""
    existing = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )
    if existing:
        return existing
    chunks = process_document(Path(document.stored_path))
    replace_document_chunks(db, document, chunks)
    return list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )


def chunks_for_user_index(db: Session, user_id: int) -> list[LangChainDocument]:
    documents = list(
        db.scalars(
            select(Document)
            .where(Document.owner_id == user_id, Document.status == "ready")
            .options(selectinload(Document.chunks))
            .order_by(Document.id)
        ).all()
    )
    result: list[LangChainDocument] = []
    for document in documents:
        chunks = document.chunks
        if not chunks:
            chunks = ensure_document_chunks(db, document)
        for chunk in chunks:
            metadata: dict[str, str | int] = {
                "document_id": str(document.id),
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
            }
            if chunk.page_number is not None:
                metadata["page_number"] = chunk.page_number
            if chunk.section:
                metadata["section"] = chunk.section
            result.append(
                LangChainDocument(page_content=chunk.content, metadata=metadata)
            )
    return result


def chunks_for_document(document: Document) -> list[LangChainDocument]:
    result: list[LangChainDocument] = []
    for chunk in document.chunks:
        metadata: dict[str, str | int] = {
            "document_id": str(document.id),
            "filename": document.filename,
            "chunk_index": chunk.chunk_index,
        }
        if chunk.page_number is not None:
            metadata["page_number"] = chunk.page_number
        if chunk.section:
            metadata["section"] = chunk.section
        result.append(LangChainDocument(page_content=chunk.content, metadata=metadata))
    return result


# Backwards-compatible helpers for existing scripts/tests.
def extract_text(path: Path) -> str:
    return "\n\n".join(section.text for section in extract_sections(path))


def split_document(document: Document, text: str) -> list[LangChainDocument]:
    return [
        LangChainDocument(
            page_content=chunk.content,
            metadata={
                "document_id": str(document.id),
                "filename": document.filename,
                "chunk_index": chunk.chunk_index,
            },
        )
        for chunk in split_sections([ExtractedSection(text=text)])
    ]
