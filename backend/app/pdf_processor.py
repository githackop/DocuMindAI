"""PDF validation, text extraction, and metadata-preserving chunking."""

import hashlib
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails validation or extraction."""


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    document_name: str
    file_hash: str
    page_number: int
    chunk_index: int
    text: str

    def to_metadata(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "file_hash": self.file_hash,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
        }


class PDFProcessor:
    """Validates, extracts page-level text, and chunks PDFs with full metadata."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_file_size_bytes: int = 25 * 1024 * 1024,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_size_bytes = max_file_size_bytes
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        name = Path(filename or "document.pdf").name.strip()
        return name or "document.pdf"

    @staticmethod
    def compute_hash(content: bytes) -> str:
        return hashlib.sha256(content).hexdigest()

    def validate_pdf(self, filename: str, content: bytes) -> str:
        safe_name = self.sanitize_filename(filename)
        if not safe_name.lower().endswith(".pdf"):
            raise PDFValidationError(
                f"'{safe_name}' is not a PDF file. Only .pdf files are supported."
            )
        if not content:
            raise PDFValidationError(f"'{safe_name}' is empty (0 bytes).")
        if len(content) > self.max_file_size_bytes:
            limit_mb = self.max_file_size_bytes / (1024 * 1024)
            raise PDFValidationError(
                f"'{safe_name}' exceeds the maximum allowed size of {limit_mb:.0f} MB."
            )
        if not content.lstrip()[:5].startswith(b"%PDF-"):
            raise PDFValidationError(
                f"'{safe_name}' does not have a valid PDF header and may be corrupted."
            )
        return safe_name

    @staticmethod
    def _clean_text(text: str) -> str:
        # Collapse excessive blank lines/whitespace while keeping paragraph breaks
        text = text.replace("\x00", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def extract_pages(self, safe_name: str, content: bytes) -> Tuple[int, List[Tuple[int, str]]]:
        """Return (total_pages, list of (1-indexed page_number, cleaned_text))."""
        try:
            reader = PdfReader(io.BytesIO(content))
        except PdfReadError as exc:
            raise PDFValidationError(
                f"'{safe_name}' could not be parsed (corrupted or invalid PDF)."
            ) from exc
        except Exception as exc:
            raise PDFValidationError(
                f"Failed to open '{safe_name}': {exc}"
            ) from exc

        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise PDFValidationError(
                        f"'{safe_name}' is password-protected and cannot be processed."
                    )
            except PDFValidationError:
                raise
            except Exception as exc:
                raise PDFValidationError(
                    f"'{safe_name}' is encrypted and could not be unlocked."
                ) from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise PDFValidationError(f"'{safe_name}' contains 0 pages.")

        pages: List[Tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("Failed extracting text on page %d of %s: %s", idx, safe_name, exc)
                raw_text = ""
            cleaned = self._clean_text(raw_text)
            if cleaned:
                pages.append((idx, cleaned))

        if not pages:
            raise PDFValidationError(
                f"No extractable text found in '{safe_name}'. It may be a scanned image-only PDF."
            )

        return total_pages, pages

    def process_pdf(
        self, filename: str, content: bytes
    ) -> Tuple[str, str, int, List[DocumentChunk]]:
        """Validate, extract, and chunk a PDF.

        Returns (document_id, file_hash, total_page_count, chunks).
        """
        safe_name = self.validate_pdf(filename, content)
        file_hash = self.compute_hash(content)
        document_id = file_hash[:16]

        total_pages, pages = self.extract_pages(safe_name, content)
        chunks: List[DocumentChunk] = []
        global_chunk_index = 0

        for page_number, page_text in pages:
            split_texts = self.splitter.split_text(page_text)
            for part in split_texts:
                cleaned_part = part.strip()
                if not cleaned_part:
                    continue
                chunk_id = f"{document_id}_p{page_number}_c{global_chunk_index}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=safe_name,
                        file_hash=file_hash,
                        page_number=page_number,
                        chunk_index=global_chunk_index,
                        text=cleaned_part,
                    )
                )
                global_chunk_index += 1

        if not chunks:
            raise PDFValidationError(
                f"'{safe_name}' produced 0 text chunks after splitting."
            )

        logger.info(
            "Processed '%s' (%d pages, %d chunks, hash=%s)",
            safe_name,
            total_pages,
            len(chunks),
            document_id,
        )
        return document_id, file_hash, total_pages, chunks
