import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from fastapi import HTTPException
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

from config import KNOWLEDGE_DIR

ALLOWED_EXTENSIONS = {".csv", ".docx", ".md", ".pdf", ".txt"}
ROLE_SCOPES = {
    "sales": {"shared", "sales"},
    "hr": {"shared", "hr"},
    "admin": {"shared", "sales", "hr"},
}
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_DOCUMENT_CHARS = 500_000
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class DocumentChunk:
    document_id: str
    name: str
    text: str


def _extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if path.suffix.lower() == ".docx":
        document = Document(path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _chunks(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()[:MAX_DOCUMENT_CHARS]
    return [
        normalized[start : start + CHUNK_SIZE]
        for start in range(0, len(normalized), CHUNK_SIZE - CHUNK_OVERLAP)
        if normalized[start : start + CHUNK_SIZE].strip()
    ]


def _accessible_scopes(role: str) -> set[str]:
    return ROLE_SCOPES.get(role, set())


def _iter_documents(role: str):
    for scope in sorted(_accessible_scopes(role)):
        scope_root = KNOWLEDGE_DIR / scope
        if not scope_root.is_dir():
            continue
        for path in scope_root.rglob("*"):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.lower() not in ALLOWED_EXTENSIONS
                or path.stat().st_size > MAX_FILE_BYTES
            ):
                continue
            yield scope, scope_root, path


def list_documents(role: str) -> list[dict[str, str]]:
    documents = []
    for scope, scope_root, path in _iter_documents(role):
        documents.append(
            {
                "document_id": f"{scope}/{path.relative_to(scope_root).as_posix()}",
                "name": path.name,
                "scope": scope,
            }
        )
    return documents


def retrieve(query: str, role: str, limit: int = 4) -> list[dict[str, object]]:
    chunks: list[DocumentChunk] = []
    for scope, scope_root, path in _iter_documents(role):
        try:
            text = _extract_text(path)
        except (OSError, ValueError, UnicodeError):
            continue
        document_id = f"{scope}/{path.relative_to(scope_root).as_posix()}"
        chunks.extend(
            DocumentChunk(document_id, path.name, chunk) for chunk in _chunks(text)
        )

    if not chunks:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
        query_vector = vectorizer.transform([query])
    except ValueError:
        return []

    scores = (matrix @ query_vector.T).toarray().ravel()
    selected = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    citations = []
    for index in selected:
        score = float(scores[index])
        if score < 0.02 or len(citations) >= limit:
            break
        chunk = chunks[index]
        citations.append(
            {
                "document_id": chunk.document_id,
                "name": chunk.name,
                "excerpt": chunk.text[:500],
                "relevance": round(score, 4),
            }
        )
    return citations


def resolve_document(document_id: str, role: str) -> Path:
    scope, separator, relative_name = document_id.partition("/")
    if not separator or scope not in _accessible_scopes(role):
        raise HTTPException(status_code=404, detail="Document not found")

    scope_root = (KNOWLEDGE_DIR / scope).resolve()
    target = (scope_root / relative_name).resolve()
    try:
        target.relative_to(scope_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc

    if (
        target.is_symlink()
        or not target.is_file()
        or target.suffix.lower() not in ALLOWED_EXTENSIONS
        or target.stat().st_size > MAX_FILE_BYTES
    ):
        raise HTTPException(status_code=404, detail="Document not found")
    return target
