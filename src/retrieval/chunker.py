"""Recursive, markdown-aware document chunker with overlap and metadata tracking."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class Document:
    """Raw input document prior to chunking."""

    text: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A single indexed chunk with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


class RecursiveChunker:
    """Splits text recursively along semantic boundaries with configurable overlap.

    Tracks the nearest preceding Markdown heading inside chunk metadata so
    citations and rerankers retain structural context.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        separators: Optional[Iterable[str]] = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators) if separators is not None else _DEFAULT_SEPARATORS

    def _make_chunk_id(self, source: str, index: int, text: str) -> str:
        digest = hashlib.sha1(f"{source}:{index}:{text[:128]}".encode("utf-8")).hexdigest()[:10]
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(source).stem).strip("_") or "doc"
        return f"{stem}_{index:03d}_{digest}"

    def _recursive_split(self, text: str, separators: tuple[str, ...]) -> List[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        sep = separators[0]
        rest = separators[1:]

        if sep == "":
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        if sep not in text:
            return self._recursive_split(text, rest)

        parts = text.split(sep)
        merged: List[str] = []
        current = ""

        for raw_part in parts:
            piece = raw_part.strip()
            if not piece:
                continue

            if len(piece) > self.chunk_size:
                if current:
                    merged.append(current)
                    current = ""
                merged.extend(self._recursive_split(piece, rest))
                continue

            candidate = f"{current}{sep}{piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = piece

        if current:
            merged.append(current)
        return merged

    def _apply_overlap(self, pieces: List[str]) -> List[str]:
        if self.chunk_overlap == 0 or len(pieces) <= 1:
            return pieces

        overlapped: List[str] = [pieces[0]]
        for idx in range(1, len(pieces)):
            prev_tail = pieces[idx - 1][-self.chunk_overlap :].lstrip()
            combined = f"{prev_tail} {pieces[idx]}".strip() if prev_tail else pieces[idx]
            if len(combined) > self.chunk_size + self.chunk_overlap:
                combined = combined[-(self.chunk_size + self.chunk_overlap) :]
            overlapped.append(combined)
        return overlapped

    def _extract_sections(self, text: str) -> List[tuple[Optional[str], str]]:
        sections: List[tuple[Optional[str], str]] = []
        current_heading: Optional[str] = None
        buffer: List[str] = []

        for line in text.splitlines():
            match = _HEADING_RE.match(line)
            if match:
                if buffer:
                    sections.append((current_heading, "\n".join(buffer).strip()))
                    buffer = []
                current_heading = match.group(2).strip()
            else:
                buffer.append(line)

        if buffer:
            sections.append((current_heading, "\n".join(buffer).strip()))

        return [(h, body) for h, body in sections if body]

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """Split a single Document into overlapping Chunks with metadata."""
        sections = self._extract_sections(doc.text)
        if not sections:
            return []

        chunks: List[Chunk] = []
        chunk_index = 0
        for heading, body in sections:
            raw_pieces = self._recursive_split(body, self.separators)
            pieces = self._apply_overlap(raw_pieces)
            for piece in pieces:
                meta = dict(doc.metadata)
                if heading:
                    meta["section"] = heading
                meta["char_count"] = len(piece)
                chunks.append(
                    Chunk(
                        chunk_id=self._make_chunk_id(doc.source, chunk_index, piece),
                        text=piece,
                        source=doc.source,
                        chunk_index=chunk_index,
                        metadata=meta,
                    )
                )
                chunk_index += 1
        return chunks

    def chunk_documents(self, docs: Iterable[Document]) -> List[Chunk]:
        """Chunk multiple documents sequentially."""
        all_chunks: List[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


def load_markdown_corpus(directory: str | Path, extensions: tuple[str, ...] = (".md", ".txt")) -> List[Document]:
    """Load all text/markdown documents from a directory sorted by filename."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Corpus directory not found: {root}")

    docs: List[Document] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            text = path.read_text(encoding="utf-8")
            docs.append(
                Document(
                    text=text,
                    source=str(path.relative_to(root)),
                    metadata={"filename": path.name},
                )
            )
    return docs
