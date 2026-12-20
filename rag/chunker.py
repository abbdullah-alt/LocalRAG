"""Custom recursive text chunker with configurable overlap and metadata preservation."""

from __future__ import annotations

from rag.models import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class RecursiveTextChunker:
    """Splits text recursively along natural semantic boundaries with overlap.

    Hierarchy of boundaries:
      1. Paragraph breaks (``\\n\\n``)
      2. Line breaks (``\\n``)
      3. Sentence endings (``. ``)
      4. Word spaces (`` ``)
      5. Hard character split (``""``) as last resort for very long tokens
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split_text(self, text: str) -> list[str]:
        """Split a raw text string into overlapping chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        pieces = self._split_recursive(cleaned, self.separators)
        return self._merge_with_overlap(pieces)

    def _split_recursive(
        self, text: str, separators: tuple[str, ...]
    ) -> list[str]:
        """Recursively break ``text`` until every piece is <= ``chunk_size``."""
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        if sep not in text:
            return self._split_recursive(text, remaining_seps)

        raw_parts = text.split(sep)
        # Re-attach separator to preserve punctuation / whitespace semantics
        segments: list[str] = []
        for idx, part in enumerate(raw_parts):
            if idx < len(raw_parts) - 1:
                piece = part + sep
            else:
                piece = part
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                segments.append(piece)
            else:
                segments.extend(self._split_recursive(piece, remaining_seps))
        return segments

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """Greedily merge small pieces into chunks up to ``chunk_size`` with overlap."""
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for piece in pieces:
            piece_len = len(piece)
            if current_parts and current_len + piece_len > self.chunk_size:
                chunk_text = "".join(current_parts).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # Build overlap prefix from the tail of the previous chunk
                overlap_text = self._extract_overlap(chunk_text)
                if overlap_text:
                    current_parts = [overlap_text]
                    current_len = len(overlap_text)
                else:
                    current_parts = []
                    current_len = 0

                # If overlap + new piece still exceeds chunk_size, trim overlap
                if current_parts and current_len + piece_len > self.chunk_size:
                    allowed = max(0, self.chunk_size - piece_len)
                    if allowed > 0:
                        trimmed = overlap_text[-allowed:].lstrip()
                        current_parts = [trimmed + " "] if trimmed else []
                        current_len = len(current_parts[0]) if current_parts else 0
                    else:
                        current_parts = []
                        current_len = 0

            current_parts.append(piece)
            current_len += piece_len

        tail = "".join(current_parts).strip()
        if tail and (not chunks or tail != chunks[-1]):
            chunks.append(tail)

        return chunks

    def _extract_overlap(self, previous_chunk: str) -> str:
        """Take up to ``chunk_overlap`` trailing characters, preferring a word boundary."""
        if self.chunk_overlap <= 0 or not previous_chunk:
            return ""
        if len(previous_chunk) <= self.chunk_overlap:
            return previous_chunk + " "

        tail = previous_chunk[-self.chunk_overlap :]
        # Snap forward to the first space so we don't start mid-word when possible
        first_space = tail.find(" ")
        if 0 < first_space < len(tail) - 1:
            tail = tail[first_space + 1 :]
        return tail.strip() + " " if tail.strip() else ""

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Chunk every non-empty page of a Document and attach exact source metadata."""
        all_chunks: list[Chunk] = []
        global_chunk_index = 0

        for page in document.pages:
            if not page.text or not page.text.strip():
                continue

            page_chunks = self.split_text(page.text)
            search_cursor = 0

            for chunk_text in page_chunks:
                # Locate approximate character offsets within the page
                probe = chunk_text[: min(40, len(chunk_text))]
                found_at = page.text.find(probe, max(0, search_cursor - self.chunk_overlap))
                if found_at == -1:
                    found_at = page.text.find(probe)
                char_start = found_at if found_at != -1 else search_cursor
                char_end = min(len(page.text), char_start + len(chunk_text))
                search_cursor = max(search_cursor, char_start + 1)

                all_chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}_c{global_chunk_index:04d}",
                        doc_id=document.doc_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=global_chunk_index,
                        text=chunk_text,
                        char_start=char_start,
                        char_end=char_end,
                    )
                )
                global_chunk_index += 1

        return all_chunks
