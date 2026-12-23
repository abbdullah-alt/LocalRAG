# LocalRAG Architecture & Grounding Guide

## Context Windows and Chunking Strategy
Large language models have finite context windows, and feeding an entire 100-page document into a prompt dilutes attention and degrades factual accuracy. Retrieval works best when each chunk holds one focused concept of roughly 400 to 600 characters.

## Recursive Text Splitting and Overlap
Naive fixed-character splitting cuts sentences in half and destroys semantic coherence. Recursive splitting tries paragraph breaks first, then single newlines, then sentence boundaries, and finally word spaces. Adding 15 to 20 percent overlap between adjacent chunks prevents facts near boundaries from being severed.

## Metadata Provenance for Citations
Attaching doc_id, filename, page_number, and chunk_index to every chunk enables verifiable inline citations. When the generator cites [1] or [2], the user interface can jump straight to the exact source passage and page number.

## Grounded Generation and Hallucination Control
Grounded prompt engineering formats retrieved chunks as numbered evidence blocks and instructs the chat model to answer strictly from those blocks. Keeping generation temperature low at 0.15 reduces creative drift and ensures the model replies "I couldn't find this in your uploaded documents." when evidence is absent.
