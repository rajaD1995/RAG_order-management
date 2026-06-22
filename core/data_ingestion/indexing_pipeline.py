"""
Orchestrates: scan source_dir -> dispatch to the right loader -> embed ->
upsert into the vector DB + BM25 index. Used by both the startup indexer
and the /api/v1/admin/reindex endpoint.
"""
from __future__ import annotations
import json
# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# This is the "conveyor belt" that turns files sitting in a folder into
# searchable chunks in the vector database. `index_directory()` is called
# once at startup (or via the admin /reindex endpoint) and walks every file:
#   file on disk -> load_chunks_for_file() -> embed_batch() -> vector_store.upsert()
#                                                            -> bm25_index.add_documents()
# Both the vector store (semantic search) and the BM25 index (keyword
# search) get updated together, because the retrieval pipeline searches
# BOTH and merges the results (see core/retrieval/hybrid_retriever.py).
#
# 💼 INTERVIEW ANGLE — "How would you index 2000 files? What if some are huge?"
#   This scaffold's `for path in files: await self.index_file(path)` loop is
#   SEQUENTIAL — file #2 doesn't start until file #1 is fully embedded and
#   upserted. That's fine for a demo with a handful of files, but it's the
#   wrong answer for 2000 files in an interview. A better design:
#     1. Fan out: process N files concurrently with `asyncio.gather` (or a
#        proper task queue like Celery/RQ if files need retry/backoff and
#        you want this to survive a process restart mid-run).
#     2. Batch the embedding calls across files, not just within one file —
#        sending the embedding model 1 text vs. 32 texts at once is far
#        more efficient (this scaffold's EmbeddingManager.embed_batch
#        already batches WITHIN a file via embedding.batch_size in
#        settings.yaml; the next step is batching ACROSS files too).
#     3. For "what if a file is huge" (e.g. a 500-page PDF) — that's a
#        chunking/memory problem, not a pipeline problem: make sure the
#        loader streams the file page-by-page instead of loading the whole
#        document into memory as one string (see document_loader.py).
#     4. Track partial progress (this scaffold's `IndexingStatus` already
#        counts indexed/failed/total) so a crash halfway through 2000 files
#        doesn't force you to restart from zero — re-running should skip
#        files that already succeeded (needs a "last indexed at" timestamp
#        per file, compared against the file's last-modified time).
#
# 🚀 PRODUCTION UPGRADE PATH
#   - Swap the sequential `for` loop for a bounded-concurrency fan-out:
#         semaphore = asyncio.Semaphore(8)  # max 8 files in flight at once
#         async def _bounded(path):
#             async with semaphore:
#                 return await self.index_file(path)
#         await asyncio.gather(*[_bounded(p) for p in files])
#   - Move this whole class behind a task queue (Celery/RQ/Arq) once you
#     need retries, scheduling, or to run indexing on a separate machine
#     from the API server.
# ============================================================================


from pathlib import Path
from typing import List

from models.data_models import Chunk, IndexingStatus
from core.data_ingestion.document_loader import load_document
from core.data_ingestion.excel_loader import MatrixExcelLoader
from core.data_ingestion.excel_loader import ExcelWorkbookLoader
from core.retrieval.embedding import EmbeddingManager
from utils.config_loader import get
from utils.exception_handler import DocumentParsingError
from utils.validators import is_supported_file, is_within_size_limit
from logger.log_manager import log_error, log_info


class IndexingPipeline:
    def __init__(self, vector_store, bm25_index, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedding_manager = embedding_manager
        self._status = IndexingStatus(total_documents=0, indexed_documents=0, failed_documents=0)

    def _load_chunks_for_file(self, path: Path) -> List[Chunk]:

        if path.suffix.lower() in [".xlsx", ".xls", ".csv"]:

            workbook_loader = ExcelWorkbookLoader(
                path,
                ocr_image_only_sheets=True
            )

            return workbook_loader.load_all_chunks()

        return load_document(path)

    async def index_file(self, path: Path) -> int:
        """Index a single file; returns number of chunks indexed."""
        if not is_supported_file(path):
            raise DocumentParsingError(f"Unsupported file type: {path.suffix}")
        if not is_within_size_limit(path):
            raise DocumentParsingError(f"File exceeds size limit: {path.name}")

        # chunks = self._load_chunks_for_file(path)
        # if not chunks:
        #     log_error("no_chunks_produced", file=str(path))
        #     return 0

        # test

        chunks = self._load_chunks_for_file(path)

        print("\nFILE:", path.name)
        print("CHUNKS:", len(chunks))

        for i, chunk in enumerate(chunks[:3]):
            print(f"\nCHUNK {i+1}")
            print(chunk.text[:500])

        embeddings = await self.embedding_manager.embed_batch([c.text for c in chunks])
        self.vector_store.upsert(chunks, embeddings)
        self.bm25_index.add_documents(chunks)
        log_info("file_indexed", file=str(path), num_chunks=len(chunks))
        log_info("embedding_started",file=path.name)
        log_info("embedding_completed",file=path.name,vectors=len(embeddings))

        return len(chunks)

    async def index_directory(self, source_dir: str | None = None) -> IndexingStatus:
        directory = Path(source_dir or get("document_ingestion.source_dir", "./data/uploads"))
        directory.mkdir(parents=True, exist_ok=True)

        files = [p for p in directory.rglob("*") if p.is_file() and is_supported_file(p)]
        self._status = IndexingStatus(
            total_documents=len(files),
            indexed_documents=0,
            failed_documents=0,
            in_progress=True,
            successful_files=[],
            failed_files=[]
        )

        for path in files:
            try:
                print(f"INDEXING: {path}")

                await self.index_file(path)

                print(f"SUCCESS: {path}")

                self._status.indexed_documents += 1

                self._status.successful_files.append({
                    "file": path.name,
                    "path": str(path)
                })

                # NEW CODE STARTS HERE
                metadata = self._load_metadata()

                metadata[str(path)] = {
                    "modified_time": path.stat().st_mtime
                }

                self._save_metadata(metadata)
                # NEW CODE ENDS HERE

            except Exception as exc:

                log_error(
                    "indexing_failed",
                    file=str(path),
                    error=str(exc)
                )

                self._status.failed_documents += 1
                self._status.failed_files.append({
                    "file": path.name,
                    "path": str(path),
                    "error": str(exc)
                })

        self._status.in_progress = False
        print(self._status.model_dump())
        return self._status
    
    # New

    def _load_metadata(self):
        path = Path("data/index_metadata.json")

        if not path.exists():
            return {}

        return json.loads(path.read_text())


    def _save_metadata(self, metadata):
        Path("data/index_metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

    def get_status(self) -> IndexingStatus:
        return self._status
    
    def _load_metadata(self):
        metadata_file = Path("data/index_metadata.json")

        if not metadata_file.exists():
            return {}

        with open(metadata_file, "r") as f:
            return json.load(f)


    def _save_metadata(self, metadata):
        metadata_file = Path("data/index_metadata.json")

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)
