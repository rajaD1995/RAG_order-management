"""
Watches the document source directory for create/modify/delete events and
triggers incremental reindexing instead of a full rebuild.
Built on `watchdog`. Run via `python -m core.data_ingestion.file_watcher`
or wire into the FastAPI app's lifespan/startup hook.
"""
from __future__ import annotations

# ============================================================================
# 🎓 BEGINNER GUIDE
# ============================================================================
# This file answers the question: "what happens when someone edits, adds,
# or deletes a document AFTER it's already been indexed?" Without this,
# you'd have to manually re-run the whole indexing pipeline over ALL files
# every time ONE file changes — wasteful and slow at scale.
#
# `watchdog` is a third-party library that watches a folder at the OS level
# and calls a method on your `FileSystemEventHandler` subclass whenever a
# file is created/modified/deleted — you don't have to poll the folder
# yourself in a loop.
#
# New concept: `asyncio.run_coroutine_threadsafe`. watchdog's callbacks
# (on_created, on_modified, ...) are called from a separate background
# THREAD, not from our main async event loop. You can't just `await`
# something from inside a thread — `run_coroutine_threadsafe` is the
# bridge that safely schedules our async `index_file()` coroutine to run
# on the main event loop from that other thread.
#
# 💼 INTERVIEW ANGLE — "How do you handle document updates without a full reindex?"
#   Answer: event-driven incremental indexing, exactly like this file —
#   on a "modified" event, delete that file's OLD chunks (by source_path)
#   from the vector store and BM25 index, then re-parse and re-embed ONLY
#   that file, then invalidate any cache entries that might have served
#   a stale answer (see cache.cache_manager.CacheManager.invalidate_by_source).
#
# 🚀 PRODUCTION UPGRADE PATH (this scaffold leaves a TODO below)
#   - `on_deleted` currently only logs — it needs to actually call
#     `vector_store.delete_by_source(path)` and `bm25_index.remove_by_source(path)`
#     (both already exist as methods) so deleted files don't keep
#     showing up in search results forever.
#   - In a real deployment, prefer polling a "last modified" timestamp per
#     file over OS-level file events if your documents live in cloud
#     storage (S3/SharePoint/Google Drive) rather than a local folder —
#     `watchdog` only watches local filesystems. For SharePoint/Outlook
#     specifically (as in your ESOR daily-report use case), you'd replace
#     this whole file with a scheduled job that calls the Microsoft Graph
#     API to check for new attachments, since there's no "local folder" to
#     watch until a human (or a script) downloads the file there first.
# ============================================================================


import asyncio
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from utils.config_loader import get
from utils.validators import is_supported_file
from logger.log_manager import log_info


class DocumentChangeHandler(FileSystemEventHandler):
    """Bridges synchronous watchdog callbacks into the async indexing pipeline."""

    def __init__(self, indexing_pipeline, loop: asyncio.AbstractEventLoop):
        self.indexing_pipeline = indexing_pipeline
        self.loop = loop

    def _schedule(self, coro) -> None:
        asyncio.run_coroutine_threadsafe(coro, self.loop)

    def on_created(self, event):
        path = Path(event.src_path)
        if not event.is_directory and is_supported_file(path):
            log_info("file_watcher_created", path=str(path))
            self._schedule(self.indexing_pipeline.index_file(path))

    def on_modified(self, event):
        path = Path(event.src_path)
        if not event.is_directory and is_supported_file(path):
            log_info("file_watcher_modified", path=str(path))
            self._schedule(self.indexing_pipeline.index_file(path))

    def on_deleted(self, event):
        path = Path(event.src_path)
        if not event.is_directory:
            log_info("file_watcher_deleted", path=str(path))
            self._schedule(self._handle_delete(str(path)))

    async def _handle_delete(self, path_str: str) -> None:
        """Remove the deleted file's chunks from BOTH indexes — if you only
        clear one, search results get inconsistent (e.g. BM25 still finds
        a deleted document but the vector store doesn't, or vice versa)."""
        self.indexing_pipeline.vector_store.delete_by_source(path_str)
        self.indexing_pipeline.bm25_index.remove_by_source(path_str)


def start_watcher(indexing_pipeline, loop: asyncio.AbstractEventLoop) -> Observer:
    source_dir = get("document_ingestion.source_dir", "./data/uploads")
    Path(source_dir).mkdir(parents=True, exist_ok=True)

    handler = DocumentChangeHandler(indexing_pipeline, loop)
    observer = Observer()
    observer.schedule(handler, source_dir, recursive=True)
    observer.start()
    log_info("file_watcher_started", source_dir=source_dir)
    return observer
