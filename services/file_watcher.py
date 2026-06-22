import asyncio
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler


class UploadFolderHandler(FileSystemEventHandler):

    def __init__(self, indexing_pipeline):
        self.indexing_pipeline = indexing_pipeline
        self.last_modified = {}

    def on_created(self, event):

        if event.is_directory:
            return

        path = Path(event.src_path)

        print(f"NEW FILE DETECTED: {path}")

        asyncio.create_task(
            self.indexing_pipeline.index_file(path)
        )

    def on_modified(self, event):

        if event.is_directory:
            return

        path = Path(event.src_path)

        now = time.time()

        if path in self.last_modified:
            if now - self.last_modified[path] < 3:
                return

        self.last_modified[path] = now

        print(f"FILE MODIFIED: {path}")

        asyncio.create_task(
            self._reindex_file(path)
        )

    def on_deleted(self, event):

        if event.is_directory:
            return

        path = Path(event.src_path)

        print(f"FILE DELETED: {path}")

        self.indexing_pipeline.vector_store.delete_document(
            path.name
        )

        self.indexing_pipeline.bm25_index.remove_by_source(
            str(path)
        )

    async def _reindex_file(self, path):

        try:

            self.indexing_pipeline.vector_store.delete_document(
                path.name
            )

            self.indexing_pipeline.bm25_index.remove_by_source(
                str(path)
            )

            await self.indexing_pipeline.index_file(path)

            print(f"REINDEXED: {path}")

        except Exception as e:
            print(f"REINDEX FAILED: {path} -> {e}")