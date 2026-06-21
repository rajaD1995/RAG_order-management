import asyncio
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer


class UploadFolderHandler(
    FileSystemEventHandler
):

    def __init__(self, indexing_pipeline):
        self.indexing_pipeline = indexing_pipeline

    def on_created(self, event):

        if event.is_directory:
            return

        path = Path(event.src_path)

        asyncio.create_task(
            self.indexing_pipeline.index_file(
                path
            )
        )