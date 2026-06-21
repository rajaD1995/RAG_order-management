from pathlib import Path

from fastapi import APIRouter, File, UploadFile, Request, Depends

from api.dependencies import get_app_state, require_role
from models.data_models import UserRole

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["documents"]
)

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post(
    "/upload",
    dependencies=[
        Depends(
            require_role(
                UserRole.ADMIN,
                UserRole.OMT
            )
        )
    ],
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...)
):
    state = get_app_state(request)

    save_path = UPLOAD_DIR / file.filename

    with open(save_path, "wb") as f:
        f.write(await file.read())

    chunks = await state.indexing_pipeline.index_file(
        save_path
    )

    return {
        "status": "success",
        "file_name": file.filename,
        "chunks_indexed": chunks
    }