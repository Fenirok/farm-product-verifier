# app/routes.py
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Depends,
    HTTPException,
    Request
)
from fastapi.responses import JSONResponse
from starlette.status import HTTP_400_BAD_REQUEST, HTTP_500_INTERNAL_SERVER_ERROR
from app.services.verifier import VerifierService
from app.config import get_settings
from app.models import VerifyResponse

router = APIRouter()
settings = get_settings()

# Instantiate verifier once (lazy-load models inside Verifier)
verifier = VerifierService(settings)


@router.post("/verify", response_model=VerifyResponse)
async def verify_endpoint(
    request: Request,
    product_name: str = Form(...),
    image: UploadFile = File(...),
    uploader_id: str = Form(None),
):
    """
    Verify that an uploaded image matches the claimed product name.
    - product_name: user-specified text (e.g., "apple").
    - image: uploaded file (jpg/png).
    - uploader_id: optional identifier of who uploaded.
    Returns structured JSON with status and reasons.
    """

    # --- Validate file extension ---
    filename = (image.filename or "").lower()
    if not any(filename.endswith(ext) for ext in settings.ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail="invalid_file_type"
        )

    # --- Read and size-check ---
    try:
        content = await image.read()
    except Exception:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail="file_read_error"
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail="empty_file"
        )

    if len(content) > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=HTTP_400_BAD_REQUEST,
            detail="file_too_large"
        )

    # --- Run verification pipeline ---
    try:
        resp = verifier.verify_bytes(
            product_name=product_name,
            image_bytes=content,
            uploader_id=uploader_id,
        )
    except Exception as e:
        # Log error if logging configured
        request.app.logger.error(f"Verifier error: {e}", exc_info=True)
        raise HTTPException(
            status_code=HTTP_500_INTERNAL_SERVER_ERROR,
            detail="internal_verification_error"
        )

    return JSONResponse(content=resp)


@router.get("/health")
async def health():
    """Simple health check endpoint."""
    return {"status": "ok"}
