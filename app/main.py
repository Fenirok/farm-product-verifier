# app/main.py
import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import router
from app.config import get_settings
from app.services.verifier import VerifierService

# Create app instance
app = FastAPI(title="Farm Product Verifier API", version="1.0.0")

# Include API routes
app.include_router(router)

# Load settings
settings = get_settings()

# Global verifier service (loaded once at startup)
verifier_service: VerifierService | None = None


@app.on_event("startup")
async def startup_event():
    """
    Startup hook to preload models and configure logging.
    """
    global verifier_service

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("farm-product-verifier")

    logger.info("Starting up Farm Product Verifier service...")

    # Initialize verifier (this will load YOLO + EfficientNet once)
    verifier_service = VerifierService()
    logger.info("Models loaded and verifier initialized.")


# Add CORS middleware if needed (adjust for your frontend/backend domains)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
    )
