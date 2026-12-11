import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .model import load_model
from .routes import router


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configured_path = os.environ.get("DELIVERY_RISK_MODEL_PATH")
        artifact_path = model_path or (Path(configured_path) if configured_path else None)
        app.state.delivery_risk_model = load_model(artifact_path) if artifact_path else None
        try:
            yield
        finally:
            app.state.delivery_risk_model = None

    app = FastAPI(title="Delivery Risk Inference", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        details = [
            {field: item[field] for field in ("loc", "msg", "type")}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    return app


app = create_app()
