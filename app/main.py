from fastapi import FastAPI
from app.api.routes import router
from app.core.exceptions import add_exception_handlers
from app.core.logger import logger

def create_app() -> FastAPI:
    app = FastAPI(title="LLM Guardrail API")
    
    # Add exception handlers
    add_exception_handlers(app)
    
    # Include routes
    app.include_router(router)
    
    logger.info("FastAPI application started")
    return app

app = create_app()
