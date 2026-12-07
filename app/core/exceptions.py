from fastapi import Request, FastAPI
from fastapi.responses import JSONResponse
from app.core.logger import logger

from typing import Optional, Any

class SecurityException(Exception):
    def __init__(
        self,
        detail: str,
        status_code: int = 400,
        request_id: Optional[str] = None,
        audit_record: Optional[Any] = None,
    ):
        self.detail = detail
        self.status_code = status_code
        self.request_id = request_id
        self.audit_record = audit_record
        super().__init__(detail)

def add_exception_handlers(app: FastAPI):
    @app.exception_handler(SecurityException)
    async def security_exception_handler(request: Request, exc: SecurityException):
        logger.warning(f"Security exception (request_id={exc.request_id}): {exc.detail}")
        payload = {"error": exc.detail}
        if exc.request_id:
            payload["request_id"] = exc.request_id
        return JSONResponse(
            status_code=exc.status_code,
            content=payload,
        )
    
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error"},
        )
