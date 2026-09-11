"""Backend-hosted administration pages for privileged data operations."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import HTMLResponse, RedirectResponse

router = APIRouter(include_in_schema=False)
_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "templates/admin_literature_jobs.html"


@router.get("/", response_class=RedirectResponse)
def backend_root() -> RedirectResponse:
    """Open the backend administration console from the service root."""

    return RedirectResponse(
        url="/admin/literature/jobs",
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@router.get("/admin", response_class=RedirectResponse)
def backend_admin_root() -> RedirectResponse:
    return RedirectResponse(
        url="/admin/literature/jobs",
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@router.get("/admin/literature/jobs", response_class=HTMLResponse)
def literature_job_admin() -> HTMLResponse:
    """Serve a same-origin task console; mutations remain protected by API dependencies."""

    try:
        content = _TEMPLATE_PATH.read_text(encoding="utf-8")
    except OSError as exc:  # pragma: no cover - packaging/deployment failure
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Backend administration template is unavailable",
        ) from exc
    return HTMLResponse(
        content,
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
        },
    )
