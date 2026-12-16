"""Launch DocuMind AI backend using settings from backend/.env."""

import uvicorn

from app.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True,
        reload_dirs=["app"],
    )


if __name__ == "__main__":
    main()
