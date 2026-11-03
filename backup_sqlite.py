import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.engine import make_url

from app.core.config import settings


def main() -> None:
    url = make_url(settings.database_url)
    if url.drivername != "sqlite" or not url.database:
        raise SystemExit("This helper is for SQLite only. Use managed backup/snapshot tooling for MySQL.")
    source_path = Path(url.database)
    if not source_path.is_absolute():
        source_path = (Path.cwd() / source_path).resolve()
    if not source_path.exists():
        raise SystemExit(f"Database file not found: {source_path}")
    backup_dir = Path(os.environ.get("BACKUP_DIR", settings.backup_dir)).resolve()
    backup_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup_path = backup_dir / f"document_chat_{timestamp}.sqlite3"
    with sqlite3.connect(source_path) as source, sqlite3.connect(backup_path) as destination:
        source.backup(destination)
    try:
        backup_path.chmod(0o600)
    except OSError:
        pass
    print(backup_path)


if __name__ == "__main__":
    main()
