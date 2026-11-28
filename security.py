"""Small local security helpers for DDT MIS."""

import re
import secrets
from pathlib import Path


class SecurityManager:
    def __init__(self):
        self.api_key = self._load_or_create_api_key()
        self.allow_external_apis = True  # Groq is explicit application configuration.

    def _load_or_create_api_key(self):
        env_path = Path(__file__).resolve().parent / ".env.local"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("LOCAL_API_KEY="):
                    return line.split("=", 1)[1].strip()
        key = secrets.token_urlsafe(32)
        try:
            with env_path.open("a", encoding="utf-8") as f:
                f.write(f"LOCAL_API_KEY={key}\n")
        except OSError:
            pass
        return key

    def validate_api_key(self, provided: str | None) -> bool:
        return bool(provided) and secrets.compare_digest(provided, self.api_key)

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        name = Path(filename).name.replace("..", "_")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        return name[:255] or "file"

    @staticmethod
    def validate_file_path(file_path: Path, allowed_base: Path) -> bool:
        try:
            return file_path.resolve().is_relative_to(allowed_base.resolve())
        except Exception:
            return False

    @staticmethod
    def secure_delete(file_path: Path) -> bool:
        try:
            if not file_path.exists() or not file_path.is_file():
                return False
            file_path.unlink()
            return True
        except OSError:
            return False

    def enable_external_apis(self, consent: bool = False):
        self.allow_external_apis = bool(consent)

    def is_external_api_allowed(self):
        return self.allow_external_apis


_security = SecurityManager()


def get_security_manager():
    return _security
