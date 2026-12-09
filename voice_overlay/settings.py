import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


PROFILE_DEFAULTS = {
    "deepseek": {
        "endpoint": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
    },
    "openai": {
        "endpoint": "https://api.openai.com/v1",
        "asr_model": "gpt-transcribe",
        "model": "gpt-4o-mini",
    },
    "gemini": {
        "endpoint": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-3.1-flash-lite",
    },
    "volc_ast": {},
    "custom": {
        "endpoint": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "asr_endpoint": "https://api.openai.com/v1",
        "asr_model": "gpt-transcribe",
        "asr_format": "openai",
    },
}


class Preferences:
    def __init__(self) -> None:
        data_dir = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        self.path = data_dir / "GameVoiceTranslator" / "settings.json"
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded = {}
        self.data = loaded if isinstance(loaded, dict) else {}

    def profiles(self) -> dict:
        stored = self.data.get("profiles", {})
        if not isinstance(stored, dict):
            stored = {}
        profiles = {}
        for name, defaults in PROFILE_DEFAULTS.items():
            updates = stored.get(name, {})
            profiles[name] = {
                key: updates[key] if isinstance(updates, dict) and isinstance(updates.get(key), str) else value
                for key, value in defaults.items()
            }
        return profiles

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(dir=self.path.parent, encoding="utf-8", mode="w", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(self.data, stream, ensure_ascii=False, indent=2)
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


def credential_id(profile: str, role: str, endpoint: str) -> str:
    normalized = endpoint.strip().rstrip("/")
    try:
        parts = urlsplit(normalized)
        normalized = parts._replace(scheme=parts.scheme.lower(), netloc=parts.netloc.lower()).geturl()
    except ValueError:
        pass
    fingerprint = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"{profile}.{role}.{fingerprint}"


class Credentials:
    SERVICE = "GameVoiceTranslator"

    def __init__(self, preferences: Preferences, *, namespace: str = "") -> None:
        from keyring.backends.Windows import WinVaultKeyring

        self.preferences = preferences
        self.backend = WinVaultKeyring()
        self.service = f"{self.SERVICE}.{namespace}" if namespace else self.SERVICE
        self.index = f"{namespace}_credentials" if namespace else "credentials"

    def read(self, identity: str) -> str:
        return self.backend.get_password(self.service, identity) or ""

    def write(self, identity: str, value: str) -> None:
        if not value:
            self._delete(identity)
            return
        self.backend.set_password(self.service, identity, value)
        self.preferences.data[self.index] = sorted(self._identities() | {identity})

    def forget(self) -> None:
        for identity in self._identities():
            self._delete(identity)

    def _identities(self) -> set[str]:
        values = self.preferences.data.get(self.index, [])
        return {value for value in values if isinstance(value, str)} if isinstance(values, list) else set()

    def _delete(self, identity: str) -> None:
        identities = self._identities()
        if identity in identities:
            from keyring.errors import PasswordDeleteError

            try:
                self.backend.delete_password(self.service, identity)
            except PasswordDeleteError:
                if self.read(identity):
                    raise
            self.preferences.data[self.index] = sorted(identities - {identity})
