"""Username-only auth store for the play UI.

Persists `{username: {token, created_at, last_login}}` to a JSON file. A
client logs in with just a username; if it doesn't exist we create it
and return a freshly-minted token (32-char hex). The token is stable per
user, so re-logging-in returns the same token.

No passwords by design — this is meant for local / trusted-LAN use to
scope sessions per player, not for public-internet defense.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Optional


class AuthStore:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._users: Dict[str, dict] = {}             # username -> record
        self._token_to_user: Dict[str, str] = {}      # token -> username
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._users = data
                self._token_to_user = {
                    u["token"]: name for name, u in data.items() if "token" in u
                }
        except Exception:
            self._users = {}
            self._token_to_user = {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self._users, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def login(self, username: str) -> dict:
        """Return {username, token, created} for the named user, creating if new."""
        username = username.strip()
        if not username:
            raise ValueError("empty username")
        if len(username) > 32:
            raise ValueError("username too long (max 32 chars)")
        with self._lock:
            created = False
            if username in self._users:
                u = self._users[username]
                u["last_login"] = time.time()
            else:
                token = secrets.token_hex(16)
                u = {
                    "token": token,
                    "created_at": time.time(),
                    "last_login": time.time(),
                }
                self._users[username] = u
                self._token_to_user[token] = username
                created = True
            self._save()
            return {"username": username, "token": u["token"], "created": created}

    def whoami(self, token: Optional[str]) -> Optional[str]:
        if not token:
            return None
        with self._lock:
            return self._token_to_user.get(token)

    def list_users(self) -> list[str]:
        with self._lock:
            return sorted(self._users.keys())
