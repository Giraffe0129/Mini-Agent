"""Isolated session stores and per-session async serialization."""

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Protocol

from .types import SessionState

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_id(session_id: str) -> None:
    if not _SAFE_ID.fullmatch(session_id):
        raise ValueError("session_id may contain only letters, digits, '_' and '-'")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


class SessionStore(Protocol):
    def load(self, session_id: str) -> SessionState | None: ...
    def save(self, state: SessionState) -> None: ...
    def list_sessions(self) -> list[str]: ...


class InMemorySessionStore:
    def __init__(self) -> None:
        self._states: dict[str, SessionState] = {}

    def load(self, session_id: str) -> SessionState | None:
        state = self._states.get(session_id)
        return SessionState.from_dict(state.to_dict()) if state else None

    def save(self, state: SessionState) -> None:
        _validate_id(state.session_id)
        self._states[state.session_id] = SessionState.from_dict(state.to_dict())

    def list_sessions(self) -> list[str]:
        return sorted(self._states)


class FileSessionStore:
    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir

    def _path(self, session_id: str) -> Path:
        _validate_id(session_id)
        return self.sessions_dir / f"{session_id}.json"

    def load(self, session_id: str) -> SessionState | None:
        path = self._path(session_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as stream:
            state = SessionState.from_dict(json.load(stream))
        if state.session_id != session_id:
            raise ValueError("Session ID mismatch in stored file")
        return state

    def save(self, state: SessionState) -> None:
        atomic_write_json(self._path(state.session_id), state.to_dict())

    def list_sessions(self) -> list[str]:
        if not self.sessions_dir.exists():
            return []
        result = []
        for path in self.sessions_dir.glob("*.json"):
            if _SAFE_ID.fullmatch(path.stem):
                result.append(path.stem)
        return sorted(result)


class SessionManager:
    def __init__(self, store: SessionStore) -> None:
        self.store = store
        self._locks: dict[str, asyncio.Lock] = {}

    async def get_or_create(self, session_id: str) -> SessionState:
        _validate_id(session_id)
        state = self.store.load(session_id)
        return state if state is not None else SessionState(session_id)

    async def save(self, state: SessionState) -> None:
        self.store.save(state)

    def get_lock(self, session_id: str) -> asyncio.Lock:
        _validate_id(session_id)
        if session_id not in self._locks:
            self._locks[session_id] = asyncio.Lock()
        return self._locks[session_id]

    async def list_sessions(self) -> list[str]:
        return self.store.list_sessions()
