# Adapted for the Slime-KL0 package and runtime. See NOTICE.
"""Centralized monkeypatch lifecycle tracking and LIFO restoration for slime_kl0.megatron."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class _RestoreEntry:
    label: str
    restore: Callable[[], None]


@dataclass
class PatchRegistry:
    """Tracks installed monkeypatches and restores them in reverse (LIFO) order."""

    _entries: list[_RestoreEntry] = field(default_factory=list)
    uninstalled: bool = False

    @property
    def patched_sites(self) -> tuple[str, ...]:
        return tuple(e.label for e in self._entries)

    def record_callback(self, label: str, restore_fn: Callable[[], None]) -> None:
        self._entries.append(_RestoreEntry(label=label, restore=restore_fn))

    def record_attr(self, target: Any, attr: str, original: Any, *, label: str | None = None) -> None:
        site = label or f"{getattr(target, '__name__', type(target).__name__)}.{attr}"

        def _restore() -> None:
            setattr(target, attr, original)

        self.record_callback(site, _restore)

    def patch_attr(self, target: Any, attr: str, replacement: Any, *, label: str | None = None) -> Any:
        original = getattr(target, attr)
        setattr(target, attr, replacement)
        self.record_attr(target, attr, original, label=label)
        return original

    def uninstall(self) -> int:
        if self.uninstalled:
            return 0
        count = 0
        while self._entries:
            entry = self._entries.pop()
            entry.restore()
            count += 1
        self.uninstalled = True
        return count


class InstallReport(dict):
    """Dict-compatible installation summary returned by ``install_kl0()`` with ``uninstall()``.

    Existing callers treating ``install_kl0(...)`` as a plain ``dict`` continue to work
    unchanged, while callers can also call ``report.uninstall()`` or use ``with install_kl0(...):``.
    """

    def __init__(self, initial: dict[str, Any] | None = None, *, registry: PatchRegistry | None = None):
        super().__init__(initial or {})
        self._registry = registry if registry is not None else PatchRegistry()

    @property
    def registry(self) -> PatchRegistry:
        return self._registry

    @property
    def patched_sites(self) -> tuple[str, ...]:
        return self._registry.patched_sites

    @property
    def uninstalled(self) -> bool:
        return self._registry.uninstalled

    def uninstall(self) -> int:
        return self._registry.uninstall()

    def __enter__(self) -> "InstallReport":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.uninstall()
