"""Structured chain of reasoning steps for agent introspection.

:class:`ThoughtChain` records an agent's reasoning process as an ordered
sequence of :class:`Thought` objects, each tagged with a
:class:`ThoughtKind`.  The chain can be rendered to a human-readable string
for logging, debugging, or inclusion in subsequent prompts.

Example::

    chain = ThoughtChain()
    chain.observe("The user asks about Python decorators.")
    chain.reason("Decorators modify functions at definition time.")
    chain.plan("Explain concept, then show a minimal example.")
    chain.action("Drafting response.")
    chain.conclude("Response sent.")

    print(chain.render())
    # [OBSERVATION] The user asks about Python decorators.
    # [REASONING] Decorators modify functions at definition time.
    # ...
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class ThoughtKind(str, Enum):
    """Category of a reasoning step."""

    OBSERVATION = "observation"
    REASONING = "reasoning"
    PLAN = "plan"
    ACTION = "action"
    CONCLUSION = "conclusion"
    CUSTOM = "custom"


# Labels used in render() output.
_KIND_LABELS: dict[ThoughtKind, str] = {
    ThoughtKind.OBSERVATION: "OBSERVATION",
    ThoughtKind.REASONING: "REASONING",
    ThoughtKind.PLAN: "PLAN",
    ThoughtKind.ACTION: "ACTION",
    ThoughtKind.CONCLUSION: "CONCLUSION",
    ThoughtKind.CUSTOM: "THOUGHT",
}


class ThoughtNotFoundError(KeyError):
    """Raised when a thought ID is not found."""

    def __init__(self, thought_id: int) -> None:
        self.thought_id = thought_id
        super().__init__(f"Thought {thought_id!r} not found.")


@dataclass
class Thought:
    """A single step in a reasoning chain.

    Attributes:
        id:         Auto-assigned integer (1-based).
        kind:       Category of the thought.
        text:       Content of the thought.
        metadata:   Arbitrary extra data.
        created_at: Unix timestamp of creation.
    """

    id: int
    kind: ThoughtKind
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return {
            "id": self.id,
            "kind": self.kind.value,
            "text": self.text,
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Thought:
        """Reconstruct a :class:`Thought` from a plain dict."""
        return cls(
            id=int(data["id"]),
            kind=ThoughtKind(data.get("kind", ThoughtKind.CUSTOM.value)),
            text=data["text"],
            metadata=dict(data.get("metadata", {})),
            created_at=float(data.get("created_at", 0.0)),
        )

    def __repr__(self) -> str:
        preview = self.text[:40] + "..." if len(self.text) > 40 else self.text
        return f"Thought(id={self.id}, kind={self.kind.value!r}, text={preview!r})"


class ThoughtChain:
    """An ordered sequence of reasoning steps.

    Args:
        clock: Callable returning the current Unix time (injectable for
            deterministic testing; defaults to :func:`time.time`).

    Example::

        chain = ThoughtChain()
        chain.observe("Input received.")
        chain.reason("Need to fetch latest prices.")
        chain.action("Calling price API.")
        chain.conclude("Returned three results to user.")
    """

    def __init__(self, *, clock: Callable[[], float] | None = None) -> None:
        self._thoughts: list[Thought] = []
        self._next_id: int = 1
        self._clock: Callable[[], float] = clock if clock is not None else time.time

    # ------------------------------------------------------------------
    # Helpers for each built-in kind
    # ------------------------------------------------------------------

    def observe(self, text: str, *, metadata: dict[str, Any] | None = None) -> Thought:
        """Record an observation."""
        return self.add(ThoughtKind.OBSERVATION, text, metadata=metadata)

    def reason(self, text: str, *, metadata: dict[str, Any] | None = None) -> Thought:
        """Record a reasoning step."""
        return self.add(ThoughtKind.REASONING, text, metadata=metadata)

    def plan(self, text: str, *, metadata: dict[str, Any] | None = None) -> Thought:
        """Record a planning step."""
        return self.add(ThoughtKind.PLAN, text, metadata=metadata)

    def action(self, text: str, *, metadata: dict[str, Any] | None = None) -> Thought:
        """Record an action step."""
        return self.add(ThoughtKind.ACTION, text, metadata=metadata)

    def conclude(self, text: str, *, metadata: dict[str, Any] | None = None) -> Thought:
        """Record a conclusion."""
        return self.add(ThoughtKind.CONCLUSION, text, metadata=metadata)

    # ------------------------------------------------------------------
    # Generic add
    # ------------------------------------------------------------------

    def add(
        self,
        kind: ThoughtKind | str,
        text: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Thought:
        """Add a thought of any kind.

        Args:
            kind:     :class:`ThoughtKind` or its string value.
            text:     Content of the thought.
            metadata: Arbitrary extra data.

        Returns:
            The new :class:`Thought`.
        """
        resolved_kind = ThoughtKind(kind) if isinstance(kind, str) else kind
        thought = Thought(
            id=self._next_id,
            kind=resolved_kind,
            text=text,
            metadata=dict(metadata or {}),
            created_at=self._clock(),
        )
        self._thoughts.append(thought)
        self._next_id += 1
        return thought

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, thought_id: int) -> Thought:
        """Return the thought with *thought_id*.

        Raises:
            ThoughtNotFoundError: If not found.
        """
        for t in self._thoughts:
            if t.id == thought_id:
                return t
        raise ThoughtNotFoundError(thought_id)

    def all(self) -> list[Thought]:
        """All thoughts in insertion order."""
        return list(self._thoughts)

    def by_kind(self, kind: ThoughtKind | str) -> list[Thought]:
        """All thoughts of *kind* in insertion order."""
        resolved = ThoughtKind(kind) if isinstance(kind, str) else kind
        return [t for t in self._thoughts if t.kind is resolved]

    def last(self, kind: ThoughtKind | str | None = None) -> Thought | None:
        """Return the most-recently added thought, optionally filtered by *kind*.

        Returns ``None`` if no matching thought exists.
        """
        if kind is None:
            return self._thoughts[-1] if self._thoughts else None
        resolved = ThoughtKind(kind) if isinstance(kind, str) else kind
        for t in reversed(self._thoughts):
            if t.kind is resolved:
                return t
        return None

    def count(self, kind: ThoughtKind | str | None = None) -> int:
        """Total thoughts, optionally filtered by *kind*."""
        if kind is None:
            return len(self._thoughts)
        resolved = ThoughtKind(kind) if isinstance(kind, str) else kind
        return sum(1 for t in self._thoughts if t.kind is resolved)

    def __len__(self) -> int:
        return len(self._thoughts)

    def __iter__(self):  # type: ignore[return]
        return iter(self._thoughts)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(
        self,
        *,
        separator: str = "\n",
        show_kind: bool = True,
        kind_format: str = "[{kind}]",
    ) -> str:
        """Render the chain to a human-readable string.

        Args:
            separator:   String placed between thought lines.
            show_kind:   If ``True``, prefix each line with the kind label.
            kind_format: Template for the kind prefix; ``{kind}`` is replaced
                with the uppercase kind label.

        Returns:
            Rendered string, or ``""`` if the chain is empty.
        """
        if not self._thoughts:
            return ""
        lines = []
        for t in self._thoughts:
            label = _KIND_LABELS.get(t.kind, t.kind.value.upper())
            if show_kind:
                prefix = kind_format.format(kind=label)
                lines.append(f"{prefix} {t.text}")
            else:
                lines.append(t.text)
        return separator.join(lines)

    # ------------------------------------------------------------------
    # Serialisation / reset
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all thoughts and reset the ID counter."""
        self._thoughts.clear()
        self._next_id = 1

    def to_dict(self) -> dict[str, Any]:
        """Serialise the chain to a plain dict."""
        return {
            "next_id": self._next_id,
            "thoughts": [t.to_dict() for t in self._thoughts],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        clock: Callable[[], float] | None = None,
    ) -> ThoughtChain:
        """Reconstruct a :class:`ThoughtChain` from a plain dict."""
        chain = cls(clock=clock)
        for d in data.get("thoughts", []):
            t = Thought.from_dict(d)
            chain._thoughts.append(t)
        if "next_id" in data:
            chain._next_id = int(data["next_id"])
        else:
            # Derive from the existing IDs so freshly added thoughts never
            # collide with restored ones (count is wrong for non-contiguous IDs).
            highest = max((t.id for t in chain._thoughts), default=0)
            chain._next_id = highest + 1
        return chain

    def __repr__(self) -> str:
        return f"ThoughtChain(count={len(self._thoughts)})"
