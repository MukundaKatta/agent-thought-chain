"""Tests for agent-thought-chain."""

from __future__ import annotations

import pytest

from agent_thought_chain import Thought, ThoughtChain, ThoughtKind
from agent_thought_chain.core import ThoughtNotFoundError

# ---------------------------------------------------------------------------
# ThoughtKind
# ---------------------------------------------------------------------------


def test_thought_kind_values():
    assert ThoughtKind.OBSERVATION.value == "observation"
    assert ThoughtKind.REASONING.value == "reasoning"
    assert ThoughtKind.PLAN.value == "plan"
    assert ThoughtKind.ACTION.value == "action"
    assert ThoughtKind.CONCLUSION.value == "conclusion"
    assert ThoughtKind.CUSTOM.value == "custom"


# ---------------------------------------------------------------------------
# Thought — construction and serialisation
# ---------------------------------------------------------------------------


def test_thought_minimal():
    t = Thought(id=1, kind=ThoughtKind.REASONING, text="Think harder.")
    assert t.id == 1
    assert t.kind is ThoughtKind.REASONING
    assert t.text == "Think harder."
    assert t.metadata == {}


def test_thought_to_dict():
    t = Thought(
        id=2,
        kind=ThoughtKind.PLAN,
        text="Plan step.",
        metadata={"step": 1},
        created_at=5.0,
    )
    d = t.to_dict()
    assert d["id"] == 2
    assert d["kind"] == "plan"
    assert d["text"] == "Plan step."
    assert d["metadata"] == {"step": 1}
    assert d["created_at"] == 5.0


def test_thought_from_dict_round_trip():
    t = Thought(
        id=3,
        kind=ThoughtKind.ACTION,
        text="Do something.",
        metadata={"key": "val"},
        created_at=1.0,
    )
    restored = Thought.from_dict(t.to_dict())
    assert restored.id == t.id
    assert restored.kind is t.kind
    assert restored.text == t.text
    assert restored.metadata == t.metadata
    assert restored.created_at == t.created_at


def test_thought_repr_short():
    t = Thought(id=1, kind=ThoughtKind.OBSERVATION, text="Short text")
    r = repr(t)
    assert "1" in r
    assert "observation" in r


def test_thought_repr_long_truncated():
    t = Thought(id=1, kind=ThoughtKind.REASONING, text="x" * 50)
    assert "..." in repr(t)


# ---------------------------------------------------------------------------
# ThoughtChain — add helpers
# ---------------------------------------------------------------------------


def test_observe():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.observe("Input received.")
    assert t.kind is ThoughtKind.OBSERVATION
    assert t.id == 1


def test_reason():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.reason("Think about it.")
    assert t.kind is ThoughtKind.REASONING


def test_plan():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.plan("Step 1, Step 2.")
    assert t.kind is ThoughtKind.PLAN


def test_action():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.action("Calling API.")
    assert t.kind is ThoughtKind.ACTION


def test_conclude():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.conclude("Done.")
    assert t.kind is ThoughtKind.CONCLUSION


def test_add_generic():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.add(ThoughtKind.CUSTOM, "Custom thought.")
    assert t.kind is ThoughtKind.CUSTOM


def test_add_with_string_kind():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.add("reasoning", "From string kind.")
    assert t.kind is ThoughtKind.REASONING


def test_add_with_invalid_string_kind_raises():
    c = ThoughtChain(clock=lambda: 0.0)
    with pytest.raises(ValueError):
        c.add("not-a-real-kind", "oops")


def test_add_assigns_incremental_ids():
    c = ThoughtChain(clock=lambda: 0.0)
    t1 = c.observe("One.")
    t2 = c.observe("Two.")
    assert t1.id == 1
    assert t2.id == 2


def test_add_with_metadata():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.observe("Note.", metadata={"source": "user"})
    assert t.metadata == {"source": "user"}


def test_add_records_timestamp():
    c = ThoughtChain(clock=lambda: 42.0)
    t = c.observe("With timestamp.")
    assert t.created_at == pytest.approx(42.0)


# ---------------------------------------------------------------------------
# ThoughtChain — retrieval
# ---------------------------------------------------------------------------


def test_get():
    c = ThoughtChain(clock=lambda: 0.0)
    t = c.observe("Hello.")
    assert c.get(t.id) is t


def test_get_missing_raises():
    c = ThoughtChain()
    with pytest.raises(ThoughtNotFoundError) as exc_info:
        c.get(999)
    assert exc_info.value.thought_id == 999


def test_all():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.reason("B")
    assert len(c.all()) == 2


def test_by_kind():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("O1")
    c.observe("O2")
    c.reason("R1")
    obs = c.by_kind(ThoughtKind.OBSERVATION)
    assert len(obs) == 2
    assert all(t.kind is ThoughtKind.OBSERVATION for t in obs)


def test_by_kind_string():
    c = ThoughtChain(clock=lambda: 0.0)
    c.plan("P")
    assert len(c.by_kind("plan")) == 1


def test_last():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("First")
    t = c.observe("Second")
    assert c.last() is t


def test_last_empty():
    c = ThoughtChain()
    assert c.last() is None


def test_last_by_kind():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("O1")
    c.reason("R1")
    t = c.observe("O2")
    assert c.last(ThoughtKind.OBSERVATION) is t


def test_last_by_kind_missing():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("O")
    assert c.last(ThoughtKind.PLAN) is None


def test_count_total():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.observe("B")
    c.reason("C")
    assert c.count() == 3


def test_count_by_kind():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.observe("B")
    c.reason("C")
    assert c.count(ThoughtKind.OBSERVATION) == 2
    assert c.count(ThoughtKind.REASONING) == 1
    assert c.count(ThoughtKind.PLAN) == 0


def test_len():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.observe("B")
    assert len(c) == 2


def test_iter():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.reason("B")
    ids = [t.id for t in c]
    assert ids == [1, 2]


# ---------------------------------------------------------------------------
# ThoughtChain — render
# ---------------------------------------------------------------------------


def test_render_default():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("Saw something.")
    c.reason("Because X.")
    out = c.render()
    assert "[OBSERVATION] Saw something." in out
    assert "[REASONING] Because X." in out


def test_render_separator():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A.")
    c.reason("B.")
    out = c.render(separator="---")
    assert "---" in out


def test_render_no_kind():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("Just text.")
    out = c.render(show_kind=False)
    assert "OBSERVATION" not in out
    assert "Just text." in out


def test_render_custom_kind_format():
    c = ThoughtChain(clock=lambda: 0.0)
    c.reason("Think.")
    out = c.render(kind_format="({kind})")
    assert "(REASONING) Think." in out


def test_render_empty():
    c = ThoughtChain()
    assert c.render() == ""


def test_render_action_label():
    c = ThoughtChain(clock=lambda: 0.0)
    c.action("Doing X.")
    assert "[ACTION] Doing X." in c.render()


def test_render_conclusion_label():
    c = ThoughtChain(clock=lambda: 0.0)
    c.conclude("All done.")
    assert "[CONCLUSION] All done." in c.render()


# ---------------------------------------------------------------------------
# ThoughtChain — clear and serialisation
# ---------------------------------------------------------------------------


def test_clear():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("A")
    c.clear()
    assert len(c) == 0
    t = c.observe("After clear.")
    assert t.id == 1


def test_to_dict_round_trip():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("O")
    c.reason("R")
    c.plan("P")

    restored = ThoughtChain.from_dict(c.to_dict())
    assert len(restored) == 3
    assert restored.all()[0].kind is ThoughtKind.OBSERVATION
    assert restored.all()[1].kind is ThoughtKind.REASONING
    assert restored.all()[2].kind is ThoughtKind.PLAN
    assert restored.render() == c.render()


def test_to_dict_round_trip_continues_ids():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("O")
    c.reason("R")

    restored = ThoughtChain.from_dict(c.to_dict())
    new = restored.add(ThoughtKind.PLAN, "P")
    assert new.id == 3


def test_from_dict_without_next_id_avoids_id_collision():
    # No next_id supplied and the sole thought has a non-contiguous id.
    data = {"thoughts": [{"id": 5, "kind": "observation", "text": "x", "metadata": {}}]}
    chain = ThoughtChain.from_dict(data)
    new = chain.add(ThoughtKind.REASONING, "y")
    assert new.id == 6
    ids = [t.id for t in chain.all()]
    assert len(ids) == len(set(ids))


def test_from_dict_empty_without_next_id():
    chain = ThoughtChain.from_dict({})
    assert chain.add(ThoughtKind.CUSTOM, "first").id == 1


def test_repr():
    c = ThoughtChain(clock=lambda: 0.0)
    c.observe("Hello.")
    r = repr(c)
    assert "ThoughtChain" in r
    assert "1" in r
