# agent-thought-chain

Structured chain of reasoning steps for agent introspection.

Record an agent's reasoning process as an ordered sequence of typed thoughts (observation, reasoning, plan, action, conclusion). Render to a human-readable string for logging or inclusion in subsequent prompts.

## Install

```bash
pip install agent-thought-chain
```

## Quick start

```python
from agent_thought_chain import ThoughtChain

chain = ThoughtChain()
chain.observe("The user asks about Python decorators.")
chain.reason("Decorators modify functions at definition time.")
chain.plan("Explain concept, then show a minimal example.")
chain.action("Drafting response.")
chain.conclude("Response sent.")

print(chain.render())
```

Output:
```
[OBSERVATION] The user asks about Python decorators.
[REASONING] Decorators modify functions at definition time.
[PLAN] Explain concept, then show a minimal example.
[ACTION] Drafting response.
[CONCLUSION] Response sent.
```

## API

### `ThoughtChain`

| Method | Description |
|---|---|
| `observe(text)` | Add an OBSERVATION thought |
| `reason(text)` | Add a REASONING thought |
| `plan(text)` | Add a PLAN thought |
| `action(text)` | Add an ACTION thought |
| `conclude(text)` | Add a CONCLUSION thought |
| `add(kind, text)` | Add a thought with any kind |
| `get(id)` | Retrieve thought by id |
| `all()` | All thoughts in order |
| `by_kind(kind)` | Filter by kind |
| `last(kind=None)` | Most recent thought (optionally by kind) |
| `count(kind=None)` | Count thoughts |
| `render(*, separator, show_kind, kind_format)` | Render to string |
| `clear()` | Remove all thoughts, reset ID counter |
| `to_dict()` / `from_dict(data)` | Serialise/restore |

### `ThoughtKind`

`OBSERVATION` · `REASONING` · `PLAN` · `ACTION` · `CONCLUSION` · `CUSTOM`

## License

MIT
