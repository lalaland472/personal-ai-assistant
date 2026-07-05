# personal-ai-assistant

A Personal AI Assistant with long-term memory, intent understanding, and tool calling.

**Week 12 Project** — 90-Day AI Learning Plan, Month 3 Finale.

## Architecture

```
User Input
    ↓
Memory Retrieval (recency + importance + relevance)
    ↓
ReAct Loop (Think → Act → Observe) with 4-layer defense
    ↓
Tool Execution (weather / time / search / remember / calculate)
    ↓
Reflection + Memory Storage
    ↓
Response
```

## Features

- **Dual Mode**: Online (DeepSeek LLM) / Offline (rule-based)
- **ReAct Loop**: Multi-step Think → Act → Observe reasoning
- **4-Layer Loop Defense**: max_steps / repeated action detection / no-progress detection / timeout
- **Long-term Memory**: recency + importance + relevance weighted retrieval
- **Reflection**: Auto-summarize interaction patterns every N turns
- **Error Learning**: Record failures and recall lessons
- **5 Tools**: weather / time / search / remember / calculate

## Quick Start

### Online Mode (DeepSeek)
```python
# Set your API key before running
export DEEPSEEK_API_KEY="sk-***"
python main.py --llm
```

### Offline Mode
```python
python main.py
```

### Notebook (ModelScope / Jupyter)
Open `notebook_version.py` — 6 cells, run top to bottom.

## Files

| File | Role |
|------|------|
| `memory.py` | MemoryStream + ReflectiveMemory + error learning |
| `agent.py` | ReActAgent core + tools + 4-layer defense |
| `main.py` | CLI entry point |
| `test_offline.py` | Offline test suite |
| `notebook_version.py` | Single-file notebook (DeepSeek + offline) |

## Integrated Capabilities

| Capability | Source Week |
|------------|:-----------:|
| Function Calling | Week 9 (ReAct) |
| Multi-step Reasoning | Week 9 (ReAct) |
| Task Planning | Week 11 (ToT) |
| Long-term Memory | Week 12 (GenAgents) |
| Reflection | Week 12 (GenAgents) |
| Error Learning | Week 12 (GenAgents) |

## Learning Context

90-day AI learning plan finale — combining all Month 3 agent capabilities:
ReAct → AutoGen → Tree of Thoughts → Generative Agents
