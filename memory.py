"""
Long-term memory with Reflection — based on Generative Agents (Park et al., 2023).

Supports:
- Memory Stream: ordered event log with recency scoring
- Reflection: periodic high-level summaries from raw events
- Semantic retrieval: recency + importance + relevance weighted search
"""

import json
import time
from datetime import datetime
from typing import Any, Optional
from collections import OrderedDict


class MemoryStream:
    """
    Ordered, searchable memory stream.

    Each entry:
    {timestamp, content, importance, reflection_of, embedding (future)}
    """

    def __init__(self, max_raw_events: int = 200):
        self._events: list[dict] = []
        self._reflections: list[dict] = []
        self._max_raw = max_raw_events

    def add_event(self, content: str, importance: float = 0.5) -> dict:
        """Add a raw event to the memory stream."""
        event = {
            "timestamp": datetime.now().isoformat(),
            "unix_ts": time.time(),
            "content": content,
            "importance": importance,
            "is_reflection": False,
        }
        self._events.append(event)

        # Trim old events if over max
        if len(self._events) > self._max_raw:
            self._events = self._events[-self._max_raw:]

        return event

    def add_reflection(self, content: str, based_on: list[int]) -> dict:
        """Add a reflection (high-level cognitive summary)."""
        reflection = {
            "timestamp": datetime.now().isoformat(),
            "unix_ts": time.time(),
            "content": content,
            "importance": 1.0,  # reflections are always important
            "is_reflection": True,
            "based_on_event_indices": based_on,
        }
        self._reflections.append(reflection)
        return reflection

    def retrieve(
        self,
        query: str,
        top_n: int = 5,
        recency_weight: float = 0.3,
        importance_weight: float = 0.3,
        relevance_weight: float = 0.4,
    ) -> list[dict]:
        """
        Retrieve most relevant memories.

        Scoring: recency × α + importance × β + relevance × γ

        relevance is approximated via keyword overlap for now
        (full embedding-based retrieval is a Day 6 upgrade)
        """
        now = time.time()
        # Combine events and reflections
        all_items = self._events + self._reflections
        if not all_items:
            return []

        # Normalization bounds
        max_age = max(now - item["unix_ts"] for item in all_items) or 1

        scored = []
        for item in all_items:
            # Recency: 1.0 (just now) → 0.0 (oldest)
            age = now - item["unix_ts"]
            recency = 1.0 - (age / max_age)

            # Importance: direct from item
            importance = item.get("importance", 0.5)

            # Relevance: keyword overlap (simple heuristic)
            query_words = set(query.lower().split())
            content_words = set(item["content"].lower().split())
            if query_words:
                relevance = len(query_words & content_words) / len(query_words)
            else:
                relevance = 0.0

            total = (
                recency * recency_weight
                + importance * importance_weight
                + relevance * relevance_weight
            )

            scored.append((total, item))

        # Sort descending, return top_n
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_n]]

    def get_recent_events(self, n: int = 20) -> list[dict]:
        """Get the n most recent raw events (for reflection trigger)."""
        return self._events[-n:]

    def event_count(self) -> int:
        return len(self._events)

    def reflection_count(self) -> int:
        return len(self._reflections)

    def to_summary(self) -> str:
        """Human-readable summary of memory state."""
        return (
            f"Memory: {len(self._events)} events, "
            f"{len(self._reflections)} reflections"
        )


class ReflectiveMemory(MemoryStream):
    """
    MemoryStream + automatic reflection trigger.

    When enough events accumulate, triggers a reflection
    that summarizes patterns from recent history.

    The reflection is stored back into memory and can be
    retrieved later — enabling cumulative learning.
    """

    def __init__(
        self,
        max_raw_events: int = 200,
        reflection_threshold: int = 10,
        llm_fn: Optional[callable] = None,
    ):
        super().__init__(max_raw_events)
        self._threshold = reflection_threshold
        self._llm = llm_fn
        self._events_since_reflection = 0
        self._reflection_history: list[str] = []

    def add_event(self, content: str, importance: float = 0.5) -> dict:
        event = super().add_event(content, importance)
        self._events_since_reflection += 1

        # Auto-trigger reflection?
        if self._events_since_reflection >= self._threshold and self._llm:
            self._trigger_reflection()

        return event

    def _trigger_reflection(self) -> None:
        """Generate a reflection from recent events."""
        recent = self.get_recent_events(self._threshold)
        events_text = "\n".join(
            f"- {e['content']}" for e in recent
        )

        prompt = f"""你是一个善于反思的助手。回顾最近的交互记录，总结出 1-2 条有价值的认知。

最近事件：
{events_text}

请用简洁的中文总结（每条不超过30字）：
1. 用户偏好或习惯：
2. 需要改进或注意的地方："""

        try:
            result = self._llm(prompt)
            reflection = self.add_reflection(
                content=result,
                based_on=list(range(
                    max(0, len(self._events) - self._threshold),
                    len(self._events),
                )),
            )
            self._reflection_history.append(result)
            self._events_since_reflection = 0
            print(f"🧠 Reflection: {result[:80]}...")
        except Exception as e:
            print(f"⚠️ Reflection trigger failed: {e}")

    def get_learned_insights(self) -> list[str]:
        """Return all accumulated reflections (user-facing)."""
        return self._reflection_history

    def record_error(self, error_type: str, context: str, fix: str) -> None:
        """
        Record an error and its fix for future learning.

        These are stored as high-importance events so they
        surface in future retrievals when similar context arises.
        """
        error_event = (
            f"❌ 错误: {error_type} | 上下文: {context} | 修正: {fix}"
        )
        self.add_event(error_event, importance=1.0)

        # Also create a reflection about it
        reflection = f"教训: {error_type} — {fix}"
        self._reflection_history.append(reflection)

    def recall_errors(self, context_hint: str) -> list[str]:
        """
        Search memory for past errors relevant to current context.
        Returns list of lessons learned.
        """
        results = self.retrieve(f"错误 {context_hint}", top_n=3)
        return [
            r["content"] for r in results
            if "❌ 错误" in r["content"] or "教训" in r["content"]
        ]


if __name__ == "__main__":
    # Quick test
    mem = ReflectiveMemory(reflection_threshold=5)

    mem.add_event("用户询问了北京天气", importance=0.6)
    mem.add_event("助手调用了天气API，返回晴天", importance=0.7)
    mem.add_event("用户追加询问了上海天气", importance=0.6)
    mem.add_event("助手再次调用天气API", importance=0.5)
    mem.add_event("用户说'以后默认先查北京的'", importance=0.9)

    print(f"Events: {mem.event_count()}, Reflections: {mem.reflection_count()}")

    # Test retrieval
    results = mem.retrieve("北京天气", top_n=3)
    print("\n检索 '北京天气':")
    for r in results:
        print(f"  [{r['unix_ts']}] {r['content']} (importance={r['importance']})")

    print(f"\n{mem.to_summary()}")
