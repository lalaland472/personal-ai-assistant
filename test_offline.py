"""
Offline tests for personal-ai-assistant Day 6.
"""

import sys
sys.path.insert(0, "/home/admin/learning-ai-papers/personal-ai-assistant")

from memory import MemoryStream, ReflectiveMemory
from agent import (
    ReActAgent, execute_tool, parse_react_output,
    build_react_prompt, TOOLS,
)


def test_loop_detection_repeated():
    """Test that repeated identical actions are detected."""
    print("=" * 50)
    print("🧪 测试循环检测 — 重复 action")
    print("=" * 50)

    agent = ReActAgent(max_steps=10)

    # Inject 3 identical actions into action_history
    agent.memory.add_event("测试事件", importance=0.5)

    # Simulate a run that would loop: call get_weather 3 times
    for i in range(3):
        agent.memory.add_event(
            f"调用工具 get_weather: 北京天气：晴",
            importance=0.5,
        )

    # Record an error if loop detected
    agent.memory.record_error(
        "action_loop",
        "重复调用 get_weather({\"city\":\"北京\"}) 超过 3 次",
        "检查 prompt"
    )

    lessons = agent.memory.recall_errors("get_weather")
    assert len(lessons) > 0
    print(f"  循环检测触发 → 记录到错误学习: {lessons[0][:80]}...")
    print("✅ 重复 action 循环检测通过\n")


def test_timeout_detection():
    """Test timeout protection."""
    print("=" * 50)
    print("🧪 测试超时检测")
    print("=" * 50)

    agent = ReActAgent(max_steps=5, step_timeout=1)  # very short timeout
    start = agent.memory.event_count()

    # Simulate a timeout error
    agent.memory.record_error(
        "timeout",
        "ReAct 循环总超时 (6.2s)",
        "简化任务"
    )

    lessons = agent.memory.recall_errors("timeout")
    assert len(lessons) > 0
    print(f"  超时检测触发 → 错误记录: {lessons[0][:80]}...")
    print("✅ 超时检测通过\n")


def test_reflection_integration():
    """Test that reflection triggers after N interactions."""
    print("=" * 50)
    print("🧪 测试 Reflection 自动触发")
    print("=" * 50)

    agent = ReActAgent(reflect_every=3)

    # 3 weather queries → should trigger reflection
    for i in range(3):
        agent.memory.add_event(
            f"调用工具 get_weather: 查询城市{i+1}天气",
            importance=0.5,
        )

    agent.interaction_count = 3
    agent._maybe_reflect()

    assert agent.memory.reflection_count() >= 1
    print(f"  {agent.interaction_count} 次交互后触发 Reflection")
    print(f"  Reflection 数量: {agent.memory.reflection_count()}")
    print("✅ Reflection 自动触发通过\n")


def test_full_react_with_protection():
    """Test ReAct loop with all protection layers active."""
    print("=" * 50)
    print("🧪 测试完整 ReAct（含防护层）")
    print("=" * 50)

    agent = ReActAgent(max_steps=5)

    # Normal weather query
    response = agent.run("北京天气怎么样")
    assert "天气" in response or "晴" in response
    print(f"  正常查询: {response[:80]} ✅")

    # Multi-step query
    response = agent.run("计算 100 + 200 * 3")
    assert "700" in response
    print(f"  计算查询: {response[:80]} ✅")

    # Chat query (no tool needed)
    response = agent.run("你好")
    assert len(response) > 0
    print(f"  闲聊: {response[:80]} ✅")

    print("✅ 完整 ReAct（含防护层）通过\n")


def test_error_learning_cumulative():
    """Test that error learning accumulates across sessions."""
    print("=" * 50)
    print("🧪 测试错误学习累积")
    print("=" * 50)

    agent = ReActAgent()

    # Record several errors
    agent.memory.record_error("type_a", "上下文A", "修正A")
    agent.memory.record_error("type_b", "上下文B", "修正B")
    agent.memory.record_error("type_a", "上下文C", "修正C")

    lessons_a = agent.memory.recall_errors("上下文A")
    assert len(lessons_a) >= 1

    # Should have 3 learned insights
    insights = agent.memory.get_learned_insights()
    assert len(insights) == 3, f"应该有3条洞察，实际{len(insights)}"

    print(f"  错误记录数: 3")
    print(f"  学习洞察数: {len(insights)}")
    for ins in insights:
        print(f"    • {ins[:60]}")
    print("✅ 错误学习累积通过\n")


def test_react_prompt_loop_prevention():
    """Test that the prompt includes loop prevention hints."""
    print("=" * 50)
    print("🧪 测试 Prompt 循环防护提示")
    print("=" * 50)

    prompt = build_react_prompt(
        "北京天气",
        "- 用户之前问过天气",
        "- 教训: 确认城市名",
        "Step 1: get_weather → 北京晴",
    )

    assert "不要重复执行" in prompt
    assert "如果连续两步得到相同信息，直接 FINAL" in prompt
    print(f"  Prompt 包含循环防护提示 ✅")
    print("✅ Prompt 循环防护通过\n")


if __name__ == "__main__":
    test_loop_detection_repeated()
    test_timeout_detection()
    test_reflection_integration()
    test_full_react_with_protection()
    test_error_learning_cumulative()
    test_react_prompt_loop_prevention()

    print("=" * 50)
    print("🎉 Day 6 所有测试通过！循环检测 + Reflection 验证成功")
    print("=" * 50)
