"""
ReAct Agent — LLM-driven Think → Act → Observe loop.

Day 6 upgrade:
- Loop detection: repeated action, no progress, parse error, timeout
- Reflection integration: auto-trigger after every N interactions
- Full 4-layer defense: max_steps → loop detection → timeout → fallback
"""

import json
import os
import re
import time
from typing import Optional

from memory import ReflectiveMemory


# ── Tool definitions ──────────────────────────────────

TOOLS = {
    "get_weather": {
        "name": "get_weather",
        "description": "查询指定城市的天气",
        "parameters": {"city": "城市名称，如 北京"},
    },
    "get_time": {
        "name": "get_time",
        "description": "获取当前时间",
        "parameters": {"timezone": "时区，如 Asia/Shanghai"},
    },
    "search_web": {
        "name": "search_web",
        "description": "搜索互联网获取信息",
        "parameters": {"query": "搜索关键词"},
    },
    "remember": {
        "name": "remember",
        "description": "将重要信息存入长期记忆",
        "parameters": {"content": "要记住的内容"},
    },
    "calculate": {
        "name": "calculate",
        "description": "执行数学计算",
        "parameters": {"expression": "数学表达式，如 3.14 * 5 ** 2"},
    },
}


def execute_tool(tool_name: str, params: dict) -> str:
    """Execute a tool and return the observation."""
    if tool_name == "get_weather":
        city = params.get("city", "未知")
        return f"[工具返回] {city}天气：晴，22-28°C，微风"

    elif tool_name == "get_time":
        tz = params.get("timezone", "Asia/Shanghai")
        from datetime import datetime
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"[工具返回] 当前时间（{tz}）：{now}"

    elif tool_name == "search_web":
        query = params.get("query", "")
        return f"[工具返回] 搜索「{query}」：找到 3 条相关结果..."

    elif tool_name == "remember":
        content = params.get("content", "")
        return f"[工具返回] 已存入记忆：{content}"

    elif tool_name == "calculate":
        expr = params.get("expression", "")
        try:
            allowed = set("0123456789+-*/().% ")
            if not all(c in allowed for c in expr):
                return f"[工具返回] 错误：表达式包含不允许的字符"
            result = eval(expr, {"__builtins__": {}}, {})
            return f"[工具返回] {expr} = {result}"
        except Exception as e:
            return f"[工具返回] 计算错误：{e}"

    else:
        return f"[工具返回] 未知工具：{tool_name}"


def build_tools_prompt() -> str:
    """Build tool descriptions for the ReAct prompt."""
    lines = []
    for name, info in TOOLS.items():
        params_str = ", ".join(
            f"{k}: {v}" for k, v in info["parameters"].items()
        )
        lines.append(f"- {name}({params_str}): {info['description']}")
    return "\n".join(lines)


def build_react_prompt(
    user_input: str,
    memory_context: str,
    error_lessons: str,
    previous_steps: str,
) -> str:
    """Build the ReAct reasoning prompt with loop prevention hint."""
    return f"""你是一个个人AI助手。你必须严格按照 ReAct 格式思考和行动。

⚠️ 重要规则：
- 如果某一步的观察结果已经足够回答用户，立即输出 FINAL
- 不要重复执行已经执行过的工具调用
- 如果连续两步得到相同信息，直接 FINAL

## 可用工具
{build_tools_prompt()}

## 相关记忆
{memory_context if memory_context else "(无)"}

## 历史教训（避免重复犯错）
{error_lessons if error_lessons else "(无)"}

## 已执行步骤
{previous_steps if previous_steps else "(无，这是第一步)"}

## 用户输入
{user_input}

## 你的任务
按以下格式输出你的下一步行动（只输出一步）：

如果还需要使用工具：
THOUGHT: <你的推理，分析当前需要什么信息>
ACTION: <工具名>
PARAMS: <JSON格式参数，如 {{"city":"北京"}}>

如果已经有足够信息回答用户：
THOUGHT: <你的最终推理，综合所有步骤>
FINAL: <给用户的回复>"""


def parse_react_output(text: str) -> dict:
    """Parse LLM's ReAct output."""
    result = {"type": "unknown", "thought": "", "action": None, "params": {}, "final": ""}

    thought_match = re.search(r'THOUGHT:\s*(.+?)(?=\n(?:ACTION|FINAL|$))', text, re.DOTALL)
    if thought_match:
        result["thought"] = thought_match.group(1).strip()

    final_match = re.search(r'FINAL:\s*(.+)', text, re.DOTALL)
    if final_match:
        result["type"] = "final"
        result["final"] = final_match.group(1).strip()
        return result

    action_match = re.search(r'ACTION:\s*(\w+)', text)
    params_match = re.search(r'PARAMS:\s*(\{.+\})', text, re.DOTALL)

    if action_match:
        result["type"] = "action"
        result["action"] = action_match.group(1).strip()
        if params_match:
            try:
                result["params"] = json.loads(params_match.group(1).strip())
            except json.JSONDecodeError:
                result["params"] = {}

    return result


# ── ReAct Agent ────────────────────────────────────────

class ReActAgent:
    """
    Full LLM-driven ReAct Agent with 4-layer loop defense.

    Defense layers:
    1. max_steps: hard step limit
    2. action_loop: detect repeated identical actions
    3. no_progress: detect same step re-executing
    4. parse_error: detect consecutive parse failures
    + timeout: absolute wall-clock limit
    """

    def __init__(
        self,
        memory: Optional[ReflectiveMemory] = None,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_steps: int = 5,
        step_timeout: int = 60,
        reflect_every: int = 5,
    ):
        self.memory = memory or ReflectiveMemory()
        self.model = model
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = base_url or "https://api.deepseek.com"
        self.max_steps = max_steps
        self.step_timeout = step_timeout
        self.reflect_every = reflect_every
        self.interaction_count = 0

    def run(self, user_input: str) -> str:
        """Process one user input through full ReAct loop with loop detection."""
        self.interaction_count += 1

        # ── Retrieve context ──
        relevant = self.memory.retrieve(user_input, top_n=3)
        memory_context = "\n".join(
            f"- {m['content']}" for m in relevant
        ) if relevant else ""

        error_lessons_list = self.memory.recall_errors(user_input)
        error_lessons = "\n".join(f"- {e}" for e in error_lessons_list)

        # ── ReAct loop with 4-layer defense ──
        steps_log = []
        final_answer = None
        action_history: list[str] = []
        start_time = time.time()

        for step_num in range(1, self.max_steps + 1):
            # Layer 0: Absolute timeout
            elapsed = time.time() - start_time
            if elapsed > self.step_timeout * self.max_steps:
                print(f"  ⏰ 总超时 ({elapsed:.1f}s)，强制退出")
                final_answer = self._fallback_reply(user_input, steps_log)
                self.memory.record_error(
                    "timeout",
                    f"ReAct 循环总超时 ({elapsed:.1f}s)",
                    "简化任务或减少 max_steps"
                )
                break

            print(f"  🔄 ReAct Step {step_num}/{self.max_steps}")
            previous_steps = "\n".join(steps_log) if steps_log else ""

            if self.api_key:
                react_output = self._call_llm(
                    user_input, memory_context, error_lessons, previous_steps
                )
            else:
                react_output = self._offline_react(
                    user_input, step_num, previous_steps
                )

            parsed = parse_react_output(react_output)
            print(f"  💭 Thought: {parsed['thought'][:80]}...")

            if parsed["type"] == "final":
                final_answer = parsed["final"]
                print(f"  ✅ Final answer ready")
                break

            elif parsed["type"] == "action":
                tool_name = parsed["action"]
                params = parsed["params"]

                # ── Layer 1: Repeated identical action detection ──
                action_sig = f"{tool_name}({json.dumps(params, sort_keys=True, ensure_ascii=False)})"
                action_history.append(action_sig)

                if action_history.count(action_sig) >= 3:
                    print(f"  🔁 循环检测: {action_sig} 已执行 3 次，强制退出")
                    final_answer = self._fallback_reply(user_input, steps_log)
                    self.memory.record_error(
                        "action_loop",
                        f"重复调用 {action_sig} 超过 3 次",
                        "检查 ReAct prompt 循环检测提示"
                    )
                    break

                # ── Layer 2: No progress detection ──
                if len(steps_log) >= 1:
                    last_step = steps_log[-1]
                    if f"ACTION: {action_sig}" in last_step:
                        print(f"  ⏸️ 无进展检测: 同一步骤重复执行，强制退出")
                        final_answer = self._fallback_reply(user_input, steps_log)
                        self.memory.record_error(
                            "no_progress",
                            f"步骤无进展: {action_sig}",
                            "观察结果可能未正确反馈给 LLM"
                        )
                        break

                # Execute tool
                if tool_name not in TOOLS:
                    observation = f"[错误] 工具 '{tool_name}' 不存在"
                    self.memory.record_error(
                        "invalid_tool",
                        f"尝试调用不存在的工具: {tool_name}",
                        f"只使用这些工具: {list(TOOLS.keys())}"
                    )
                else:
                    observation = execute_tool(tool_name, params)

                print(f"  🔧 {tool_name}({params})")
                print(f"  👁️  {observation[:80]}...")

                steps_log.append(
                    f"Step {step_num}: THOUGHT: {parsed['thought']}\n"
                    f"ACTION: {action_sig}\n"
                    f"OBSERVATION: {observation}"
                )
                self.memory.add_event(
                    f"调用工具 {tool_name}: {observation[:100]}",
                    importance=0.5,
                )

            else:
                # ── Layer 3: Consecutive parse error detection ──
                print(f"  ⚠️ 解析失败，重试...")
                steps_log.append(f"Step {step_num}: PARSE_ERROR")

                parse_errors = sum(1 for s in steps_log if "PARSE_ERROR" in s)
                if parse_errors >= 3:
                    print(f"  ❌ 连续 3 次解析失败，中止")
                    final_answer = "抱歉，我遇到了技术问题。请换个方式描述你的需求。"
                    self.memory.record_error(
                        "parse_error_loop",
                        "连续 3 次 ReAct 解析失败",
                        "检查 LLM 输出格式"
                    )
                    break

        # ── Fallback ──
        if final_answer is None:
            final_answer = self._fallback_reply(user_input, steps_log)
            self.memory.record_error(
                "react_loop_exhausted",
                f"ReAct 循环耗尽 ({self.max_steps}步)",
                "简化任务或增加 max_steps"
            )

        # ── Day 6: Reflection integration ──
        self._maybe_reflect()

        # ── Store interaction ──
        self.memory.add_event(
            f"用户: {user_input}",
            importance=self._estimate_importance(user_input),
        )
        self.memory.add_event(
            f"助手回复: {final_answer[:150]}",
            importance=0.5,
        )

        return final_answer

    def _maybe_reflect(self) -> None:
        """Trigger reflection if enough interactions have passed."""
        if self.interaction_count > 0 and self.interaction_count % self.reflect_every == 0:
            recent = self.memory.get_recent_events(min(10, self.memory.event_count()))
            if not recent:
                return

            events_text = "\n".join(f"- {e['content']}" for e in recent)
            # Heuristic reflection (no API call)
            insights = []

            # Count tool usage patterns
            weather_count = sum(1 for e in recent if "weather" in e["content"].lower())
            time_count = sum(1 for e in recent if "时间" in e["content"])
            calc_count = sum(1 for e in recent if "calculate" in e["content"])
            errors = sum(1 for e in recent if "错误" in e["content"] or "教训" in e["content"])

            if weather_count >= 3:
                insights.append("用户偏好：频繁查询天气，建议预加载常查城市")
            if time_count >= 2:
                insights.append("用户关注时间信息")
            if calc_count >= 2:
                insights.append("用户经常需要计算")
            if errors >= 2:
                insights.append("近期错误较多，建议检查工具调用参数")

            if insights:
                reflection_text = " | ".join(insights)
                self.memory.add_reflection(
                    content=reflection_text,
                    based_on=list(range(
                        max(0, len(recent) - len(recent)),
                        len(recent),
                    )),
                )
                print(f"  🧠 Reflection: {reflection_text[:100]}")

    def _call_llm(self, user_input, memory_context, error_lessons, previous_steps) -> str:
        """Call LLM for ReAct reasoning."""
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        prompt = build_react_prompt(user_input, memory_context, error_lessons, previous_steps)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    def _offline_react(self, user_input, step_num, previous_steps) -> str:
        """Simplified ReAct for offline testing."""
        user_lower = user_input.lower()

        if step_num == 1:
            if "天气" in user_lower and ("算" in user_lower or "温差" in user_lower or "对比" in user_lower):
                if "北京" in user_input and "上海" in user_input:
                    return (
                        "THOUGHT: 用户想比较北京和上海天气。先查北京。\n"
                        'ACTION: get_weather\nPARAMS: {"city":"北京"}'
                    )
            if "天气" in user_lower:
                city = "北京"
                for c in ["上海", "深圳", "广州", "杭州", "成都"]:
                    if c in user_input: city = c; break
                return (
                    f"THOUGHT: 用户想查天气。\n"
                    f"ACTION: get_weather\nPARAMS: {{\"city\":\"{city}\"}}"
                )
            if "几点" in user_lower or "时间" in user_lower:
                return (
                    "THOUGHT: 用户想知道时间。\n"
                    'ACTION: get_time\nPARAMS: {"timezone":"Asia/Shanghai"}'
                )
            if any(kw in user_lower for kw in ["算", "计算", "+", "-", "*", "/"]):
                expr = re.search(r'[\d\+\-\*\/\(\)\.\s]+', user_input)
                expr_str = expr.group(0).strip() if expr else "0"
                return (
                    "THOUGHT: 用户需要计算。\n"
                    f"ACTION: calculate\nPARAMS: {{\"expression\":\"{expr_str}\"}}"
                )
            if "记住" in user_lower:
                content = user_input.replace("记住", "").strip("：:，。 ")
                return (
                    "THOUGHT: 用户想让我记住一些东西。\n"
                    f"ACTION: remember\nPARAMS: {{\"content\":\"{content}\"}}"
                )
            if "搜" in user_lower or "搜索" in user_lower:
                return (
                    "THOUGHT: 用户想搜索信息。\n"
                    f"ACTION: search_web\nPARAMS: {{\"query\":\"{user_input}\"}}"
                )
            return (
                "THOUGHT: 简单对话，不需要工具。\n"
                "FINAL: 你好！有什么我可以帮你的？"
            )

        elif step_num == 2:
            if "天气" in user_input.lower() and "上海" in user_input and "上海" not in previous_steps:
                return (
                    "THOUGHT: 已查到北京天气，还需要上海天气做对比。\n"
                    'ACTION: get_weather\nPARAMS: {"city":"上海"}'
                )
            if "OBSERVATION:" in previous_steps:
                obs = previous_steps.split("OBSERVATION:")[-1].strip().split("\n")[0]
                return (
                    "THOUGHT: 已获取所需信息。\n"
                    f"FINAL: {obs}"
                )
            return (
                "THOUGHT: 信息足够，汇总回答。\n"
                "FINAL: 已为你查询完毕！"
            )

        else:
            return (
                "THOUGHT: 多步推理完成，汇总。\n"
                "FINAL: 已为你完成查询！"
            )

    def _fallback_reply(self, user_input: str, steps_log: list) -> str:
        """Generate a fallback reply when loop exhausts."""
        if steps_log:
            for step in reversed(steps_log):
                if "OBSERVATION:" in step:
                    return step.split("OBSERVATION:")[1].strip()
        return "抱歉，这个问题我需要更多信息才能回答。能否换个方式描述一下？"

    def _estimate_importance(self, text: str) -> float:
        important_kw = ["记住", "重要", "关键", "必须", "紧急", "别忘了", "偏好"]
        score = 0.3
        for kw in important_kw:
            if kw in text: score += 0.15
        return min(score, 1.0)

    def get_status(self) -> dict:
        return {
            "interactions": self.interaction_count,
            "memory": self.memory.to_summary(),
            "insights": self.memory.get_learned_insights(),
            "tools_available": list(TOOLS.keys()),
        }


if __name__ == "__main__":
    agent = ReActAgent(reflect_every=3)

    tests = [
        "北京天气怎么样",
        "现在几点了",
        "计算 3.14 * 25",
        "北京和上海今天天气对比",
        "记住：用户每周三下午开会",
        "你好",
    ]

    for inp in tests:
        print(f"\n{'='*50}")
        print(f"👤 用户: {inp}")
        response = agent.run(inp)
        print(f"\n🤖 最终回复: {response}")

    print(f"\n{'='*50}")
    status = agent.get_status()
    print(f"📊 状态: {status['memory']}")
    if status["insights"]:
        print(f"🧠 学习到的洞察:\n  " + "\n  ".join(status["insights"]))
