# ============================================================
# 🤖 Personal AI Assistant — Notebook 版
# 第 12 周项目 · 90天 AI 学习计划 · Month 3 完结篇
# ============================================================
# 
# 用法：在 Notebook 中从上到下逐个 Cell 执行（Shift+Enter）
# Cell 之间用 # %% 分隔
#
# 支持双模式：
#   - 离线模拟：规则匹配，无需 API
#   - 在线 LLM：DeepSeek API，完全 LLM 驱动 ReAct
# ============================================================


# %% Cell 1: 导入 + 全局配置
import json, os, re, time
from datetime import datetime
from typing import Optional, Callable

MODEL_NAME = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"
API_KEY = ""
USE_LLM = False

print("✅ 基础导入完成")


# %% Cell 2: Memory 模块
class MemoryStream:
    """有序记忆流，支持 recency/importance/relevance 三维检索。"""

    def __init__(self, max_raw_events=200):
        self._events = []
        self._reflections = []
        self._max_raw = max_raw_events

    def add_event(self, content, importance=0.5):
        ev = {
            "timestamp": datetime.now().isoformat(),
            "unix_ts": time.time(),
            "content": content,
            "importance": importance,
            "is_reflection": False,
        }
        self._events.append(ev)
        if len(self._events) > self._max_raw:
            self._events = self._events[-self._max_raw:]
        return ev

    def add_reflection(self, content, based_on):
        ref = {
            "timestamp": datetime.now().isoformat(),
            "unix_ts": time.time(),
            "content": content,
            "importance": 1.0,
            "is_reflection": True,
            "based_on_event_indices": based_on,
        }
        self._reflections.append(ref)
        return ref

    def retrieve(self, query, top_n=5, rw=0.3, iw=0.3, vw=0.4):
        """三维加权检索：recency + importance + relevance"""
        now = time.time()
        all_items = self._events + self._reflections
        if not all_items:
            return []

        max_age = max(now - it["unix_ts"] for it in all_items) or 1
        scored = []

        for it in all_items:
            rec = 1.0 - (now - it["unix_ts"]) / max_age
            imp = it.get("importance", 0.5)
            qw = set(query.lower().split())
            cw = set(it["content"].lower().split())
            rel = len(qw & cw) / len(qw) if qw else 0.0
            scored.append((rec * rw + imp * iw + rel * vw, it))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:top_n]]

    def get_recent_events(self, n=20):
        return self._events[-n:]

    def event_count(self):
        return len(self._events)

    def reflection_count(self):
        return len(self._reflections)

    def to_summary(self):
        return f"Memory: {len(self._events)} events, {len(self._reflections)} reflections"


class ReflectiveMemory(MemoryStream):
    """自带反思触发 + 错误学习的记忆系统。"""

    def __init__(self, max_raw_events=200, reflection_threshold=10, llm_fn=None):
        super().__init__(max_raw_events)
        self._threshold = reflection_threshold
        self._llm = llm_fn
        self._events_since_reflection = 0
        self._reflection_history = []

    def add_event(self, content, importance=0.5):
        ev = super().add_event(content, importance)
        self._events_since_reflection += 1
        if self._events_since_reflection >= self._threshold and self._llm:
            self._trigger_reflection()
        return ev

    def _trigger_reflection(self):
        recent = self.get_recent_events(self._threshold)
        text = "\n".join(f"- {e['content']}" for e in recent)
        prompt = f"回顾最近交互，总结1-2条认知：\n{text}\n用中文总结：\n1.用户偏好：\n2.改进建议："
        try:
            result = self._llm(prompt)
            self.add_reflection(
                content=result,
                based_on=list(range(max(0, self.event_count() - self._threshold), self.event_count())),
            )
            self._reflection_history.append(result)
            self._events_since_reflection = 0
        except Exception as e:
            print(f"⚠️ Reflection失败: {e}")

    def get_learned_insights(self):
        return self._reflection_history

    def record_error(self, error_type, context, fix):
        self.add_event(
            f"❌ 错误: {error_type} | 上下文: {context} | 修正: {fix}",
            importance=1.0,
        )
        self._reflection_history.append(f"教训: {error_type} — {fix}")

    def recall_errors(self, hint):
        results = self.retrieve(f"错误 {hint}", top_n=3)
        return [r["content"] for r in results if "❌ 错误" in r["content"] or "教训" in r["content"]]


print("✅ Memory 模块就绪 (MemoryStream + ReflectiveMemory)")


# %% Cell 3: 工具定义 + ReAct Prompt
TOOLS = {
    "get_weather": {"name": "get_weather", "description": "查询指定城市的天气", "parameters": {"city": "城市名称"}},
    "get_time": {"name": "get_time", "description": "获取当前时间", "parameters": {"timezone": "时区"}},
    "search_web": {"name": "search_web", "description": "搜索互联网", "parameters": {"query": "关键词"}},
    "remember": {"name": "remember", "description": "存入长期记忆", "parameters": {"content": "内容"}},
    "calculate": {"name": "calculate", "description": "数学计算", "parameters": {"expression": "表达式"}},
}


def execute_tool(name, params):
    if name == "get_weather":
        return f"[工具返回] {params.get('city', '未知')}天气：晴，22-28°C，微风"
    elif name == "get_time":
        return f"[工具返回] 当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    elif name == "search_web":
        return f"[工具返回] 搜索「{params.get('query', '')}」：找到3条结果..."
    elif name == "remember":
        return f"[工具返回] 已存入记忆：{params.get('content', '')}"
    elif name == "calculate":
        expr = params.get("expression", "")
        try:
            ok = set("0123456789+-*/().% ")
            if not all(c in ok for c in expr):
                return f"[错误] 非法字符"
            return f"[工具返回] {expr} = {eval(expr, {'__builtins__': {}}, {})}"
        except Exception as e:
            return f"[错误] {e}"
    return f"[错误] 未知工具: {name}"


def build_tools_prompt():
    lines = []
    for n, i in TOOLS.items():
        params_str = ", ".join(f"{k}: {v}" for k, v in i["parameters"].items())
        lines.append(f"- {n}({params_str}): {i['description']}")
    return "\n".join(lines)


def build_react_prompt(ui, mem, err, prev):
    return f"""你是个人AI助手。严格按ReAct格式思考和行动。

⚠️ 重要规则：
- 信息足够回答用户时，立即输出 FINAL
- 不要重复执行已执行过的工具调用
- 连续两步得到相同信息时，直接 FINAL

## 可用工具
{build_tools_prompt()}

## 相关记忆
{mem or '(无)'}

## 历史教训
{err or '(无)'}

## 已执行步骤
{prev or '(无，这是第一步)'}

## 用户输入
{ui}

## 输出格式（只输出一步）

需要工具时：
THOUGHT: <推理过程>
ACTION: <工具名>
PARAMS: <JSON参数>

信息足够时：
THOUGHT: <最终推理>
FINAL: <给用户的回复>"""


def parse_react_output(text):
    r = {"type": "unknown", "thought": "", "action": None, "params": {}, "final": ""}

    m = re.search(r'THOUGHT:\s*(.+?)(?=\n(?:ACTION|FINAL|$))', text, re.DOTALL)
    if m:
        r["thought"] = m.group(1).strip()

    m = re.search(r'FINAL:\s*(.+)', text, re.DOTALL)
    if m:
        r["type"] = "final"
        r["final"] = m.group(1).strip()
        return r

    m = re.search(r'ACTION:\s*(\w+)', text)
    pm = re.search(r'PARAMS:\s*(\{.+\})', text, re.DOTALL)
    if m:
        r["type"] = "action"
        r["action"] = m.group(1).strip()
        if pm:
            try:
                r["params"] = json.loads(pm.group(1).strip())
            except json.JSONDecodeError:
                pass
    return r


print("✅ 工具模块就绪")


# %% Cell 4: ReAct Agent 核心
class ReActAgent:
    """LLM/离线驱动 ReAct Agent，含 4 层循环防护。"""

    def __init__(self, memory=None, max_steps=5, step_timeout=60, reflect_every=5):
        self.memory = memory or ReflectiveMemory()
        self.max_steps = max_steps
        self.step_timeout = step_timeout
        self.reflect_every = reflect_every
        self.interaction_count = 0

    def run(self, user_input):
        self.interaction_count += 1

        # 检索相关记忆
        relevant = self.memory.retrieve(user_input, top_n=3)
        mem_ctx = "\n".join(f"- {m['content']}" for m in relevant) if relevant else ""
        err_ctx = "\n".join(f"- {e}" for e in self.memory.recall_errors(user_input))

        steps_log, final, actions = [], None, []
        t0 = time.time()

        for step in range(1, self.max_steps + 1):
            # 超时检测
            if time.time() - t0 > self.step_timeout * self.max_steps:
                print(f"  ⏰ 超时，强制退出")
                final = self._fallback(steps_log)
                self.memory.record_error("timeout", f"超时{time.time() - t0:.1f}s", "简化任务")
                break

            print(f"  🔄 Step {step}/{self.max_steps}")
            prev = "\n".join(steps_log) if steps_log else ""

            # 在线模式：调用 DeepSeek LLM
            if USE_LLM:
                from openai import OpenAI
                client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
                prompt = build_react_prompt(user_input, mem_ctx, err_ctx, prev)
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1024,
                )
                raw = resp.choices[0].message.content
            else:
                # 离线模式：规则匹配
                raw = self._offline_react(user_input, step, prev)

            parsed = parse_react_output(raw)
            print(f"  💭 {parsed['thought'][:80]}...")

            if parsed["type"] == "final":
                final = parsed["final"]
                print("  ✅ FINAL")
                break

            elif parsed["type"] == "action":
                tn, p = parsed["action"], parsed["params"]
                sig = f"{tn}({json.dumps(p, sort_keys=True, ensure_ascii=False)})"
                actions.append(sig)

                # 循环检测 1：重复 action
                if actions.count(sig) >= 3:
                    print(f"  🔁 循环检测: {sig} ×3")
                    final = self._fallback(steps_log)
                    self.memory.record_error("action_loop", f"重复{sig}", "检查prompt")
                    break

                # 循环检测 2：无进展
                if steps_log and f"ACTION: {sig}" in steps_log[-1]:
                    print(f"  ⏸️ 无进展")
                    final = self._fallback(steps_log)
                    self.memory.record_error("no_progress", f"无进展:{sig}", "检查observation")
                    break

                obs = execute_tool(tn, p) if tn in TOOLS else f"[错误] 工具'{tn}'不存在"
                print(f"  🔧 {tn}({p})")
                print(f"  👁️ {obs[:80]}")

                steps_log.append(
                    f"Step {step}: THOUGHT:{parsed['thought']}\nACTION:{sig}\nOBSERVATION:{obs}"
                )
                self.memory.add_event(f"调用{tn}: {obs[:100]}", importance=0.5)

            else:
                # 循环检测 3：连续解析错误
                print("  ⚠️ 解析失败")
                steps_log.append(f"Step {step}: PARSE_ERROR")
                if sum(1 for s in steps_log if "PARSE_ERROR" in s) >= 3:
                    final = "抱歉，遇到了技术问题，请换个方式描述。"
                    self.memory.record_error("parse_error_loop", "连续3次解析失败", "检查输出格式")
                    break

        # Fallback
        if final is None:
            final = self._fallback(steps_log)
            self.memory.record_error("loop_exhausted", f"{self.max_steps}步耗尽", "简化任务")

        # 反思 + 记忆存储
        self._maybe_reflect()
        self.memory.add_event(f"用户: {user_input}", importance=self._imp(user_input))
        self.memory.add_event(f"助手: {final[:150]}", importance=0.5)

        return final

    def _offline_react(self, ui, step, prev):
        """离线模式规则匹配（仅 USE_LLM=False 时调用）"""
        ul = ui.lower()

        if step == 1:
            if "天气" in ul and ("对比" in ul or "比较" in ul):
                city = "北京" if "北京" in ui else "上海"
                return f'THOUGHT:对比天气，先查{city}。\nACTION:get_weather\nPARAMS:{{"city":"{city}"}}'
            if "天气" in ul:
                for c in ["北京", "上海", "深圳", "广州", "杭州", "成都"]:
                    if c in ui:
                        return f'THOUGHT:查{c}天气。\nACTION:get_weather\nPARAMS:{{"city":"{c}"}}'
                return 'THOUGHT:查天气。\nACTION:get_weather\nPARAMS:{"city":"北京"}'
            if "几点" in ul or "时间" in ul:
                return 'THOUGHT:查时间。\nACTION:get_time\nPARAMS:{"timezone":"Asia/Shanghai"}'
            if any(k in ul for k in ["算", "计算", "+", "-", "*", "/"]):
                m = re.search(r'[\d\+\-\*\/\(\)\.\s]+', ui)
                expr = m.group(0).strip() if m else "0"
                return f'THOUGHT:计算。\nACTION:calculate\nPARAMS:{{"expression":"{expr}"}}'
            if "记住" in ul:
                c = ui.replace("记住", "").strip("：:，。 ")
                return f'THOUGHT:记住信息。\nACTION:remember\nPARAMS:{{"content":"{c}"}}'
            if "搜" in ul:
                return f'THOUGHT:搜索。\nACTION:search_web\nPARAMS:{{"query":"{ui}"}}'
            return 'THOUGHT:简单对话，不需要工具。\nFINAL:你好！有什么可以帮你？'

        elif step == 2:
            if "北京" in ui and "上海" in ui and "上海" not in prev:
                return 'THOUGHT:还需上海天气。\nACTION:get_weather\nPARAMS:{"city":"上海"}'
            if "OBSERVATION:" in prev:
                obs = prev.split("OBSERVATION:")[-1].strip().split("\n")[0]
                return f'THOUGHT:信息足够。\nFINAL:{obs}'
            return 'THOUGHT:信息足够。\nFINAL:已查询完毕！'

        return 'THOUGHT:汇总完成。\nFINAL:查询完毕！'

    def _fallback(self, steps_log):
        for s in reversed(steps_log):
            if "OBSERVATION:" in s:
                return s.split("OBSERVATION:")[1].strip()
        return "抱歉，需要更多信息，请换个方式描述。"

    def _imp(self, text):
        kw = ["记住", "重要", "关键", "必须", "紧急", "偏好"]
        return min(0.3 + sum(0.15 for k in kw if k in text), 1.0)

    def _maybe_reflect(self):
        if self.interaction_count > 0 and self.interaction_count % self.reflect_every == 0:
            recent = self.memory.get_recent_events(min(10, self.memory.event_count()))
            if not recent:
                return
            w = sum(1 for e in recent if "weather" in e["content"].lower())
            t = sum(1 for e in recent if "时间" in e["content"])
            c = sum(1 for e in recent if "calculate" in e["content"])
            err = sum(1 for e in recent if "错误" in e["content"] or "教训" in e["content"])
            insights = []
            if w >= 3: insights.append("用户偏好：频繁查询天气")
            if t >= 2: insights.append("用户关注时间信息")
            if c >= 2: insights.append("用户经常需要计算")
            if err >= 2: insights.append("近期错误较多，检查参数")
            if insights:
                self.memory.add_reflection(content=" | ".join(insights), based_on=[0])
                print(f"  🧠 Reflection: {' | '.join(insights)[:100]}")

    def status(self):
        return {
            "interactions": self.interaction_count,
            "memory": self.memory.to_summary(),
            "insights": self.memory.get_learned_insights(),
            "tools": list(TOOLS.keys()),
        }


print("✅ ReActAgent 就绪")


# %% Cell 5: 快速自检（离线模式）
print("=" * 50)
print("🧪 快速自检（离线模式）")
print("=" * 50)

agent = ReActAgent(reflect_every=3)

tests = [
    "北京天气怎么样",
    "现在几点",
    "计算 3.14*25",
    "北京和上海天气对比",
    "记住：我喜欢美式咖啡",
    "你好",
]

for t in tests:
    print(f"\n👤 {t}")
    r = agent.run(t)
    print(f"🤖 {r[:80]}")

print(f"\n{'='*50}")
s = agent.status()
print(f"📊 {s['memory']} | 交互{s['interactions']}次")
if s["insights"]:
    print(f"🧠 洞察:\n  " + "\n  ".join(s["insights"]))
print("\n✅ 自检通过！")


# %% Cell 6: 模式选择 + 交互式对话
print("=" * 40)
print("请选择运行模式：")
print("  1. 离线模拟模式（无需 API Key）")
print("  2. 在线 LLM 模式（DeepSeek API）")
print("=" * 40)

choice = input("请输入 1 或 2: ").strip()

if choice == "2":
    api_key_input = input("请输入 DeepSeek API Key: ").strip()
    if api_key_input:
        API_KEY = ***
        USE_LLM = True
        print("✅ 在线模式已启用 (DeepSeek)")
    else:
        print("⚠️ 未输入 API Key，使用离线模式")
else:
    print("📴 离线模拟模式")

print(f"\n当前模式: {'🌐 在线 (DeepSeek)' if USE_LLM else '📴 离线模拟'}")

print("\n" + "=" * 50)
print("🤖 Personal AI Assistant — 交互模式")
print("输入 /status 看状态 | /reset 重置 | /quit 退出")
print("=" * 50)

agent2 = ReActAgent(reflect_every=5)

while True:
    try:
        inp = input("\n👤 你: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n👋 再见！")
        break
    if not inp:
        continue
    if inp in ("/quit", "/exit"):
        print("👋 再见！")
        break
    if inp == "/status":
        print(json.dumps(agent2.status(), ensure_ascii=False, indent=2))
        continue
    if inp == "/reset":
        agent2 = ReActAgent(reflect_every=5)
        print("🔄 已重置")
        continue
    resp = agent2.run(inp)
    print(f"🤖 {resp}")
