"""
personal-ai-assistant — A Personal AI Assistant with long-term memory.

Dual mode: DeepSeek LLM (online) / rule-based (offline).

Usage:
    python main.py              # Offline mode (rule-based)
    python main.py --llm        # Online mode (DeepSeek, needs API key)

Environment variables:
    DEEPSEEK_API_KEY — DeepSeek API key
"""

import sys
import os

from agent import ReActAgent, TOOLS


def main():
    use_llm = "--llm" in sys.argv

    if use_llm:
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        if not api_key:
            api_key = input("请输入 DeepSeek API Key: ").strip()
        if not api_key:
            print("❌ 未提供 API Key，切换为离线模式")
            use_llm = False

    print("=" * 50)
    print("🤖 Personal AI Assistant")
    print("=" * 50)
    print(f"模式: {'🌐 在线 (DeepSeek)' if use_llm else '📴 离线模拟'}")
    print(f"工具: {', '.join(TOOLS.keys())}")
    print("输入 /quit 退出 | /status 查看状态 | /reset 重置")
    print("=" * 50)

    agent = ReActAgent(reflect_every=5)

    # Override for online mode
    if use_llm:
        agent.api_key = ***
        agent.model = "deepseek-chat"
        agent.base_url = "https://api.deepseek.com"

    while True:
        try:
            user_input = input("\n👤 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见！")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit"):
            print("👋 再见！")
            break

        if user_input == "/status":
            import json
            print(json.dumps(agent.get_status(), ensure_ascii=False, indent=2))
            continue

        if user_input == "/reset":
            agent = ReActAgent(reflect_every=5)
            print("🔄 已重置")
            continue

        # 在线模式直接调 LLM，离线模式用规则匹配
        if use_llm:
            from openai import OpenAI
            from agent import build_react_prompt, parse_react_output, execute_tool

            steps_log = []
            actions = []
            final = None
            import time
            t0 = time.time()

            for step in range(1, agent.max_steps + 1):
                if time.time() - t0 > agent.step_timeout * agent.max_steps:
                    break

                print(f"  🔄 Step {step}/{agent.max_steps}")

                relevant = agent.memory.retrieve(user_input, top_n=3)
                mem_ctx = "\n".join(f"- {m['content']}" for m in relevant) if relevant else ""
                err_ctx = "\n".join(f"- {e}" for e in agent.memory.recall_errors(user_input))

                client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
                prompt = build_react_prompt(user_input, mem_ctx, err_ctx, "\n".join(steps_log))
                resp = client.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=1024,
                )
                raw = resp.choices[0].message.content

                parsed = parse_react_output(raw)
                print(f"  💭 {parsed['thought'][:80]}...")

                if parsed["type"] == "final":
                    final = parsed["final"]
                    break

                elif parsed["type"] == "action":
                    tn, p = parsed["action"], parsed["params"]
                    obs = execute_tool(tn, p) if tn in TOOLS else f"[错误] 未知工具: {tn}"
                    print(f"  🔧 {tn}({p}) → {obs[:60]}")
                    steps_log.append(f"Step {step}: ACTION:{tn}({json.dumps(p, ensure_ascii=False)}) OBSERVATION:{obs}")

            if final is None:
                final = "抱歉，需要更多信息。"
            response = final
        else:
            response = agent.run(user_input)

        print(f"🤖 {response}")


if __name__ == "__main__":
    main()
