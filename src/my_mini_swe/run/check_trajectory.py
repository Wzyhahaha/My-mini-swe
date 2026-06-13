"""查看轨迹文件内容"""
import json

with open("trajectory.json", encoding="utf-8") as f:
    d = json.load(f)

print(f"Messages: {len(d['messages'])}")
print(f"Exit: {d['info']['exit_status']}")
print(f"Cost: {d['info']['model_stats']['instance_cost']}")
print(f"API calls: {d['info']['model_stats']['api_calls']}")
print()
print("=== 对话记录 ===")
for i, msg in enumerate(d["messages"]):
    role = msg.get("role", "?")
    content = msg.get("content", "")
    actions = msg.get("extra", {}).get("actions", [])
    if content:
        print(f"[{i}] {role}: {content[:150]}")
    if actions:
        for a in actions:
            print(f"     -> bash: {a.get('command', '?')[:100]}")
