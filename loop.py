"""Both the task agent and the rule editor use this same tool loop."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict


@dataclass(frozen=True)
class Done:
    result: dict


def agent_loop(agent, task: dict, budget: int) -> dict:
    """Keep messages local to one run and stop at a final reply or the hard budget."""
    messages = [{"role": "user", "content": task}]
    while True:
        reply = agent.read_reply(messages)
        if isinstance(reply, Done):
            return reply.result
        call_id = len(messages)//2 + 1
        if call_id > budget:
            raise ValueError("tool budget exceeded")
        messages.append({"role": "assistant", "tool_calls": [
            {"id": call_id, "name": reply.name, "arguments": reply.arguments}]})
        result = agent.run_tool(reply)
        messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
