"""Task 0: prove Bolna's GraphAgent can be driven turn-by-turn with text only."""
import asyncio
import os

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv; load_dotenv()
import bench.bolna_env  # noqa
for k, v in {
    "AZURE_OPENAI_ENDPOINT": "https://dummy.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "dummy",
    "OPENAI_API_KEY": "dummy",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
}.items():
    os.environ.setdefault(k, v)

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from bolna.agent_types.graph_agent import GraphAgent  # noqa: E402

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
SIM_MODEL = os.environ["SIM_MODEL"]

cfg = {
    "agent_information": "A clinic receptionist calling to book a check-up. Speaks Hinglish.",
    "current_node_id": "greet",
    "provider": "custom", "model": SIM_MODEL, "base_url": LLM_BASE_URL, "llm_key": LLM_API_KEY,
    "turn_based_conversation": True, "temperature": 0.3,
    "nodes": [
        {"id": "greet", "prompt": "Greet the caller in Hinglish and ask if they have two minutes to talk.",
         "edges": [{"to_node_id": "collect", "condition": "caller agrees to talk"}]},
        {"id": "collect", "prompt": "Ask the caller which day suits them for the check-up.", "edges": []},
    ],
}


async def agent_turn(agent, history):
    text, route = [], None
    async for chunk in agent.generate(history, synthesize=False, meta_info={}):
        if isinstance(chunk, dict):
            route = chunk.get("routing_info", route)
        elif not getattr(chunk, "is_function_call", False) and isinstance(getattr(chunk, "data", None), str):
            text.append(chunk.data)
    return " ".join(text).strip(), route


async def main():
    agent = GraphAgent(cfg)
    history = [{"role": "system", "content": cfg["agent_information"]}]
    for caller in ["Hello?", "Haan bolo, do minute hai mere paas.", "Saturday morning theek rahega."]:
        history.append({"role": "user", "content": caller})
        reply, route = await agent_turn(agent, history)
        history.append({"role": "assistant", "content": reply})
        r = route or {}
        print(f"CALLER: {caller}\nAGENT : {reply}\nROUTE : {r.get('previous_node')} -> {r.get('current_node')} "
              f"transitioned={r.get('transitioned')} type={r.get('routing_type')}\n")
    print("final node:", agent.current_node_id)


asyncio.run(main())
