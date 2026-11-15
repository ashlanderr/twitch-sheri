"""Прогоняет короткие сцены на настоящей модели, каждую с чистой историей.

Сцены: JSON {"название": [["ник", "текст"], ...]}. Каждая реплика идёт отдельным
ходом, Шери отвечает сам. Реплики не должны опираться на конкретный ответ Шери.
Третьим элементом можно сказать, когда реплика пришла:
- "пока думает": ход по прошлой реплике ещё идёт, ответ можно придержать;
- "до ответа": ответ на прошлую уже ушёл, но автор писал, ещё не видя его.

    python scripts/eval_scenes.py evals/scenes.json --memory evals/memory --out out.txt
"""
import argparse
import asyncio
import json
import logging
import shutil
import sys
import tempfile
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from replay_chat import ROLES, START, CostingRouterAI, Recorder

from sheri.agent import Agent
from sheri.config import load_config
from sheri.events import Event, EventQueue, Role
from sheri.memory import Memory
from sheri.__main__ import make_tools


async def run_scene(name, lines, config, memory_dir, llm, limit):
    async with limit:
        config = replace(config, data_dir=Path(tempfile.mkdtemp()))
        if memory_dir:
            shutil.copytree(memory_dir, config.data_dir / "memory")
        memory = Memory(config.data_dir / "memory")
        log = [f"## {name}"]
        agent = Agent(llm, make_tools(config, Recorder(log), memory), memory, config)
        agent.queue = EventQueue(config.debounce_seconds, config.batch_max_wait_seconds, config.max_batch)
        # Ход по реплике запускается, когда известны все реплики «пока думает» после неё.
        turn = None
        for user, text, *when in lines:
            event = Event("twitch", ROLES.get(user, Role.VIEWER), user, text, START)
            if when == ["пока думает"]:
                log.append(f"{user} (пока Шери думает): {text}")
                agent.queue.put(event)
                continue
            await run_turn(agent, turn, log)
            log.append(f"{user} (ещё не видел ответ): {text}" if when else f"{user}: {text}")
            turn = (event, when == ["до ответа"])
        await run_turn(agent, turn, log)
        return "\n".join(log)


async def run_turn(agent, turn, log):
    if turn is None:
        return
    event, late = turn
    if late:
        pretend_sent_before_reply(agent)
    await handle(agent, [event], log)
    # Что придержанный ответ не забрал, приходит следующим ходом, как в жизни.
    while not agent.queue.empty():
        pretend_sent_before_reply(agent)
        await handle(agent, await agent.queue.next_batch(), log)


def pretend_sent_before_reply(agent):
    """В сцене у всех реплик одно время START, поэтому окно прошлого ответа
    растягиваем так, чтобы реплика в него попала."""
    if agent.last_reply:
        agent.last_reply = (START, START + timedelta(minutes=1))


async def handle(agent, events, log):
    size = len(log)
    try:
        await agent.handle(events)
    except Exception as error:
        log.append(f"    [ошибка: {error}]")
    if len(log) == size:
        log.append("    ... (молчит)")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", type=Path)
    parser.add_argument("--prompts", type=Path, default=None)
    parser.add_argument("--memory", type=Path, default=None)
    parser.add_argument("--only", default=None, help="подстрока в названии сцены")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))
    if args.only:
        scenes = {k: v for k, v in scenes.items() if args.only in k}
    config = load_config()
    if args.prompts:
        config = replace(config, prompts_dir=args.prompts)
    llm = CostingRouterAI(config)
    limit = asyncio.Semaphore(6)
    parts = await asyncio.gather(
        *(run_scene(name, lines, config, args.memory, llm, limit) for name, lines in scenes.items())
    )
    text = "\n\n".join(parts) + f"\n\nстоимость: {llm.cost:.2f}"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    asyncio.run(main())
