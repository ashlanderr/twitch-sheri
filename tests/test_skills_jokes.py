import json
import random

import pytest

from sheri.agent import build_system_prompt
from sheri.config import ROOT
from sheri.events import Role
from sheri.jokes import Jokes, select_jokes, word_matches
from sheri.memory import Memory
from sheri.skills import SkillError, Skills
from sheri.tools import Tools, TurnContext

CTX = TurnContext(actor="vasya", role=Role.VIEWER)


class NoChannel:
    pass


def write_skill(directory, name, description="Когда нужно", body="Делай так."):
    folder = directory / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n", encoding="utf-8"
    )


def test_skills_index_and_read(tmp_path):
    write_skill(tmp_path, "anekdot", "Рассказать анекдот", "# Как\n\nИщи в базе.")
    write_skill(tmp_path, "roast", "Прожарка")
    skills = Skills(tmp_path)
    assert skills.index() == "- anekdot: Рассказать анекдот\n- roast: Прожарка"
    assert skills.read(" Anekdot ") == "# Как\n\nИщи в базе."
    with pytest.raises(SkillError, match="есть: anekdot, roast"):
        skills.read("nope")


def test_skill_name_must_match_folder(tmp_path):
    folder = tmp_path / "anekdot"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: other\ndescription: x\n---\ntext", encoding="utf-8")
    with pytest.raises(SkillError):
        Skills(tmp_path)


def test_repo_skills_load():
    skills = Skills(ROOT / "skills")
    assert "anekdot" in skills.index()
    assert "joke_search" in skills.read("anekdot")


def test_system_prompt_lists_skills_before_memory(tmp_path):
    write_skill(tmp_path / "skills", "anekdot", "Рассказать анекдот")
    prompt = build_system_prompt(ROOT / "prompts", Memory(tmp_path / "memory"), Skills(tmp_path / "skills"))
    assert prompt.index("- anekdot: Рассказать анекдот") < prompt.index("# Индекс памяти")
    assert "Шериф" in prompt


async def test_use_skill_tool(tmp_path):
    write_skill(tmp_path, "anekdot", body="Ищи в базе.")
    tools = Tools(NoChannel(), Memory(tmp_path / "memory"), skills=Skills(tmp_path))
    assert (await tools.call("use_skill", '{"name": "anekdot"}', CTX)).text == "Ищи в базе."
    assert (await tools.call("use_skill", '{"name": "x"}', CTX)).text.startswith("ошибка: скилла x нет")


def test_tool_list_does_not_depend_on_jokes(tmp_path):
    # Список инструментов входит в кэш токенов и не должен зависеть от наличия базы.
    memory = Memory(tmp_path / "memory")
    with_jokes = Tools(NoChannel(), memory, jokes=make_jokes(tmp_path, [joke("1", "кот")]))
    assert Tools(NoChannel(), memory).schemas == with_jokes.schemas


def row(id, text, target=0.9, votes=100):
    return {"id": id, "text": text, "target": target, "n_votes": votes}


def test_select_jokes_filters_and_sorts():
    long_text = "Ну очень длинный анекдот. " * 20
    rows = [
        row("low", "Средний анекдот про кота и его хозяина на даче.", target=0.6),
        row("top", "Лучший анекдот про кота и его хозяина на даче.​", target=0.95),
        row("few", "Анекдот, за который почти не голосовали.", votes=3),
        row("long", long_text),
        row("short", "Коротко."),
        row("politics", "Встречаются Путин и кот, и кот говорит."),
        row("ethnic", "Встречаются русский, еврей и кот на улице."),
        row("dup", "Лучший анекдот про кота и его хозяина на даче.", target=0.94),
    ]
    assert [(j["id"], j["text"]) for j in select_jokes(rows)] == [
        ("top", "Лучший анекдот про кота и его хозяина на даче."),
        ("low", "Средний анекдот про кота и его хозяина на даче."),
    ]


@pytest.mark.parametrize("query, word, expected", [
    ("кот", "кота", True),
    ("кот", "котика", False),
    ("кот", "котов", True),
    ("кот", "который", False),
    ("кот", "котлет", False),
    ("стрим", "стримы", True),
    ("программист", "программиста", True),
    ("программист", "программа", False),
    ("рыбалка", "рыбалку", True),
])
def test_word_matches(query, word, expected):
    assert word_matches(query, word) is expected


def joke(id, text, score=0.9):
    return {"id": id, "text": text, "score": score}


def make_jokes(tmp_path, jokes, seed=0):
    path = tmp_path / "jokes.jsonl"
    path.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jokes), encoding="utf-8")
    return Jokes(path, tmp_path / "seen.json", random.Random(seed))


def test_search_by_topic_prefers_more_matching_words(tmp_path):
    base = [joke(str(n), f"просто анекдот номер {n} про погоду") for n in range(30)]
    jokes = make_jokes(tmp_path, base + [
        joke("cat", "Пришёл кот к ветеринару."),
        joke("both", "Тёща и кот поругались."),
    ])
    assert jokes.search("тёща кот", limit=1) == ["Тёща и кот поругались."]
    assert jokes.search("кот", limit=5) == ["Пришёл кот к ветеринару."]


def test_search_does_not_repeat_and_survives_restart(tmp_path):
    jokes = make_jokes(tmp_path, [joke(str(n), f"анекдот про кота {n}") for n in range(4)])
    first = jokes.search("кот", limit=3)
    reloaded = make_jokes(tmp_path, [joke(str(n), f"анекдот про кота {n}") for n in range(4)], seed=1)
    second = reloaded.search("кот", limit=3)
    assert len(first) == 3 and len(second) == 1
    assert not set(first) & set(second)
    assert reloaded.search("кот") == []


def test_empty_query_gives_random_jokes(tmp_path):
    jokes = make_jokes(tmp_path, [joke(str(n), f"анекдот {n}") for n in range(10)])
    assert len(jokes.search("", limit=5)) == 5


async def test_joke_search_tool(tmp_path):
    memory = Memory(tmp_path / "memory")
    tools = Tools(NoChannel(), memory, jokes=make_jokes(tmp_path, [joke("1", "Кот\nи мышь")]))
    assert (await tools.call("joke_search", '{"query": "кот"}', CTX)).text == "1. Кот\nи мышь"
    assert (await tools.call("joke_search", '{"query": "кот"}', CTX)).text.startswith("ничего не нашлось")
    missing = Tools(NoChannel(), memory)
    assert (await missing.call("joke_search", '{"query": "кот"}', CTX)).text.startswith("ошибка: база")

