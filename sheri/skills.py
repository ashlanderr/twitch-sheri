import re
from dataclasses import dataclass
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9_-]{1,50}$")


class SkillError(Exception):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str


class Skills:
    """Скиллы: подробные инструкции под отдельные задачи, по папке на скилл.

    В системном промпте всегда лежит только индекс: имя и строка описания.
    Полный текст модель открывает инструментом use_skill, когда он нужен.
    Файл skills/<имя>/SKILL.md начинается с заголовка между строками ---
    с полями name и description.
    """

    def __init__(self, directory: Path | None = None):
        self._skills: dict[str, Skill] = {}
        if directory is None or not directory.is_dir():
            return
        for path in sorted(directory.glob("*/SKILL.md")):
            skill = _parse(path)
            self._skills[skill.name] = skill

    def index(self) -> str:
        lines = [f"- {skill.name}: {skill.description}" for skill in self._skills.values()]
        return "\n".join(lines) or "Скиллов нет."

    def read(self, name: str) -> str:
        skill = self._skills.get(name.strip().lower())
        if skill is None:
            raise SkillError(f"скилла {name} нет, есть: {', '.join(self._skills) or 'никаких'}")
        return skill.body


def _parse(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8").lstrip("﻿")
    _, head, body = text.split("---\n", 2) if text.startswith("---\n") else ("", "", "")
    fields = dict(line.split(": ", 1) for line in head.splitlines() if ": " in line)
    name = fields.get("name", "").strip()
    description = " ".join(fields.get("description", "").split())
    if name != path.parent.name or not NAME_RE.fullmatch(name):
        raise SkillError(f"{path}: name в заголовке должен совпадать с именем папки")
    if not description or not body.strip():
        raise SkillError(f"{path}: нужны description и текст скилла")
    return Skill(name, description, body.strip())
