"""База анекдотов для joke_search.

Анекдоты берутся из дампа anekdot.ru с голосами читателей (датасет d0rj/anekdot
на Hugging Face). В репозиторий они не попадают: при первом запуске бот сам
скачивает дамп, оставляет лучшие и кладёт их в data/jokes.jsonl.
"""
import hashlib
import json
import logging
import math
import os
import random
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)

# Ревизия закреплена, файл сверяется по sha256, как веса GigaAM.
DATASET_URL = (
    "https://huggingface.co/datasets/d0rj/anekdot/resolve/"
    "62e91b81313cca9928208f68405805a71fd28274/data/anekdots/train-00000.parquet"
)
DATASET_SHA256 = "8bd5d4c6853e21d6b1a6b2a8f8dc55b9de75219c4b011f905b567e3cbf6bda98"

KEEP = 20_000
MIN_VOTES = 50
MIN_LENGTH = 40
# Анекдот должен влезть в одно сообщение чата вместе с подгонкой под ситуацию.
MAX_LENGTH = 400
# Что в базу не берём. Новости и политика быстро устаревают, а шутки про
# национальности и оскорбления на Twitch под запретом. Модель и сама отсеивает
# такое по правилам из промпта, но надёжнее, если этого вообще нет в выдаче.
BLOCKED_RE = re.compile(
    r"путин|медведев|песков|лавров|шойгу|навальн|зеленск|байден|трамп|обам|госдум|депутат|"
    r"министр|кремл|санкци|украин|хохл|выбор[аыо]|президент|губернатор|\bсво\b|мобилизац|"
    r"ельцин|жириновск|зюганов|лужков|чубайс|явлинск|лебедь|матвиенко|сенатор|клинтон|"
    r"негр|евре|жид|рабинович|хач|чурк|чукч|цыган|грузин|армян|таджик|узбек|кавказ|"
    r"пидор|пидар|гомик|педик|\bгей|даун|аутист|"
    r"http|www\.",
    re.IGNORECASE,
)

# Больше вариантов — лучше выбор: выбирает модель неплохо, а сочиняет плохо.
RESULTS = 8
# Из скольких лучших совпадений случайно выбираются результаты: так на один
# и тот же запрос не приходят одни и те же анекдоты.
POOL = 15
# Без темы анекдоты берутся из самых высоко оценённых: база отсортирована по оценке.
TOP_RANDOM = 3000
SEEN_LIMIT = 1000

WORD_RE = re.compile(r"[а-яa-z0-9]+")
STOPWORDS = {
    "и", "в", "во", "не", "на", "что", "как", "это", "так", "его", "она", "они", "оно",
    "ты", "вы", "мы", "он", "я", "а", "но", "да", "нет", "за", "по", "из", "от", "до",
    "для", "про", "или", "же", "ли", "бы", "то", "все", "всё", "уже", "еще", "ещё", "там",
    "тут", "вот", "мне", "меня", "тебя", "тебе", "его", "ее", "её", "их", "был", "была",
    "было", "были", "есть", "анекдот", "анекдоты", "шутка", "шутку",
}


def words(text: str) -> set[str]:
    return {
        word
        for word in WORD_RE.findall(text.lower().replace("ё", "е"))
        if len(word) >= 3 and word not in STOPWORDS
    }


def word_matches(query_word: str, word: str) -> bool:
    """Грубая морфология: совпадает начало слова без окончания запроса, а хвост
    не длиннее окончания. «Кот» найдёт кота, котов и котика, но не «который»
    и «котлету», «программист» найдёт программиста, но не программу."""
    ending = 1 if len(query_word) <= 5 else 2
    prefix = query_word[: max(3, len(query_word) - ending)]
    tail = 2 if len(query_word) <= 4 else 3
    return word.startswith(prefix) and len(word) <= len(query_word) + tail


def select_jokes(rows: list[dict]) -> list[dict]:
    """Оставляет лучшие короткие анекдоты без политики, национальностей и ссылок."""
    chosen = []
    seen_texts = set()
    for row in sorted(rows, key=lambda row: -row["target"]):
        text = row["text"].replace("​", "").strip()
        if not MIN_LENGTH <= len(text) <= MAX_LENGTH or row["n_votes"] < MIN_VOTES:
            continue
        if BLOCKED_RE.search(text) or text in seen_texts:
            continue
        seen_texts.add(text)
        chosen.append({"id": row["id"], "text": text, "score": round(row["target"], 3)})
        if len(chosen) >= KEEP:
            break
    return chosen


def ensure_jokes(path: Path) -> None:
    """Скачивает и собирает базу, если её ещё нет. Один раз, около 150 МБ."""
    if path.exists():
        return
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name("anekdot-train.parquet.part")
    log.info("Скачиваю базу анекдотов, около 150 МБ, это один раз")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(DATASET_URL) as source, partial.open("wb") as output:
            while chunk := source.read(1 << 20):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != DATASET_SHA256:
            raise RuntimeError("база анекдотов: sha256 не совпал")
        columns = ["id", "text", "target", "n_votes"]
        jokes = select_jokes(pq.read_table(partial, columns=columns).to_pylist())
    finally:
        partial.unlink(missing_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for joke in jokes:
            output.write(json.dumps(joke, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
    log.info("База анекдотов готова: %s шт.", len(jokes))


class Jokes:
    """Поиск по теме в локальной базе. Выданные анекдоты запоминаются и больше
    не выдаются, чтобы Шери не рассказывал одно и то же на каждом стриме."""

    def __init__(self, path: Path, seen_path: Path, rng: random.Random | None = None):
        self.seen_path = seen_path
        self.rng = rng or random.Random()
        with path.open(encoding="utf-8") as lines:
            self.jokes = [json.loads(line) for line in lines if line.strip()]
        self.index: dict[str, list[int]] = defaultdict(list)
        for number, joke in enumerate(self.jokes):
            for word in words(joke["text"]):
                self.index[word].append(number)
        self.seen: list[str] = (
            json.loads(seen_path.read_text(encoding="utf-8")) if seen_path.exists() else []
        )

    def search(self, query: str, limit: int = RESULTS) -> list[str]:
        seen = set(self.seen)
        query_words = words(query)
        if query_words:
            scores: dict[int, float] = defaultdict(float)
            # Сколько слов запроса нашлось: «тёща кот» сначала про обоих сразу.
            coverage: dict[int, int] = defaultdict(int)
            for query_word in query_words:
                matches = {
                    number
                    for word, numbers in self.index.items()
                    if word_matches(query_word, word)
                    for number in numbers
                }
                if not matches:
                    continue
                idf = math.log(len(self.jokes) / len(matches))
                for number in matches:
                    scores[number] += idf
                    coverage[number] += 1
            ranked = sorted(
                (number for number in scores if self.jokes[number]["id"] not in seen),
                key=lambda number: (-coverage[number], -scores[number], -self.jokes[number]["score"]),
            )
            best = [number for number in ranked[:POOL] if coverage[number] == coverage[ranked[0]]]
            if len(best) >= limit:
                found = self.rng.sample(best, limit)
            else:
                # Лучших совпадений мало: отдаём их все и добираем следующими по порядку.
                found = ranked[:limit]
        else:
            pool = [number for number, joke in enumerate(self.jokes) if joke["id"] not in seen]
            pool = pool[:TOP_RANDOM]
            found = self.rng.sample(pool, min(limit, len(pool)))
        self._remember([self.jokes[number]["id"] for number in found])
        return [self.jokes[number]["text"] for number in found]

    def _remember(self, ids: list[str]) -> None:
        if not ids:
            return
        self.seen = (self.seen + ids)[-SEEN_LIMIT:]
        self.seen_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_path.write_text(json.dumps(self.seen), encoding="utf-8")


def load_jokes(path: Path, seen_path: Path) -> Jokes | None:
    """Без базы бот работает дальше, просто joke_search ответит ошибкой."""
    try:
        ensure_jokes(path)
        return Jokes(path, seen_path)
    except Exception:
        log.exception("База анекдотов недоступна, Шери будет без неё")
        return None
