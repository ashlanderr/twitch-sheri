"""Скачивает чат записи стрима с Twitch в формат replay_chat.py.

    python scripts/download_chat.py 2928628759 --out data/chats/2928628759.json

Пишет JSON-список {"t": секунды от начала, "user": ник, "text": текст}.
Берёт тот же публичный GQL-запрос, что и плеер Twitch, вход не нужен.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx

GQL_URL = "https://gql.twitch.tv/gql"
# Публичный Client-Id веб-плеера Twitch.
CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"
QUERY_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"


def fetch_page(client: httpx.Client, video_id: str, offset: int) -> dict:
    # Запрос по курсору Twitch пускает только с токеном проверки целостности,
    # а по смещению в секундах без него. Поэтому листаем по секундам.
    variables = {"videoID": video_id, "contentOffsetSeconds": offset}
    body = [{
        "operationName": "VideoCommentsByOffsetOrCursor",
        "variables": variables,
        "extensions": {"persistedQuery": {"version": 1, "sha256Hash": QUERY_HASH}},
    }]
    for attempt in range(5):
        response = client.post(GQL_URL, json=body)
        if response.status_code == 200:
            data = response.json()[0]
            if "errors" not in data:
                return data["data"]["video"]["comments"]
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Twitch не отдал чат: {response.status_code} {response.text[:200]}")


def download(video_id: str) -> list[dict]:
    messages = []
    seen: set[str] = set()
    offset = 0
    with httpx.Client(headers={"Client-Id": CLIENT_ID}, timeout=30) as client:
        while True:
            comments = fetch_page(client, video_id, offset)
            fresh = 0
            for edge in comments["edges"]:
                node = edge["node"]
                if node["id"] in seen:
                    continue
                seen.add(node["id"])
                fresh += 1
                text = "".join(fragment["text"] for fragment in node["message"]["fragments"])
                user = (node["commenter"] or {}).get("login", "")
                messages.append({"t": node["contentOffsetSeconds"], "user": user, "text": text})
            if not comments["pageInfo"]["hasNextPage"] or not comments["edges"]:
                return messages
            last = comments["edges"][-1]["node"]["contentOffsetSeconds"]
            # Страница может начинаться с той же секунды: повторы отсеиваются по id,
            # а если новых нет совсем, сдвигаемся на секунду вперёд.
            offset = last if fresh and last > offset else offset + 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    messages = download(args.video_id.rstrip("/").rsplit("/", 1)[-1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(messages, ensure_ascii=False, indent=0), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"{len(messages)} сообщений → {args.out}")


if __name__ == "__main__":
    main()
