"""
news_parser.py — скрапінг двох новинних сайтів за датою.

Джерела:
  1. pravda.com.ua  — Українська правда
  2. glavcom.ua     — Главком

Запуск:
  python news_parser.py [--days 7] [--out output]
"""

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import time
from typing import List, Optional
from urllib.parse import urljoin

import requests
import simplemma
from bs4 import BeautifulSoup
from stop_words import get_stop_words

from settings import (
    DEFAULT_DAYS,
    DELAY_SEC,
    HEADERS,
    OUTPUT_DIR,
    REQUEST_TIMEOUT,
    TITLE_BADGES,
    TOKEN_RE,
)

# ─── Стоп-слова ───────────────────────────────────────────────────────────────

_STOP_UK: set = set(get_stop_words("ukrainian"))
_STOP_EN: set = set(get_stop_words("english"))
STOP_WORDS: set = _STOP_UK | _STOP_EN | {
    "це", "той", "ця", "ті", "того", "тому", "тій", "тих", "цей",
    "який", "яка", "яке", "які", "яких", "якого", "якій", "якому",
}

# ─── Модель даних ─────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class NewsItem:
    source: str
    date: str           # ISO: YYYY-MM-DD
    time: str           # HH:MM
    title: str
    url: Optional[str] = None
    terms: tuple = dataclasses.field(default_factory=tuple)


# ─── URL-конструктори ─────────────────────────────────────────────────────────

def pravda_url(d: dt.date) -> str:
    return f"https://www.pravda.com.ua/news/date_{d.strftime('%d%m%Y')}/"

def glavcom_url(d: dt.date) -> str:
    return f"https://glavcom.ua/news/archive/{d.strftime('%d-%m-%Y')}.html"


# ─── Допоміжні функції ────────────────────────────────────────────────────────

def fetch(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.text


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def strip_badges(title: str) -> str:
    """Видалити службові мітки-префікси (ВІДЕО, ФОТО…) із заголовку."""
    parts = title.split()
    i = 0
    while i < len(parts) and parts[i].lower().strip(".:") in TITLE_BADGES:
        i += 1
    return " ".join(parts[i:]) if i < len(parts) else title


def parse_time(s: str) -> Optional[dt.time]:
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", s)
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return dt.time(hh, mm)
    return None


def tokenize_and_lemmatize(text: str) -> List[str]:
    """Токенізація + лематизація (simplemma, uk) + фільтрація стоп-слів."""
    text = (text or "").replace("’", "'").lower()
    result = []
    for w in TOKEN_RE.findall(text):
        if len(w) < 3:
            continue
        lemma = simplemma.lemmatize(w, lang="uk").lower()
        if lemma not in STOP_WORDS and len(lemma) >= 3:
            result.append(lemma)
    return result


# ─── Парсери сайтів ───────────────────────────────────────────────────────────

def parse_pravda(html: str, page_url: str, day: dt.date) -> List[NewsItem]:
    soup = BeautifulSoup(html, "lxml")
    items: List[NewsItem] = []

    for time_div in soup.select("div.article_time"):
        t = parse_time(time_div.get_text(" ", strip=True))
        if t is None:
            continue

        content = time_div.find_next_sibling("div", class_="article_content")
        if content is None:
            continue

        a_tag = content.select_one("div.article_title a[href]")
        if a_tag is None:
            continue

        # Видалити мітки-теги всередині посилання
        for badge in a_tag.select("span.article_label"):
            badge.decompose()

        title = strip_badges(normalize(a_tag.get_text(" ", strip=True)))
        if not title:
            continue

        url = urljoin(page_url, a_tag["href"].strip())
        items.append(
            NewsItem(
                source="pravda",
                date=day.isoformat(),
                time=t.strftime("%H:%M"),
                title=title,
                url=url,
                terms=tuple(tokenize_and_lemmatize(title)),
            )
        )

    # Дедублікація за (date, time, title)
    seen = set()
    unique = []
    for it in items:
        key = (it.date, it.time, it.title)
        if key not in seen:
            seen.add(key)
            unique.append(it)
    return unique


def parse_glavcom(html: str, page_url: str, day: dt.date) -> List[NewsItem]:
    soup = BeautifulSoup(html, "lxml")
    items: List[NewsItem] = []

    for body in soup.select("div.article_body"):
        a_tag = body.select_one("div.article_title a[href]")
        if a_tag is None:
            continue

        title = strip_badges(normalize(a_tag.get_text(" ", strip=True)))
        if not title:
            continue

        url = urljoin(page_url, a_tag["href"].strip())

        date_div = body.select_one("div.article_date")
        if date_div is None:
            continue

        t = parse_time(date_div.get_text(" ", strip=True))
        if t is None:
            continue

        items.append(
            NewsItem(
                source="glavcom",
                date=day.isoformat(),
                time=t.strftime("%H:%M"),
                title=title,
                url=url,
                terms=tuple(tokenize_and_lemmatize(title)),
            )
        )

    seen = set()
    unique = []
    for it in items:
        key = (it.date, it.time, it.title)
        if key not in seen:
            seen.add(key)
            unique.append(it)
    return unique


# ─── Головний скрапер ─────────────────────────────────────────────────────────

def scrape(days: int = DEFAULT_DAYS) -> List[NewsItem]:
    """Зібрати новини за останні `days` днів з обох сайтів."""
    days = max(days, DEFAULT_DAYS)
    yesterday = dt.date.today() - dt.timedelta(days=1)
    all_items: List[NewsItem] = []

    for offset in range(days):
        d = yesterday - dt.timedelta(days=offset)
        print(f"  [{d.isoformat()}]", end="")

        # — Правда —
        p_url = pravda_url(d)
        try:
            html = fetch(p_url)
            parsed = parse_pravda(html, p_url, d)
            all_items.extend(parsed)
            print(f"  pravda:{len(parsed)}", end="")
        except Exception as e:
            print(f"  pravda:ERR({e})", end="")
        time.sleep(DELAY_SEC)

        # — Главком —
        g_url = glavcom_url(d)
        try:
            html = fetch(g_url)
            parsed = parse_glavcom(html, g_url, d)
            all_items.extend(parsed)
            print(f"  glavcom:{len(parsed)}", end="")
        except Exception as e:
            print(f"  glavcom:ERR({e})", end="")
        time.sleep(DELAY_SEC)

        print()

    # Сортування: новіші — першими
    all_items.sort(key=lambda x: (x.date, x.time), reverse=True)
    return all_items


# ─── Збереження ───────────────────────────────────────────────────────────────

def save(items: List[NewsItem], out_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(out_dir, exist_ok=True)

    for source, base in [("pravda", "latest_pravda"), ("glavcom", "latest_glavcom")]:
        src_items = [it for it in items if it.source == source]

        json_path = os.path.join(out_dir, f"{base}.json")
        txt_path  = os.path.join(out_dir, f"{base}.txt")

        data = [dataclasses.asdict(it) for it in src_items]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        with open(txt_path, "w", encoding="utf-8") as f:
            for it in src_items:
                f.write(f"{it.date} {it.time} [{it.source}] {it.title} -> {it.url}\n")

        print(f"  [OK] {json_path} ({len(src_items)} записів)")
        print(f"  [OK] {txt_path}")


# ─── Точка входу ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Скрапер новин (Правда + Главком)")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS,
                    help=f"Кількість днів (мін. {DEFAULT_DAYS})")
    ap.add_argument("--out",  type=str, default=OUTPUT_DIR,
                    help="Папка для виходу")
    args = ap.parse_args()

    print("=" * 60)
    print("news_parser.py — скрапінг новин (pravda + glavcom)")
    print("=" * 60)
    print(f"\nКількість днів: {max(args.days, DEFAULT_DAYS)}")
    print("Збір даних...")

    items = scrape(max(args.days, DEFAULT_DAYS))
    print(f"\nВсього записів: {len(items)}")

    print("\nЗбереження...")
    save(items, args.out)
    print("\n[Готово] Запустіть monitoring_analysis.py для аналізу.")


if __name__ == "__main__":
    main()
