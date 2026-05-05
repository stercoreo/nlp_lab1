"""
settings.py — спільна конфігурація для ЛР №1.
"""
import datetime as dt
import re

# ─── Загальні параметри ────────────────────────────────────────────────────────

DEFAULT_DAYS: int = 7           # кількість днів моніторингу
REQUEST_TIMEOUT: int = 20       # секунди на HTTP-запит
DELAY_SEC: float = 0.4          # пауза між запитами (щоб не блокували)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

OUTPUT_DIR = "output"

# ─── Сміттєві мітки у заголовках ──────────────────────────────────────────────

TITLE_BADGES = {
    "відео", "фото", "оновлено", "breaking", "live",
    "video", "photo", "updated", "online", "трансляція",
}

# ─── Часові відрізки (ранок / обід / вечір) ───────────────────────────────────

SLOTS = [
    ("morning",   dt.time(0,  0), dt.time(11, 59)),
    ("afternoon", dt.time(12, 0), dt.time(17, 59)),
    ("evening",   dt.time(18, 0), dt.time(23, 59)),
]

SLOT_UK = {"morning": "Ранок", "afternoon": "Обід", "evening": "Вечір"}

# ─── Токенізація ───────────────────────────────────────────────────────────────

# Лише кириличні та латинські слова (апостроф у середині — підтримуємо)
TOKEN_RE = re.compile(r"[A-Za-zЀ-ӿ][\w'’'Ѐ-ӿ]*")