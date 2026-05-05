"""
monitoring_analysis.py — аналіз даних моніторингу новин (ЛР №1).

Читає latest_pravda.json та latest_glavcom.json з папки output/,
будує Таблицю 1, зберігає CSV, малює графіки, прогнозує МНК.

Запуск:
  python monitoring_analysis.py [--in output] [--out output/analysis]
"""

import argparse
import datetime as dt
import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from settings import DEFAULT_DAYS, OUTPUT_DIR, SLOTS, SLOT_UK

# ─── Завантаження даних ───────────────────────────────────────────────────────

def load_items(in_dir: str) -> list:
    items = []
    for fname in ("latest_pravda.json", "latest_glavcom.json"):
        p = os.path.join(in_dir, fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                items.extend(json.load(f))
        else:
            print(f"  [WARN] Файл не знайдено: {p}")
    return items


def parse_dt(item: dict) -> dt.datetime | None:
    try:
        d = dt.date.fromisoformat(item["date"])
        hh, mm = item["time"].split(":")
        return dt.datetime.combine(d, dt.time(int(hh), int(mm)))
    except Exception:
        return None


def slot_for(t: dt.time) -> str:
    for name, start, end in SLOTS:
        if start <= t <= end:
            return name
    return "morning"


# ─── Побудова таблиці (Table 1) ───────────────────────────────────────────────

def build_table(items: list, days: int = DEFAULT_DAYS) -> tuple[pd.DataFrame, Counter, dt.date]:
    """
    Повертає:
      - DataFrame з колонками: day, date, period, top_terms (col3),
        freqs, sum_top_freq (col5), comment
      - Counter усіх термінів за весь час
      - Максимальна дата з датасету
    """
    dts = [parse_dt(it) for it in items]
    valid_dts = [x for x in dts if x is not None]
    if not valid_dts:
        raise ValueError("Немає валідних записів у JSON-файлах!")

    max_day = max(x.date() for x in valid_dts)
    min_day = max_day - dt.timedelta(days=days - 1)

    # Групування по (дата ISO, слот)
    buckets: dict = {}
    for it in items:
        dti = parse_dt(it)
        if dti is None:
            continue
        if not (min_day <= dti.date() <= max_day):
            continue
        s = slot_for(dti.time())
        key = (dti.date().isoformat(), s)
        buckets.setdefault(key, []).extend(it.get("terms", []))

    # Побудова рядків: 7 днів × 3 слоти
    global_counter = Counter()
    rows = []
    for day_offset in range(days - 1, -1, -1):
        d = max_day - dt.timedelta(days=day_offset)
        day_iso = d.isoformat()
        for slot_name, slot_start, _ in SLOTS:
            terms = buckets.get((day_iso, slot_name), [])
            c = Counter(terms)
            global_counter.update(c)
            top5 = c.most_common(5)

            rows.append({
                "day":          days - day_offset,
                "date":         day_iso,
                "period":       SLOT_UK[slot_name],
                "top_terms":    " | ".join(w for w, _ in top5),  # col3
                "freqs":        ", ".join(str(n) for _, n in top5),
                "sum_top_freq": int(sum(n for _, n in top5)),     # col5
                "comment":      "",
                "slot_order":   dt.datetime.combine(d, slot_start),
            })

    df = (
        pd.DataFrame(rows)
          .sort_values("slot_order")
          .reset_index(drop=True)
    )
    return df, global_counter, max_day


# ─── МНК: тренд + прогноз ─────────────────────────────────────────────────────

def ls_fit_forecast(y: np.ndarray, future_steps: int = 21) -> tuple:
    """Лінійний МНК. Повертає (fit, forecast, metrics_dict)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)

    if n < 2 or np.allclose(y, y[0]):
        fit = np.full(n, float(y[0]) if n else 0.0)
        fc  = np.full(future_steps, float(y[0]) if n else 0.0)
        return fit, fc, {"a": 0.0, "b": float(y[0]) if n else 0.0,
                          "r2": 0.0, "rmse": 0.0}

    a, b = np.polyfit(t, y, deg=1)
    fit  = a * t + b
    tf   = np.arange(n, n + future_steps, dtype=float)
    fc   = a * tf + b

    resid  = y - fit
    rmse   = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return fit, fc, {"a": float(a), "b": float(b), "r2": r2, "rmse": rmse}


def build_future_timestamps(df: pd.DataFrame, future_steps: int = 21) -> list:
    """Часові мітки для прогнозу (продовження слотів)."""
    slot_names = [s[0] for s in SLOTS]
    last_slot_uk = df["period"].iloc[-1]
    # Зворотній переклад
    inv_uk = {v: k for k, v in SLOT_UK.items()}
    last_slot = inv_uk.get(last_slot_uk, "morning")
    idx = slot_names.index(last_slot) if last_slot in slot_names else 0

    last_dt = df["slot_order"].iloc[-1]
    cur_day = last_dt.date()
    future_ts = []
    for _ in range(future_steps):
        idx += 1
        if idx >= len(SLOTS):
            idx = 0
            cur_day += dt.timedelta(days=1)
        _, slot_start, _ = SLOTS[idx]
        future_ts.append(dt.datetime.combine(cur_day, slot_start))
    return future_ts


# ─── Візуалізація ─────────────────────────────────────────────────────────────

def plot_wordcloud(global_counter: Counter, out_dir: str) -> None:
    """Хмара слів (колонка 3 — терміни)."""
    wc_path = os.path.join(out_dir, "wordcloud_col3.png")
    try:
        from wordcloud import WordCloud
        wc = WordCloud(
            width=1400, height=800,
            background_color="white",
            collocations=False,
            max_words=100,
            colormap="tab20",
        ).generate_from_frequencies(dict(global_counter))
        plt.figure(figsize=(13, 7))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title("Хмара слів: найчастіші терміни (усі слоти, усі дні)",
                  fontsize=14, pad=10)
        plt.tight_layout()
        plt.savefig(wc_path, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"  [OK] {wc_path}")
    except ImportError:
        print("  [WARN] Встановіть wordcloud: pip install wordcloud")


def plot_line_col5(df: pd.DataFrame, out_dir: str) -> None:
    """Лінійний графік: сума частот по слотах (колонка 5)."""
    lp = os.path.join(out_dir, "line_col5.png")
    plt.figure(figsize=(13, 5))
    plt.plot(df["slot_order"], df["sum_top_freq"],
             marker="o", linewidth=1.5, markersize=4, color="steelblue")
    plt.title("Колонка 5: сума топ-5 частот (часовий ряд по слотах)", fontsize=13)
    plt.xlabel("Дата + слот")
    plt.ylabel("Сума частот")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(lp, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {lp}")


def plot_trend_col5(df: pd.DataFrame, fit: np.ndarray,
                    fc: np.ndarray, future_ts: list, metrics: dict,
                    out_dir: str) -> None:
    """Тренд + прогноз колонки 5."""
    tp = os.path.join(out_dir, "trend_forecast_col5.png")
    y = df["sum_top_freq"].to_numpy(float)
    slots = df["slot_order"].tolist()

    plt.figure(figsize=(13, 5))
    plt.plot(slots, y,   "o-", lw=1.5, ms=4, label="Спостереження", color="steelblue")
    plt.plot(slots, fit,  "--", lw=2,   label=f"МНК-тренд  (a={metrics['a']:.2f})", color="darkorange")
    plt.plot(future_ts, fc, "s--", lw=1.5, ms=4, alpha=0.8,
             label="Прогноз (7 дн.)", color="crimson")
    plt.title(f"Колонка 5: МНК-тренд + прогноз   R²={metrics['r2']:.3f}", fontsize=13)
    plt.xlabel("Дата + слот")
    plt.ylabel("Сума топ-5 частот")
    plt.xticks(
        ticks=slots[::3] + future_ts[::3],
        labels=[s.strftime("%d.%m %H:%M") for s in slots[::3]] +
               [s.strftime("%d.%m") for s in future_ts[::3]],
        rotation=45, ha="right", fontsize=7,
    )
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(tp, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {tp}")


def plot_trend_top3(daily_df: pd.DataFrame, top3: list,
                    fits: dict, fcs: dict, out_dir: str) -> None:
    """*** Тренд + прогноз для топ-3 термінів (бонусне завдання)."""
    tp = os.path.join(out_dir, "trend_forecast_top3_terms.png")
    dates_obs = pd.to_datetime(daily_df["date"])
    last_day  = dates_obs.iloc[-1].date()
    dates_fc  = [
        dt.datetime.combine(last_day + dt.timedelta(days=i), dt.time(12, 0))
        for i in range(1, 8)
    ]

    plt.figure(figsize=(13, 6))
    colors = ["#e41a1c", "#377eb8", "#4daf4a"]
    for i, term in enumerate(top3):
        y   = daily_df[term].to_numpy(float)
        fit = fits[term]
        fc  = fcs[term]
        c   = colors[i]
        plt.plot(dates_obs, y,   "o-",  color=c, lw=1.5, ms=4, label=f"{term} (obs)")
        plt.plot(dates_obs, fit,  "--",  color=c, lw=1.5, alpha=0.6)
        plt.plot(dates_fc,  fc,  "s--", color=c, lw=1.5, ms=4, alpha=0.8,
                 label=f"{term} (прогноз)")

    plt.title("*** Топ-3 терміни: добові частоти + МНК-тренд + прогноз на тиждень",
              fontsize=12)
    plt.xlabel("Дата")
    plt.ylabel("Добова частота")
    plt.legend(ncol=2, fontsize=9)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(tp, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  [OK] {tp}")


# ─── Головна функція ──────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Аналіз даних моніторингу (ЛР №1)")
    ap.add_argument("--in",  dest="in_dir",  default=OUTPUT_DIR)
    ap.add_argument("--out", dest="out_dir", default=os.path.join(OUTPUT_DIR, "analysis"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 60)
    print("monitoring_analysis.py — аналіз моніторингу (ЛР №1)")
    print("=" * 60)

    # 1. Завантаження
    print(f"\n[1] Завантаження JSON з {args.in_dir}...")
    items = load_items(args.in_dir)
    if not items:
        print("  [ERR] Немає даних. Спочатку запустіть news_parser.py")
        return
    print(f"  Всього записів: {len(items)}")

    # 2. Таблиця 1
    print("\n[2] Побудова Таблиці 1 (7 дн. x 3 слоти)...")
    df, global_counter, max_day = build_table(items)
    print(f"  Рядків у таблиці: {len(df)}")

    # CSV
    csv_path = os.path.join(args.out_dir, "table1.csv")
    df.drop(columns=["slot_order"]).to_csv(
        csv_path, index=False, encoding="utf-8-sig", sep=";"
    )
    print(f"  [OK] {csv_path}")

    # Топ-5 глобально
    top5 = global_counter.most_common(5)
    print(f"\n  Топ-5 термінів (за весь тиждень):")
    for w, n in top5:
        print(f"    '{w}' — {n}")

    # 3. Візуалізація
    print("\n[3] Візуалізація...")
    plot_wordcloud(global_counter, args.out_dir)
    plot_line_col5(df, args.out_dir)

    # 4. МНК-тренд + прогноз (колонка 5)
    print("\n[4] МНК-тренд та прогноз (колонка 5)...")
    y5 = df["sum_top_freq"].to_numpy(float)
    future_steps = DEFAULT_DAYS * 3     # ще 7 днів × 3 слоти = 21
    fit5, fc5, m5 = ls_fit_forecast(y5, future_steps)
    future_ts = build_future_timestamps(df, future_steps)
    plot_trend_col5(df, fit5, fc5, future_ts, m5, args.out_dir)

    print(f"\n  Параметри моделі col5:")
    print(f"    a (нахил) = {m5['a']:.3f}")
    print(f"    b (вільний член) = {m5['b']:.2f}")
    print(f"    R² = {m5['r2']:.4f}")
    print(f"    RMSE = {m5['rmse']:.2f}")

    # 5. *** Топ-3 терміни (бонусне завдання)
    print("\n[5] *** Топ-3 терміни: добові ряди + тренд + прогноз...")
    top3 = [w for w, _ in global_counter.most_common(3)]
    print(f"  Топ-3: {top3}")

    # Добові суми для кожного терміну
    daily_rows = []
    for offset in range(DEFAULT_DAYS - 1, -1, -1):
        d = max_day - dt.timedelta(days=offset)
        d_iso = d.isoformat()
        day_items = [it for it in items if it.get("date") == d_iso]
        c = Counter(t for it in day_items for t in it.get("terms", []))
        daily_rows.append({"date": d_iso, **{term: int(c.get(term, 0)) for term in top3}})

    daily_df = pd.DataFrame(daily_rows)

    # Зберегти добові ряди
    daily_csv = os.path.join(args.out_dir, "top3_terms_daily.csv")
    daily_df.to_csv(daily_csv, index=False, encoding="utf-8-sig", sep=";")
    print(f"  [OK] {daily_csv}")

    # Тренд + прогноз для кожного терміну
    fits, fcs, all_metrics = {}, {}, []
    for term in top3:
        y = daily_df[term].to_numpy(float)
        fit, fc, mm = ls_fit_forecast(y, future_steps=7)
        fits[term] = fit
        fcs[term]  = fc
        all_metrics.append({"term": term, **mm})
        print(f"    '{term}': a={mm['a']:.3f}, R²={mm['r2']:.3f}")

    plot_trend_top3(daily_df, top3, fits, fcs, args.out_dir)

    # 6. Зведені метрики
    print("\n[6] Зведені метрики...")
    metrics_all = [{"series": "col5_sum_top_freq", **m5}] + all_metrics
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    pd.DataFrame(metrics_all).to_csv(
        metrics_path, index=False, encoding="utf-8-sig", sep=";"
    )
    print(f"  [OK] {metrics_path}")

    print(f"\n{'=' * 60}")
    print("[Готово] Всі файли у папці:", args.out_dir)
    print("  table1.csv              — Таблиця 1 (7 дн. x 3 слоти)")
    print("  wordcloud_col3.png      — Хмара слів (колонка 3)")
    print("  line_col5.png           — Часовий ряд (колонка 5)")
    print("  trend_forecast_col5.png — МНК-тренд + прогноз (колонка 5)")
    print("  top3_terms_daily.csv    — *** Добові ряди топ-3 термінів")
    print("  trend_forecast_top3_terms.png — *** Тренд + прогноз топ-3")
    print("  metrics.csv             — Метрики моделей")
    print("=" * 60)


if __name__ == "__main__":
    main()
