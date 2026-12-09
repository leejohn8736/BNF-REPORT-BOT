"""
BNF 25일선 이격도 역추세 신호 알림 시스템 + US1/KR1 RSI 65 과열 리포트
사용법:
  python bnf_signal.py KR
  python bnf_signal.py KR1
  python bnf_signal.py US
  python bnf_signal.py US1
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    import FinanceDataReader as fdr
except ImportError:
    fdr = None

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
STATE_DIR = ROOT / "state"
DATA_DIR = ROOT / "docs" / "data"
STATE_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CFG = {
    "rules": {
        "ema_len": 25,
        "rsi_len": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 65,
        "lookback_days": 10,
        "stop_lookback_days": 10,
        "max_hold_days": 20,
        "regime_ma_len": 200,
    },
    "thresholds": {
        "large": {"bull": -20, "bear": -25},
        "volatile": {"bull": -25, "bear": -30},
    },
    "KR": {
        "regime_index": "^KS11",
        "kospi_top_n": 200,
        "kosdaq_top_n": 150,
        "extra": {},
    },
    "KR1": {
        "regime_index": "^KS11",
        "kospi_top_n": 200,
        "kosdaq_top_n": 150,
        "extra": {},
    },
    "US": {
        "regime_index": "QQQ",
        "large": ["SPY", "QQQ", "DIA", "IWM", "SMH", "SOXX", "XLK", "XLF", "XLE"],
        "volatile": ["PLTR", "COIN", "MSTR", "CRWD", "SNOW", "SHOP", "NET", "ARM", "SMCI", "IONQ"],
        "nasdaq100": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"],
    },
    "US1": {
        "regime_index": "QQQ",
        "dow30": ["AAPL", "MSFT", "NVDA", "JPM", "V", "UNH", "GS", "HD", "CAT", "WMT"],
        "sp500": ["AMZN", "GOOGL", "META", "TSLA", "AVGO", "LLY", "XOM", "COST"],
        "nasdaq100": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"],
    },
}


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[경고] JSON 로드 실패 ({path.name}): {e}")
        return default


def load_cfg() -> dict:
    raw = load_json(CONFIG_PATH, DEFAULT_CFG)
    if not isinstance(raw, dict):
        raw = DEFAULT_CFG
    cfg = {
        **DEFAULT_CFG,
        **raw,
        "rules": {**DEFAULT_CFG["rules"], **(raw.get("rules") or {})},
        "thresholds": {
            **DEFAULT_CFG["thresholds"],
            **(raw.get("thresholds") or {}),
        },
        "KR": {**DEFAULT_CFG["KR"], **(raw.get("KR") or {})},
        "KR1": {**DEFAULT_CFG["KR1"], **(raw.get("KR1") or {})},
        "US": {**DEFAULT_CFG["US"], **(raw.get("US") or {})},
        "US1": {**DEFAULT_CFG["US1"], **(raw.get("US1") or {})},
    }
    for grp in ("large", "volatile"):
        if isinstance(cfg["thresholds"].get(grp), dict):
            cfg["thresholds"][grp] = {
                **DEFAULT_CFG["thresholds"][grp],
                **cfg["thresholds"][grp],
            }
    return cfg


CFG = load_cfg()
R = CFG["rules"]
KST = dt.timezone(dt.timedelta(hours=9))


# ---------------------------------------------------------------- 유니버스
def kr_universe(cfg_section: str = "KR"):
    """코스피 시총 상위 N(large) + 코스닥 시총 상위 N(volatile). 실패 시 캐시/기본값 사용."""
    cache = STATE_DIR / "kr_universe.json"
    kr_cfg = CFG.get(cfg_section) or CFG["KR"]
    if fdr is not None:
        try:
            out = {}
            for mkt, n, grp, sfx in (
                ("KOSPI", int(kr_cfg.get("kospi_top_n", 200)), "large", ".KS"),
                ("KOSDAQ", int(kr_cfg.get("kosdaq_top_n", 150)), "volatile", ".KQ"),
            ):
                df = fdr.StockListing(mkt)
                if df is None or df.empty:
                    continue
                df = df[df["Code"].astype(str).str.fullmatch(r"\d{6}")]
                if "Marcap" in df.columns:
                    df = df.sort_values("Marcap", ascending=False)
                df = df.head(n)
                for _, r in df.iterrows():
                    code = str(r["Code"]).strip()
                    name = str(r.get("Name", code)).strip()
                    out[f"{code}{sfx}"] = {"name": name, "group": grp}
            for t, v in (kr_cfg.get("extra") or {}).items():
                if isinstance(v, dict):
                    out[str(t)] = {
                        "name": str(v.get("name", t)),
                        "group": str(v.get("group", "large")),
                    }
            if len(out) > 20:
                cache.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                return out
        except Exception as e:
            print(f"[{cfg_section}] 종목목록 조회 실패, 캐시 사용: {e}")

    cached = load_json(cache, {})
    if isinstance(cached, dict) and cached:
        return cached
    return {
        "005930.KS": {"name": "삼성전자", "group": "large"},
        "000660.KS": {"name": "SK하이닉스", "group": "large"},
    }


def us_universe():
    u = CFG["US"]
    out = {}
    for t in (u.get("nasdaq100") or []) + (u.get("large") or []):
        out[str(t)] = {"name": str(t), "group": "large"}
    for t in (u.get("volatile") or []):
        out[str(t)] = {"name": str(t), "group": "volatile"}
    if not out:
        return {
            "AAPL": {"name": "AAPL", "group": "large"},
            "TSLA": {"name": "TSLA", "group": "volatile"},
        }
    return out


def us1_universe():
    """US1 전용: 다우 30 + S&P 500 + 나스닥 100 종목 풀(중복 제거)."""
    u = CFG.get("US1") or {}
    out = {}
    groups = (
        ("dow30", u.get("dow30") or []),
        ("sp500", u.get("sp500") or u.get("sp500_core") or []),
        ("nasdaq100", u.get("nasdaq100") or []),
    )
    for grp, tickers in groups:
        for t in tickers:
            tk = str(t).strip()
            if tk and tk not in out:
                out[tk] = {"name": tk, "group": grp}
    return out


# ---------------------------------------------------------------- 지표
def rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    v = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(np.nan, index=df.index)

    ema = c.ewm(span=int(R["ema_len"]), adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()

    out = pd.DataFrame({
        "close": c,
        "high": h,
        "low": l,
        "volume": v,
        "ema": ema,
        "dev": (c / ema - 1) * 100,
        "rsi": rsi(c, int(R["rsi_len"])),
        "hist": hist,
    })
    vol_ma20 = out["volume"].rolling(20).mean()
    out["vol_ratio"] = out["volume"] / vol_ma20.replace(0, np.nan)
    return out.dropna(subset=["close", "high", "low", "ema"])


def _extract_ticker_df(raw: pd.DataFrame, ticker: str, single_ticker: bool) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(-1)
        if ticker in lvl0:
            sub = raw[ticker].copy()
        elif ticker in lvl1:
            sub = raw.xs(ticker, axis=1, level=-1).copy()
        elif single_ticker:
            sub = raw.copy()
            sub.columns = lvl0
        else:
            return pd.DataFrame()
    else:
        sub = raw.copy()

    if isinstance(sub.columns, pd.MultiIndex):
        sub.columns = sub.columns.get_level_values(0)
    if not {"Close", "High", "Low"}.issubset(set(sub.columns)):
        return pd.DataFrame()
    return sub.dropna(subset=["Close", "High", "Low"])


def download(tickers, period: str = "2y") -> dict:
    frames = {}
    unique_tickers = list(dict.fromkeys(str(t) for t in tickers if t))
    for i in range(0, len(unique_tickers), 100):
        chunk = unique_tickers[i : i + 100]
        d = pd.DataFrame()
        for attempt in range(3):
            try:
                d = yf.download(
                    chunk,
                    period=period,
                    auto_adjust=True,
                    progress=False,
                    group_by="ticker",
                    threads=True,
                )
                if d is not None and not d.empty:
                    break
            except Exception as e:
                print(f"[다운로드] 재시도 {attempt + 1}/3: {e}")
            time.sleep(3)

        single = len(chunk) == 1
        for t in chunk:
            try:
                sub = _extract_ticker_df(d, t, single)
                if len(sub) > 30:
                    frames[t] = sub
            except Exception as e:
                print(f"[다운로드] {t} 파싱 실패: {e}")
        time.sleep(0.2)
    return frames


# ---------------------------------------------------------------- 텔레그램
def telegram(text: str) -> bool:
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN") or "").strip()
    chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()

    if not token or not chat:
        print("[텔레그램 미설정] 토큰 또는 채팅 ID가 없습니다.\n" + text)
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text[i : i + 3800] for i in range(0, len(text), 3800)] or [text]
    for idx, part in enumerate(chunks, start=1):
        try:
            r = requests.post(
                url,
                data={
                    "chat_id": chat,
                    "text": part,
                    "disable_web_page_preview": "true",
                },
                timeout=20,
            )
            if not r.ok:
                print(f"[텔레그램 전송 실패 {idx}/{len(chunks)}] {r.status_code}: {r.text[:200]}")
                return False
        except Exception as e:
            print(f"[텔레그램 전송 예외 {idx}/{len(chunks)}] {e}")
            return False
    print(f"[텔레그램 전송 완료] {len(chunks)}건")
    return True


# ---------------------------------------------------------------- 헬퍼
def fmt_px(x: float, market: str) -> str:
    return f"{x:,.0f}" if market == "KR" else f"{x:,.2f}"


def exit_icon(label: str) -> str:
    if "손절" in label:
        return "🔴"
    if "익절" in label:
        return "🟡"
    return "⚪"


def resolve_threshold(group: str, regime: str) -> float:
    grp_cfg = CFG["thresholds"].get(group)
    if isinstance(grp_cfg, dict):
        if regime in grp_cfg:
            return float(grp_cfg[regime])
        if "bull" in grp_cfg:
            return float(grp_cfg["bull"])
    if isinstance(grp_cfg, (int, float)):
        return float(grp_cfg)
    fallback = DEFAULT_CFG["thresholds"].get(group, {"bull": -20, "bear": -25})
    return float(fallback.get(regime, fallback["bull"]))


def calc_stop_and_targets(ind: pd.DataFrame, entry: float, ema_val: float):
    stop_lb = max(1, int(R["stop_lookback_days"]))
    raw_stop = float(ind["low"].iloc[-stop_lb:].min())
    stop = min(raw_stop, entry * 0.98)
    if stop >= entry:
        stop = entry * 0.95
    risk = max(entry - stop, entry * 0.01)
    target_2r = entry + 2.0 * risk
    return round(stop, 4), round(float(ema_val), 4), round(target_2r, 4)


# ---------------------------------------------------------------- KR1: RSI 65 과열 전용
def run_kr1():
    universe = kr_universe("KR1")
    mkt_cfg = CFG.get("KR1", DEFAULT_CFG["KR1"])
    idx_t = mkt_cfg.get("regime_index", "^KS11")
    ob_th = float(R.get("rsi_overbought", 65))

    print(f"[KR1] 한국 종목 {len(universe)}개 다운로드 시작...")
    data = download(list(universe.keys()) + [idx_t], period="1y")

    asof = None
    entered = []
    holding = []

    for t, info in universe.items():
        if t not in data:
            continue
        try:
            ind = indicators(data[t])
            if len(ind) < 20 or pd.isna(ind["rsi"].iloc[-1]) or pd.isna(ind["rsi"].iloc[-2]):
                continue

            last = ind.iloc[-1]
            prev = ind.iloc[-2]
            d_last = ind.index[-1].date()
            asof = max(asof, d_last) if asof else d_last

            rsi_now = float(last["rsi"])
            rsi_prev = float(prev["rsi"])
            if rsi_now < ob_th:
                continue

            item = {
                "ticker": t,
                "name": info.get("name", t),
                "group": info.get("group", "large"),
                "close": round(float(last["close"]), 0),
                "rsi": round(rsi_now, 1),
                "rsi_prev": round(rsi_prev, 1),
                "dev": round(float(last["dev"]), 2),
                "date": str(d_last),
            }
            if rsi_prev < ob_th:
                entered.append(item)
            else:
                holding.append(item)
        except Exception as e:
            print(f"[KR1] {t} RSI 계산 실패: {e}")

    if asof is None:
        print("[KR1] 유효한 시세 데이터가 없습니다.")
        return

    asof_s = str(asof)
    entered.sort(key=lambda x: x["rsi"], reverse=True)
    holding.sort(key=lambda x: x["rsi"], reverse=True)

    head = (
        f"[RSI {ob_th:g} 과열 리포트 한국(코스피·코스닥) · {asof_s}]\n"
        f"조건: RSI({int(R['rsi_len'])}) ≥ {ob_th:g} 과열 진입\n"
    )
    parts = []
    if entered:
        lines = [
            f"🔥 {x['name']} ({x['ticker']})\n   RSI {x['rsi_prev']}→{x['rsi']} | 종가 {fmt_px(x['close'], 'KR')}"
            for x in entered
        ]
        parts.append(f"[과열 신규 진입 {len(entered)}건]\n\n" + "\n\n".join(lines))
    else:
        parts.append(f"오늘은 RSI {ob_th:g} 과열 신규 진입 종목이 없습니다.")

    if holding:
        lines = [
            f"📈 {x['name']} ({x['ticker']})\n   RSI {x['rsi']} | 종가 {fmt_px(x['close'], 'KR')}"
            for x in holding[:15]
        ]
        parts.append(f"[과열 유지 중 {len(holding)}건]\n\n" + "\n\n".join(lines))

    telegram(head + "\n" + "\n\n".join(parts))

    updated_str = dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    out = {
        "market": "KR1",
        "mode": "rsi_overbought",
        "rsi_overbought": ob_th,
        "asof": asof_s,
        "updated": updated_str,
        "entered": entered,
        "holding": holding,
        "count": len(universe),
    }
    (DATA_DIR / "kr1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_file = STATE_DIR / "meta_KR1.json"
    meta_file.write_text(
        json.dumps(
            {
                "last_asof": asof_s,
                "updated": updated_str,
                "entered": len(entered),
                "holding": len(holding),
                "count": len(universe),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[KR1] 완료 asof={asof_s} 과열진입={len(entered)} 과열유지={len(holding)}")


# ---------------------------------------------------------------- US1: RSI 65 과열 전용
def run_us1():
    universe = us1_universe()
    mkt_cfg = CFG.get("US1", DEFAULT_CFG["US1"])
    idx_t = mkt_cfg.get("regime_index", "QQQ")
    ob_th = float(R.get("rsi_overbought", 65))

    print(f"[US1] 다우/S&P500/나스닥100 종목 {len(universe)}개 다운로드 시작...")
    data = download(list(universe.keys()) + [idx_t], period="1y")

    asof = None
    entered = []
    holding = []

    for t, info in universe.items():
        if t not in data:
            continue
        try:
            ind = indicators(data[t])
            if len(ind) < 20 or pd.isna(ind["rsi"].iloc[-1]) or pd.isna(ind["rsi"].iloc[-2]):
                continue

            last = ind.iloc[-1]
            prev = ind.iloc[-2]
            d_last = ind.index[-1].date()
            asof = max(asof, d_last) if asof else d_last

            rsi_now = float(last["rsi"])
            rsi_prev = float(prev["rsi"])
            if rsi_now < ob_th:
                continue

            item = {
                "ticker": t,
                "name": info.get("name", t),
                "group": info.get("group", "nasdaq100"),
                "close": round(float(last["close"]), 2),
                "rsi": round(rsi_now, 1),
                "rsi_prev": round(rsi_prev, 1),
                "dev": round(float(last["dev"]), 2),
                "date": str(d_last),
            }
            if rsi_prev < ob_th:
                entered.append(item)
            else:
                holding.append(item)
        except Exception as e:
            print(f"[US1] {t} RSI 계산 실패: {e}")

    if asof is None:
        print("[US1] 유효한 시세 데이터가 없습니다.")
        return

    asof_s = str(asof)
    entered.sort(key=lambda x: x["rsi"], reverse=True)
    holding.sort(key=lambda x: x["rsi"], reverse=True)

    head = (
        f"[RSI {ob_th:g} 과열 리포트 미국(다우·S&P500·나스닥100) · {asof_s}]\n"
        f"조건: RSI({int(R['rsi_len'])}) ≥ {ob_th:g} 과열 진입\n"
    )
    parts = []
    if entered:
        lines = [
            f"🔥 {x['name']} ({x['ticker']})\n   RSI {x['rsi_prev']}→{x['rsi']} | 종가 {fmt_px(x['close'], 'US')}"
            for x in entered
        ]
        parts.append(f"[과열 신규 진입 {len(entered)}건]\n\n" + "\n\n".join(lines))
    else:
        parts.append(f"오늘은 RSI {ob_th:g} 과열 신규 진입 종목이 없습니다.")

    if holding:
        lines = [
            f"📈 {x['name']} ({x['ticker']})\n   RSI {x['rsi']} | 종가 {fmt_px(x['close'], 'US')}"
            for x in holding[:15]
        ]
        parts.append(f"[과열 유지 중 {len(holding)}건]\n\n" + "\n\n".join(lines))

    telegram(head + "\n" + "\n\n".join(parts))

    updated_str = dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    out = {
        "market": "US1",
        "mode": "rsi_overbought",
        "rsi_overbought": ob_th,
        "asof": asof_s,
        "updated": updated_str,
        "entered": entered,
        "holding": holding,
        "count": len(universe),
    }
    (DATA_DIR / "us1.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    meta_file = STATE_DIR / "meta_US1.json"
    meta_file.write_text(
        json.dumps(
            {
                "last_asof": asof_s,
                "updated": updated_str,
                "entered": len(entered),
                "holding": len(holding),
                "count": len(universe),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[US1] 완료 asof={asof_s} 과열진입={len(entered)} 과열유지={len(holding)}")


# ---------------------------------------------------------------- 메인(KR / KR1 / US / US1)
def run(market: str):
    market = market.upper()
    if market == "KR1":
        run_kr1()
        return
    if market == "US1":
        run_us1()
        return

    universe = kr_universe("KR") if market == "KR" else us_universe()
    mkt_cfg = CFG.get(market, DEFAULT_CFG.get(market, {}))
    idx_t = mkt_cfg.get("regime_index", "^KS11" if market == "KR" else "QQQ")

    print(f"[{market}] 종목 {len(universe)}개 다운로드 시작...")
    data = download(list(universe.keys()) + [idx_t], period="2y")

    regime = "bull"
    idx_info = {}
    regime_ma_len = int(R["regime_ma_len"])
    if idx_t in data and len(data[idx_t]) >= regime_ma_len:
        ic = data[idx_t]["Close"].astype(float)
        ma = ic.rolling(regime_ma_len).mean()
        if pd.notna(ma.iloc[-1]):
            regime = "bull" if float(ic.iloc[-1]) >= float(ma.iloc[-1]) else "bear"
            idx_info = {
                "ticker": idx_t,
                "close": round(float(ic.iloc[-1]), 2),
                "ma": round(float(ma.iloc[-1]), 2),
            }

    pos_file = STATE_DIR / f"positions_{market}.json"
    hist_file = STATE_DIR / f"history_{market}.json"
    meta_file = STATE_DIR / f"meta_{market}.json"

    positions = load_json(pos_file, [])
    history = load_json(hist_file, [])
    meta = load_json(meta_file, {})
    if not isinstance(positions, list):
        positions = []
    if not isinstance(history, list):
        history = []
    if not isinstance(meta, dict):
        meta = {}

    rows, buys = [], []
    asof = None
    lb = max(1, int(R["lookback_days"]))
    rsi_os = float(R["rsi_oversold"])

    for t, info in universe.items():
        if t not in data:
            continue
        try:
            ind = indicators(data[t])
            if len(ind) < 40:
                continue

            last = ind.iloc[-1]
            prev = ind.iloc[-2]
            d_last = ind.index[-1].date()
            asof = max(asof, d_last) if asof else d_last

            group = info.get("group", "large")
            th = resolve_threshold(group, regime)
            win = ind.iloc[-lb:]

            dev_ok_now = float(last["dev"]) <= th
            dev_ok_recent = float(win["dev"].min()) <= th
            rsi_ok_recent = float(win["rsi"].min()) <= rsi_os
            cross = (float(prev["hist"]) <= 0.0) and (float(last["hist"]) > 0.0)

            stage = 0
            if dev_ok_now:
                stage = 1
            if dev_ok_recent and rsi_ok_recent:
                stage = max(stage, 2)
            if dev_ok_recent and rsi_ok_recent and cross:
                stage = 3

            row = {
                "ticker": t,
                "name": info.get("name", t),
                "group": group,
                "th": th,
                "close": round(float(last["close"]), 4),
                "ema": round(float(last["ema"]), 4),
                "dev": round(float(last["dev"]), 2),
                "dev_min": round(float(win["dev"].min()), 2),
                "rsi": round(float(last["rsi"]), 1),
                "rsi_min": round(float(win["rsi"].min()), 1),
                "hist": round(float(last["hist"]), 4),
                "hist_prev": round(float(prev["hist"]), 4),
                "vol_ratio": round(float(last["vol_ratio"]), 2) if pd.notna(last["vol_ratio"]) else None,
                "stage": stage,
                "date": str(d_last),
            }

            if stage == 3:
                entry = float(last["close"])
                stop, target_ema, target_2r = calc_stop_and_targets(ind, entry, float(last["ema"]))
                row.update({
                    "stop": stop,
                    "target_ema": target_ema,
                    "target_2r": target_2r,
                })
                buys.append(row)

            rows.append(row)
        except Exception as e:
            print(f"[{market}] {t} 지표 계산 실패: {e}")

    if asof is None:
        print(f"[{market}] 유효한 시세 데이터가 없습니다.")
        return

    asof_s = str(asof)
    msgs = []
    max_hold = int(R["max_hold_days"])

    still_open = []
    for p in positions:
        t = p.get("ticker")
        if t not in data or p.get("entry_date") == asof_s:
            still_open.append(p)
            continue

        try:
            ind = indicators(data[t])
            last_chk_raw = p.get("last_checked") or p.get("entry_date")
            last_chk_date = dt.date.fromisoformat(str(last_chk_raw)[:10])
            after = ind[ind.index.date > last_chk_date]

            closed = None
            for d_i, r in after.iterrows():
                p["days"] = int(p.get("days", 0)) + 1
                low_px = float(r["low"])
                high_px = float(r["high"])
                ema_px = float(r["ema"])
                close_px = float(r["close"])
                stop_px = float(p["stop"])
                t2r_px = float(p["target_2r"])

                if low_px <= stop_px:
                    closed = ("[손절]", stop_px, d_i)
                elif high_px >= ema_px:
                    closed = ("[익절(25EMA 도달)]", ema_px, d_i)
                elif high_px >= t2r_px:
                    closed = ("[익절(2R 도달)]", t2r_px, d_i)
                elif p["days"] >= max_hold:
                    closed = ("[기간만료]", close_px, d_i)
                if closed:
                    break

            p["last_checked"] = asof_s
            p["last_close"] = round(float(ind["close"].iloc[-1]), 4)
            entry_px = float(p["entry"])

            if closed:
                label, exit_px, d_i = closed
                ret = (exit_px / entry_px - 1.0) * 100.0
                p.update({
                    "exit": round(exit_px, 4),
                    "exit_date": str(d_i.date()),
                    "result": label,
                    "ret": round(ret, 2),
                })
                history.insert(0, p)
                ico = exit_icon(label)
                msgs.append(
                    f"{ico} {label} {p.get('name', t)} ({t})\n"
                    f"   진입 {fmt_px(entry_px, market)} → {fmt_px(exit_px, market)} ({ret:+.1f}%)"
                )
            else:
                p["ret_now"] = round((float(p["last_close"]) / entry_px - 1.0) * 100.0, 2)
                still_open.append(p)
        except Exception as e:
            print(f"[{market}] 포지션 추적 실패 ({t}): {e}")
            still_open.append(p)

    positions = still_open

    open_t = {p.get("ticker") for p in positions}
    for b in buys:
        if b["ticker"] in open_t:
            continue
        positions.append({
            "ticker": b["ticker"],
            "name": b["name"],
            "entry": b["close"],
            "entry_date": asof_s,
            "last_checked": asof_s,
            "stop": b["stop"],
            "target_ema": b["target_ema"],
            "target_2r": b["target_2r"],
            "days": 0,
        })
        open_t.add(b["ticker"])
        msgs.insert(
            0,
            f"🟢 [매수 신호] {b['name']} ({b['ticker']})\n"
            f"   종가 {fmt_px(b['close'], market)} | 이격 최저 {b['dev_min']}% (기준 {b['th']}%)\n"
            f"   RSI 최저 {b['rsi_min']} | MACD히스토 {b['hist_prev']:+.3g}→{b['hist']:+.3g}\n"
            f"   손절 {fmt_px(b['stop'], market)} | 익절① 25EMA {fmt_px(b['target_ema'], market)}"
            f" | 익절② 2R {fmt_px(b['target_2r'], market)}",
        )

    watch = sorted([r for r in rows if r["stage"] == 2], key=lambda r: r["dev_min"])
    flag = "한국" if market == "KR" else "미국"
    reg_txt = "상승장(지수>200일선)" if regime == "bull" else "하락장(지수<200일선)"

    head = f"[BNF 신호 리포트 {flag} · {asof_s}]\n시장: {reg_txt}\n"
    if msgs:
        body = "\n\n".join(msgs)
    else:
        body = "오늘은 매수/청산 신호가 없습니다."

    if watch:
        watch_lines = [
            f"⏳ {w['name']} ({w['ticker']})\n   이격 {w['dev']}% | RSI {w['rsi']}"
            for w in watch[:15]
        ]
        body += "\n\n[대기 종목] (이격·RSI 충족, MACD 전환 대기)\n\n" + "\n\n".join(watch_lines)

    if positions:
        body += f"\n\n[추적 중 {len(positions)}건]"

    telegram(head + "\n" + body)

    rows.sort(key=lambda r: r["dev"])
    updated_str = dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    active_thresholds = {
        g: resolve_threshold(g, regime)
        for g in CFG["thresholds"]
        if not str(g).startswith("_")
    }

    out = {
        "market": market,
        "asof": asof_s,
        "regime": regime,
        "index": idx_info,
        "updated": updated_str,
        "thresholds": active_thresholds,
        "buys": buys,
        "watch": watch,
        "positions": positions,
        "history": history[:100],
        "candidates": [r for r in rows if r["stage"] >= 1 or r["dev"] <= -10][:80],
        "count": len(rows),
    }

    meta[market] = {
        "last_asof": asof_s,
        "updated": updated_str,
        "regime": regime,
        "buys": len(buys),
        "watch": len(watch),
        "positions": len(positions),
        "count": len(rows),
    }

    (DATA_DIR / f"{market.lower()}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pos_file.write_text(json.dumps(positions, ensure_ascii=False, indent=2), encoding="utf-8")
    hist_file.write_text(json.dumps(history[:300], ensure_ascii=False, indent=2), encoding="utf-8")
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[{market}] 완료 asof={asof_s} 매수={len(buys)} 대기={len(watch)} 추적={len(positions)}")


if __name__ == "__main__":
    for m in (sys.argv[1:] or ["KR", "US"]):
        run(m.upper())
