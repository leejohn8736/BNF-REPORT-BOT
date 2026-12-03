"""
BNF 25일선 이격도 역추세 신호 알림 시스템
- 단계1 관찰: 종가가 25EMA 대비 기준 이격도 이하
- 단계2 대기: + 최근 RSI(14) 과매도(<=30)
- 매수 신호: 최근 N일 내 이격도·RSI 조건 충족 + 오늘 MACD 히스토그램이 0선 아래→위 전환
- 청산 추적: 손절(직전 저점) / 익절(25EMA 도달) / 2R 도달 / 보유기간 만료
사용법: python bnf_signal.py KR 또는 python bnf_signal.py US
"""

import json
import os
import sys
import time
import datetime as dt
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

DEFAULT_CFG = {
    "rules": {
        "ma_period": 25,
        "rsi_period": 14,
        "rsi_oversold": 30,
        "lookback_days": 5,
        "swing_low_lookback": 10,
        "max_hold_days": 15,
        "target_r_multiple": 2.0,
    },
    "thresholds": {
        "dev": {
            "large": -8.0,
            "volatile": -12.0,
        }
    },
    "KR": {
        "kospi_top_n": 50,
        "kosdaq_top_n": 30,
        "index_ticker": "^KS11",
        "extra": {},
    },
    "US": {
        "index_ticker": "^IXIC",
        "nasdaq100": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"],
        "large": [],
        "volatile": [],
    },
}

if CONFIG_PATH.exists():
    CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
else:
    CFG = DEFAULT_CFG

STATE_DIR = ROOT / "state"
DATA_DIR = ROOT / "docs" / "data"
STATE_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

R = {**DEFAULT_CFG["rules"], **CFG.get("rules", {})}
KST = dt.timezone(dt.timedelta(hours=9))


def load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[경고] JSON 로드 실패 ({path.name}): {e}")
        return default


def send_telegram(text: str):
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("[텔레그램 미설정] 토큰 또는 채팅 ID가 없습니다.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text[i : i + 3800] for i in range(0, len(text), 3800)] or [text]

    for part in chunks:
        try:
            res = requests.post(
                url,
                json={"chat_id": chat_id, "text": part, "disable_web_page_preview": True},
                timeout=15,
            )
            if not res.ok:
                print(f"[텔레그램 발송 실패] {res.status_code}: {res.text}")
        except Exception as e:
            print(f"[텔레그램 발송 에러] {e}")


def kr_universe():
    cache = STATE_DIR / "kr_universe.json"
    kr_cfg = CFG.get("KR", DEFAULT_CFG["KR"])
    if fdr is not None:
        try:
            out = {}
            for mkt, n, grp, sfx in (
                ("KOSPI", kr_cfg.get("kospi_top_n", 50), "large", ".KS"),
                ("KOSDAQ", kr_cfg.get("kosdaq_top_n", 30), "volatile", ".KQ"),
            ):
                df = fdr.StockListing(mkt)
                df = df[df["Code"].astype(str).str.fullmatch(r"\d{6}")]
                df = df.sort_values("Marcap", ascending=False).head(int(n))
                for _, r in df.iterrows():
                    out[str(r["Code"]) + sfx] = {"name": str(r["Name"]), "group": grp}
            for t, v in kr_cfg.get("extra", {}).items():
                out[t] = v
            if len(out) > 20:
                cache.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
                return out
        except Exception as e:
            print(f"[KR 유니버스 조회 실패, 캐시 사용] {e}")

    cached = load_json(cache, {})
    if cached:
        return cached
    return {
        "005930.KS": {"name": "삼성전자", "group": "large"},
        "000660.KS": {"name": "SK하이닉스", "group": "large"},
    }


def us_universe():
    u = CFG.get("US", DEFAULT_CFG["US"])
    out = {}
    for t in u.get("nasdaq100", []) + u.get("large", []):
        out[t] = {"name": t, "group": "large"}
    for t in u.get("volatile", []):
        out[t] = {"name": t, "group": "volatile"}
    if not out:
        out = {
            "AAPL": {"name": "AAPL", "group": "large"},
            "TSLA": {"name": "TSLA", "group": "volatile"},
        }
    return out


def fetch_ohlcv(ticker: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(set(df.columns)):
        return pd.DataFrame()
    df = df.dropna(subset=["Close", "Low", "High"]).copy()
    return df


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].astype(float)
    ma_period = int(R["ma_period"])
    rsi_period = int(R["rsi_period"])
    swing_lb = int(R["swing_low_lookback"])

    ema25 = close.ewm(span=ma_period, adjust=False).mean()
    dev = (close - ema25) / ema25 * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    exp12 = close.ewm(span=12, adjust=False).mean()
    exp26 = close.ewm(span=26, adjust=False).mean()
    macd = exp12 - exp26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    swing_low = df["Low"].astype(float).rolling(window=swing_lb, min_periods=1).min().shift(1)

    df["EMA25"] = ema25
    df["Dev"] = dev
    df["RSI"] = rsi
    df["MACD_Hist"] = hist
    df["SwingLow"] = swing_low
    return df


def get_market_regime(market: str) -> dict:
    mkt_cfg = CFG.get(market, DEFAULT_CFG[market])
    idx_ticker = mkt_cfg.get("index_ticker", "^KS11" if market == "KR" else "^IXIC")
    try:
        df = fetch_ohlcv(idx_ticker, period="1y")
        if len(df) >= 200:
            close = df["Close"].astype(float)
            sma200 = close.rolling(200).mean().iloc[-1]
            cur = float(close.iloc[-1])
            regime = "bull" if cur >= float(sma200) else "bear"
            return {
                "ticker": idx_ticker,
                "price": round(cur, 2),
                "sma200": round(float(sma200), 2),
                "regime": regime,
            }
    except Exception as e:
        print(f"[{market}] 지수 국면 조회 실패: {e}")
    return {"ticker": idx_ticker, "price": None, "sma200": None, "regime": "neutral"}


def resolve_dev_threshold(group: str, regime: str) -> float:
    raw = CFG.get("thresholds", {}).get("dev", DEFAULT_CFG["thresholds"]["dev"]).get(group, -10.0)
    if isinstance(raw, dict):
        return float(raw.get(regime, raw.get("default", -10.0)))
    return float(raw)


def evaluate_exits(positions: list, latest_map: dict, asof_s: str):
    active = []
    closed = []
    max_hold = int(R["max_hold_days"])
    target_r = float(R["target_r_multiple"])

    for pos in positions:
        ticker = pos["ticker"]
        snap = latest_map.get(ticker)
        if not snap:
            active.append(pos)
            continue

        cur_price = float(snap["price"])
        cur_low = float(snap["low"])
        cur_high = float(snap["high"])
        ema25_val = float(snap["ema25"])

        entry_price = float(pos["entry_price"])
        stop_price = float(pos["stop_price"])
        risk_per_share = max(entry_price - stop_price, 1e-6)
        target_2r = entry_price + risk_per_share * target_r

        hold_days = int(pos.get("hold_days", 0)) + 1
        pos["hold_days"] = hold_days
        pos["last_price"] = round(cur_price, 2)

        exit_reason = None
        exit_price = None

        if cur_low <= stop_price:
            exit_reason = "손절(직전 저점)"
            exit_price = stop_price
        elif cur_high >= target_2r:
            exit_reason = f"익절({target_r:g}R 도달)"
            exit_price = target_2r
        elif cur_high >= ema25_val:
            exit_reason = "익절(25EMA 도달)"
            exit_price = ema25_val
        elif hold_days >= max_hold:
            exit_reason = f"보유기간 만료({max_hold}일)"
            exit_price = cur_price

        if exit_reason:
            ret_pct = (exit_price - entry_price) / entry_price * 100.0
            closed.append({
                **pos,
                "exit_date": asof_s,
                "exit_price": round(float(exit_price), 2),
                "return_pct": round(float(ret_pct), 2),
                "exit_reason": exit_reason,
            })
        else:
            active.append(pos)

    return active, closed


def run(market: str):
    market = market.upper()
    print(f"[{market}] BNF Signal 분석 시작...")
    universe = kr_universe() if market == "KR" else us_universe()
    idx_info = get_market_regime(market)
    regime = idx_info["regime"]

    asof_s = dt.datetime.now(KST).strftime("%Y-%m-%d")
    pos_file = STATE_DIR / f"positions_{market}.json"
    hist_file = STATE_DIR / f"history_{market}.json"
    meta_file = STATE_DIR / f"meta_{market}.json"

    positions = load_json(pos_file, [])
    history = load_json(hist_file, [])
    meta = load_json(meta_file, {})

    lookback = int(R["lookback_days"])
    rsi_os = float(R["rsi_oversold"])
    target_r = float(R["target_r_multiple"])

    buys = []
    watch = []
    rows = []
    latest_map = {}

    for ticker, info in universe.items():
        try:
            df = fetch_ohlcv(ticker, period="1y")
            if df.empty or len(df) < 40:
                continue

            df = calc_indicators(df)
            latest = df.iloc[-1]
            prev = df.iloc[-2]

            group = info.get("group", "large")
            th_dev = resolve_dev_threshold(group, regime)

            price_val = float(latest["Close"])
            low_val = float(latest["Low"])
            high_val = float(latest["High"])
            ema25_val = float(latest["EMA25"])
            dev_val = float(latest["Dev"])
            rsi_val = float(latest["RSI"])
            hist_cur = float(latest["MACD_Hist"])
            hist_prev = float(prev["MACD_Hist"])
            swing_low_val = float(latest["SwingLow"]) if pd.notna(latest["SwingLow"]) else low_val * 0.95

            latest_map[ticker] = {
                "price": price_val,
                "low": low_val,
                "high": high_val,
                "ema25": ema25_val,
            }

            recent_slice = df.tail(lookback)
            cond_dev_recent = (recent_slice["Dev"] <= th_dev).any()
            cond_rsi_recent = (recent_slice["RSI"] <= rsi_os).any()
            min_dev_recent = float(recent_slice["Dev"].min())
            min_rsi_recent = float(recent_slice["RSI"].min())

            is_stage1 = dev_val <= th_dev
            is_stage2 = cond_dev_recent and cond_rsi_recent
            is_buy = is_stage2 and (hist_prev < 0 and hist_cur >= 0)

            stop_price = min(swing_low_val, price_val * 0.98)
            if stop_price >= price_val:
                stop_price = price_val * 0.95
            risk_per_share = max(price_val - stop_price, price_val * 0.01)
            target_2r = price_val + risk_per_share * target_r

            item = {
                "ticker": ticker,
                "name": info.get("name", ticker),
                "group": group,
                "price": round(price_val, 2),
                "dev": round(dev_val, 2),
                "min_dev": round(min_dev_recent, 2),
                "th_dev": round(th_dev, 2),
                "rsi": round(rsi_val, 1),
                "min_rsi": round(min_rsi_recent, 1),
                "macd_hist_prev": round(hist_prev, 4),
                "macd_hist_cur": round(hist_cur, 4),
                "stop_price": round(stop_price, 2),
                "target_ema25": round(ema25_val, 2),
                "target_2r": round(target_2r, 2),
                "stage": 2 if is_stage2 else (1 if is_stage1 else 0),
            }
            rows.append(item)

            if is_buy:
                buys.append(item)
            elif is_stage1 or is_stage2:
                watch.append(item)

            time.sleep(0.15)
        except Exception as e:
            print(f"[에러] {ticker} 분석 실패: {e}")

    positions, closed_today = evaluate_exits(positions, latest_map, asof_s)

    existing_tickers = {p["ticker"] for p in positions}
    for b in buys:
        if b["ticker"] not in existing_tickers:
            positions.append({
                "ticker": b["ticker"],
                "name": b["name"],
                "entry_date": asof_s,
                "entry_price": b["price"],
                "last_price": b["price"],
                "stop_price": b["stop_price"],
                "target_ema25": b["target_ema25"],
                "target_2r": b["target_2r"],
                "hold_days": 0,
            })
            existing_tickers.add(b["ticker"])

    if closed_today:
        history = closed_today + history

    rows.sort(key=lambda r: r["dev"])
    out_payload = {
        "market": market,
        "asof": asof_s,
        "regime": regime,
        "index": idx_info,
        "updated": dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "buys": buys,
        "watch": watch,
        "closed_today": closed_today,
        "positions": positions,
        "history": history[:100],
        "candidates": [r for r in rows if r["stage"] >= 1 or r["dev"] <= -10][:80],
        "count": len(rows),
    }

    (DATA_DIR / f"{market.lower()}.json").write_text(
        json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pos_file.write_text(json.dumps(positions, ensure_ascii=False, indent=2), encoding="utf-8")
    hist_file.write_text(json.dumps(history[:300], ensure_ascii=False, indent=2), encoding="utf-8")

    meta[market] = {
        "last_asof": asof_s,
        "updated": out_payload["updated"],
        "buys": len(buys),
        "watch": len(watch),
        "closed": len(closed_today),
        "positions": len(positions),
    }
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"📊 BNF 신호 리포트 ({market}) · {asof_s} | 국면: {regime}"]

    if buys:
        lines.append("\n🟢 [매수 신호]")
        for b in buys:
            lines.append(
                f"- {b['name']} ({b['ticker']}) 종가 {b['price']} | "
                f"이격 {b['dev']}% (기준 {b['th_dev']}%) | RSI {b['rsi']} | "
                f"MACD {b['macd_hist_prev']}→{b['macd_hist_cur']} | "
                f"손절 {b['stop_price']} / 25EMA {b['target_ema25']} / 2R {b['target_2r']}"
            )
    else:
        lines.append("\n💤 오늘 신규 매수 신호 없음")

    if closed_today:
        lines.append("\n🔔 [청산 발생]")
        for c in closed_today:
            lines.append(
                f"- {c['name']} ({c['ticker']}) {c['exit_reason']} | "
                f"청산가 {c['exit_price']} ({c['return_pct']:+.2f}%)"
            )

    if watch:
        lines.append("\n👀 [관찰/대기 종목]")
        for w in watch[:10]:
            st_label = "대기(이격+RSI)" if w["stage"] == 2 else "관찰(이격)"
            lines.append(
                f"- [{st_label}] {w['name']} ({w['ticker']}) | "
                f"이격 {w['dev']}% (기준 {w['th_dev']}%) | RSI {w['rsi']}"
            )

    lines.append(f"\n📌 현재 추적 포지션: {len(positions)}건")
    send_telegram("\n".join(lines))

    print(
        f"[{market}] 완료 asof={asof_s} 매수={len(buys)} "
        f"대기={len(watch)} 청산={len(closed_today)} 추적={len(positions)}"
    )


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["KR", "US"]
    for m in targets:
        run(m)
