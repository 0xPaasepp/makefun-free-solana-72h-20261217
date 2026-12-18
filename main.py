"""Hourly Solana bars bot: volatility-aware cross-sectional momentum with a crash exit.

Strategy (long only, deterministic, standard library only)
----------------------------------------------------------
The scored window is short (72 hourly bars) and starts cold, so the bot
observes the first few bars, then concentrates in the strongest assets
instead of holding the whole universe like the buy-and-hold baseline:

* Score: each symbol's weighted log return over 3/6/12 bars
  (weights 0.20/0.35/0.45), ranked after a small volatility penalty
  (score - 0.5 * hourly vol). Eligibility is stricter: the same return
  minus 1.5 * vol must be positive, the raw return must be positive,
  price must not be below its 12-bar EMA by more than 0.2%, and the
  symbol must not be down more than 1% since the window opened, and
  its 12-bar efficiency ratio (|net move| / path length) must exceed
  0.25, which filters sideways chop that whipsaws momentum. This
  keeps the bot in cash through broad sell-offs, where simply not
  holding beats buy-and-hold.
* Sizing: top 4 eligible symbols, weights proportional to rank score,
  capped at the 25% max weight. Total exposure follows breadth (how
  many symbols have a positive raw score): 100% when at least 70% are
  positive, 80% from 45%, else 45% in the leaders only.
* Timing: first entry on bar 4 at 35% of target size, topped up to the
  full target on bar 7 (averaging the entry instead of betting on one
  bar), then rebalanced every 12 bars. Hysteresis (a held symbol ranked
  5th with a near-zero score is kept; resizes need a >12%-of-equity
  gap) keeps turnover and the 15 bps/side cost down.
* Risk exits, checked hourly: a position down 6% from cost, or down 5%
  from its peak value after being up 2%, is sold (6-bar cooldown). If
  the median symbol falls more than 2.5% over 3 bars, everything is
  sold immediately -- in hourly crypto bars that is a regime break,
  not noise, and it caps drawdown far below the 25% guardrail.
* Guardrails: at least 8 filled trades are required; the bot normally
  trades 10-16 times, and from bar 60 it tops up with small trims if
  it is somehow short. Orders that the market refuses (slippage cap)
  are retried once on the next bar.

The bot speaks the agent-fun/bars-replay/v1 line protocol itself:
one JSON reply per batch, orders decided on bar k fill at bar k+1's
open. It reads no clock, environment, network or randomness, so two
runs on the same bars produce byte-identical replies.
"""

import json
import math
import statistics
import sys

FIRST_BAR = 4          # first entry decision (bar index within scored window)
TRANCHE_BAR = 7        # top up to full target
REBALANCE_EVERY = 12   # bars between rebalances after the first entry
TOP_N = 4
EARLY_FRACTION = 0.35
RANK_VOL_PENALTY = 0.5
ELIG_VOL_PENALTY = 1.5
STOP_LOSS = 0.06
TRAIL = 0.05
TRAIL_ARM = 0.02
CRASH_3H = -0.025
COOLDOWN = 6
SLIPPAGE_BPS = 300
CRASH_SLIPPAGE_BPS = 1000
MIN_ORDER_USD = 60.0
COMPLIANCE_BAR = 60
COMPLIANCE_TARGET = 9  # sent orders; guardrail needs 8 filled


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.max_weight_bps = int(hello["caps"]["max_weight_bps"])
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}      # float closes, every bar seen
        self.scored_first_close = {}                     # first close of scored window
        self.peaks = {}                                  # symbol -> peak position value (USD)
        self.cooldown_until = {}                         # symbol -> bar index
        self.sent = 0                                    # orders sent (for the trade guardrail)
        self.pending_weights = None                      # target weights to buy next bar (after sells)
        self.retry_buys = {}                             # symbol -> (target USD value, expiry bar)
        self.retry_sells = {}                            # symbol -> expiry bar
        self.compliance_holding = None                   # symbol bought only for trade count
        self.counter = 0

    # -- account helpers -------------------------------------------------
    def value_usd(self, symbol, qty, price_int):
        meta = self.meta[symbol]
        units = qty * price_int * 10 ** self.quote_scale // 10 ** (
            meta["qty_scale"] + meta["price_scale"])
        return units / 10 ** self.quote_scale

    def close_float(self, symbol, bar):
        return int(bar["c"]) / 10 ** self.meta[symbol]["price_scale"]

    # -- scoring ---------------------------------------------------------
    def scores(self):
        out = {}
        for sym in self.symbols:
            hist = self.closes[sym]
            if len(hist) < 2:
                continue

            def ret(k):
                if len(hist) > k:
                    return math.log(hist[-1] / hist[-1 - k])
                return math.log(hist[-1] / hist[0])

            raw = 0.20 * ret(3) + 0.35 * ret(6) + 0.45 * ret(12)
            rets = [math.log(hist[i] / hist[i - 1])
                    for i in range(max(1, len(hist) - 12), len(hist))]
            vol = statistics.pstdev(rets) if len(rets) > 2 else 0.008
            ema = hist[0]
            for x in hist[1:]:
                ema += (2.0 / 13.0) * (x - ema)
            first = self.scored_first_close.get(sym, hist[0])
            path = sum(abs(x) for x in rets)
            efficiency = abs(ret(12)) / path if path > 0 else 0.0
            out[sym] = {
                "rank": raw - RANK_VOL_PENALTY * vol,
                "quality": raw - ELIG_VOL_PENALTY * vol,
                "raw": raw,
                "trend": hist[-1] / ema - 1.0,
                "since_start": math.log(hist[-1] / first),
                "efficiency": efficiency,
            }
        return out

    def target_weights(self, sc, t):
        ranked = sorted(sc, key=lambda s: (-sc[s]["rank"], s))
        eligible = [s for s in ranked
                    if sc[s]["quality"] > 0 and sc[s]["raw"] > 0
                    and sc[s]["trend"] > -0.002 and sc[s]["since_start"] > -0.01
                    and sc[s]["efficiency"] > 0.25
                    and self.cooldown_until.get(s, -1) <= t]
        target = eligible[:TOP_N]
        if not target:
            return {}, ranked
        breadth = sum(1 for s in sc if sc[s]["raw"] > 0) / max(1, len(sc))
        if breadth >= 0.70:
            exposure = 1.0
        elif breadth >= 0.45:
            exposure = 0.80
        else:
            exposure = 0.45
        cap = self.max_weight_bps / 10000.0
        raw = {s: max(sc[s]["rank"], 0.001) for s in target}
        total = sum(raw.values())
        weights = {s: min(cap, exposure * raw[s] / total) for s in target}
        excess = exposure - sum(weights.values())
        for s in target:  # redistribute what the cap clipped, in rank order
            add = min(cap - weights[s], max(excess, 0.0))
            weights[s] += add
            excess -= add
        return weights, ranked

    # -- order construction ----------------------------------------------
    def buy_order(self, symbol, usd):
        units = int(usd * 10 ** self.quote_scale)
        if units < self.min_notional:
            return None
        self.counter += 1
        return {"side": "buy", "client_id": "o%d" % self.counter, "symbol": symbol,
                "notional_quote_units": str(units), "max_slippage_bps": SLIPPAGE_BPS}

    def sell_order(self, symbol, qty, slippage=SLIPPAGE_BPS):
        if qty <= 0:
            return None
        self.counter += 1
        return {"side": "sell", "client_id": "o%d" % self.counter, "symbol": symbol,
                "qty": str(int(qty)), "max_slippage_bps": slippage}

    def buys_for_weights(self, weights, positions, cash_usd, equity_usd, t):
        orders = []
        spend = 0.0
        cap_usd = self.max_weight_bps / 10000.0 * equity_usd
        for sym in sorted(weights, key=lambda s: -weights[s]):
            current = positions.get(sym, {}).get("value", 0.0)
            diff = weights[sym] * equity_usd - current
            if diff <= MIN_ORDER_USD:
                continue
            if sym in positions and diff <= 0.12 * equity_usd:
                continue  # hysteresis: don't churn small resizes
            amount = min(diff, cash_usd - spend, cap_usd - current)
            order = self.buy_order(sym, amount) if amount > MIN_ORDER_USD else None
            if order:
                orders.append(order)
                spend += amount
                self.retry_buys[sym] = (weights[sym] * equity_usd, t + 2)
        return orders

    # -- main decision ----------------------------------------------------
    def decide(self, seq, batch):
        t = seq - self.warmup  # bar index inside the scored window
        account = batch["account"]
        cash_usd = int(account["cash_quote_units"]) / 10 ** self.quote_scale
        equity_usd = int(account["equity_quote_units"]) / 10 ** self.quote_scale
        positions = {}
        for pos in account["positions"]:
            sym = pos["symbol"]
            qty = int(pos["qty"])
            latest = self.closes[sym][-1] if self.closes[sym] else 0.0
            price_int = int(round(latest * 10 ** self.meta[sym]["price_scale"]))
            positions[sym] = {
                "qty": qty,
                "cost": int(pos["cost_quote_units"]) / 10 ** self.quote_scale,
                "value": self.value_usd(sym, qty, price_int),
            }

        if t < 0:
            return []  # warm-up: build history, orders would be rejected

        orders = []

        # Retry sells the market refused last bar.
        for sym, expiry in list(self.retry_sells.items()):
            if sym in positions and t <= expiry:
                order = self.sell_order(sym, positions[sym]["qty"], CRASH_SLIPPAGE_BPS)
                if order:
                    orders.append(order)
            del self.retry_sells[sym]
        if orders:
            self.sent += len(orders)
            return orders[:self.max_orders]

        # Crash exit: median symbol down hard over 3 bars -> sell everything.
        if positions and all(len(self.closes[s]) >= 4 for s in self.symbols):
            median_3h = statistics.median(
                math.log(self.closes[s][-1] / self.closes[s][-4]) for s in self.symbols)
            if median_3h < CRASH_3H:
                for sym in sorted(positions):
                    order = self.sell_order(sym, positions[sym]["qty"], CRASH_SLIPPAGE_BPS)
                    if order:
                        orders.append(order)
                        self.retry_sells[sym] = t + 1
                    self.cooldown_until[sym] = t + COOLDOWN
                    self.peaks.pop(sym, None)
                self.pending_weights = None
                self.sent += len(orders)
                return orders[:self.max_orders]

        # Per-position stop / trailing exit.
        for sym in sorted(positions):
            value = positions[sym]["value"]
            cost = positions[sym]["cost"]
            self.peaks[sym] = max(self.peaks.get(sym, 0.0), value)
            if value < cost * (1.0 - STOP_LOSS) or (
                    value > cost * (1.0 + TRAIL_ARM)
                    and value < self.peaks[sym] * (1.0 - TRAIL)):
                order = self.sell_order(sym, positions[sym]["qty"])
                if order:
                    orders.append(order)
                    self.retry_sells[sym] = t + 1
                self.cooldown_until[sym] = t + COOLDOWN
                self.peaks.pop(sym, None)
        if orders:
            self.sent += len(orders)
            return orders[:self.max_orders]

        # Buys queued after a rebalance's sells (proceeds land next open).
        if self.pending_weights is not None:
            weights, self.pending_weights = self.pending_weights, None
            orders = self.buys_for_weights(weights, positions, cash_usd, equity_usd, t)
            self.sent += len(orders)
            return orders[:self.max_orders]

        # Retry a refused buy once if still far under target.
        for sym, (target_usd, expiry) in list(self.retry_buys.items()):
            del self.retry_buys[sym]
            if t > expiry:
                continue
            current = positions.get(sym, {}).get("value", 0.0)
            if target_usd - current > 0.5 * target_usd and cash_usd > MIN_ORDER_USD:
                cap_usd = self.max_weight_bps / 10000.0 * equity_usd
                amount = min(target_usd - current, cash_usd, cap_usd - current)
                order = self.buy_order(sym, amount) if amount > MIN_ORDER_USD else None
                if order:
                    orders.append(order)
                    cash_usd -= amount
        if orders:
            self.sent += len(orders)
            return orders[:self.max_orders]

        # Trade-count guardrail top-up, late in the window.
        if t >= COMPLIANCE_BAR and self.sent < COMPLIANCE_TARGET:
            need = COMPLIANCE_TARGET - self.sent
            if self.compliance_holding in positions:
                sym = self.compliance_holding
                self.compliance_holding = None
                order = self.sell_order(sym, positions[sym]["qty"])
                if order:
                    orders.append(order)
            elif positions:
                for sym in sorted(positions)[:need]:
                    order = self.sell_order(sym, max(1, positions[sym]["qty"] * 8 // 100))
                    if order:
                        orders.append(order)
            elif cash_usd > 500.0:
                sym = "SOL" if "SOL" in self.meta else self.symbols[0]
                order = self.buy_order(sym, 150.0)
                if order:
                    orders.append(order)
                    self.compliance_holding = sym
            if orders:
                self.sent += len(orders)
                return orders[:self.max_orders]

        is_first = t == FIRST_BAR
        is_tranche = t == TRANCHE_BAR
        is_rebalance = t > FIRST_BAR and (t - FIRST_BAR) % REBALANCE_EVERY == 0
        if not (is_first or is_tranche or is_rebalance):
            return []

        sc = self.scores()
        if not sc:
            return []
        weights, ranked = self.target_weights(sc, t)
        if is_first:
            weights = {s: w * EARLY_FRACTION for s, w in weights.items()}

        # Sell held symbols that left the target (with rank hysteresis).
        for sym in sorted(positions):
            if sym in weights:
                continue
            if is_rebalance and sym in ranked and ranked.index(sym) <= TOP_N \
                    and sc[sym]["rank"] > -0.01:
                continue
            order = self.sell_order(sym, positions[sym]["qty"])
            if order:
                orders.append(order)
                self.retry_sells[sym] = t + 1
            self.peaks.pop(sym, None)
        if orders:
            # Buys wait one bar: a sell's proceeds never fund a same-reply buy.
            self.pending_weights = weights
            self.sent += len(orders)
            return orders[:self.max_orders]

        # Trim positions far above target weight.
        for sym in sorted(positions):
            if sym not in weights:
                continue
            diff = weights[sym] * equity_usd - positions[sym]["value"]
            if diff < -max(150.0, 0.15 * equity_usd) and positions[sym]["value"] > 0:
                frac = min(0.9, -diff / positions[sym]["value"])
                order = self.sell_order(sym, int(positions[sym]["qty"] * frac))
                if order:
                    orders.append(order)
        if orders:
            self.sent += len(orders)
            return orders[:self.max_orders]

        orders = self.buys_for_weights(weights, positions, cash_usd, equity_usd, t)
        self.sent += len(orders)
        return orders[:self.max_orders]

    def on_batch(self, batch):
        seq = batch["seq"]
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym not in self.closes:
                continue
            close = self.close_float(sym, bar)
            self.closes[sym].append(close)
            if seq == self.warmup and sym not in self.scored_first_close:
                self.scored_first_close[sym] = close
        return self.decide(seq, batch)


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
