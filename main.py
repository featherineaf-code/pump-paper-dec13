"""Dec13 Relay Guard (tightened after a local replay pass): a capital-preservation paper bot for pump.fun replay.

Idea in one line: most fresh coins bleed fees, so this bot waits for a coin
that has already attracted broad, repeated buying, risks only a small slice
of the 10 SOL paper stack on it, and leaves quickly when the move stalls or
reverses. It never chases a vertical candle and never averages down.

Deterministic, standard library only, no network and no keys: the harness
feeds batches on stdin through the vendored make.fun shim and every decision
below is a pure function of those batches.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = 1_000_000_000

# --- risk budget -----------------------------------------------------------
# Small stakes: even a string of full stops costs a fraction of the stack,
# while 0.05-0.18 SOL is still far above the 0.01 SOL round-trip guardrail.
BASE_STAKE = 60_000_000          # 0.06 SOL
MAX_STAKE = 180_000_000          # 0.18 SOL
MIN_STAKE = 30_000_000           # 0.03 SOL; below this fees eat the trade
MAX_SLIPPAGE_BPS = 300           # 3%: refuse fills that moved far from signal
SELL_SLIPPAGE_BPS = 500          # exits matter more than the last percent

# --- entry filters ---------------------------------------------------------
MIN_REAL_RESERVE = 15 * SOL       # some real SOL already in the curve
MAX_REAL_RESERVE = 85 * SOL      # late curves have less room before complete
MIN_TRADES = 60                  # repeated interest, not one wallet's splash
MIN_BUYERS = 25                   # distinct recent buyers
MIN_BUY_SHARE = 0.72             # share of recent volume that is buying
MIN_NET_INFLOW = 3_500_000_000   # 3.5 SOL net recent inflow
MIN_RISE = 1.12                  # price at least +12% from first sighting
MAX_RISE = 3.2                   # ...but not already parabolic
MAX_SINGLE_TRADE_SHARE = 0.45    # one whale must not be the whole signal
RECENT_SLOTS = 1_250             # ~8 minutes of flow at 0.4s slots
COOLDOWN_SLOTS = 3_000           # no re-entry into a coin we just left

# --- exit rules ------------------------------------------------------------
STOP_LOSS = 0.95                 # sell if marked value falls to 95% of cost
TAKE_PROFIT = 1.25               # bank a +25% move outright
TRAIL_ARM = 1.12                 # once +12%, protect the peak ...
TRAIL_DROP = 0.90                # ... and exit on a 10% fall from that peak
MAX_HOLD_SLOTS = 6_000           # ~40 minutes: stale positions free the slot
STALE_GAIN = 1.08                # time exit only if not clearly working


class Coin:
    """Rolling flow statistics for one mint."""

    __slots__ = ("first_price", "first_slot", "trades", "flow", "last_slot")

    def __init__(self, price, slot):
        self.first_price = price
        self.first_slot = slot
        self.trades = 0
        self.flow = deque()      # (slot, is_buy, lamports, user)
        self.last_slot = slot


coins = {}          # mint -> Coin
held_since = {}     # mint -> slot we first saw the position
peak_value = {}     # mint -> best marked value / cost ratio seen
cooldown = {}       # mint -> slot before which we will not re-enter
entered = set()     # mints ever bought (for breadth toward the guardrail)


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def observe(state, batch):
    """Fold this batch's events into the per-coin flow windows."""
    touched = []
    for e in batch["events"]:
        mint = e["mint"]
        curve = state.curves.get(mint)
        price = price_of(curve)
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(price, e["slot"])
        elif coin.first_price <= 0 and price > 0:
            coin.first_price = price
        coin.last_slot = e["slot"]
        if e["event"] == "TradeEvent":
            coin.trades += 1
            amount = int(e.get("sol_amount") or e.get("quote_amount") or 0)
            coin.flow.append((e["slot"], bool(e.get("is_buy")), amount, e.get("user", "")))
            touched.append(mint)
        # Prune flow outside the recent window.
        cutoff = e["slot"] - RECENT_SLOTS
        while coin.flow and coin.flow[0][0] < cutoff:
            coin.flow.popleft()
    return touched


def flow_stats(coin):
    buy_vol = sell_vol = biggest = 0
    buyers = set()
    for _slot, is_buy, amount, user in coin.flow:
        if is_buy:
            buy_vol += amount
            buyers.add(user)
        else:
            sell_vol += amount
        if amount > biggest:
            biggest = amount
    total = buy_vol + sell_vol
    return buy_vol, sell_vol, total, biggest, len(buyers)


def entry_score(state, mint):
    """Return a stake in lamports if the coin passes every filter, else 0."""
    curve = state.curves.get(mint)
    coin = coins.get(mint)
    if curve is None or coin is None or curve.complete:
        return 0
    if mint in entered or state.slot < cooldown.get(mint, 0):
        return 0
    if not (MIN_REAL_RESERVE <= curve.real_quote_reserves <= MAX_REAL_RESERVE):
        return 0
    if coin.trades < MIN_TRADES or coin.first_price <= 0:
        return 0
    rise = price_of(curve) / coin.first_price
    if not (MIN_RISE <= rise <= MAX_RISE):
        return 0
    buy_vol, sell_vol, total, biggest, buyers = flow_stats(coin)
    if total <= 0 or buyers < MIN_BUYERS:
        return 0
    if buy_vol / total < MIN_BUY_SHARE:
        return 0
    if buy_vol - sell_vol < MIN_NET_INFLOW:
        return 0
    if biggest / total > MAX_SINGLE_TRADE_SHARE:
        return 0
    # Size up only modestly with signal strength; preservation first.
    strength = (buy_vol / total - MIN_BUY_SHARE) + min(buyers, 30) / 100.0
    stake = int(BASE_STAKE * (1.0 + min(strength, 1.0)))
    cap = state.max_buy_lamports(mint)
    stake = min(stake, MAX_STAKE, cap)
    return stake if stake >= MIN_STAKE else 0


def exit_orders(state, budget):
    """Sell positions whose stop, target, trail or time rule has fired."""
    orders = []
    for mint in sorted(state.positions):
        if len(orders) >= budget:
            break
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        if any(p.order["side"] == "sell" and p.order["mint"] == mint
               for p in state.pending.values()):
            continue
        marked = holding.token_amount * price_of(curve)
        ratio = marked / holding.cost_lamports
        peak_value[mint] = max(peak_value.get(mint, ratio), ratio)
        held = state.slot - held_since.get(mint, state.slot)
        fire = (
            ratio <= STOP_LOSS
            or ratio >= TAKE_PROFIT
            or (peak_value[mint] >= TRAIL_ARM and ratio <= peak_value[mint] * TRAIL_DROP)
            or (held >= MAX_HOLD_SLOTS and ratio < STALE_GAIN)
        )
        if fire:
            orders.append({
                "side": "sell",
                "mint": mint,
                "token_amount": holding.token_amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
            cooldown[mint] = state.slot + COOLDOWN_SLOTS
    return orders


def on_batch(state, batch):
    touched = observe(state, batch)
    caps = state.hello["caps"]
    budget = caps["max_orders_per_batch"]

    for mint in state.positions:
        held_since.setdefault(mint, state.slot)
    for mint in list(held_since):
        if mint not in state.positions:
            held_since.pop(mint, None)
            peak_value.pop(mint, None)

    orders = exit_orders(state, budget)

    # Entries: strongest qualifying coins first, deterministic tie-break.
    slots = caps["max_open_positions"] - state.committed_position_count()
    free = state.free_cash_lamports()
    tx = state.tx_fee_lamports()
    candidates = []
    for mint in dict.fromkeys(touched):
        if mint in state.positions:
            continue
        stake = entry_score(state, mint)
        if stake:
            candidates.append((stake, mint))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    for stake, mint in candidates:
        if len(orders) >= budget or slots <= 0:
            break
        if free < stake + tx:
            continue
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": stake,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        })
        entered.add(mint)
        free -= stake + tx
        slots -= 1
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
