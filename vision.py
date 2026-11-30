from decimal import Decimal, ROUND_HALF_UP
import requests
import streamlit as st

# ==========================================
# 1. INSTRUMENT SPECIFICATIONS & BINANCE MAPPING
# ==========================================
INSTRUMENT_SPECS = {
    "BTC/USDT": {"binance_symbol": "BTCUSDT",  "pip_size": Decimal("1.00"),   "tick_decimals": 2, "contract_size": Decimal("1"),      "max_safe_lev": 100, "fallback_bid": 95000.00, "fallback_ask": 95005.00},
    "ETH/USDT": {"binance_symbol": "ETHUSDT",  "pip_size": Decimal("0.01"),   "tick_decimals": 2, "contract_size": Decimal("1"),      "max_safe_lev": 100, "fallback_bid": 3200.00,  "fallback_ask": 3200.50},
    "SOL/USDT": {"binance_symbol": "SOLUSDT",  "pip_size": Decimal("0.01"),   "tick_decimals": 2, "contract_size": Decimal("1"),      "max_safe_lev": 50,  "fallback_bid": 185.00,   "fallback_ask": 185.05},
    "EUR/USDT": {"binance_symbol": "EURUSDT",  "pip_size": Decimal("0.0001"), "tick_decimals": 4, "contract_size": Decimal("100000"), "max_safe_lev": 500, "fallback_bid": 1.0850,   "fallback_ask": 1.0852},
    "GBP/USDT": {"binance_symbol": "GBPUSDT",  "pip_size": Decimal("0.0001"), "tick_decimals": 4, "contract_size": Decimal("100000"), "max_safe_lev": 500, "fallback_bid": 1.2700,   "fallback_ask": 1.2703},
    "EUR/USD":  {"binance_symbol": "EURUSDT",  "pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "max_safe_lev": 500, "fallback_bid": 1.08500,  "fallback_ask": 1.08502},
    "GBP/USD":  {"binance_symbol": "GBPUSDT",  "pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "max_safe_lev": 500, "fallback_bid": 1.27000,  "fallback_ask": 1.27003},
    "USD/JPY":  {"binance_symbol": None,       "pip_size": Decimal("0.01"),   "tick_decimals": 3, "contract_size": Decimal("100000"), "max_safe_lev": 500, "fallback_bid": 150.250,  "fallback_ask": 150.254},
    "USD/GHS":  {"binance_symbol": None,       "pip_size": Decimal("0.0001"), "tick_decimals": 4, "contract_size": Decimal("100000"), "max_safe_lev": 200, "fallback_bid": 12.5500,  "fallback_ask": 12.5650},
}

# ==========================================
# 2. LIVE MARKET DATA FETCHERS (BINANCE + FX)
# ==========================================
@st.cache_data(ttl=5)
def fetch_live_fx_rates_usd() -> dict:
    try:
        resp = requests.get("https://open.er-api.com/v6/latest/USD", timeout=4)
        data = resp.json()
        if data.get("result") == "success":
            rates = data["rates"]
            rates["USDT"] = 1.0
            return rates
    except Exception:
        pass
    return {"USD": 1.0, "USDT": 1.0, "GHS": 12.55, "EUR": 0.92, "GBP": 0.79, "JPY": 150.25}

def fetch_binance_book_ticker(symbol: str):
    if not symbol:
        return None
    try:
        url = f"https://api.binance.com/api/v3/ticker/bookTicker?symbol={symbol}"
        resp = requests.get(url, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            return float(data["bidPrice"]), float(data["askPrice"])
    except Exception:
        pass
    return None

def convert_to_account_ccy(amount: Decimal, from_ccy: str, to_ccy: str, usd_rates: dict) -> Decimal:
    if from_ccy == to_ccy or (from_ccy in ("USD", "USDT") and to_ccy in ("USD", "USDT")):
        return amount
    rate_from_usd = Decimal("1") / Decimal(str(usd_rates.get(from_ccy, 1.0)))
    rate_to_usd = Decimal(str(usd_rates.get(to_ccy, 1.0)))
    return amount * rate_from_usd * rate_to_usd

# ==========================================
# 3. AUTO-LEVERAGE & TARGET MARGIN OPTIMIZER
# ==========================================
def optimize_leverage_and_quote(
    pair: str,
    client_side: str,
    collateral_account: Decimal,
    target_desk_profit: Decimal,
    commission_account: Decimal,
    base_markup_pips: Decimal,
    mkt_bid: Decimal,
    mkt_ask: Decimal,
    account_ccy: str,
    usd_rates: dict,
) -> tuple[Decimal, Decimal, Decimal, str]:
    """
    Calculates the exact Leverage and Client Quoted Price needed to guarantee
    the target desk profit while protecting the client from instant liquidation.
    """
    spec = INSTRUMENT_SPECS[pair]
    pip_size = spec["pip_size"]
    max_lev = Decimal(str(spec["max_safe_lev"]))
    base_ccy, quote_ccy = pair.split("/")
    benchmark_price = mkt_ask if client_side == "BUY" else mkt_bid

    # Net profit required from spread markup alone
    needed_markup_profit = max(Decimal("0"), target_desk_profit - commission_account)

    # Calculate value of 1 pip per 1 unit of account currency notional
    # For XXX/USD -> pip_size / price ; For USD/XXX -> pip_size / price
    pip_yield_per_notional = pip_size / benchmark_price

    # 1. Compute ideal notional exposure needed at base_markup_pips
    if needed_markup_profit > 0 and base_markup_pips > 0:
        ideal_notional = needed_markup_profit / (base_markup_pips * pip_yield_per_notional)
    else:
        ideal_notional = collateral_account * Decimal("10")

    # 2. Compute required leverage = Ideal Notional / Client Collateral
    raw_leverage = (ideal_notional / collateral_account) if collateral_account > 0 else Decimal("1")
    applied_leverage = max(Decimal("1"), min(max_lev, raw_leverage.quantize(Decimal("1"), rounding=ROUND_HALF_UP)))

    # 3. Actual Notional Exposure with capped safe leverage
    actual_notional_account = collateral_account * applied_leverage

    # 4. If leverage hit the safety cap and profit is still below target, dynamically adjust spread pips
    if needed_markup_profit > 0 and actual_notional_account > 0:
        required_pips = needed_markup_profit / (actual_notional_account * pip_yield_per_notional)
        final_markup_pips = max(base_markup_pips, required_pips)
    else:
        final_markup_pips = base_markup_pips

    # 5. Safety Guard: Cap markup cost at 25% of client's collateral to avoid instant stop-out
    max_safe_markup_account = collateral_account * Decimal("0.25")
    projected_markup_account = actual_notional_account * final_markup_pips * pip_yield_per_notional
    status_msg = "Optimal: Target profit achieved within safe leverage bounds."

    if projected_markup_account > max_safe_markup_account and actual_notional_account > 0:
        final_markup_pips = max_safe_markup_account / (actual_notional_account * pip_yield_per_notional)
        status_msg = "Risk Guard Triggered: Markup capped at 25% of client margin to prevent instant liquidation."
    elif raw_leverage > max_lev:
        status_msg = f"Leverage capped at 1:{max_lev} (Max Safe Limit); spread widened dynamically to hit profit target."

    # 6. Compute exact Client Execution Price
    price_adjustment = final_markup_pips * pip_size
    if client_side == "BUY":
        quoted_price = benchmark_price + price_adjustment
    else:
        quoted_price = benchmark_price - price_adjustment

    return applied_leverage, quoted_price, final_markup_pips, status_msg

# ==========================================
# 4. CORE PRECISION PRICING ENGINE
# ==========================================
def compute_precise_fx(
    pair: str,
    client_side: str,
    base_units: Decimal,
    mkt_bid: Decimal,
    mkt_ask: Decimal,
    client_exec_price: Decimal,
    client_exit_price: Decimal,
    leverage: Decimal,
    commission_account: Decimal,
    account_ccy: str,
    usd_rates: dict,
) -> dict:
    spec = INSTRUMENT_SPECS[pair]
    pip_size = spec["pip_size"]
    base_ccy, quote_ccy = pair.split("/")

    if client_side == "BUY":
        benchmark_mkt_price = mkt_ask
        dealer_spread_diff = client_exec_price - benchmark_mkt_price
        client_trade_diff = client_exit_price - client_exec_price
    else:
        benchmark_mkt_price = mkt_bid
        dealer_spread_diff = benchmark_mkt_price - client_exec_price
        client_trade_diff = client_exec_price - client_exit_price

    dealer_pips = dealer_spread_diff / pip_size
    client_pips = client_trade_diff / pip_size
    raw_mkt_spread_pips = (mkt_ask - mkt_bid) / pip_size

    pip_value_quote = base_units * pip_size

    if quote_ccy == account_ccy or (quote_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        conv_rate_exec = Decimal("1")
        conv_rate_exit = Decimal("1")
        notional_account = base_units * client_exec_price
    elif base_ccy == account_ccy or (base_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        conv_rate_exec = Decimal("1") / client_exec_price
        conv_rate_exit = Decimal("1") / client_exit_price
        notional_account = base_units
    else:
        rate_quote_to_usd = Decimal("1") / Decimal(str(usd_rates.get(quote_ccy, 1.0)))
        rate_usd_to_acc = Decimal(str(usd_rates.get(account_ccy, 1.0)))
        conv_rate_exec = rate_quote_to_usd * rate_usd_to_acc
        conv_rate_exit = conv_rate_exec
        notional_account = base_units * client_exec_price * conv_rate_exec

    pip_val_account_exec = pip_value_quote * conv_rate_exec
    pip_val_account_exit = pip_value_quote * conv_rate_exit

    dealer_markup_pnl = (dealer_pips * pip_val_account_exec) + commission_account
    client_gross_pnl = client_pips * pip_val_account_exit
    client_net_pnl = client_gross_pnl - commission_account

    required_margin = notional_account / leverage if leverage > 0 else notional_account
    margin_impact_pct = (dealer_markup_pnl / required_margin * Decimal("100")) if required_margin > 0 else Decimal("0")
    client_roi_on_margin = (client_net_pnl / required_margin * Decimal("100")) if required_margin > 0 else Decimal("0")
    dealer_bps = (dealer_markup_pnl / notional_account * Decimal("10000")) if notional_account > 0 else Decimal("0")

    return {
        "base_units": base_units,
        "benchmark_mkt_price": benchmark_mkt_price,
        "raw_mkt_spread_pips": raw_mkt_spread_pips,
        "dealer_pips": dealer_pips,
        "client_pips": client_pips,
        "pip_val_account_exit": pip_val_account_exit,
        "dealer_markup_pnl": dealer_markup_pnl,
        "client_gross_pnl": client_gross_pnl,
        "client_net_pnl": client_net_pnl,
        "notional_account": notional_account,
        "required_margin": required_margin,
        "margin_impact_pct": margin_impact_pct,
        "client_roi_on_margin": client_roi_on_margin,
        "dealer_bps": dealer_bps,
    }

# ==========================================
# 5. STREAMLIT UI (100% ENGLISH & ENUMERATED)
# ==========================================
st.set_page_config(page_title="Spectra Smart Pricing Engine", layout="wide")
st.title("⚡ Spectra — Smart Auto-Leverage & Target Margin Engine")

usd_rates = fetch_live_fx_rates_usd()

# --- SIDEBAR ---
with st.sidebar:
    st.header("1. Instrument & Account Setup")
    pair = st.selectbox("1.1 Trading Pair / Asset", list(INSTRUMENT_SPECS.keys()))
    spec = INSTRUMENT_SPECS[pair]
    base_ccy, quote_ccy = pair.split("/")
    decimals = spec["tick_decimals"]
    step_val = 10 ** (-decimals)
    fmt_str = f"%.{decimals}f"

    client_side = st.radio("1.2 Client Order Side", ["BUY", "SELL"], horizontal=True)
    account_ccy = st.selectbox("1.3 Account Settlement Currency", ["USD", "USDT", "GHS", "EUR", "GBP"])

    st.divider()
    st.header("2. Pricing & Leverage Mode")
    auto_mode = st.toggle("🤖 Auto-Set Leverage & Markup for Target Margin", value=True)

    vol_currency_options = list(dict.fromkeys([account_ccy, "USD", "GHS", "EUR", "GBP", "USDT", base_ccy]))
    input_ccy = st.selectbox("2.1 Client Input Currency", vol_currency_options)

    if auto_mode:
        collateral_input = st.number_input(
            f"2.2 Client Deposit / Margin ({input_ccy})",
            min_value=1.0,
            value=277.00,
            step=10.0,
            format="%.2f"
        )
        target_profit_val = st.number_input(
            f"2.3 Target Spectra Profit ({account_ccy})",
            min_value=0.10,
            value=10.00,
            step=1.00,
            format="%.2f"
        )
        base_markup_pips = st.number_input("2.4 Standard Base Markup (Pips)", min_value=0.5, value=5.0, step=0.5)
        commission_val = st.number_input(f"2.5 Fixed Commission ({account_ccy})", min_value=0.0, value=0.0, step=0.50)
    else:
        volume_input = st.number_input(
            f"2.2 Total Notional Volume ({input_ccy})",
            min_value=1.0,
            value=10000.00,
            step=100.0,
            format="%.2f"
        )
        manual_leverage = st.number_input("2.3 Manual Leverage (1:X)", min_value=1, max_value=1000, value=100)
        commission_val = st.number_input(f"2.4 Fixed Commission ({account_ccy})", min_value=0.0, value=0.0, step=0.50)

# --- LIVE PRICE STATE ---
if "last_pair" not in st.session_state or st.session_state.last_pair != pair:
    st.session_state.last_pair = pair
    live_tick = fetch_binance_book_ticker(spec["binance_symbol"])
    if live_tick:
        st.session_state.bid_val, st.session_state.ask_val = live_tick
        st.session_state.data_source = f"Live Binance Order Book ({spec['binance_symbol']})"
    else:
        if base_ccy == "USD" and quote_ccy in usd_rates:
            mid = float(usd_rates[quote_ccy])
            st.session_state.bid_val = round(mid, decimals)
            st.session_state.ask_val = round(mid + float(spec["pip_size"]) * 10, decimals)
            st.session_state.data_source = "Live FX Reference Feed (Open ER-API)"
        else:
            st.session_state.bid_val = float(spec["fallback_bid"])
            st.session_state.ask_val = float(spec["fallback_ask"])
            st.session_state.data_source = "Static Fallback Feed"

# --- MAIN AREA: 1. MARKET & EXECUTION INPUTS ---
col_header, col_btn = st.columns([4, 1])
with col_header:
    st.subheader("1. Real-Time Market Feed & Client Quote")
    st.caption(f"Source: **{st.session_state.data_source}** | Max Safe Leverage: **1:{spec['max_safe_lev']}**")
with col_btn:
    if st.button("🔄 Refresh Live Price", use_container_width=True):
        live_tick = fetch_binance_book_ticker(spec["binance_symbol"])
        if live_tick:
            st.session_state.bid_val, st.session_state.ask_val = live_tick
        elif base_ccy == "USD" and quote_ccy in usd_rates:
            st.cache_data.clear()
            usd_rates = fetch_live_fx_rates_usd()
            mid = float(usd_rates[quote_ccy])
            st.session_state.bid_val = round(mid, decimals)
            st.session_state.ask_val = round(mid + float(spec["pip_size"]) * 10, decimals)
        st.rerun()

c1, c2, c3, c4 = st.columns(4)
with c1:
    mkt_bid = st.number_input("1.1 Market BID Price", value=float(st.session_state.bid_val), step=step_val, format=fmt_str)
with c2:
    mkt_ask = st.number_input("1.2 Market ASK Price", value=float(st.session_state.ask_val), step=step_val, format=fmt_str)

mkt_bid_dec = Decimal(str(mkt_bid))
mkt_ask_dec = Decimal(str(mkt_ask))
mkt_mid_dec = (mkt_bid_dec + mkt_ask_dec) / Decimal("2")

# --- COMPUTE AUTO OR MANUAL PARAMETERS ---
if auto_mode:
    collateral_account = convert_to_account_ccy(Decimal(str(collateral_input)), input_ccy, account_ccy, usd_rates)
    applied_lev, auto_quoted_price, final_pips, status_msg = optimize_leverage_and_quote(
        pair=pair,
        client_side=client_side,
        collateral_account=collateral_account,
        target_desk_profit=Decimal(str(target_profit_val)),
        commission_account=Decimal(str(commission_val)),
        base_markup_pips=Decimal(str(base_markup_pips)),
        mkt_bid=mkt_bid_dec,
        mkt_ask=mkt_ask_dec,
        account_ccy=account_ccy,
        usd_rates=usd_rates,
    )
    with c3:
        client_exec = st.number_input("1.3 Auto-Calculated Client Quote", value=float(round(auto_quoted_price, decimals)), step=step_val, format=fmt_str)
    with c4:
        default_exit = client_exec + (25 * float(spec["pip_size"])) if client_side == "BUY" else client_exec - (25 * float(spec["pip_size"]))
        client_exit = st.number_input("1.4 Client Target / Closing Price", value=float(default_exit), step=step_val, format=fmt_str)

    # Convert notional exposure in account_ccy to exact base_units
    notional_account_target = collateral_account * applied_lev
    if base_ccy == account_ccy or (base_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        base_units = notional_account_target
    elif quote_ccy == account_ccy or (quote_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        base_units = notional_account_target / mkt_mid_dec
    else:
        notional_base_ccy = convert_to_account_ccy(notional_account_target, account_ccy, base_ccy, usd_rates)
        base_units = notional_base_ccy
else:
    applied_lev = Decimal(str(manual_leverage))
    status_msg = "Manual Mode: Leverage and quoted price are manually controlled."
    with c3:
        default_exec = mkt_ask + (5 * float(spec["pip_size"])) if client_side == "BUY" else mkt_bid - (5 * float(spec["pip_size"]))
        client_exec = st.number_input("1.3 Client Quoted Price", value=float(default_exec), step=step_val, format=fmt_str)
    with c4:
        default_exit = default_exec + (25 * float(spec["pip_size"])) if client_side == "BUY" else default_exec - (25 * float(spec["pip_size"]))
        client_exit = st.number_input("1.4 Client Target / Closing Price", value=float(default_exit), step=step_val, format=fmt_str)

    notional_account_manual = convert_to_account_ccy(Decimal(str(volume_input)), input_ccy, account_ccy, usd_rates)
    if base_ccy == account_ccy or (base_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        base_units = notional_account_manual
    elif quote_ccy == account_ccy or (quote_ccy in ("USD", "USDT") and account_ccy in ("USD", "USDT")):
        base_units = notional_account_manual / mkt_mid_dec
    else:
        base_units = convert_to_account_ccy(notional_account_manual, account_ccy, base_ccy, usd_rates)

res = compute_precise_fx(
    pair=pair,
    client_side=client_side,
    base_units=base_units,
    mkt_bid=mkt_bid_dec,
    mkt_ask=mkt_ask_dec,
    client_exec_price=Decimal(str(client_exec)),
    client_exit_price=Decimal(str(client_exit)),
    leverage=applied_lev,
    commission_account=Decimal(str(commission_val)),
    account_ccy=account_ccy,
    usd_rates=usd_rates
)

if auto_mode:
    if "Risk Guard" in status_msg:
        st.warning(f"⚠️ {status_msg}")
    else:
        st.success(f"✅ {status_msg}")

st.divider()

# --- MAIN AREA: 2. EXECUTION METRICS ---
st.subheader("2. Execution Results & Auto-Leverage Metrics")

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    label="2.1 Spectra Desk Profit (Guaranteed)",
    value=f"{res['dealer_markup_pnl']:+,.2f} {account_ccy}",
    delta=f"{res['dealer_pips']:+.2f} pips ({res['dealer_bps']:.2f} bps)"
)
m2.metric(
    label="2.2 Applied Auto-Leverage",
    value=f"1 : {applied_lev}",
    delta=f"Margin Cost Impact: {res['margin_impact_pct']:.1f}% of collateral",
    delta_color="off"
)
m3.metric(
    label="2.3 Client Net PnL (At Target Close)",
    value=f"{res['client_net_pnl']:+,.2f} {account_ccy}",
    delta=f"{res['client_pips']:+.2f} pips (ROI: {res['client_roi_on_margin']:+.1f}%)"
)
m4.metric(
    label="2.4 Total Notional Position",
    value=f"{res['notional_account']:,.2f} {account_ccy}",
    delta=f"Client Margin Locked: {res['required_margin']:,.2f} {account_ccy}",
    delta_color="off"
)

# --- MAIN AREA: 3. AUDIT LOG ---
st.subheader("3. Mathematical & Risk Audit Log")
st.table({
    "Audit Parameter": [
        "1. Client Collateral / Input",
        "2. Auto-Computed Leverage",
        "3. Total Controlled Notional",
        "4. Converted Base Units",
        "5. Market Cover Benchmark",
        "6. Quoted Price to Client",
        "7. Desk Spread Captured",
        "8. Spectra Total Revenue",
        "9. Client Free Margin Buffer",
        "10. Client Net PnL (at Target)"
    ],
    "Computed Value": [
        f"{collateral_input if auto_mode else volume_input:,.2f} {input_ccy}",
        f"1 : {applied_lev}",
        f"{res['notional_account']:,.2f} {account_ccy}",
        f"{res['base_units']:,.4f} {base_ccy}",
        f"{res['benchmark_mkt_price']} ({'ASK' if client_side == 'BUY' else 'BID'})",
        f"{client_exec}",
        f"{res['dealer_pips']:+.2f} pips",
        f"{res['dealer_markup_pnl']:+,.2f} {account_ccy}",
        f"{max(Decimal('0'), res['required_margin'] - res['dealer_markup_pnl']):,.2f} {account_ccy} ({max(Decimal('0'), Decimal('100') - res['margin_impact_pct']):.1f}%)",
        f"{res['client_net_pnl']:+,.2f} {account_ccy}"
    ]
})
