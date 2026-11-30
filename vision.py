from decimal import Decimal, ROUND_HALF_UP
import streamlit as st

# ==========================================
# 1. CONFIGURATION DES INSTRUMENTS (SPECTRA)
# ==========================================
INSTRUMENT_SPECS = {
    "EUR/USD": {"pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "default_bid": 1.08500, "default_ask": 1.08502},
    "GBP/USD": {"pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "default_bid": 1.27000, "default_ask": 1.27003},
    "USD/JPY": {"pip_size": Decimal("0.01"),   "tick_decimals": 3, "contract_size": Decimal("100000"), "default_bid": 150.250, "default_ask": 150.254},
    "USD/GHS": {"pip_size": Decimal("0.0001"), "tick_decimals": 4, "contract_size": Decimal("100000"), "default_bid": 12.5500, "default_ask": 12.5650},
    "USD/CHF": {"pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "default_bid": 0.88200, "default_ask": 0.88203},
    "EUR/GBP": {"pip_size": Decimal("0.0001"), "tick_decimals": 5, "contract_size": Decimal("100000"), "default_bid": 0.85430, "default_ask": 0.85434},
    "BTC/USDT": {"pip_size": Decimal("1.00"),  "tick_decimals": 2, "contract_size": Decimal("1"),      "default_bid": 95000.00, "default_ask": 95005.00},
    "ETH/USDT": {"pip_size": Decimal("0.01"),  "tick_decimals": 2, "contract_size": Decimal("1"),      "default_bid": 3200.00,  "default_ask": 3200.50},
}

# ==========================================
# 2. MOTEUR DE CALCUL HAUTE PRÉCISION
# ==========================================
def compute_precise_fx(
    pair: str,
    client_side: str,
    volume_input: Decimal,
    is_lots: bool,
    mkt_bid: Decimal,
    mkt_ask: Decimal,
    client_exec_price: Decimal,
    client_exit_price: Decimal,
    leverage: Decimal,
    commission_usd: Decimal,
    account_ccy: str,
    cross_rate: Decimal,
) -> dict:
    spec = INSTRUMENT_SPECS[pair]
    pip_size = spec["pip_size"]
    base_ccy, quote_ccy = pair.split("/")

    # 1. Volume exact en unités de devise de base
    units = volume_input * spec["contract_size"] if is_lots else volume_input

    # 2. Prix de référence marché selon le sens du client
    # Si le client ACHÈTE (BUY), le desk se couvre sur le ASK du marché.
    # Si le client VEND (SELL), le desk se couvre sur le BID du marché.
    if client_side == "BUY":
        benchmark_mkt_price = mkt_ask
        dealer_spread_diff = client_exec_price - benchmark_mkt_price
        client_trade_diff = client_exit_price - client_exec_price
    else:
        benchmark_mkt_price = mkt_bid
        dealer_spread_diff = benchmark_mkt_price - client_exec_price
        client_trade_diff = client_exec_price - client_exit_price

    # 3. Calcul des pips exacts (avec pipettes / fractions de pip)
    dealer_pips = dealer_spread_diff / pip_size
    client_pips = client_trade_diff / pip_size
    raw_mkt_spread_pips = (mkt_ask - mkt_bid) / pip_size

    # 4. Valeur d'1 pip en devise de cotation (Quote Currency)
    pip_value_quote = units * pip_size

    # 5. Facteur de conversion vers la devise du compte (Account Currency)
    # On utilise le prix de sortie (client_exit_price) pour valoriser le PnL final au taux réel de clôture
    if quote_ccy == account_ccy:
        conv_rate_exec = Decimal("1")
        conv_rate_exit = Decimal("1")
        notional_account = units * client_exec_price
    elif base_ccy == account_ccy:
        conv_rate_exec = Decimal("1") / client_exec_price
        conv_rate_exit = Decimal("1") / client_exit_price
        notional_account = units
    else:
        conv_rate_exec = cross_rate
        conv_rate_exit = cross_rate
        notional_account = units * client_exec_price * cross_rate

    pip_val_account_exec = pip_value_quote * conv_rate_exec
    pip_val_account_exit = pip_value_quote * conv_rate_exit

    # 6. PnL Financier & Métriques institutionnelles
    dealer_markup_pnl = (dealer_pips * pip_val_account_exec) + commission_usd
    client_gross_pnl = client_pips * pip_val_account_exit
    client_net_pnl = client_gross_pnl - commission_usd

    required_margin = notional_account / leverage if leverage > 0 else notional_account
    dealer_bps = (dealer_markup_pnl / notional_account * Decimal("10000")) if notional_account > 0 else Decimal("0")

    return {
        "units": units,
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
        "dealer_bps": dealer_bps,
    }

# ==========================================
# 3. INTERFACE UTILISATEUR STREAMLIT
# ==========================================
st.set_page_config(page_title="Spectra FX/Crypto Pricer", layout="wide")
st.title("⚡ Spectra — Calculateur de Pricing, Pips & PnL (FX / Crypto)")

# --- BARRE LATÉRALE : PARAMÈTRES DE L'INSTRUMENT ---
with st.sidebar:
    st.header("1. Instrument & Compte")
    pair = st.selectbox("Paire / Actif", list(INSTRUMENT_SPECS.keys()))
    spec = INSTRUMENT_SPECS[pair]
    decimals = spec["tick_decimals"]
    step_val = 10 ** (-decimals)
    fmt_str = f"%.{decimals}f"

    client_side = st.radio("Sens de l'ordre Client", ["BUY", "SELL"], horizontal=True)
    account_ccy = st.selectbox("Devise du compte", ["USD", "USDT", "EUR", "GHS"])
    
    vol_mode = st.radio("Unité de saisie du volume", ["Lots", "Unités directes"], horizontal=True)
    is_lots = vol_mode == "Lots"
    volume_input = st.number_input(
        f"Volume ({'Lots' if is_lots else pair.split('/')[0]})",
        min_value=0.0001,
        value=1.00 if is_lots else 100000.0,
        step=0.10 if is_lots else 1000.0,
        format="%.4f"
    )

    leverage = st.number_input("Effet de levier (1:X)", min_value=1, max_value=1000, value=100)
    commission_usd = st.number_input(f"Commission fixe ({account_ccy})", min_value=0.0, value=0.0, step=1.0)

    base_ccy, quote_ccy = pair.split("/")
    cross_rate = 1.0
    if quote_ccy != account_ccy and base_ccy != account_ccy:
        cross_rate = st.number_input(
            f"Taux de conversion ({quote_ccy}/{account_ccy})",
            min_value=0.00001,
            value=1.27000,
            step=0.0001,
            format="%.5f"
        )

# --- ZONE PRINCIPALE : INPUTS DE PRIX EN TEMPS RÉEL ---
st.subheader("2. Saisie des Prix (Marché vs Cotation Client)")
col1, col2, col3, col4 = st.columns(4)

with col1:
    mkt_bid = st.number_input("Prix Marché BID", value=float(spec["default_bid"]), step=step_val, format=fmt_str)
with col2:
    mkt_ask = st.number_input("Prix Marché ASK", value=float(spec["default_ask"]), step=step_val, format=fmt_str)
with col3:
    default_exec = spec["default_ask"] + (5 * float(spec["pip_size"])) if client_side == "BUY" else spec["default_bid"] - (5 * float(spec["pip_size"]))
    client_exec = st.number_input("Prix Vendu/Côté au Client", value=float(default_exec), step=step_val, format=fmt_str)
with col4:
    default_exit = default_exec + (25 * float(spec["pip_size"])) if client_side == "BUY" else default_exec - (25 * float(spec["pip_size"]))
    client_exit = st.number_input("Prix de Clôture / Cible Client", value=float(default_exit), step=step_val, format=fmt_str)

# --- EXÉCUTION DU CALCUL ---
res = compute_precise_fx(
    pair=pair,
    client_side=client_side,
    volume_input=Decimal(str(volume_input)),
    is_lots=is_lots,
    mkt_bid=Decimal(str(mkt_bid)),
    mkt_ask=Decimal(str(mkt_ask)),
    client_exec_price=Decimal(str(client_exec)),
    client_exit_price=Decimal(str(client_exit)),
    leverage=Decimal(str(leverage)),
    commission_usd=Decimal(str(commission_usd)),
    account_ccy=account_ccy,
    cross_rate=Decimal(str(cross_rate)),
)

st.divider()

# --- AFFICHAGE DES RÉSULTATS ---
st.subheader("3. Résultats d'Exécution & PnL")

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    label="Marge / Gain Spectra (Markup)",
    value=f"{res['dealer_markup_pnl']:+,.2f} {account_ccy}",
    delta=f"{res['dealer_pips']:+.2f} pips ({res['dealer_bps']:.2f} bps)"
)
m2.metric(
    label="Gain / Perte Net Client",
    value=f"{res['client_net_pnl']:+,.2f} {account_ccy}",
    delta=f"{res['client_pips']:+.2f} pips"
)
m3.metric(
    label="Valeur de 1 Pip (à clôture)",
    value=f"{res['pip_val_account_exit']:,.4f} {account_ccy}",
    delta=f"Pip size: {spec['pip_size']}"
)
m4.metric(
    label="Exposition Notionnelle",
    value=f"{res['notional_account']:,.2f} {account_ccy}",
    delta=f"Marge requise: {res['required_margin']:,.2f} {account_ccy}",
    delta_color="off"
)

# --- DÉTAIL TECHNIQUE POUR AUDIT / DATA ---
with st.expander("Voir le détail d'audit mathématique (Data Engineering)", expanded=True):
    st.table({
        "Paramètre": [
            "Volume exact exécuté",
            "Prix de couverture marché (Benchmark)",
            "Spread brut du marché",
            "Écart capté par le Desk (Markup)",
            "Écart réalisé par le Client",
            "PnL Brut Client (hors comm.)",
            "Gain Total Desk (Markup + Comm.)"
        ],
        "Valeur": [
            f"{res['units']:,.4f} {base_ccy}",
            f"{res['benchmark_mkt_price']} ({'ASK' if client_side == 'BUY' else 'BID'})",
            f"{res['raw_mkt_spread_pips']:.2f} pips",
            f"{res['dealer_pips']:+.2f} pips",
            f"{res['client_pips']:+.2f} pips",
            f"{res['client_gross_pnl']:+,.2f} {account_ccy}",
            f"{res['dealer_markup_pnl']:+,.2f} {account_ccy}"
        ]
    })
