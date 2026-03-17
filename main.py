import yfinance as yf
import pandas_ta as ta
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime

# Plot Setup - 7 subplots
fig, (ax1, ax2, ax3, ax4, ax5, ax6, ax7) = plt.subplots(7, 1, figsize=(15, 26), sharex=True,
                                                       gridspec_kw={'height_ratios': [3, 1.5, 1, 1, 1, 1, 1]})
plt.subplots_adjust(hspace=0.4)

def fetch_data():
    df = yf.download("TSLA", period="3mo", interval="4h", progress=False)
    df.columns = [col.lower() if not isinstance(col, tuple) else col[0].lower() for col in df.columns]
    return df

def update(frame):
    df = fetch_data()
    if df.empty:
        return

    for ax in [ax1, ax2, ax3, ax4, ax5, ax6, ax7]:
        ax.clear()

    # Indicators
    df = df.join(ta.macd(df['close'], fast=12, slow=26, signal=9))
    df['rsi_14'] = ta.rsi(df['close'], length=14)
    df = df.join(ta.stoch(df['high'], df['low'], df['close'], k=14, d=3, smooth_k=3))
    df['roc_12'] = ta.roc(df['close'], length=12)
    df['obv'] = ta.obv(df['close'], df['volume'])
    df['adl'] = ta.ad(df['high'], df['low'], df['close'], df['volume'])
    df = df.join(ta.aroon(high=df['high'], low=df['low'], length=25))
    df = df.join(ta.bbands(df['close'], length=20, std=2))
    df = df.join(ta.ichimoku(df['high'], df['low'], df['close'], offset=0)[0])  # Ichimoku clouds

    # --- Price chart with Bollinger Bands and Ichimoku ---
    ax1.plot(df.index, df['close'], label='Close', color='blue')
    ax1.plot(df.index, df['BBU_20_2.0'], label='Upper BB', color='orange', linestyle='--', linewidth=0.8)
    ax1.plot(df.index, df['BBM_20_2.0'], label='Middle BB', color='gray', linestyle=':', linewidth=0.8)
    ax1.plot(df.index, df['BBL_20_2.0'], label='Lower BB', color='orange', linestyle='--', linewidth=0.8)

    # Ichimoku Lines
    ax1.plot(df.index, df['ITS_9'], label='Tenkan-sen', color='red', linewidth=0.8)
    ax1.plot(df.index, df['IKS_26'], label='Kijun-sen', color='darkred', linewidth=0.8)
    ax1.plot(df.index, df['ICS_26'], label='Chikou Span', color='purple', linewidth=0.8)

    # Ichimoku Cloud (shaded)
    ax1.fill_between(df.index, df['ISA_9'], df['ISB_26'],
                     where=df['ISA_9'] >= df['ISB_26'],
                     facecolor='lightgreen', alpha=0.3, interpolate=True, label='Cloud Bullish')
    ax1.fill_between(df.index, df['ISA_9'], df['ISB_26'],
                     where=df['ISA_9'] < df['ISB_26'],
                     facecolor='lightcoral', alpha=0.3, interpolate=True, label='Cloud Bearish')

    ax1.set_title(f"TSLA Swing Trade Dashboard - {datetime.now().strftime('%H:%M:%S')}")
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc='upper left')
    ax1.grid(True)

    # MACD
    ax2.plot(df.index, df['MACD_12_26_9'], label='MACD', color='purple')
    ax2.plot(df.index, df['MACDs_12_26_9'], label='Signal', color='orange')
    ax2.bar(df.index, df['MACDh_12_26_9'], label='Histogram', color='gray', width=0.01)
    ax2.set_title("MACD (12,26,9)")
    ax2.set_ylabel("MACD")
    ax2.legend()
    ax2.grid(True)

    # RSI
    ax3.plot(df.index, df['rsi_14'], label='RSI 14', color='teal')
    ax3.axhline(70, color='red', linestyle='--', alpha=0.5)
    ax3.axhline(30, color='green', linestyle='--', alpha=0.5)
    ax3.set_title("RSI (14)")
    ax3.set_ylabel("RSI")
    ax3.legend()
    ax3.grid(True)

    # Double Stochastic
    ax4.plot(df.index, df['STOCHk_14_3_3'], label='%K', color='blue')
    ax4.plot(df.index, df['STOCHd_14_3_3'], label='%D', color='orange')
    ax4.axhline(80, color='red', linestyle='--', alpha=0.5)
    ax4.axhline(20, color='green', linestyle='--', alpha=0.5)
    ax4.set_title("Double Stochastic (%K & %D)")
    ax4.set_ylabel("Stochastic")
    ax4.legend()
    ax4.grid(True)

    # ROC
    ax5.plot(df.index, df['roc_12'], label='ROC 12', color='brown')
    ax5.axhline(0, color='black', linestyle='--', alpha=0.5)
    ax5.set_title("Price Rate of Change (ROC)")
    ax5.set_ylabel("ROC (%)")
    ax5.legend()
    ax5.grid(True)

    # OBV & ADL
    ax6.plot(df.index, df['obv'], label='OBV', color='darkgreen')
    ax6.plot(df.index, df['adl'], label='ADL', color='darkblue')
    ax6.set_title("OBV & Accumulation/Distribution Line")
    ax6.set_ylabel("Volume")
    ax6.legend()
    ax6.grid(True)

    # Aroon
    ax7.plot(df.index, df['AROONU_25'], label='Aroon Up', color='green')
    ax7.plot(df.index, df['AROOND_25'], label='Aroon Down', color='red')
    ax7.axhline(50, color='gray', linestyle='--', alpha=0.5)
    ax7.set_title("Aroon Indicator (25)")
    ax7.set_ylabel("Aroon")
    ax7.set_xlabel("Time")
    ax7.legend()
    ax7.grid(True)


# Update every 60 seconds
ani = FuncAnimation(fig, update, interval=60000)

plt.show()
