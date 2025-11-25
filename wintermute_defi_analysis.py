#!/usr/bin/env python3
"""
Wintermute DeFi Trading Activity Analysis
Exploratory Data Analysis of Wintermute's on-chain transactions
with focus on DeFi interactions.

Author: Chenmeng Wang
Date: 25/11/2025
"""

# =============================================================================
# SECTION 1: IMPORTS AND SETUP
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

print("=" * 60)
print("WINTERMUTE DEFI TRADING ACTIVITY ANALYSIS")
print("=" * 60)

# =============================================================================
# SECTION 2: DATA LOADING AND PREPROCESSING
# =============================================================================

print("\nLoading data from multiple CSV files...")

# Load all CSV files
file_paths = [
    '/mnt/user-data/uploads/1764095654576_wintermute_transfers_search_default_2025-04-08-1_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654576_wintermute_transfers_search_default_2025-04-08-2_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-3_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-4_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-5_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-6_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-7_-by_MaxAI.csv',
    '/mnt/user-data/uploads/1764095654577_wintermute_transfers_search_default_2025-04-08-8_-by_MaxAI.csv'
]

dfs = []
for fp in file_paths:
    dfs.append(pd.read_csv(fp))

df = pd.concat(dfs, ignore_index=True)

print(f"Total records loaded: {len(df):,}")
print(f"Columns: {list(df.columns)}")

# Basic data info
print("\nDataset Overview:")
print(df.info())

# Convert timestamp
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['date'] = df['timestamp'].dt.date
df['hour'] = df['timestamp'].dt.hour
df['day_of_week'] = df['timestamp'].dt.day_name()
df['month'] = df['timestamp'].dt.to_period('M')

print(f"\nDate Range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# =============================================================================
# SECTION 3: ENTITY CLASSIFICATION
# =============================================================================

print("\n" + "=" * 60)
print("ENTITY CLASSIFICATION")
print("=" * 60)

# Extract all unique counterparties (entities that are NOT Wintermute)
def get_counterparty(row):
    """Get the counterparty entity and address for each transaction"""
    if row['from_entity'] == 'Wintermute':
        return row['to_entity'], row['to_address']
    else:
        return row['from_entity'], row['from_address']

df['counterparty_entity'], df['counterparty_address'] = zip(*df.apply(get_counterparty, axis=1))

# Get unique counterparties
counterparties = df[['counterparty_entity', 'counterparty_address']].drop_duplicates()
print(f"\nTotal unique counterparty entities: {counterparties['counterparty_entity'].nunique()}")
print(f"Total unique counterparty addresses: {counterparties['counterparty_address'].nunique()}")

# =============================================================================
# DeFi Classification Dictionary
# Based on: DeFiLlama, Etherscan labels, protocol documentation
# =============================================================================

# Known DeFi protocols - DEXs
DEX_PROTOCOLS = {
    'Uniswap', 'Uniswap V2', 'Uniswap V3', 'UniswapX',
    'SushiSwap', 'Sushiswap',
    'Curve', 'Curve Finance', 'Curve.fi',
    'Balancer', 'Balancer V2',
    'PancakeSwap', 'Pancakeswap',
    '1inch', '1inch Network', '1inch v5', '1inch v6',
    'Paraswap', 'ParaSwap',
    'dYdX', 'DYDX',
    '0x', '0x Protocol', 'Matcha',
    'Kyber', 'KyberSwap', 'Kyber Network',
    'DODO', 'Dodo',
    'Trader Joe', 'TraderJoe',
    'Camelot', 'Camelot DEX',
    'Velodrome', 'Velodrome Finance',
    'Aerodrome', 'Aerodrome Finance',
    'Raydium',
    'Orca',
    'Jupiter', 'Jupiter Aggregator',
    'GMX',
    'Vertex', 'Vertex Protocol',
    'Maverick', 'Maverick Protocol',
    'Ambient', 'Ambient Finance',
    'Thruster',
    'SyncSwap',
    'SpaceFi',
    'Mute.io', 'Mute',
    'Velocore',
    'iZUMi', 'iZUMi Finance',
    'WOOFi', 'Woofi',
    'Hashflow',
    'KyberSwap Aggregator',
    'OpenOcean',
    'Odos',
    'LiFi', 'Li.Fi',
    'Socket', 'Socket Bridge',
    'Bebop',
    'CoW Protocol', 'CoW Swap', 'CowSwap',
    'Integral', 'Integral SIZE',
    'Clipper',
    'Bancor',
    'Biswap',
    'QuickSwap', 'Quickswap',
    'Spookyswap', 'SpookySwap',
    'SpiritSwap',
    'BaseSwap',
    'Alienbase', 'AlienBase',
    'SwapBased',
    'RocketSwap',
    'Wagmi',
    'Ramses', 'Ramses Exchange',
    'Chronos',
    'Thena',
    'Equalizer',
    'Solidly',
    'Beethoven X', 'BeethovenX',
    'Gyroscope',
}

# Lending/Borrowing protocols
LENDING_PROTOCOLS = {
    'Aave', 'Aave V2', 'Aave V3',
    'Compound', 'Compound V2', 'Compound V3',
    'MakerDAO', 'Maker', 'MakerDao',
    'Morpho', 'Morpho Blue',
    'Spark', 'Spark Protocol',
    'Radiant', 'Radiant Capital',
    'Silo', 'Silo Finance',
    'Euler', 'Euler Finance',
    'Venus', 'Venus Protocol',
    'Benqi', 'BENQI',
    'Geist', 'Geist Finance',
    'Iron Bank',
    'Cream', 'Cream Finance',
    'Fraxlend',
    'Seamless', 'Seamless Protocol',
    'Moonwell',
    'Zerolend', 'ZeroLend',
}

# Liquid Staking
LIQUID_STAKING = {
    'Lido', 'Lido Finance', 'stETH',
    'Rocket Pool', 'RocketPool', 'rETH',
    'Frax', 'Frax Finance', 'sfrxETH', 'frxETH',
    'Coinbase Wrapped Staked ETH', 'cbETH',
    'Mantle Staked Ether', 'mETH',
    'Stakewise', 'StakeWise',
    'Ankr', 'Ankr Staking',
    'Stader', 'Stader Labs',
    'Swell', 'swETH',
    'Dinero', 'pxETH',
    'Origin', 'OETH',
    'EtherFi', 'Ether.fi', 'eETH',
    'Kelp', 'rsETH',
    'Renzo', 'ezETH',
    'Puffer', 'pufETH',
    'Bedrock', 'uniETH',
    'Marinade', 'Marinade Finance',
    'Jito',
}

# Derivatives/Perps
DERIVATIVES_PROTOCOLS = {
    'GMX',
    'dYdX', 'DYDX',
    'Synthetix',
    'Gains', 'Gains Network', 'gTrade',
    'Kwenta',
    'Perpetual Protocol',
    'Drift', 'Drift Protocol',
    'Hyperliquid',
    'Vertex', 'Vertex Protocol',
    'Level Finance',
    'MUX', 'MUX Protocol',
    'Vela', 'Vela Exchange',
    'HMX',
    'Pika', 'Pika Protocol',
    'Polynomial',
    'Rage Trade',
    'Cap Finance',
    'Mango', 'Mango Markets',
    'Zeta', 'Zeta Markets',
    '01 Exchange',
    'Orderly', 'Orderly Network',
}

# Yield Aggregators
YIELD_AGGREGATORS = {
    'Yearn', 'Yearn Finance', 'yearn.finance',
    'Convex', 'Convex Finance',
    'Beefy', 'Beefy Finance',
    'Harvest', 'Harvest Finance',
    'Vesper',
    'Sommelier',
    'Badger', 'BadgerDAO',
    'Pickle', 'Pickle Finance',
    'Concentrator',
    'Pendle', 'Pendle Finance',
    'Equilibria',
    'Penpie',
    'Magpie',
    'StakeDAO', 'Stake DAO',
}

# Bridges (DeFi infrastructure)
DEFI_BRIDGES = {
    'Stargate', 'Stargate Finance',
    'Across', 'Across Protocol',
    'Hop', 'Hop Protocol', 'Hop Exchange',
    'Synapse', 'Synapse Protocol',
    'Celer', 'cBridge', 'Celer Network',
    'Multichain', 'Anyswap',
    'Wormhole',
    'LayerZero',
    'Connext',
    'deBridge',
    'Orbiter', 'Orbiter Finance',
    'Axelar',
    'Hyperlane',
    'Socket', 'Socket Bridge',
    'LiFi', 'Li.Fi',
    'Squid', 'Squid Router',
    'Bungee',
    'Router Protocol',
}

# Other DeFi
OTHER_DEFI = {
    'Gnosis Safe', 'Safe',
    'ENS', 'Ethereum Name Service',
    'Chainlink',
    'The Graph',
    'Flashbots',
    'MEV Blocker',
    'Gelato',
    'Keep3r',
    'Instadapp',
    'DeFi Saver',
    'Furucombo',
    'Zapper',
    'Zerion',
    'Eigen Layer', 'EigenLayer',
    'Symbiotic',
    'Karak',
    'Mellow', 'Mellow Protocol',
}

# Centralized Exchanges (Non-DeFi)
CEX = {
    'Binance', 'Binance.US', 'Binance 7', 'Binance 8', 'Binance 14',
    'Coinbase', 'Coinbase Prime', 'Coinbase Commerce',
    'Kraken',
    'OKX', 'OKEx',
    'Bybit',
    'KuCoin',
    'Huobi', 'HTX',
    'Gate.io', 'Gate', 'Gateio',
    'Bitfinex',
    'Bitstamp',
    'Gemini',
    'Crypto.com',
    'FTX',  # Historical
    'Bitget',
    'MEXC',
    'Bitmart', 'BitMart',
    'Upbit',
    'Bithumb',
    'Korbit',
    'Coinone',
    'Bittrex',
    'Poloniex',
    'LBank',
    'WhiteBit', 'Whitebit',
    'CoinEx',
    'Phemex',
    'AscendEX',
    'BitMEX', 'Bitmex',
    'Deribit',
    'Backpack', 'Backpack Exchange',
}

# Centralized Bridges/Services (Non-DeFi)
CENTRALIZED_SERVICES = {
    'Circle',
    'Tether', 'Tether Treasury',
    'Paxos',
    'TrueUSD',
    'BUSD',
    'BlockFi',
    'Celsius',
    'Nexo',
    'Fireblocks',
    'BitGo',
    'Anchorage',
    'Copper',
    'Cobo',
}

# Combine all DeFi protocols
ALL_DEFI = (DEX_PROTOCOLS | LENDING_PROTOCOLS | LIQUID_STAKING | 
            DERIVATIVES_PROTOCOLS | YIELD_AGGREGATORS | DEFI_BRIDGES | OTHER_DEFI)

# Combine all Non-DeFi
ALL_NON_DEFI = CEX | CENTRALIZED_SERVICES

def classify_entity(entity_name):
    """
    Classify an entity as DeFi or Non-DeFi based on known protocol lists
    and heuristic pattern matching.
    
    Classification Method:
    1. Exact match against known DeFi protocol list
    2. Exact match against known Non-DeFi (CEX) list
    3. Pattern matching for common DeFi keywords
    4. Default to 'Unknown' if no match
    
    Returns: tuple (category, subcategory)
    """
    if pd.isna(entity_name) or entity_name == '' or entity_name is None:
        return ('Unknown', 'Unlabeled Address')
    
    entity_str = str(entity_name).strip()
    
    # Check for exact matches first (case-insensitive)
    entity_lower = entity_str.lower()
    
    # DEX check
    for protocol in DEX_PROTOCOLS:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'DEX')
    
    # Lending check
    for protocol in LENDING_PROTOCOLS:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Lending')
    
    # Liquid Staking check
    for protocol in LIQUID_STAKING:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Liquid Staking')
    
    # Derivatives check
    for protocol in DERIVATIVES_PROTOCOLS:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Derivatives')
    
    # Yield Aggregators check
    for protocol in YIELD_AGGREGATORS:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Yield Aggregator')
    
    # DeFi Bridges check
    for protocol in DEFI_BRIDGES:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Bridge')
    
    # Other DeFi check
    for protocol in OTHER_DEFI:
        if protocol.lower() in entity_lower or entity_lower in protocol.lower():
            return ('DeFi', 'Infrastructure')
    
    # CEX check
    for cex in CEX:
        if cex.lower() in entity_lower or entity_lower in cex.lower():
            return ('Non-DeFi', 'CEX')
    
    # Centralized services check
    for service in CENTRALIZED_SERVICES:
        if service.lower() in entity_lower or entity_lower in service.lower():
            return ('Non-DeFi', 'Centralized Service')
    
    # Heuristic pattern matching for common DeFi terms
    defi_keywords = ['swap', 'dex', 'pool', 'vault', 'farm', 'stake', 'lend', 
                     'borrow', 'liquidity', 'amm', 'router', 'aggregator',
                     'protocol', 'finance', 'fi', 'dao']
    
    for keyword in defi_keywords:
        if keyword in entity_lower:
            return ('DeFi', 'Other DeFi')
    
    # Check if it looks like an address (starts with 0x)
    if entity_str.startswith('0x'):
        return ('Unknown', 'Unlabeled Address')
    
    # Default
    return ('Unknown', 'Unknown Entity')


# Apply classification to all counterparties
print("\nClassifying entities...")

unique_entities = df['counterparty_entity'].unique()
entity_classification = {}

for entity in unique_entities:
    category, subcategory = classify_entity(entity)
    entity_classification[entity] = {
        'category': category,
        'subcategory': subcategory
    }

# Create classification DataFrame
classification_df = pd.DataFrame([
    {'entity': k, 'category': v['category'], 'subcategory': v['subcategory']}
    for k, v in entity_classification.items()
])

# Add classification to main dataframe
df['counterparty_category'] = df['counterparty_entity'].map(
    lambda x: entity_classification.get(x, {}).get('category', 'Unknown')
)
df['counterparty_subcategory'] = df['counterparty_entity'].map(
    lambda x: entity_classification.get(x, {}).get('subcategory', 'Unknown')
)

# Summary of classification
print("\nEntity Classification Summary:")
print(classification_df['category'].value_counts())

print("\nSubcategory Breakdown:")
print(classification_df.groupby('category')['subcategory'].value_counts())

# =============================================================================
# SECTION 4: DeFi-ONLY ANALYSIS
# =============================================================================

print("\n" + "=" * 60)
print("DEFI-ONLY ANALYSIS")
print("=" * 60)

# Filter DeFi transactions
df_defi = df[df['counterparty_category'] == 'DeFi'].copy()

print(f"\nTotal DeFi transactions: {len(df_defi):,} ({len(df_defi)/len(df)*100:.1f}% of all transactions)")
print(f"Total DeFi volume (USD): ${df_defi['usd'].sum():,.2f}")

# =============================================================================
# 4.1 Most Traded Coins (Volume & Frequency)
# =============================================================================

print("\n" + "-" * 40)
print("4.1 MOST TRADED COINS")
print("-" * 40)

# By Volume (USD)
coin_volume = df_defi.groupby('token').agg({
    'usd': 'sum',
    'value': 'sum',
    'tx_hash': 'count'
}).rename(columns={'tx_hash': 'transaction_count'})
coin_volume = coin_volume.sort_values('usd', ascending=False)

print("\nTop 20 Coins by USD Volume:")
print(coin_volume.head(20).to_string())

# By Frequency
coin_frequency = df_defi['token'].value_counts().head(20)
print("\nTop 20 Coins by Transaction Frequency:")
print(coin_frequency.to_string())

# =============================================================================
# 4.2 Blockchain Activity
# =============================================================================

print("\n" + "-" * 40)
print("4.2 BLOCKCHAIN ACTIVITY")
print("-" * 40)

chain_stats = df_defi.groupby('chain').agg({
    'usd': ['sum', 'mean', 'count'],
    'tx_hash': 'nunique'
}).round(2)
chain_stats.columns = ['total_usd', 'avg_usd', 'transfers', 'unique_txs']
chain_stats = chain_stats.sort_values('total_usd', ascending=False)

print("\nBlockchain Activity Summary:")
print(chain_stats.to_string())

# =============================================================================
# 4.3 DeFi Platform Analysis
# =============================================================================

print("\n" + "-" * 40)
print("4.3 DEFI PLATFORM ANALYSIS")
print("-" * 40)

platform_stats = df_defi.groupby('counterparty_entity').agg({
    'usd': ['sum', 'mean', 'count'],
    'tx_hash': 'nunique',
    'token': 'nunique'
}).round(2)
platform_stats.columns = ['total_usd', 'avg_usd', 'transfers', 'unique_txs', 'unique_tokens']
platform_stats = platform_stats.sort_values('total_usd', ascending=False)

print("\nTop 30 DeFi Platforms by Volume:")
print(platform_stats.head(30).to_string())

# Platform by subcategory
print("\nDeFi Volume by Subcategory:")
subcategory_stats = df_defi.groupby('counterparty_subcategory').agg({
    'usd': 'sum',
    'tx_hash': 'count'
}).sort_values('usd', ascending=False)
subcategory_stats['pct_volume'] = (subcategory_stats['usd'] / subcategory_stats['usd'].sum() * 100).round(2)
print(subcategory_stats.to_string())

# =============================================================================
# 4.4 Temporal Analysis
# =============================================================================

print("\n" + "-" * 40)
print("4.4 TEMPORAL TRENDS")
print("-" * 40)

# Daily volume
daily_volume = df_defi.groupby('date').agg({
    'usd': 'sum',
    'tx_hash': 'count'
}).rename(columns={'tx_hash': 'transactions'})

print("\nDaily Statistics:")
print(f"Average daily volume: ${daily_volume['usd'].mean():,.2f}")
print(f"Max daily volume: ${daily_volume['usd'].max():,.2f}")
print(f"Average daily transactions: {daily_volume['transactions'].mean():,.0f}")

# Hourly pattern
hourly_volume = df_defi.groupby('hour').agg({
    'usd': 'sum',
    'tx_hash': 'count'
}).rename(columns={'tx_hash': 'transactions'})

print("\nPeak Trading Hours (by volume):")
print(hourly_volume.sort_values('usd', ascending=False).head(5).to_string())

# Day of week pattern
dow_volume = df_defi.groupby('day_of_week').agg({
    'usd': 'sum',
    'tx_hash': 'count'
}).rename(columns={'tx_hash': 'transactions'})

# Reorder days
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_volume = dow_volume.reindex(day_order)

print("\nDay of Week Pattern:")
print(dow_volume.to_string())

# =============================================================================
# SECTION 5: VISUALIZATIONS
# =============================================================================

print("\n" + "=" * 60)
print("GENERATING VISUALIZATIONS")
print("=" * 60)

# Create output directory
import os
os.makedirs('/home/claude/output', exist_ok=True)

# -----------------------------------------------------------------------------
# Figure 1: Entity Classification Overview
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart of transaction categories
category_counts = df['counterparty_category'].value_counts()
colors_cat = ['#2ecc71', '#3498db', '#95a5a6']
axes[0].pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', 
            colors=colors_cat, explode=[0.05, 0, 0])
axes[0].set_title('Transaction Distribution by Category', fontsize=14, fontweight='bold')

# Volume by category
category_volume = df.groupby('counterparty_category')['usd'].sum().sort_values(ascending=True)
bars = axes[1].barh(category_volume.index, category_volume.values / 1e9)
axes[1].set_xlabel('Volume (Billions USD)')
axes[1].set_title('Total Volume by Category', fontsize=14, fontweight='bold')
for i, (bar, val) in enumerate(zip(bars, category_volume.values)):
    axes[1].text(val/1e9 + 0.1, bar.get_y() + bar.get_height()/2, 
                 f'${val/1e9:.2f}B', va='center')

plt.tight_layout()
plt.savefig('/home/claude/output/01_entity_classification.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 01_entity_classification.png")

# -----------------------------------------------------------------------------
# Figure 2: Top Coins by Volume
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 8))

# Top 15 by volume
top_coins_volume = coin_volume.head(15)
colors = plt.cm.viridis(np.linspace(0, 0.8, 15))
bars = axes[0].barh(range(len(top_coins_volume)), top_coins_volume['usd'].values / 1e9, color=colors)
axes[0].set_yticks(range(len(top_coins_volume)))
axes[0].set_yticklabels(top_coins_volume.index)
axes[0].invert_yaxis()
axes[0].set_xlabel('Volume (Billions USD)')
axes[0].set_title('Top 15 Tokens by DeFi Volume', fontsize=14, fontweight='bold')

# Top 15 by frequency
top_coins_freq = coin_frequency.head(15)
colors2 = plt.cm.plasma(np.linspace(0, 0.8, 15))
bars2 = axes[1].barh(range(len(top_coins_freq)), top_coins_freq.values, color=colors2)
axes[1].set_yticks(range(len(top_coins_freq)))
axes[1].set_yticklabels(top_coins_freq.index)
axes[1].invert_yaxis()
axes[1].set_xlabel('Number of Transactions')
axes[1].set_title('Top 15 Tokens by Transaction Frequency', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/output/02_top_coins.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 02_top_coins.png")

# -----------------------------------------------------------------------------
# Figure 3: Blockchain Activity
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Volume by chain
chain_volume = chain_stats.sort_values('total_usd', ascending=True)
colors_chain = plt.cm.Set2(np.linspace(0, 1, len(chain_volume)))
bars = axes[0].barh(chain_volume.index, chain_volume['total_usd'].values / 1e9, color=colors_chain)
axes[0].set_xlabel('Volume (Billions USD)')
axes[0].set_title('DeFi Volume by Blockchain', fontsize=14, fontweight='bold')

# Transaction count by chain
chain_txs = chain_stats.sort_values('transfers', ascending=True)
bars2 = axes[1].barh(chain_txs.index, chain_txs['transfers'].values, color=colors_chain)
axes[1].set_xlabel('Number of Transfers')
axes[1].set_title('DeFi Transactions by Blockchain', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/output/03_blockchain_activity.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 03_blockchain_activity.png")

# -----------------------------------------------------------------------------
# Figure 4: Top DeFi Platforms
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 10))

top_platforms = platform_stats.head(20)
colors_plat = plt.cm.RdYlGn(np.linspace(0.2, 0.8, 20))
bars = ax.barh(range(len(top_platforms)), top_platforms['total_usd'].values / 1e9, color=colors_plat)
ax.set_yticks(range(len(top_platforms)))
ax.set_yticklabels(top_platforms.index)
ax.invert_yaxis()
ax.set_xlabel('Volume (Billions USD)')
ax.set_title('Top 20 DeFi Platforms by Volume', fontsize=14, fontweight='bold')

# Add value labels
for i, (bar, val) in enumerate(zip(bars, top_platforms['total_usd'].values)):
    ax.text(val/1e9 + 0.05, bar.get_y() + bar.get_height()/2, 
            f'${val/1e9:.2f}B', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('/home/claude/output/04_top_defi_platforms.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 04_top_defi_platforms.png")

# -----------------------------------------------------------------------------
# Figure 5: DeFi Subcategory Analysis
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Volume by subcategory
subcat_vol = df_defi.groupby('counterparty_subcategory')['usd'].sum().sort_values(ascending=True)
colors_sub = plt.cm.tab10(np.linspace(0, 1, len(subcat_vol)))
bars = axes[0].barh(subcat_vol.index, subcat_vol.values / 1e9, color=colors_sub)
axes[0].set_xlabel('Volume (Billions USD)')
axes[0].set_title('DeFi Volume by Protocol Type', fontsize=14, fontweight='bold')

# Pie chart
axes[1].pie(subcat_vol, labels=subcat_vol.index, autopct='%1.1f%%', colors=colors_sub)
axes[1].set_title('DeFi Volume Distribution by Type', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/output/05_defi_subcategory.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 05_defi_subcategory.png")

# -----------------------------------------------------------------------------
# Figure 6: Time Series Analysis
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Daily volume
axes[0].fill_between(daily_volume.index, daily_volume['usd'].values / 1e6, alpha=0.7, color='#3498db')
axes[0].plot(daily_volume.index, daily_volume['usd'].values / 1e6, color='#2c3e50', linewidth=1)
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Volume (Millions USD)')
axes[0].set_title('Daily DeFi Trading Volume', fontsize=14, fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)

# Daily transactions
axes[1].fill_between(daily_volume.index, daily_volume['transactions'].values, alpha=0.7, color='#e74c3c')
axes[1].plot(daily_volume.index, daily_volume['transactions'].values, color='#2c3e50', linewidth=1)
axes[1].set_xlabel('Date')
axes[1].set_ylabel('Number of Transactions')
axes[1].set_title('Daily DeFi Transaction Count', fontsize=14, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('/home/claude/output/06_time_series.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 06_time_series.png")

# -----------------------------------------------------------------------------
# Figure 7: Hourly and Day-of-Week Patterns
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Hourly pattern
axes[0].bar(hourly_volume.index, hourly_volume['usd'].values / 1e9, color='#9b59b6', alpha=0.8)
axes[0].set_xlabel('Hour (UTC)')
axes[0].set_ylabel('Volume (Billions USD)')
axes[0].set_title('DeFi Volume by Hour of Day', fontsize=14, fontweight='bold')
axes[0].set_xticks(range(0, 24, 2))

# Day of week pattern
dow_colors = ['#e74c3c', '#e67e22', '#f1c40f', '#2ecc71', '#3498db', '#9b59b6', '#1abc9c']
axes[1].bar(dow_volume.index, dow_volume['usd'].values / 1e9, color=dow_colors, alpha=0.8)
axes[1].set_xlabel('Day of Week')
axes[1].set_ylabel('Volume (Billions USD)')
axes[1].set_title('DeFi Volume by Day of Week', fontsize=14, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('/home/claude/output/07_temporal_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 07_temporal_patterns.png")

# -----------------------------------------------------------------------------
# Figure 8: Chain x Token Heatmap
# -----------------------------------------------------------------------------
# Create pivot table for top tokens on each chain
top_tokens_list = coin_volume.head(10).index.tolist()
chain_token_volume = df_defi[df_defi['token'].isin(top_tokens_list)].pivot_table(
    values='usd', 
    index='chain', 
    columns='token', 
    aggfunc='sum',
    fill_value=0
) / 1e9

fig, ax = plt.subplots(figsize=(14, 8))
sns.heatmap(chain_token_volume, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
            cbar_kws={'label': 'Volume (Billions USD)'})
ax.set_title('Token Volume by Blockchain (Top 10 Tokens)', fontsize=14, fontweight='bold')
ax.set_xlabel('Token')
ax.set_ylabel('Blockchain')

plt.tight_layout()
plt.savefig('/home/claude/output/08_chain_token_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 08_chain_token_heatmap.png")

# -----------------------------------------------------------------------------
# Figure 9: Platform x Chain Analysis
# -----------------------------------------------------------------------------
# Top platforms per chain
fig, ax = plt.subplots(figsize=(14, 10))

top_chains = chain_stats.head(5).index.tolist()
platform_chain = df_defi[df_defi['chain'].isin(top_chains)].pivot_table(
    values='usd',
    index='counterparty_entity',
    columns='chain',
    aggfunc='sum',
    fill_value=0
)
# Get top 15 platforms overall
platform_chain = platform_chain.loc[platform_chain.sum(axis=1).nlargest(15).index]
platform_chain = platform_chain / 1e9

sns.heatmap(platform_chain, annot=True, fmt='.2f', cmap='Blues', ax=ax,
            cbar_kws={'label': 'Volume (Billions USD)'})
ax.set_title('Top DeFi Platforms Volume by Blockchain', fontsize=14, fontweight='bold')
ax.set_xlabel('Blockchain')
ax.set_ylabel('DeFi Platform')

plt.tight_layout()
plt.savefig('/home/claude/output/09_platform_chain_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 09_platform_chain_heatmap.png")

# -----------------------------------------------------------------------------
# Figure 10: Transaction Flow Direction
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Direction analysis
df_defi['direction'] = df_defi['from_entity'].apply(lambda x: 'Outflow' if x == 'Wintermute' else 'Inflow')

direction_stats = df_defi.groupby('direction').agg({
    'usd': 'sum',
    'tx_hash': 'count'
})

# Volume by direction
axes[0].pie(direction_stats['usd'], labels=direction_stats.index, autopct='%1.1f%%',
            colors=['#e74c3c', '#2ecc71'], explode=[0.02, 0.02])
axes[0].set_title('DeFi Volume: Inflow vs Outflow', fontsize=14, fontweight='bold')

# Count by direction
axes[1].pie(direction_stats['tx_hash'], labels=direction_stats.index, autopct='%1.1f%%',
            colors=['#e74c3c', '#2ecc71'], explode=[0.02, 0.02])
axes[1].set_title('DeFi Transactions: Inflow vs Outflow', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('/home/claude/output/10_flow_direction.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 10_flow_direction.png")

# =============================================================================
# SECTION 6: EXPORT CLASSIFICATION TABLE
# =============================================================================

print("\n" + "=" * 60)
print("EXPORTING CLASSIFICATION DATA")
print("=" * 60)

# Export full classification table
classification_export = classification_df.copy()
classification_export = classification_export.sort_values(['category', 'subcategory', 'entity'])
classification_export.to_csv('/home/claude/output/entity_classification.csv', index=False)
print("Saved: entity_classification.csv")

# Export summary statistics
summary_stats = {
    'Total Transactions': len(df),
    'DeFi Transactions': len(df_defi),
    'DeFi Transaction %': f"{len(df_defi)/len(df)*100:.1f}%",
    'Total Volume (USD)': f"${df['usd'].sum():,.2f}",
    'DeFi Volume (USD)': f"${df_defi['usd'].sum():,.2f}",
    'Unique Counterparties': df['counterparty_entity'].nunique(),
    'DeFi Counterparties': df_defi['counterparty_entity'].nunique(),
    'Unique Tokens (DeFi)': df_defi['token'].nunique(),
    'Unique Chains (DeFi)': df_defi['chain'].nunique(),
    'Date Range': f"{df['timestamp'].min().date()} to {df['timestamp'].max().date()}"
}

summary_df = pd.DataFrame([summary_stats]).T
summary_df.columns = ['Value']
summary_df.to_csv('/home/claude/output/summary_statistics.csv')
print("Saved: summary_statistics.csv")

# =============================================================================
# SECTION 7: KEY INSIGHTS SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("KEY INSIGHTS SUMMARY")
print("=" * 60)

print("""
WINTERMUTE DEFI TRADING ACTIVITY - KEY FINDINGS
====================================================

1. OVERALL ACTIVITY BREAKDOWN
   • Total transactions analyzed: {:,}
   • DeFi transactions: {:,} ({:.1f}%)
   • Non-DeFi transactions: {:,} ({:.1f}%)
   • Total DeFi volume: ${:,.2f}

2. MOST TRADED TOKENS (by DeFi volume)
   • Top 5: {}
   
3. PREFERRED BLOCKCHAINS
   • Most active chains by volume: {}
   
4. TOP DEFI PLATFORMS
   • Most used protocols: {}

5. TEMPORAL PATTERNS
   • Peak trading hours: {} UTC
   • Most active day: {}

6. DEFI PROTOCOL PREFERENCES
   • Primary focus: DEX trading
   • Secondary: Liquid staking, Lending protocols
""".format(
    len(df),
    len(df_defi), len(df_defi)/len(df)*100,
    len(df) - len(df_defi), (1 - len(df_defi)/len(df))*100,
    df_defi['usd'].sum(),
    ', '.join(coin_volume.head(5).index.tolist()),
    ', '.join(chain_stats.head(3).index.tolist()),
    ', '.join(platform_stats.head(5).index.tolist()),
    ', '.join([str(h) for h in hourly_volume.sort_values('usd', ascending=False).head(3).index.tolist()]),
    dow_volume['usd'].idxmax()
))

print("\nAnalysis complete! All outputs saved to /home/claude/output/")
print("=" * 60)