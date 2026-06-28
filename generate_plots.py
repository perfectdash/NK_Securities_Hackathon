import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Set style for professional look
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.titlesize': 18
})

# Create assets folder if it doesn't exist
os.makedirs("assets", exist_ok=True)

print("Starting visualization generation...")

# ----------------- Plot 1: Model Comparison (MSE) -----------------
print("Generating Plot 1: Model Comparison...")
models = [
    'Approach 1\n(Clustered CatBoost + NN Meta-Aggregator)', 
    'Approach 2\n(ExtraTrees Iterative Imputation)'
]
mses = [7e-6, 1e-6]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(models, mses, color=['#4F46E5', '#10B981'], width=0.5, edgecolor='black', linewidth=1)

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height:.1e}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Mean Squared Error (MSE)', fontsize=14)
ax.set_title('Competition Submission Performance (Lower is Better)', fontsize=16, pad=15)
ax.set_ylim(0, 9e-6)
plt.tight_layout()
plt.savefig('assets/model_comparison.png', dpi=300)
plt.close()
print("Plot 1 saved to assets/model_comparison.png")

# ----------------- Load Parquet Data -----------------
# We will use Approach 2's test file first (since it is smaller and faster to load)
test_path = "Approach 2 - MSE - 1E-6/Data/test_data.parquet"
train_path = "Approach 1 - MSE - 7E-6/Data/train_data.parquet"

print("Loading test dataset (6.6MB)...")
test_df = pd.read_parquet(test_path)

# ----------------- Plot 2: Implied Volatility Smile -----------------
print("Generating Plot 2: Implied Volatility Smile...")
# Find call and put IV columns
call_iv_cols = sorted([col for col in test_df.columns if col.startswith('call_iv_')])
put_iv_cols = sorted([col for col in test_df.columns if col.startswith('put_iv_')])

# Parse strikes
strikes = [int(col.split('_')[-1]) for col in call_iv_cols]

# Select a row that has complete (non-NaN) data to showcase the smile
complete_rows = test_df[call_iv_cols].dropna()
if len(complete_rows) > 0:
    row_idx = complete_rows.index[0]
    underlying_val = test_df.loc[row_idx, 'underlying']
    call_ivs = test_df.loc[row_idx, call_iv_cols].values
    put_ivs = test_df.loc[row_idx, put_iv_cols].values

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(strikes, call_ivs, 'o-', color='#3B82F6', label='Call IV', linewidth=2)
    ax.plot(strikes, put_ivs, 's--', color='#EF4444', label='Put IV', linewidth=2)
    
    # Draw a line for underlying price
    ax.axvline(x=underlying_val, color='#10B981', linestyle=':', label=f'Underlying Price ({underlying_val:.1f})', linewidth=2.5)

    ax.set_xlabel('Strike Price', fontsize=14)
    ax.set_ylabel('Implied Volatility (IV)', fontsize=14)
    ax.set_title('Implied Volatility Smile / Skew', fontsize=16, pad=15)
    ax.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.savefig('assets/iv_smile.png', dpi=300)
    plt.close()
    print("Plot 2 saved to assets/iv_smile.png")
else:
    print("No complete rows found in test set to plot IV smile. Creating fallback plot.")
    # Fallback to mean IV across dataset
    mean_call_ivs = test_df[call_iv_cols].mean().values
    mean_put_ivs = test_df[put_iv_cols].mean().values
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(strikes, mean_call_ivs, 'o-', color='#3B82F6', label='Mean Call IV', linewidth=2)
    ax.plot(strikes, mean_put_ivs, 's--', color='#EF4444', label='Mean Put IV', linewidth=2)
    ax.set_xlabel('Strike Price', fontsize=14)
    ax.set_ylabel('Implied Volatility (IV)', fontsize=14)
    ax.set_title('Mean Implied Volatility Smile', fontsize=16, pad=15)
    ax.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.savefig('assets/iv_smile.png', dpi=300)
    plt.close()
    print("Plot 2 saved (fallback) to assets/iv_smile.png")

# ----------------- Plot 3: Call-Put Correlation Heatmap -----------------
print("Generating Plot 3: Call-Put Correlation...")
# Sample subset of columns to keep the heatmap clean
sample_strikes = strikes[::3]  # take every 3rd strike
sample_call_cols = [f'call_iv_{s}' for s in sample_strikes]
sample_put_cols = [f'put_iv_{s}' for s in sample_strikes]

corr_cols = sample_call_cols + sample_put_cols
# Rename columns for presentation
rename_dict = {}
for col in corr_cols:
    parts = col.split('_')
    rename_dict[col] = f"{parts[0].capitalize()} IV {parts[-1]}"

sub_df = test_df[corr_cols].rename(columns=rename_dict)
corr_matrix = sub_df.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=0.8, vmax=1.0, square=True)
plt.title('High Interdependency: Call and Put Implied Volatilities', fontsize=16, pad=15)
plt.tight_layout()
plt.savefig('assets/correlation_heatmap.png', dpi=300)
plt.close()
print("Plot 3 saved to assets/correlation_heatmap.png")

# ----------------- Plot 4: Maturity Clusters (from Train Data) -----------------
print("Loading train dataset for clustering analysis (116MB)...")
try:
    train_df = pd.read_parquet(train_path)
    
    print("Generating Plot 4: Maturity Clustering...")
    # Calculate diff_days
    train_df['expiry'] = pd.to_datetime(train_df['expiry'])
    train_df['timestamp'] = pd.to_datetime(train_df['timestamp'], unit='ns')
    # Time to maturity in years (approximate representation)
    train_df['diff_days'] = (train_df['expiry'] + pd.Timedelta(days=1) - train_df['timestamp']).dt.total_seconds() / (86400 * 365)

    # Perform K-Means on unique diff_days values to capture regimes cleanly
    unique_diff_days = train_df[['diff_days']].drop_duplicates().dropna().sort_values('diff_days')
    
    if len(unique_diff_days) >= 6:
        kmeans = KMeans(n_clusters=6, random_state=24)
        unique_diff_days['cluster'] = kmeans.fit_predict(unique_diff_days[['diff_days']])
        
        # Sort clusters by their mean value to order them
        cluster_order = unique_diff_days.groupby('cluster')['diff_days'].mean().sort_values().index
        cluster_mapping = {old: new for new, old in enumerate(cluster_order)}
        unique_diff_days['ordered_cluster'] = unique_diff_days['cluster'].map(cluster_mapping)
        
        # Map back to train df
        train_df = train_df.merge(unique_diff_days[['diff_days', 'ordered_cluster']], on='diff_days', how='left')
        
        # Plot distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        # Unique diff days grouped by ordered cluster
        colors = sns.color_palette("Set2", 6)
        
        for cluster_idx in range(6):
            cluster_data = train_df[train_df['ordered_cluster'] == cluster_idx]['diff_days'].unique()
            # Plot as vertical line bands or histograms
            ax.hist(train_df[train_df['ordered_cluster'] == cluster_idx]['diff_days'], 
                    bins=15, alpha=0.75, label=f'Maturity Regime {cluster_idx + 1}', color=colors[cluster_idx], edgecolor='grey')
            
        ax.set_xlabel('Time to Maturity (T in Years)', fontsize=14)
        ax.set_ylabel('Data Frequency', fontsize=14)
        ax.set_title('Discovered Maturity Regimes via K-Means (6 Clusters)', fontsize=16, pad=15)
        ax.legend(fontsize=12)
        plt.tight_layout()
        plt.savefig('assets/maturity_clusters.png', dpi=300)
        plt.close()
        print("Plot 4 saved to assets/maturity_clusters.png")
    else:
        print("Not enough unique diff_days to cluster. Generating basic histogram.")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(train_df['diff_days'].dropna(), bins=30, color='#6366F1', edgecolor='black')
        ax.set_xlabel('Time to Maturity (T in Years)', fontsize=14)
        ax.set_ylabel('Data Frequency', fontsize=14)
        ax.set_title('Time to Maturity Distribution', fontsize=16, pad=15)
        plt.tight_layout()
        plt.savefig('assets/maturity_clusters.png', dpi=300)
        plt.close()
        print("Plot 4 saved (fallback) to assets/maturity_clusters.png")
except Exception as e:
    print(f"Error generating Plot 4 (Maturity Clusters): {e}")

print("All plots generated successfully!")
