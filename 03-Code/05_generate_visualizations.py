import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from upsetplot import from_contents, UpSet
import os
import matplotlib

# Use a non-interactive backend to save plots without showing
matplotlib.use('Agg')

def main():
    print("Setting up paths and loading data...")
    data_dir = "../02-Data_Processed"
    plot_dir = "../04-Plots"
    os.makedirs(plot_dir, exist_ok=True)
    
    # Load all unaligned SEQN identifiers
    seqn_m1 = np.load(os.path.join(data_dir, "modality1_seqn.npy"))
    seqn_m2 = np.load(os.path.join(data_dir, "modality2_seqn.npy"))
    seqn_m3 = np.load(os.path.join(data_dir, "modality3_seqn.npy"))
    labels_df = pd.read_csv(os.path.join(data_dir, "labels.csv"))
    seqn_labels = labels_df['SEQN'].values
    
    # Load aligned datasets
    aligned_seqn = np.load(os.path.join(data_dir, "aligned_seqn.npy"))
    aligned_labels = np.load(os.path.join(data_dir, "aligned_labels.npy"))
    aligned_tabular = np.load(os.path.join(data_dir, "aligned_tabular.npy"))
    aligned_spirometry = np.load(os.path.join(data_dir, "aligned_spirometry.npy"))
    aligned_microbiome = np.load(os.path.join(data_dir, "aligned_microbiome.npy"))
    
    sns.set_theme(style="whitegrid")
    
    # 1. UpSet Plot for Data Alignment
    print("Generating UpSet plot...")
    contents = {
        'Tabular (M1)': seqn_m1,
        'Spirometry (M2)': seqn_m2,
        'Microbiome (M3)': seqn_m3,
        'Labels': seqn_labels
    }
    data = from_contents(contents)
    fig = plt.figure(figsize=(10, 6))
    upset = UpSet(data, subset_size='count', sort_by='cardinality', intersection_plot_elements=3)
    upset.plot(fig=fig)
    plt.title("Multi-modal Data Alignment (Intersection)", fontsize=16)
    plt.savefig(os.path.join(plot_dir, "01_Data_Alignment_UpSet.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 2. COPD Rank Distribution
    print("Generating COPD Rank distribution plot...")
    plt.figure(figsize=(8, 6))
    ranks, counts = np.unique(aligned_labels, return_counts=True)
    sns.barplot(x=ranks, y=counts, palette='viridis')
    plt.title("Distribution of COPD Severity Ranks (Final Cohort)", fontsize=16)
    plt.xlabel("COPD Rank", fontsize=14)
    plt.ylabel("Number of Samples", fontsize=14)
    for i, count in enumerate(counts):
        plt.text(i, count + max(counts)*0.01, str(count), ha='center', va='bottom', fontsize=12)
    plt.savefig(os.path.join(plot_dir, "02_COPD_Rank_Distribution.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 3. Modality 1: Clinical Tabular Features Clustermap
    print("Generating Modality 1 Clustermap...")
    # Take a random subset to avoid memory/speed issues and visual clutter (e.g., 500 samples)
    np.random.seed(42)
    subset_idx = np.random.choice(aligned_tabular.shape[0], size=min(500, aligned_tabular.shape[0]), replace=False)
    sub_tabular = aligned_tabular[subset_idx]
    sub_labels = aligned_labels[subset_idx].flatten()
    
    # Standardize features for visualization
    sub_tabular_std = (sub_tabular - sub_tabular.mean(axis=0)) / (sub_tabular.std(axis=0) + 1e-8)
    
    # Select top 50 features with highest variance to show in heatmap
    variances = np.var(sub_tabular_std, axis=0)
    top_50_idx = np.argsort(variances)[-50:]
    sub_tabular_top50 = sub_tabular_std[:, top_50_idx]
    
    # Create color mapping for COPD ranks
    unique_ranks = np.unique(sub_labels)
    lut = dict(zip(unique_ranks, sns.color_palette("plasma", len(unique_ranks))))
    row_colors = pd.Series(sub_labels).map(lut)
    
    g = sns.clustermap(sub_tabular_top50, row_colors=row_colors.values, cmap="vlag", 
                       figsize=(12, 10), standard_scale=1, yticklabels=False, xticklabels=False)
    g.fig.suptitle('Clinical Features (M1) Clustering (Top 50 variance features)', fontsize=16, y=1.02)
    
    # Add legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=lut[rank]) for rank in unique_ranks]
    plt.legend(handles, lut.keys(), title='COPD Rank', bbox_to_anchor=(1.2, 1), bbox_transform=plt.gcf().transFigure, loc='upper right')
    
    plt.savefig(os.path.join(plot_dir, "03_Modality1_Clinical_Features.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 4. Modality 2: Spirometry Waveforms
    print("Generating Modality 2 Spirometry Waveforms...")
    # aligned_spirometry is (N, 2, 1200)
    time_steps = np.arange(aligned_spirometry.shape[2])
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    channel_names = ['Channel 0 (e.g. Flow)', 'Channel 1 (e.g. Volume)']
    colors = sns.color_palette("Set1", n_colors=len(unique_ranks))
    
    for c_idx in range(2):
        ax = axes[c_idx]
        for idx, rank in enumerate(unique_ranks):
            rank_mask = (aligned_labels.flatten() == rank)
            waveforms = aligned_spirometry[rank_mask, c_idx, :]
            mean_wave = np.mean(waveforms, axis=0)
            std_wave = np.std(waveforms, axis=0)
            
            ax.plot(time_steps, mean_wave, label=f'Rank {int(rank)}', color=colors[idx], linewidth=2)
            ax.fill_between(time_steps, mean_wave - std_wave, mean_wave + std_wave, color=colors[idx], alpha=0.1)
        
        ax.set_title(f'Spirometry Waveform Envelope - {channel_names[c_idx]}', fontsize=14)
        ax.set_ylabel('Normalized Amplitude', fontsize=12)
        if c_idx == 1:
            ax.set_xlabel('Time Steps', fontsize=12)
        ax.legend(title='COPD Rank')
        
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "04_Modality2_Spirometry_Waveforms.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # 5. Modality 3: Microbiome Stacked Barplot
    print("Generating Modality 3 Microbiome Stacked Barplot...")
    # Find top 15 most abundant Genera overall
    mean_abundance = np.mean(aligned_microbiome, axis=0)
    top15_idx = np.argsort(mean_abundance)[-15:]
    
    # Calculate average abundance of these top 15 genera for each COPD rank
    rank_microbiome_means = []
    for rank in unique_ranks:
        rank_mask = (aligned_labels.flatten() == rank)
        mean_ab = np.mean(aligned_microbiome[rank_mask][:, top15_idx], axis=0)
        rank_microbiome_means.append(mean_ab)
        
    df_microbiome = pd.DataFrame(rank_microbiome_means, columns=[f'Genus_feature_{i}' for i in top15_idx], index=[f'Rank {int(r)}' for r in unique_ranks])
    
    # Normalize to 100% for stacked bar
    df_microbiome_pct = df_microbiome.div(df_microbiome.sum(axis=1), axis=0) * 100
    
    df_microbiome_pct.plot(kind='bar', stacked=True, colormap='tab20', figsize=(12, 8))
    plt.title('Top 15 Oral Microbiome Genera Relative Abundance by COPD Rank', fontsize=16)
    plt.xlabel('COPD Rank', fontsize=14)
    plt.ylabel('Relative Abundance (%)', fontsize=14)
    plt.legend(title='Microbiome Genus Features', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "05_Modality3_Microbiome_Composition.png"), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"All visualizations have been successfully generated in {plot_dir}/")

if __name__ == "__main__":
    main()
