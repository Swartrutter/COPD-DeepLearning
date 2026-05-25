import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from scipy import stats
import os

def confidence_ellipse(x, y, ax, n_std=1.96, facecolor='none', **kwargs):
    if x.size != y.size:
        raise ValueError("x and y must be the same size")
    
    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, **kwargs)
    
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)
    
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)
    
    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)
        
    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

def main():
    print("Visualizing oral microbiome data...")
    
    labels_path = "../02-Data_Processed/labels.csv"
    microbiome_path = "../02-Data_Processed/modality3_microbiome.npy"
    seqn_path = "../02-Data_Processed/modality3_seqn.npy"
    
    # 1. Load processed dataset
    df_labels = pd.read_csv(labels_path)
    features = np.load(microbiome_path)
    seqns = np.load(seqn_path)
    
    # Map SEQN to COPD_Rank
    label_map = df_labels.set_index('SEQN')['COPD_Rank'].to_dict()
    ranks = np.array([label_map[s] for s in seqns])
    
    # Group names
    group_names = {
        0: 'Normal',
        1: 'Pre-COPD',
        2: 'PRISm',
        3: 'Mild COPD',
        4: 'Mod COPD',
        5: 'Sev COPD'
    }
    
    # Elegant color palette for academic publication
    colors = {
        0: '#2b8cbe', # Blue
        1: '#7bccc4', # Light Blue
        2: '#bae4bc', # Light Green
        3: '#fec44f', # Yellow
        4: '#fe9929', # Orange
        5: '#d95f0e'  # Red
    }
    
    # Create output directories for artifacts
    artifact_dir = r"C:\Users\Administrator\.gemini\antigravity\brain\d52a6f35-7974-4c2a-9c57-0c598130d547"
    os.makedirs(artifact_dir, exist_ok=True)
    
    # ----------------------------------------------------
    # FIG 1: PCoA Space Distribution Plot
    # ----------------------------------------------------
    print("Plotting PCoA space distribution...")
    # PC1 and PC2 indices (from the 20 Beta PCoA dimensions at the end of feature matrix)
    # Features has 186 dims: Genus (0-150), Alpha (151-165), Beta (166-185)
    pc1_idx = 166
    pc2_idx = 167
    
    pc1 = features[:, pc1_idx]
    pc2 = features[:, pc2_idx]
    
    plt.figure(figsize=(10, 8), dpi=300)
    ax = plt.gca()
    
    # Set background styling
    sns.set_theme(style='white')
    
    # Plot scatters group by group
    for rank_val in range(6):
        mask = (ranks == rank_val)
        if np.sum(mask) == 0:
            continue
        
        # Draw scatter
        ax.scatter(pc1[mask], pc2[mask], 
                   c=colors[rank_val], 
                   label=group_names[rank_val], 
                   alpha=0.6, 
                   edgecolors='none', 
                   s=15)
        
        # Draw 95% confidence ellipse
        confidence_ellipse(pc1[mask], pc2[mask], ax, 
                           n_std=1.96, 
                           edgecolor=colors[rank_val], 
                           linewidth=2, 
                           linestyle='--', 
                           label=f'{group_names[rank_val]} (95% CI)')
        
    ax.set_title("Oral Microbiome Beta Diversity (Bray-Curtis PCoA)", fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel("PCoA Axis 1", fontsize=12, labelpad=10)
    ax.set_ylabel("PCoA Axis 2", fontsize=12, labelpad=10)
    
    # Refine borders
    sns.despine(top=True, right=True)
    
    # Relocate legend to avoid overlapping
    handles, labels = ax.get_legend_handles_labels()
    # Keep only the first 6 handles (scatters) and 6 ellipses for cleaner legend
    ax.legend(handles[:6], labels[:6], loc='best', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
    
    plt.tight_layout()
    pcoa_fig_path = os.path.join(artifact_dir, "oral_microbiome_pcoa_distribution.png")
    plt.savefig(pcoa_fig_path, dpi=300)
    plt.close()
    print(f"Saved: {pcoa_fig_path}")
    
    # ----------------------------------------------------
    # FIG 2: Alpha Diversity Boxplot
    # ----------------------------------------------------
    print("Plotting Alpha diversity trends...")
    # ObservedOTUs_6000 is index 153, ShanWienDiv_6000 is index 158
    obs_idx = 153
    shannon_idx = 158
    
    obs_vals = features[:, obs_idx]
    shannon_vals = features[:, shannon_idx]
    
    # Create DataFrame for plotting
    plot_df = pd.DataFrame({
        'ObservedOTUs': obs_vals,
        'Shannon': shannon_vals,
        'Rank': ranks,
        'Group': [group_names[r] for r in ranks]
    })
    
    # Sort groups order
    group_order = [group_names[r] for r in range(6)]
    
    # Set up matplotlib figure with 2 subplots side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # Color palette as list
    palette_list = [colors[i] for i in range(6)]
    
    # 1. Observed OTUs Boxplot
    sns.boxplot(data=plot_df, x='Group', y='ObservedOTUs', order=group_order, ax=ax1, 
                palette=palette_list, width=0.5, showfliers=False, linewidth=1.5)
    sns.stripplot(data=plot_df, x='Group', y='ObservedOTUs', order=group_order, ax=ax1,
                  color='black', alpha=0.1, size=2, jitter=0.2)
    ax1.set_title("Observed OTUs (Depth=6000)", fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel("Clinical Status", fontsize=11, labelpad=8)
    ax1.set_ylabel("Observed OTUs Count", fontsize=11, labelpad=8)
    ax1.set_xticklabels(group_order, rotation=30, ha='right')
    
    # Kruskal-Wallis Test for Observed OTUs
    groups_obs = [obs_vals[ranks == i] for i in range(6)]
    stat_obs, p_obs = stats.kruskal(*groups_obs)
    ax1.text(0.05, 0.95, f"Kruskal-Wallis p = {p_obs:.2e}", transform=ax1.transAxes, 
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Shannon Index Boxplot
    sns.boxplot(data=plot_df, x='Group', y='Shannon', order=group_order, ax=ax2, 
                palette=palette_list, width=0.5, showfliers=False, linewidth=1.5)
    sns.stripplot(data=plot_df, x='Group', y='Shannon', order=group_order, ax=ax2,
                  color='black', alpha=0.1, size=2, jitter=0.2)
    ax2.set_title("Shannon Diversity Index (Depth=6000)", fontsize=14, fontweight='bold', pad=12)
    ax2.set_xlabel("Clinical Status", fontsize=11, labelpad=8)
    ax2.set_ylabel("Shannon Index Value", fontsize=11, labelpad=8)
    ax2.set_xticklabels(group_order, rotation=30, ha='right')
    
    # Kruskal-Wallis Test for Shannon
    groups_shannon = [shannon_vals[ranks == i] for i in range(6)]
    stat_sha, p_sha = stats.kruskal(*groups_shannon)
    ax2.text(0.05, 0.95, f"Kruskal-Wallis p = {p_sha:.2e}", transform=ax2.transAxes, 
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    sns.despine(top=True, right=True)
    plt.tight_layout()
    alpha_fig_path = os.path.join(artifact_dir, "oral_microbiome_alpha_trends.png")
    plt.savefig(alpha_fig_path, dpi=300)
    plt.close()
    print(f"Saved: {alpha_fig_path}")
    print("Microbiome visualizations generated successfully.")

if __name__ == "__main__":
    main()
