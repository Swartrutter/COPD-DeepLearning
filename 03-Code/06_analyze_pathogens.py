import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib

matplotlib.use('Agg')

def main():
    data_dir = "../02-Data_Processed"
    plot_dir = "../04-Plots"
    
    # Load aligned data
    aligned_labels = np.load(os.path.join(data_dir, "aligned_labels.npy")).flatten()
    aligned_microbiome = np.load(os.path.join(data_dir, "aligned_microbiome.npy"))
    
    # Target features (0-indexed in array)
    # RB_genus530 -> index 529
    # RB_genus1232 -> index 1231
    # RB_genus1186 -> index 1185
    
    targets = {
        'Streptococcus (RB_genus530)': 529,
        'Haemophilus (RB_genus1232)': 1231,
        'Enterobacteriaceae;NA (RB_genus1186)': 1185
    }
    
    unique_ranks = np.unique(aligned_labels)
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (name, idx) in enumerate(targets.items()):
        ax = axes[i]
        
        # Extract relative abundance for this specific genus
        abundance = aligned_microbiome[:, idx]
        
        # Create a dataframe for seaborn
        df = pd.DataFrame({'COPD_Rank': aligned_labels, 'Relative_Abundance': abundance})
        
        # We use a boxplot or barplot to show the mean and confidence interval
        sns.barplot(data=df, x='COPD_Rank', y='Relative_Abundance', ax=ax, palette='viridis', capsize=.1)
        
        ax.set_title(f'{name}\nTrend across COPD Ranks')
        ax.set_xlabel('COPD Rank')
        ax.set_ylabel('Relative Abundance')
        
    plt.tight_layout()
    out_path = os.path.join(plot_dir, "06_Pathogen_Trends.png")
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    
    print(f"Pathogen trends plot saved to {out_path}")

if __name__ == "__main__":
    main()
