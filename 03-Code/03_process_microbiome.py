import pandas as pd
import numpy as np
import os
import time

def main():
    print("STEP 3: Oral Microbiome Data Preprocessing Started.")
    
    labels_path = "../02-Data_Processed/labels.csv"
    genus_path = "../01-Data_Raw/2009-2010 and 2011-2012 Oral Microbiome Data/Relative Abundance/Relative Abundance Genus - DADA2 Remove unassigned bacteria.txt"
    alpha_path = "../01-Data_Raw/2009-2010 and 2011-2012 Oral Microbiome Data/Alpha Diversity/Alpha Diversity - DADA2 Remove unassigned bacteria.txt"
    beta_path = "../01-Data_Raw/2009-2010 and 2011-2012 Oral Microbiome Data/Beta Diversity/Beta Diversity Bray-Curtis - DADA2 Remove unassigned bacteria.txt"
    
    # 1. Load labels to find available SEQN
    print("Loading labels...")
    df_labels = pd.read_csv(labels_path)
    seqn_labels = set(df_labels['SEQN'].dropna().astype(int))
    print(f"Total labels SEQN count: {len(seqn_labels)}")
    
    # 2. Get SEQN lists from each microbiome file to find intersection
    print("Scanning microbiome file columns/headers for SEQN...")
    df_genus_head = pd.read_csv(genus_path, sep='\t', usecols=['SEQN'], na_values='.')
    seqn_genus = set(df_genus_head['SEQN'].dropna().astype(int))
    print(f"Genus relative abundance SEQN count: {len(seqn_genus)}")
    
    df_alpha_head = pd.read_csv(alpha_path, sep='\t', usecols=['SEQN'], na_values='.')
    seqn_alpha = set(df_alpha_head['SEQN'].dropna().astype(int))
    print(f"Alpha diversity SEQN count: {len(seqn_alpha)}")
    
    with open(beta_path, 'r') as f:
        beta_header = f.readline().strip().split('\t')
    seqn_beta_raw = [x for x in beta_header[1:] if x != '']
    seqn_beta = []
    for x in seqn_beta_raw:
        try:
            seqn_beta.append(int(float(x)))
        except ValueError:
            pass
    seqn_beta = set(seqn_beta)
    print(f"Beta diversity distance matrix SEQN count: {len(seqn_beta)}")
    
    # Find intersection of all four sets
    overlap_microbiome = seqn_genus.intersection(seqn_alpha).intersection(seqn_beta)
    print(f"Overlapping SEQN count among all three microbiome datasets: {len(overlap_microbiome)}")
    
    aligned_seqns = sorted(list(seqn_labels.intersection(overlap_microbiome)))
    print(f"Overlapping SEQN count with labels (Final Target Samples): {len(aligned_seqns)}")
    
    # 3. Process Genus relative abundance
    print("\n--- Processing Genus Relative Abundance ---")
    t0 = time.time()
    df_genus = pd.read_csv(genus_path, sep='\t', na_values='.')
    df_genus = df_genus.dropna(subset=['SEQN'])
    df_genus['SEQN'] = df_genus['SEQN'].astype(int)
    
    genus_cols = [col for col in df_genus.columns if col != 'SEQN']
    
    # Fill any NaN in genus abundance with 0 (since it's relative abundance, NaN usually means 0 or undetected)
    df_genus[genus_cols] = df_genus[genus_cols].fillna(0.0)
    
    # Filter rare genera (present in < 5% of samples)
    non_zero_counts = (df_genus[genus_cols] > 0).sum(axis=0)
    keep_cols = non_zero_counts[non_zero_counts >= 0.05 * len(df_genus)].index.tolist()
    print(f"Genera count after filtering rare ones (present in >= 5% samples): {len(keep_cols)}")
    
    # Filter by variance to keep Top-200
    variances = df_genus[keep_cols].var(axis=0)
    top_200_cols = variances.nlargest(200).index.tolist()
    print("Selected Top-200 high-variance genera.")
    
    # Perform Centered Log-Ratio (CLR) transformation with pseudo-count = 1e-6
    epsilon = 1e-6
    genus_matrix = df_genus[top_200_cols].values
    genus_matrix_smooth = genus_matrix + epsilon
    
    log_genus = np.log(genus_matrix_smooth)
    log_geometric_mean = np.mean(log_genus, axis=1, keepdims=True)
    clr_matrix = log_genus - log_geometric_mean
    
    df_clr = pd.DataFrame(clr_matrix, columns=top_200_cols)
    df_clr['SEQN'] = df_genus['SEQN'].values
    print(f"Genus preprocessing completed in {time.time() - t0:.2f} seconds.")
    
    # 4. Process Alpha diversity variables
    print("\n--- Processing Alpha Diversity ---")
    t0 = time.time()
    df_alpha = pd.read_csv(alpha_path, sep='\t', na_values='.')
    df_alpha = df_alpha.dropna(subset=['SEQN'])
    df_alpha['SEQN'] = df_alpha['SEQN'].astype(int)
    
    indices = ['ObservedOTUs', 'ShanWienDiv', 'InverseSimpson']
    depths = [2000, 4000, 6000, 8000, 10000]
    
    df_alpha_avg = pd.DataFrame()
    df_alpha_avg['SEQN'] = df_alpha['SEQN']
    
    for idx_name in indices:
        for depth in depths:
            cols = [f"RB_{idx_name}_{depth}_{i}" for i in range(10)]
            existing_cols = [c for c in cols if c in df_alpha.columns]
            if len(existing_cols) > 0:
                col_name = f"Alpha_{idx_name}_{depth}"
                # Explicitly convert to numeric to ensure float types
                df_col_data = df_alpha[existing_cols].apply(pd.to_numeric, errors='coerce')
                df_alpha_avg[col_name] = df_col_data.mean(axis=1, skipna=True)
            else:
                print(f"Warning: Columns for {idx_name} at depth {depth} not found.")
                
    # Fill any remaining NaN in Alpha diversity using the mean of the column (across all samples)
    alpha_cols = [c for c in df_alpha_avg.columns if c != 'SEQN']
    for c in alpha_cols:
        col_mean = df_alpha_avg[c].mean()
        df_alpha_avg[c] = df_alpha_avg[c].fillna(col_mean)
        
    print(f"Alpha diversity aggregation (15 features) completed in {time.time() - t0:.2f} seconds.")
    
    # 5. Process Beta diversity using Classical PCoA
    print("\n--- Processing Beta Diversity (Classical PCoA) ---")
    t0 = time.time()
    df_beta = pd.read_csv(beta_path, sep='\t', index_col=0, na_values='.')
    df_beta.columns = [int(float(c)) for c in df_beta.columns]
    df_beta.index = [int(float(r)) for r in df_beta.index]
    
    # Fill NaN in distance matrix (if any) with 0.0 - distance matrix should theoretically not have NaN, but just in case
    if df_beta.isna().sum().sum() > 0:
        print("Warning: Distance matrix contains NaN values. Filling with 0.")
        df_beta = df_beta.fillna(0.0)
        
    D = df_beta.values
    # Double centering
    A = -0.5 * (D ** 2)
    row_means = np.mean(A, axis=1, keepdims=True)
    col_means = np.mean(A, axis=0, keepdims=True)
    grand_mean = np.mean(A)
    B = A - row_means - col_means + grand_mean
    
    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    
    # Sort eigenvalues in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Take top 20 positive eigenvalues
    k = 20
    pos_eigenvalues = eigenvalues[:k]
    if np.any(pos_eigenvalues < 0):
        print("Warning: negative eigenvalues found in top 20, clipping to 0.")
        pos_eigenvalues = np.clip(pos_eigenvalues, a_min=0, a_max=None)
        
    X_beta = eigenvectors[:, :k] * np.sqrt(pos_eigenvalues)
    
    df_pcoa = pd.DataFrame(X_beta, columns=[f"PCoA_PC{i+1}" for i in range(k)])
    df_pcoa['SEQN'] = df_beta.index
    print(f"Beta PCoA dimension reduction (20 dimensions) completed in {time.time() - t0:.2f} seconds.")
    
    # 6. Align and concatenate features for the overlapping SEQN
    print("\n--- Concatenating and Aligning All Features ---")
    df_clr = df_clr.set_index('SEQN')
    df_alpha_avg = df_alpha_avg.set_index('SEQN')
    df_pcoa = df_pcoa.set_index('SEQN')
    
    clr_aligned = df_clr.loc[aligned_seqns].values
    alpha_aligned = df_alpha_avg.loc[aligned_seqns].values
    pcoa_aligned = df_pcoa.loc[aligned_seqns].values
    
    microbiome_features = np.hstack([clr_aligned, alpha_aligned, pcoa_aligned])
    print(f"Genus CLR features shape: {clr_aligned.shape}")
    print(f"Alpha diversity features shape: {alpha_aligned.shape}")
    print(f"Beta PCoA features shape: {pcoa_aligned.shape}")
    print(f"Combined microbiome features shape: {microbiome_features.shape}")
    
    # 7. Save outputs
    out_dir = "../02-Data_Processed"
    os.makedirs(out_dir, exist_ok=True)
    
    out_features_path = os.path.join(out_dir, "modality3_microbiome.npy")
    out_seqn_path = os.path.join(out_dir, "modality3_seqn.npy")
    
    np.save(out_features_path, microbiome_features.astype(np.float32))
    np.save(out_seqn_path, np.array(aligned_seqns, dtype=np.int32))
    
    print("\n--- Output Validation ---")
    print(f"Saved: {out_features_path}")
    print(f"Saved: {out_seqn_path}")
    
    # Re-load to verify shape and NaN check
    test_features = np.load(out_features_path)
    test_seqns = np.load(out_seqn_path)
    print(f"Verified features shape: {test_features.shape}")
    print(f"Verified SEQN list shape: {test_seqns.shape}")
    print(f"Number of NaN in final features: {np.isnan(test_features).sum()}")
    print(f"Number of Inf in final features: {np.isinf(test_features).sum()}")
    print("STEP 3 completed successfully.")

if __name__ == "__main__":
    main()
