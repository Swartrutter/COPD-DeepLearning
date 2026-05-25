import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split

def main():
    print("Loading SEQN lists and aligning multimodal data...")
    
    base_dir = "../02-Data_Processed"
    
    # 1. Load SEQN identifiers
    seqn_m1 = np.load(os.path.join(base_dir, "modality1_seqn.npy"))
    seqn_m2 = np.load(os.path.join(base_dir, "modality2_seqn.npy"))
    seqn_m3 = np.load(os.path.join(base_dir, "modality3_seqn.npy"))
    
    labels_df = pd.read_csv(os.path.join(base_dir, "labels.csv"))
    seqn_labels = labels_df['SEQN'].values
    
    # 2. Find common SEQNs across all 4 lists
    common_seqn_set = set(seqn_m1) & set(seqn_m2) & set(seqn_m3) & set(seqn_labels)
    # Sort to ensure consistent order
    common_seqn = np.sort(list(common_seqn_set))
    
    print(f"Modality 1 samples: {len(seqn_m1)}")
    print(f"Modality 2 samples: {len(seqn_m2)}")
    print(f"Modality 3 samples: {len(seqn_m3)}")
    print(f"Labels samples: {len(seqn_labels)}")
    print(f"Common samples (Intersection): {len(common_seqn)}")
    
    if len(common_seqn) == 0:
        print("Error: No common samples found!")
        return

    # Helper function to get alignment indices
    def get_indices(original_seqns, target_seqns):
        seqn_to_idx = {s: i for i, s in enumerate(original_seqns)}
        return [seqn_to_idx[s] for s in target_seqns]
    
    # 3. Get indices for each array based on the common sorted SEQN
    idx_m1 = get_indices(seqn_m1, common_seqn)
    idx_m2 = get_indices(seqn_m2, common_seqn)
    idx_m3 = get_indices(seqn_m3, common_seqn)
    idx_labels = get_indices(seqn_labels, common_seqn)
    
    print("Loading data matrices and extracting common samples...")
    # 4. Load data matrices and extract
    data_m1 = np.load(os.path.join(base_dir, "modality1_tabular.npy"))
    data_m2 = np.load(os.path.join(base_dir, "modality2_spirometry.npy"))
    data_m3 = np.load(os.path.join(base_dir, "modality3_microbiome.npy"))
    
    aligned_m1 = data_m1[idx_m1]
    aligned_m2 = data_m2[idx_m2]
    aligned_m3 = data_m3[idx_m3]
    aligned_labels = labels_df.iloc[idx_labels]['COPD_Rank'].values.astype(np.int32)
    
    # Verify alignment logic with random checks
    print("Verifying alignment logic...")
    for i in [0, len(common_seqn) // 2, -1]:
        assert common_seqn[i] == seqn_m1[idx_m1[i]], "M1 SEQN mismatch"
        assert common_seqn[i] == seqn_m2[idx_m2[i]], "M2 SEQN mismatch"
        assert common_seqn[i] == seqn_m3[idx_m3[i]], "M3 SEQN mismatch"
        assert common_seqn[i] == labels_df.iloc[idx_labels[i]]['SEQN'], "Labels SEQN mismatch"
    
    # 5. Save aligned data
    print("Saving aligned data...")
    np.save(os.path.join(base_dir, "aligned_seqn.npy"), common_seqn)
    np.save(os.path.join(base_dir, "aligned_tabular.npy"), aligned_m1)
    np.save(os.path.join(base_dir, "aligned_spirometry.npy"), aligned_m2)
    np.save(os.path.join(base_dir, "aligned_microbiome.npy"), aligned_m3)
    np.save(os.path.join(base_dir, "aligned_labels.npy"), aligned_labels)
    
    print("Alignment complete! Shapes of final datasets:")
    print(f"aligned_seqn.npy: {common_seqn.shape}")
    print(f"aligned_tabular.npy: {aligned_m1.shape}")
    print(f"aligned_spirometry.npy: {aligned_m2.shape}")
    print(f"aligned_microbiome.npy: {aligned_m3.shape}")
    print(f"aligned_labels.npy: {aligned_labels.shape}")
    
    # 6. Train/Val/Test Split (7:1.5:1.5 stratified by COPD_Rank)
    print("\nSplitting dataset into Train/Val/Test (7:1.5:1.5)...")
    indices = np.arange(len(common_seqn))
    
    # First split: 70% Train, 30% Temp
    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices, aligned_labels, test_size=0.3, stratify=aligned_labels, random_state=42
    )
    
    # Second split: 50% Val, 50% Test of the Temp subset (15% and 15% of total)
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
    
    # Sort indices for predictability
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)
    
    # Save split indices
    np.save(os.path.join(base_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(base_dir, "val_idx.npy"), val_idx)
    np.save(os.path.join(base_dir, "test_idx.npy"), test_idx)
    print("Saved split index files.")
    
    # 7. Print data quality report and class distributions
    group_names = {
        0: 'Normal', 1: 'Pre-COPD', 2: 'PRISm', 
        3: 'Mild COPD', 4: 'Mod COPD', 5: 'Sev COPD'
    }
    
    print("\n================ DATASET SPLIT SUMMARY ================")
    print(f"Total aligned samples: {len(common_seqn)}")
    print(f"Train samples: {len(train_idx)} ({len(train_idx)/len(common_seqn)*100:.1f}%)")
    print(f"Val samples:   {len(val_idx)} ({len(val_idx)/len(common_seqn)*100:.1f}%)")
    print(f"Test samples:  {len(test_idx)} ({len(test_idx)/len(common_seqn)*100:.1f}%)")
    
    def print_dist(split_name, y_split):
        unique, counts = np.unique(y_split, return_counts=True)
        dist = dict(zip(unique, counts))
        total = len(y_split)
        print(f"\n{split_name} Split Class Distribution:")
        for r in range(6):
            cnt = dist.get(r, 0)
            pct = cnt / total * 100
            print(f"  Rank {r} ({group_names[r]:<10}): {cnt:<5} ({pct:.2f}%)")
            
    print_dist("Train", y_train)
    print_dist("Val", y_val)
    print_dist("Test", y_test)
    
    print("\nMultimodal alignment and train-val-test split completed successfully.")

if __name__ == "__main__":
    main()
