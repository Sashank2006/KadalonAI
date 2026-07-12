import os
import shutil
from pathlib import Path

# Path to your combined dataset
dataset_path = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\processed\combined_dataset'

# Original dataset paths (to track which images came from where)
naval_train = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\positives\naval-object-detection\train\images'
naval_val = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\positives\naval-object-detection\valid\images'
naval_test = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\positives\naval-object-detection\test\images'

mines_train = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\positives\underwater-mines-detection\train\images'

brackish_train = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\negatives\brackish\train\images'
brackish_val = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\negatives\brackish\valid\images'
brackish_test = r'C:\Users\sivas\OneDrive\Desktop\AI ML Project\underwater_detection\datasets\raw\negatives\brackish\test\images'

# Get list of original filenames from each dataset
naval_train_files = set([Path(f).stem for f in os.listdir(naval_train) if f.endswith(('.png', '.jpg', '.jpeg'))])
naval_val_files = set([Path(f).stem for f in os.listdir(naval_val) if f.endswith(('.png', '.jpg', '.jpeg'))])
naval_test_files = set([Path(f).stem for f in os.listdir(naval_test) if f.endswith(('.png', '.jpg', '.jpeg'))])

mines_train_files = set([Path(f).stem for f in os.listdir(mines_train) if f.endswith(('.png', '.jpg', '.jpeg'))])

brackish_train_files = set([Path(f).stem for f in os.listdir(brackish_train) if f.endswith(('.png', '.jpg', '.jpeg'))])
brackish_val_files = set([Path(f).stem for f in os.listdir(brackish_val) if f.endswith(('.png', '.jpg', '.jpeg'))])
brackish_test_files = set([Path(f).stem for f in os.listdir(brackish_test) if f.endswith(('.png', '.jpg', '.jpeg'))])

print("=" * 70)
print("CLASS UNIFICATION - YOLO FORMAT")
print("=" * 70)

def unify_labels(split_name, original_files_dict):
    """
    split_name: 'train', 'valid', or 'test' (actual folder name)
    original_files_dict: dict with dataset names as keys, sets of filenames as values
    """
    labels_path = os.path.join(dataset_path, 'labels', split_name)
    
    if not os.path.exists(labels_path):
        print(f"  ⚠️  Path not found: {labels_path}")
        return 0, 0, 0
    
    processed = 0
    threat_count = 0
    nonthreat_count = 0
    
    for label_file in os.listdir(labels_path):
        if not label_file.endswith('.txt'):
            continue
        
        file_stem = Path(label_file).stem
        label_filepath = os.path.join(labels_path, label_file)
        
        # Determine which dataset this image came from
        dataset_type = None
        new_class = None
        
        # Check if it's from Naval
        if file_stem in original_files_dict.get('naval', set()):
            dataset_type = 'THREAT (Naval)'
            new_class = 1
        # Check if it's from Mines
        elif file_stem in original_files_dict.get('mines', set()):
            dataset_type = 'THREAT (Mines)'
            new_class = 1
        # Check if it's from Brackish
        elif file_stem in original_files_dict.get('brackish', set()):
            dataset_type = 'NON-THREAT (Brackish)'
            new_class = 0
        else:
            print(f"  ⚠️  WARNING: {label_file} - unknown origin")
            continue
        
        # Read original label
        with open(label_filepath, 'r') as f:
            lines = f.readlines()
        
        # Rewrite labels with new class
        modified_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 5:  # class + 4 bbox coordinates
                # Replace first element (class) with new_class
                parts[0] = str(new_class)
                modified_lines.append(' '.join(parts) + '\n')
        
        # Write back
        with open(label_filepath, 'w') as f:
            f.writelines(modified_lines)
        
        processed += 1
        if new_class == 1:
            threat_count += 1
        else:
            nonthreat_count += 1
    
    return processed, threat_count, nonthreat_count

# Process each split - use actual folder names
splits_map = {
    'train': ('train', naval_train_files, mines_train_files, brackish_train_files),
    'valid': ('valid', naval_val_files, set(), brackish_val_files),
    'test': ('test', naval_test_files, set(), brackish_test_files)
}

for split_key, (split_folder, naval_files, mines_files, brackish_files) in splits_map.items():
    original_files = {
        'naval': naval_files,
        'mines': mines_files,
        'brackish': brackish_files
    }
    
    processed, threat_count, nonthreat_count = unify_labels(split_folder, original_files)
    
    if processed > 0:
        print(f"\n{split_folder.upper()} split:")
        print(f"  Total labels processed: {processed}")
        print(f"  Threat objects (class=1): {threat_count}")
        print(f"  Non-threat objects (class=0): {nonthreat_count}")

print("\n" + "=" * 70)
print("✅ CLASS UNIFICATION COMPLETE")
print("=" * 70)
print("\nAll labels now use:")
print("  0 = non-threat (fish, crabs, jellyfish, etc)")
print("  1 = threat-like (naval mines, underwater mines)")