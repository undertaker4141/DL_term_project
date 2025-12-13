import sys
import os
import torch
from os.path import join

# Add parent directory to path to allow importing modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data.sirs_dataset as datasets

def test_loading():
    datadir = r'd:\DL_term_project\Datasets'
    
    datadir_set1 = join(datadir, 'training set/training set 1_13700')
    datadir_set2 = join(datadir, 'training set/training set 2_Berkeley_Real')
    datadir_set3 = join(datadir, 'training set/training set 3_Nature')
    datadir_set4 = join(datadir, 'training set/training set 4_unaligned_train250')

    print("Testing Set 1...")
    ds1 = datasets.UnifiedDSRDataset(
        datadir_set1, size=10, enable_transforms=True,
        subfolders={'input': 'syn', 't': 't', 'r': 'r'}, compute_r=False)
    print(f"Set 1 length: {len(ds1)}")
    item1 = ds1[0]
    print(f"Set 1 item keys: {item1.keys()}")
    print(f"Set 1 shapes: Input={item1['input'].shape}, T={item1['target_t'].shape}, R={item1['target_r'].shape}")

    print("\nTesting Set 2...")
    ds2 = datasets.UnifiedDSRDataset(
        datadir_set2, size=10, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer', 'r': 'reflection_layer'}, compute_r=True)
    print(f"Set 2 length: {len(ds2)}")
    item2 = ds2[0]
    print(f"Set 2 shapes: Input={item2['input'].shape}, T={item2['target_t'].shape}, R={item2['target_r'].shape}")

    print("\nTesting Set 3...")
    ds3 = datasets.UnifiedDSRDataset(
        datadir_set3, size=10, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer', 'r': 'reflection_layer'}, compute_r=True)
    print(f"Set 3 length: {len(ds3)}")
    item3 = ds3[0]
    print(f"Set 3 shapes: Input={item3['input'].shape}, T={item3['target_t'].shape}, R={item3['target_r'].shape}")

    print("\nTesting Set 4 (Compute R)...")
    ds4 = datasets.UnifiedDSRDataset(
        datadir_set4, size=10, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer'}, compute_r=True)
    print(f"Set 4 length: {len(ds4)}")
    item4 = ds4[0]
    print(f"Set 4 shapes: Input={item4['input'].shape}, T={item4['target_t'].shape}, R={item4['target_r'].shape}")
    
    # Verify R computation
    # R should be roughly Input - T (ignoring clipping for a moment)
    # Since transforms are applied, exact pixel match might be tricky if not careful, 
    # but logically R = clamp(I - T, 0, 1).
    # Let's check mean difference.
    diff = torch.abs(item4['target_r'] - torch.clamp(item4['input'] - item4['target_t'], 0, 1))
    print(f"Set 4 R computation check (mean diff): {diff.mean().item()}")

    print("\nTesting FusionDataset...")
    fusion_ds = datasets.FusionDataset([ds1, ds2, ds3, ds4], [0.4, 0.2, 0.2, 0.2])
    print(f"FusionDataset length: {len(fusion_ds)}")
    
    loader = torch.utils.data.DataLoader(fusion_ds, batch_size=4, shuffle=True)
    for i, batch in enumerate(loader):
        print(f"Batch {i} keys: {batch.keys()}")
        print(f"Batch {i} Input shape: {batch['input'].shape}")
        break

if __name__ == '__main__':
    test_loading()
