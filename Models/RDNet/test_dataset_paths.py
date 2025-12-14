"""
測試腳本：檢查資料集載入是否正常
"""
import os
import sys

print("[測試] 檢查資料集路徑...")

base_dir = "d:/DL_term_project/Datasets"

# 測試四個資料集路徑
datasets = [
    ("13700", "syn", "t", "r"),
    ("Berkeley_Real", "blended", "transmission_layer", None),
    ("Nature", "blended", "transmission_layer", None),
    ("unaligned", "blended", "transmission_layer", None)
]

for ds_name, input_folder, t_folder, r_folder in datasets:
    ds_path = os.path.join(base_dir, ds_name)
    input_path = os.path.join(ds_path, input_folder)
    t_path = os.path.join(ds_path, t_folder)
    
    print(f"\n[{ds_name}]")
    print(f"  資料集路徑: {ds_path}")
    print(f"  存在: {os.path.exists(ds_path)}")
    
    if os.path.exists(ds_path):
        print(f"  Input 資料夾: {input_path}")
        print(f"    存在: {os.path.exists(input_path)}")
        if os.path.exists(input_path):
            try:
                files = os.listdir(input_path)
                print(f"    檔案數: {len(files)}")
                if len(files) > 0:
                    print(f"    範例: {files[:3]}")
            except Exception as e:
                print(f"   Error: {e}")
        
        print(f"  T 資料夾: {t_path}")
        print(f"    存在: {os.path.exists(t_path)}")
        
        if r_folder:
            r_path = os.path.join(ds_path, r_folder)
            print(f"  R 資料夾: {r_path}")
            print(f"    存在: {os.path.exists(r_path)}")

print("\n[完成] 資料集路徑檢查")
