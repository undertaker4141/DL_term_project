"""
RDNet 統一訓練腳本
整合多資料集載入與 Windows 優化
"""

import os
import sys
from os.path import join
import random
import numpy as np
from PIL import Image

import torch

# Windows 修復: 禁用 torch.compile (避免 Triton 依賴)
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.disable = True
print("[Windows 優化] 已禁用 torch.compile，使用 eager 模式")

import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset, DataLoader

# RDNet 原始模組
from engine import Engine
from options.net_options.train_options import TrainOptions
from tools import mutils


# ============================================================================
# 資料集類別定義 (內聯以避免 gitignore 阻擋)
# ============================================================================

class UnifiedDSRDataset(Dataset):
    """
    統一的反射移除資料集載入器
    支援多種資料夾結構與動態反射層計算
    """
    
    def __init__(self, datadir, subfolders=None, fns=None, compute_r=False, 
                 size=None, enable_transforms=False, load_size=224, 
                 crop_size=224, if_align=False):
        super().__init__()
        
        self.datadir = datadir
        self.compute_r = compute_r
        self.enable_transforms = enable_transforms
        self.load_size = load_size
        self.crop_size = crop_size
        self.if_align = if_align
        
        # 設定預設子資料夾名稱
        if subfolders is None:
            subfolders = {
                'input': 'blended',
                'target_t': 'transmission_layer',
                'target_r': 'reflection_layer'
            }
        
        self.input_dir = join(datadir, subfolders['input'])
        self.target_t_dir = join(datadir, subfolders['target_t'])
        
        # 只有在不計算反射層時才需要反射層資料夾
        if not compute_r and 'target_r' in subfolders:
            self.target_r_dir = join(datadir, subfolders['target_r'])
        else:
            self.target_r_dir = None
        
        # 讀取檔案列表
        if fns is not None:
            self.fns = fns
        else:
            self.fns = self._get_file_list(self.input_dir)
        
        # 限制資料集大小
        if size is not None:
            self.fns = self.fns[:size]
        
        print(f'[UnifiedDSRDataset] 載入 {len(self.fns)} 張圖片')
        print(f'  - 輸入: {self.input_dir}')
        print(f'  - 傳輸層: {self.target_t_dir}')
        print(f'  - 計算 R: {self.compute_r}')
    
    def _get_file_list(self, directory):
        """取得目錄中的所有圖片檔案"""
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        files = []
        for f in os.listdir(directory):
            if any(f.lower().endswith(ext) for ext in extensions):
                files.append(f)
        return sorted(files)
    
    def __len__(self):
        return len(self.fns)
    
    def __getitem__(self, index):
        fn = self.fns[index]
        
        # 讀取輸入圖片與傳輸層
        input_path = join(self.input_dir, fn)
        target_t_path = join(self.target_t_dir, fn)
        
        input_img = self._load_image(input_path)
        target_t = self._load_image(target_t_path)
        
        # 讀取或計算反射層
        if self.compute_r:
            # 動態計算: R = Input - T
            target_r = np.clip(input_img.astype(np.float32) - target_t.astype(np.float32), 0, 255).astype(np.uint8)
        else:
            target_r_path = join(self.target_r_dir, fn)
            target_r = self._load_image(target_r_path)
        
        # 資料增強
        if self.enable_transforms:
            input_img, target_t, target_r = self._apply_transforms(input_img, target_t, target_r)
        
        # 轉換為 Tensor (RDNet 預期 [0, 1] 範圍)
        input_tensor = self._to_tensor(input_img)
        target_t_tensor = self._to_tensor(target_t)
        target_r_tensor = self._to_tensor(target_r)
        
        return {
            'input': input_tensor,
            'target_t': target_t_tensor,
            'target_r': target_r_tensor,
            'fn': fn
        }
    
    def _load_image(self, path):
        """載入圖片並轉換為 numpy array"""
        img = Image.open(path).convert('RGB')
        return np.array(img)
    
    def _apply_transforms(self, input_img, target_t, target_r):
        """應用資料增強 (統一隨機種子確保三張圖片使用相同變換)"""
        seed = random.randint(0, 2**31)
        
        def transform_single(img, seed):
            random.seed(seed)
            np.random.seed(seed)
            
            # Resize
            img = Image.fromarray(img)
            img = img.resize((self.load_size, self.load_size), Image.BICUBIC)
            
            # Random Crop
            if self.crop_size < self.load_size:
                i = random.randint(0, self.load_size - self.crop_size)
                j = random.randint(0, self.load_size - self.crop_size)
                img = img.crop((j, i, j + self.crop_size, i + self.crop_size))
            
            # Random Flip
            if random.random() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            
            return np.array(img)
        
        input_img = transform_single(input_img, seed)
        target_t = transform_single(target_t, seed)
        target_r = transform_single(target_r, seed)
        
        return input_img, target_t, target_r
    
    def _to_tensor(self, img):
        """轉換為 PyTorch Tensor (歸一化到 [0, 1])"""
        img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        return img


class FusionDataset(Dataset):
    """混合多個資料集進行訓練"""
    
    def __init__(self, datasets, fusion_ratio):
        super().__init__()
        
        assert len(datasets) == len(fusion_ratio), "資料集數量與比例不符"
        assert abs(sum(fusion_ratio) - 1.0) < 1e-6, "混合比例總和必須為 1.0"
        
        self.datasets = datasets
        self.fusion_ratio = fusion_ratio
        
        # 使用最大資料集的長度
        self.total_length = max(len(ds) for ds in datasets)
        
        print('[FusionDataset] 混合資料集資訊:')
        for i, (ds, ratio) in enumerate(zip(datasets, fusion_ratio)):
            print(f'  Dataset {i+1}: {len(ds):6d} 張, 比例 {ratio:.1%}')
        print(f'  有效 Epoch 長度: {self.total_length}')
    
    def __len__(self):
        return self.total_length
    
    def __getitem__(self, index):
        # 根據比例隨機選擇資料集
        r = random.random()
        cumsum = 0
        for ds, ratio in zip(self.datasets, self.fusion_ratio):
            cumsum += ratio
            if r < cumsum:
                idx = index % len(ds)
                return ds[idx]
        
        # 兜底
        return self.datasets[0][index % len(self.datasets[0])]


# ============================================================================
# 主訓練流程
# ============================================================================

def main():
    # Windows 多進程支援
    if __name__ != '__main__':
        return
    
    # 解析參數
    opt = TrainOptions().parse()
    cudnn.benchmark = True
    
    # 設定基本參數
    opt.lambda_gan = 0  # RDNet 預設不使用 GAN Loss
    opt.display_id = 0  # 關閉 Visdom
    
    # ========================================
    # 資料集路徑設定 (與 DExNet, RefDet 共用)
    # ========================================
    base_dir = opt.base_dir if hasattr(opt, 'base_dir') else 'd:/DL_term_project/Datasets'
    training_dir = join(base_dir, 'training set')
    
    # Dataset 1: 13700 合成資料 (含真實 R)
    dataset_syn = UnifiedDSRDataset(
        datadir=join(training_dir, 'training set 1_13700'),
        subfolders={'input': 'syn', 'target_t': 't', 'target_r': 'r'},
        compute_r=False,  # 有真實 R
        enable_transforms=True,
        load_size=int(opt.loadSize.split(',')[0]) if hasattr(opt, 'loadSize') else 256,
        crop_size=int(opt.fineSize.split(',')[0]) if hasattr(opt, 'fineSize') else 224,
        size=opt.max_dataset_size
    )
    
    # Dataset 2: Berkeley Real (需計算 R)
    dataset_real = UnifiedDSRDataset(
        datadir=join(training_dir, 'training set 2_Berkeley_Real'),
        subfolders={'input': 'blended', 'target_t': 'transmission_layer'},
        compute_r=True,  # 動態計算 R
        enable_transforms=True,
        load_size=int(opt.loadSize.split(',')[0]) if hasattr(opt, 'loadSize') else 256,
        crop_size=int(opt.fineSize.split(',')[0]) if hasattr(opt, 'fineSize') else 224
    )
    
    # Dataset 3: Nature (需計算 R)
    dataset_nature = UnifiedDSRDataset(
        datadir=join(training_dir, 'training set 3_Nature'),
        subfolders={'input': 'blended', 'target_t': 'transmission_layer'},
        compute_r=True,
        enable_transforms=True,
        load_size=int(opt.loadSize.split(',')[0]) if hasattr(opt, 'loadSize') else 256,
        crop_size=int(opt.fineSize.split(',')[0]) if hasattr(opt, 'fineSize') else 224
    )
    
    # Dataset 4: Unaligned (需計算 R)
    dataset_unaligned = UnifiedDSRDataset(
        datadir=join(training_dir, 'training set 4_unaligned_train250'),
        subfolders={'input': 'blended', 'target_t': 'transmission_layer'},
        compute_r=True,
        enable_transforms=True,
        load_size=int(opt.loadSize.split(',')[0]) if hasattr(opt, 'loadSize') else 256,
        crop_size=int(opt.fineSize.split(',')[0]) if hasattr(opt, 'fineSize') else 224
    )
    
    # 混合資料集 (比例 0.4 : 0.2 : 0.2 : 0.2)
    train_dataset_fusion = FusionDataset(
        datasets=[dataset_syn, dataset_real, dataset_nature, dataset_unaligned],
        fusion_ratio=[0.4, 0.2, 0.2, 0.2]
    )
    
    # DataLoader (Windows 優化)
    train_dataloader = DataLoader(
        train_dataset_fusion,
        batch_size=opt.batchSize,
        shuffle=True,
        num_workers=opt.nThreads,
        pin_memory=True,
        prefetch_factor=2 if opt.nThreads > 0 else None,  # 強制預取2個batch
        persistent_workers=True if opt.nThreads > 0 else False  # 駐留 workers
    )
    
    # ========================================
    # 評估資料集 (使用 RDNet 原始格式)
    # ========================================
    from data.dataset_sir import DSRTestDataset
    from data.image_folder import read_fns
    
    datadir_test = join(base_dir, 'testing set')
    
    eval_dataset_real = DSRTestDataset(
        join(datadir_test, f'real20_{opt.real20_size}'),
        fns=read_fns('data/real_test.txt'),
        if_align=opt.if_align
    )
    
    eval_dataset_solidobject = DSRTestDataset(
        join(datadir_test, 'SIR2/SolidObjectDataset'),
        if_align=opt.if_align
    )
    
    eval_dataset_postcard = DSRTestDataset(
        join(datadir_test, 'SIR2/PostcardDataset'),
        if_align=opt.if_align
    )
    
    eval_dataset_wild = DSRTestDataset(
        join(datadir_test, 'SIR2/WildSceneDataset'),
        if_align=opt.if_align
    )
    
    # 評估 DataLoader
    eval_dataloader_real = DataLoader(
        eval_dataset_real, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True
    )
    eval_dataloader_solidobject = DataLoader(
        eval_dataset_solidobject, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True
    )
    eval_dataloader_postcard = DataLoader(
        eval_dataset_postcard, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True
    )
    eval_dataloader_wild = DataLoader(
        eval_dataset_wild, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True
    )
    
    # ========================================
    # 初始化訓練引擎
    # ========================================
    
    # Windows 優化: 啟用混合精度訓練 (AMP)
    print('[優化] 啟用 AMP 混合精度訓練')
    opt.use_amp = True  # 標記啟用 AMP
    
    engine = Engine(
        opt,
        eval_dataset_real,
        eval_dataset_solidobject,
        eval_dataset_postcard,
        eval_dataloader_wild
    )
    
    # Windows 優化: 凍結 VGG Loss Network (節省顯存)
    if hasattr(engine.model, 'vgg') and engine.model.vgg is not None:
        print('[優化] 凍結 VGG Perceptual Loss Network')
        for param in engine.model.vgg.parameters():
            param.requires_grad = False
        engine.model.vgg.eval()

    
    result_dir = join(f'./experiment/{opt.name}/results', mutils.get_formatted_time())
    
    # ========================================
    # 訓練迴圈
    # ========================================
    print('\n' + '='*60)
    print('開始訓練 RDNet')
    print('='*60)
    print(f'資料集: 13700(40%) + Berkeley(20%) + Nature(20%) + Unaligned(20%)')
    print(f'Batch Size: {opt.batchSize}')
    print(f'Epochs: {opt.nEpochs}')
    print(f'Learning Rate: {opt.lr}')
    print('='*60 + '\n')
    
    while engine.epoch <= opt.nEpochs:
        print(f'\n[Epoch {engine.epoch}/{opt.nEpochs}]')
        engine.train(train_dataloader)
    
    print('\n訓練完成！')


if __name__ == '__main__':
    main()
