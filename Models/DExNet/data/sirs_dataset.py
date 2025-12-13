import math
import os.path
import os.path
import random
from os.path import join

import cv2
import numpy as np
import torch.utils.data
import torchvision.transforms.functional as TF
from PIL import Image
from scipy.signal import convolve2d

from data.image_folder import make_dataset
from data.torchdata import Dataset as BaseDataset
from data.transforms import to_tensor


def scale_width(img, target_width):
    # [修改] 將函數名稱從 __scale_width 改為 scale_width 以避免命名範圍問題
    # [原代碼]
    # def __scale_width(img, target_width):

    ow, oh = img.size
    if (ow == target_width):
        return img
    w = target_width
    h = int(target_width * oh / ow)
    h = math.ceil(h / 2.) * 2  # round up to even
    return img.resize((w, h), Image.BICUBIC)


def scale_height(img, target_height):
    # [修改] 將函數名稱從 __scale_height 改為 scale_height 以避免命名範圍問題
    # [原代碼]
    # def __scale_height(img, target_height):

    ow, oh = img.size
    if (oh == target_height):
        return img
    h = target_height
    w = int(target_height * ow / oh)
    w = math.ceil(w / 2.) * 2
    return img.resize((w, h), Image.BICUBIC)


def paired_data_transforms(img_1, img_2, unaligned_transforms=False):
    def get_params(img, output_size):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return i, j, th, tw

    target_size = int(random.randint(224, 448) / 2.) * 2
    ow, oh = img_1.size
    if ow >= oh:
        img_1 = scale_height(img_1, target_size)
        img_2 = scale_height(img_2, target_size)
    else:
        img_1 = scale_width(img_1, target_size)
        img_2 = scale_width(img_2, target_size)

    if random.random() < 0.5:
        img_1 = TF.hflip(img_1)
        img_2 = TF.hflip(img_2)

    if random.random() < 0.5:
        angle = random.choice([90, 180, 270])
        img_1 = TF.rotate(img_1, angle)
        img_2 = TF.rotate(img_2, angle)

    i, j, h, w = get_params(img_1, (224, 224))
    img_1 = TF.crop(img_1, i, j, h, w)

    if unaligned_transforms:
        # print('random shift')
        i_shift = random.randint(-10, 10)
        j_shift = random.randint(-10, 10)
        i += i_shift
        j += j_shift

    img_2 = TF.crop(img_2, i, j, h, w)

    return img_1, img_2


class ReflectionSynthesis(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.
        R_ = np.asarray(R_, np.float32) / 255.

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode='same')

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        T, R = a * T_, b * R_

        if random.random() < 0.7:
            I = T + R - T * R
        else:
            I = T + R
            if np.max(I) > 1:
                m = I[I > 1]
                m = (np.mean(m) - 1) * 1.3
                I = np.clip(T + np.clip(R - m, 0, 1), 0, 1)

        return T_, R_, I

class ReflectionSynthesis_w_ab(object):
    def __init__(self):
        # Kernel Size of the Gaussian Blurry
        self.kernel_sizes = [5, 7, 9, 11]
        self.kernel_probs = [0.1, 0.2, 0.3, 0.4]

        # Sigma of the Gaussian Blurry
        self.sigma_range = [2, 5]
        self.alpha_range = [0.8, 1.0]
        self.beta_range = [0.4, 1.0]

    def __call__(self, T_, R_):
        T_ = np.asarray(T_, np.float32) / 255.
        R_ = np.asarray(R_, np.float32) / 255.

        kernel_size = np.random.choice(self.kernel_sizes, p=self.kernel_probs)
        sigma = np.random.uniform(self.sigma_range[0], self.sigma_range[1])
        kernel = cv2.getGaussianKernel(kernel_size, sigma)
        kernel2d = np.dot(kernel, kernel.T)
        for i in range(3):
            R_[..., i] = convolve2d(R_[..., i], kernel2d, mode='same')

        a = np.random.uniform(self.alpha_range[0], self.alpha_range[1])
        b = np.random.uniform(self.beta_range[0], self.beta_range[1])
        T, R = a * T_, b * R_

        if random.random() < 0.7:
            I = T + R - T * R
        else:
            I = T + R
            if np.max(I) > 1:
                m = I[I > 1]
                m = (np.mean(m) - 1) * 1.3
                I = np.clip(T + np.clip(R - m, 0, 1), 0, 1)

        return T, R, I


class DataLoader(torch.utils.data.DataLoader):
    def __init__(self, dataset, batch_size, shuffle, *args, **kwargs):
        super(DataLoader, self).__init__(dataset, batch_size, shuffle, *args, **kwargs)
        self.shuffle = shuffle

    def reset(self):
        if self.shuffle:
            print('Reset Dataset...')
            self.dataset.reset()


class DSRDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, enable_transforms=True):
        super(DSRDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.enable_transforms = enable_transforms
        sortkey = lambda key: os.path.split(key)[-1]
        self.paths = sorted(make_dataset(datadir, fns), key=sortkey)
        if size is not None:
            self.paths = np.random.choice(self.paths, size)

        self.syn_model = ReflectionSynthesis()
        self.reset(shuffle=False)

    def reset(self, shuffle=True):
        if shuffle:
            random.shuffle(self.paths)
        num_paths = len(self.paths) // 2
        self.B_paths = self.paths[0:num_paths]
        self.R_paths = self.paths[num_paths:2 * num_paths]

    def data_synthesis(self, t_img, r_img):
        if self.enable_transforms:
            t_img, r_img = paired_data_transforms(t_img, r_img)

        t_img, r_img, m_img = self.syn_model(t_img, r_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)

        return B, R, M

    def __getitem__(self, index):
        index_B = index % len(self.B_paths)
        index_R = index % len(self.R_paths)

        B_path = self.B_paths[index_B]
        R_path = self.R_paths[index_R]

        t_img = Image.open(B_path).convert('RGB')
        r_img = Image.open(R_path).convert('RGB')

        B, R, M = self.data_synthesis(t_img, r_img)
        fn = os.path.basename(B_path)
        return {'input': M, 'target_t': B, 'target_r': R, 'fn': fn, 'real': False}

    def __len__(self):
        if self.size is not None:
            return min(max(len(self.B_paths), len(self.R_paths)), self.size)
        else:
            return max(len(self.B_paths), len(self.R_paths))

class UnifiedDSRDataset(BaseDataset):
    # [新增] 統一的資料集類別，支援自定義資料夾名稱與自動計算反射層
    def __init__(self, datadir, fns=None, size=None, enable_transforms=True,
                 subfolders=None, compute_r=False):
        super(UnifiedDSRDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.enable_transforms = enable_transforms
        self.compute_r = compute_r
        
        # Default subfolder names
        # [新增] 設定預設或自定義的子資料夾名稱
        self.subfolders = subfolders if subfolders else {
            'input': 'syn',
            't': 't',
            'r': 'r'
        }
        
        # Determine valid filenames (intersection of available files in required folders)
        input_dir = join(datadir, self.subfolders['input'])
        t_dir = join(datadir, self.subfolders['t'])
        
        if not os.path.exists(input_dir) or not os.path.exists(t_dir):
             print(f"Warning: Directories not found in {datadir}")
             self.paths = []
             return

        input_fns = set(os.listdir(input_dir))
        t_fns = set(os.listdir(t_dir))
        valid_fns = input_fns.intersection(t_fns)
        
        if not compute_r:
            r_dir = join(datadir, self.subfolders['r'])
            if os.path.exists(r_dir):
                r_fns = set(os.listdir(r_dir))
                valid_fns = valid_fns.intersection(r_fns)
            else:
                 print(f"Warning: Reflection directory not found in {datadir}")
                 self.paths = []
                 return

        if fns is not None:
            valid_fns = valid_fns.intersection(set(fns))

        sortkey = lambda key: os.path.split(key)[-1]
        self.paths = sorted(list(valid_fns), key=sortkey)
        
        if size is not None:
            # If size is larger than available data, we might want to repeat or just take all?
            # Existing code samples random subset if size is specified.
            if len(self.paths) > size:
                self.paths = np.random.choice(self.paths, size, replace=False).tolist()

        self.reset(shuffle=False)

    def reset(self, shuffle=True):
        if shuffle:
            random.shuffle(self.paths)

    def __getitem__(self, index):
        fn = self.paths[index % len(self.paths)]
        
        input_path = join(self.datadir, self.subfolders['input'], fn)
        t_path = join(self.datadir, self.subfolders['t'], fn)
        
        input_img = Image.open(input_path).convert('RGB')
        t_img = Image.open(t_path).convert('RGB')
        
        if not self.compute_r:
            r_path = join(self.datadir, self.subfolders['r'], fn)
            r_img = Image.open(r_path).convert('RGB')
        else:
            # Placeholder, will compute later after transforms or just use dummy
            # Actually, to use paired_data_transforms, we need 2 images.
            # If we compute R = I - T, we should do it after transforms to ensure alignment?
            # Or we can treat I and T as the pair for transforms.
            # But wait, paired_data_transforms takes 2 images.
            # If we have R, we usually transform (T, R) and synthesize I?
            # No, this dataset is "Pre-synthesized" or "Real".
            # So we have (I, T, R).
            # We need to apply the SAME transform to all 3.
            # The existing `paired_data_transforms` only takes 2 images.
            # We need to modify it or create a wrapper to transform 3 images.
            # OR, since I is already synthesized from T and R (or captured together),
            # we must transform them identically.
            pass

        # Handling transforms for 3 images (I, T, R)
        # We can hack `paired_data_transforms` to accept a list or handle 3 images.
        # Or just use functional transforms with same params.
        
        if self.enable_transforms:
             # Generate random params
             target_size = int(random.randint(224, 448) / 2.) * 2
             
             # Resize
             ow, oh = input_img.size
             if ow >= oh:
                 input_img = scale_height(input_img, target_size)
                 t_img = scale_height(t_img, target_size)
                 if not self.compute_r: r_img = scale_height(r_img, target_size)
             else:
                 input_img = scale_width(input_img, target_size)
                 t_img = scale_width(t_img, target_size)
                 if not self.compute_r: r_img = scale_width(r_img, target_size)

             # Flip
             if random.random() < 0.5:
                 input_img = TF.hflip(input_img)
                 t_img = TF.hflip(t_img)
                 if not self.compute_r: r_img = TF.hflip(r_img)

             # Rotate
             if random.random() < 0.5:
                 angle = random.choice([90, 180, 270])
                 input_img = TF.rotate(input_img, angle)
                 t_img = TF.rotate(t_img, angle)
                 if not self.compute_r: r_img = TF.rotate(r_img, angle)
             
             # Crop
             # Get params from input_img
             w, h = input_img.size
             th, tw = 224, 224
             if w == tw and h == th:
                 i, j = 0, 0
             else:
                 i = random.randint(0, h - th)
                 j = random.randint(0, w - tw)
             
             input_img = TF.crop(input_img, i, j, th, tw)
             t_img = TF.crop(t_img, i, j, th, tw)
             if not self.compute_r: r_img = TF.crop(r_img, i, j, th, tw)

        # Convert to tensor
        B = TF.to_tensor(input_img)
        T = TF.to_tensor(t_img)
        
        if self.compute_r:
            # [新增] 若 compute_r 為 True，則自動計算反射層 R = Input - T
            # 並將數值限制在 0 到 1 之間
            R = torch.clamp(B - T, 0, 1)
        else:
            R = TF.to_tensor(r_img)

        return {'input': B, 'target_t': T, 'target_r': R, 'fn': fn, 'real': True}

    def __len__(self):
        return len(self.paths)


class DSRTestDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, enable_transforms=False, unaligned_transforms=False,
                 round_factor=1, flag=None, if_align=False):
        super(DSRTestDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = fns or os.listdir(join(datadir, 'blended'))
        self.enable_transforms = enable_transforms
        self.unaligned_transforms = unaligned_transforms
        self.round_factor = round_factor
        self.flag = flag
        self.if_align = if_align

        if size is not None:
            self.fns = self.fns[:size]

    def align(self, x1, x2):
        h, w = x1.height, x1.width
        h, w = h // 32 * 32, w // 32 * 32
        x1 = x1.resize((w, h))
        x2 = x2.resize((w, h))
        return x1, x2

    def __getitem__(self, index):
        fn = self.fns[index]

        t_img = Image.open(join(self.datadir, 'transmission_layer', fn)).convert('RGB')
        m_img = Image.open(join(self.datadir, 'blended', fn)).convert('RGB')

        if self.if_align:
            t_img, m_img = self.align(t_img, m_img)

        if self.enable_transforms:
            t_img, m_img = paired_data_transforms(t_img, m_img, self.unaligned_transforms)

        B = TF.to_tensor(t_img)
        M = TF.to_tensor(m_img)

        dic = {'input': M, 'target_t': B, 'fn': fn, 'real': True, 'target_r': M - B}
        if self.flag is not None:
            dic.update(self.flag)
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class SIRTestDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None, if_align=False):
        super(SIRTestDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = fns or os.listdir(join(datadir, 'blended'))
        self.if_align = if_align

        if size is not None:
            self.fns = self.fns[:size]

    def align(self, x1, x2, x3):
        h, w = x1.height, x1.width
        h, w = h // 32 * 32, w // 32 * 32
        x1 = x1.resize((w, h))
        x2 = x2.resize((w, h))
        x3 = x3.resize((w, h))
        return x1, x2, x3

    def __getitem__(self, index):
        fn = self.fns[index]

        t_img = Image.open(join(self.datadir, 'transmission_layer', fn)).convert('RGB')
        r_img = Image.open(join(self.datadir, 'reflection_layer', fn)).convert('RGB')
        m_img = Image.open(join(self.datadir, 'blended', fn)).convert('RGB')

        if self.if_align:
            t_img, r_img, m_img = self.align(t_img, r_img, m_img)

        B = TF.to_tensor(t_img)
        R = TF.to_tensor(r_img)
        M = TF.to_tensor(m_img)

        dic = {'input': M, 'target_t': B, 'fn': fn, 'real': True, 'target_r': R, 'target_r_hat': M - B}
        return dic

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class RealDataset(BaseDataset):
    def __init__(self, datadir, fns=None, size=None):
        super(RealDataset, self).__init__()
        self.size = size
        self.datadir = datadir
        self.fns = fns or os.listdir(join(datadir))

        if size is not None:
            self.fns = self.fns[:size]

    def align(self, x):
        h, w = x.height, x.width
        h, w = h // 32 * 32, w // 32 * 32
        x = x.resize((w, h))
        return x

    def __getitem__(self, index):
        fn = self.fns[index]
        B = -1
        m_img = Image.open(join(self.datadir, fn)).convert('RGB')
        M = to_tensor(self.align(m_img))
        data = {'input': M, 'target_t': B, 'fn': fn}
        return data

    def __len__(self):
        if self.size is not None:
            return min(len(self.fns), self.size)
        else:
            return len(self.fns)


class FusionDataset(BaseDataset):
    def __init__(self, datasets, fusion_ratios=None):
        self.datasets = datasets
        self.size = sum([len(dataset) for dataset in datasets])
        self.fusion_ratios = fusion_ratios or [1. / len(datasets)] * len(datasets)
        print('[i] using a fusion dataset: %d %s imgs fused with ratio %s' % (
            self.size, [len(dataset) for dataset in datasets], self.fusion_ratios))

    def reset(self):
        for dataset in self.datasets:
            dataset.reset()

    def __getitem__(self, index):
        residual = 1
        for i, ratio in enumerate(self.fusion_ratios):
            if random.random() < ratio / residual or i == len(self.fusion_ratios) - 1:
                dataset = self.datasets[i]
                return dataset[index % len(dataset)]
            residual -= ratio

    def __len__(self):
        return self.size
