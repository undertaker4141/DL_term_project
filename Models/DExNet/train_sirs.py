import os
from os.path import join

import torch.backends.cuda
import torch.backends.cudnn as cudnn

import data.sirs_dataset as datasets
import util.util as util
from data.image_folder import read_fns
from engine import Engine
from options.net_options.train_options import TrainOptions
from tools import mutils
from math import cos, pi


if __name__ == '__main__':
    opt = TrainOptions().parse()
    print(opt)
    if torch.cuda.is_available():
        # [新增] 檢查 CUDA 是否可用，僅在有 GPU 時設定 cudnn
        # [原代碼]
        # cudnn.benchmark = False
        # torch.backends.cuda.matmul.allow_tf32 = True
        cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True

    opt.display_freq = 10

    if opt.debug:
        opt.display_id = 1
        opt.display_freq = 1
        opt.print_freq = 20
        opt.nEpochs = 40
        opt.max_dataset_size = 9999
        opt.no_log = False
        opt.nThreads = 0
        opt.decay_iter = 0
        opt.serial_batches = True
        opt.no_flip = True

    # modify the following code to
    # datadir = os.path.join(os.path.expanduser('~'), 'datasets/reflection-removal')
    datadir = os.path.join(opt.base_dir)

    # [新增] 設定資料集路徑 (Set 1, 2, 3, 4)
    # [原代碼]
    # datadir_syn = join(datadir, 'syn')
    # datadir_real = join(datadir, 'real')
    # datadir_nature = join(datadir, 'nature')

    datadir_set1 = join(opt.base_dir, 'training set/training set 1_13700')
    datadir_set2 = join(opt.base_dir, 'training set/training set 2_Berkeley_Real')
    datadir_set3 = join(opt.base_dir, 'training set/training set 3_Nature')
    datadir_set4 = join(opt.base_dir, 'training set/training set 4_unaligned_train250')

    # [修改] 使用 UnifiedDSRDataset 載入各個資料集
    # Set 1: 合成資料 (syn, t, r) -> 包含反射層 GT
    # [原代碼]
    # train_dataset_syn = datasets.DSRDataset_w_ab(
    #     datadir_syn, size=opt.max_dataset_size, enable_transforms=True)
    train_dataset_1 = datasets.UnifiedDSRDataset(
        datadir_set1, size=opt.max_dataset_size, enable_transforms=True,
        subfolders={'input': 'syn', 't': 't', 'r': 'r'}, compute_r=False)

    # Set 2: 真實資料 (blended, transmission_layer, reflection_layer) -> 自動計算 R (空資料夾)
    # [原代碼]
    # train_dataset_real = datasets.DSRDataset_w_ab(
    #     datadir_real, enable_transforms=True)
    train_dataset_2 = datasets.UnifiedDSRDataset(
        datadir_set2, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer', 'r': 'reflection_layer'}, compute_r=True)

    # Set 3: 自然資料 (blended, transmission_layer, reflection_layer) -> 自動計算 R (空資料夾)
    # [原代碼]
    # train_dataset_nature = datasets.DSRDataset_w_ab(
    #     datadir_nature, enable_transforms=True)
    train_dataset_3 = datasets.UnifiedDSRDataset(
        datadir_set3, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer', 'r': 'reflection_layer'}, compute_r=True)

    # Set 4: 未對齊資料 (blended, transmission_layer, 無 reflection) -> 自動計算 R
    train_dataset_4 = datasets.UnifiedDSRDataset(
        datadir_set4, enable_transforms=True,
        subfolders={'input': 'blended', 't': 'transmission_layer'}, compute_r=True)

    # [新增] 建立 FusionDataset，混合所有資料集，比例為 [0.4, 0.2, 0.2, 0.2]
    # [原代碼]
    # train_dataset_fusion = datasets.FusionDataset([train_dataset_syn, train_dataset_real, train_dataset_nature], [0.1, 0.1, 0.1])
    train_dataset_fusion = datasets.FusionDataset(
        [train_dataset_1, train_dataset_2, train_dataset_3, train_dataset_4],
        [0.4, 0.2, 0.2, 0.2])


    # [修改] 優化資料載入：加入 prefetch_factor 和 persistent_workers
    # [原代碼]
    # train_dataloader_fusion = datasets.DataLoader(
    #     train_dataset_fusion, batch_size=opt.batchSize, shuffle=not opt.serial_batches,
    #     num_workers=opt.nThreads, pin_memory=True)
    train_dataloader_fusion = datasets.DataLoader(
        train_dataset_fusion, batch_size=opt.batchSize, shuffle=not opt.serial_batches,
        num_workers=opt.nThreads, pin_memory=True,
        prefetch_factor=2, persistent_workers=True if opt.nThreads > 0 else False)

    eval_dataset_real = datasets.DSRTestDataset(join(datadir, f'testing set/Berkeley real20_{opt.real20_size}'),
                                                if_align=opt.if_align)
    eval_dataset_solidobject = datasets.DSRTestDataset(join(datadir, 'testing set/SIR2/SolidObjectDataset'),
                                                       if_align=opt.if_align)
    eval_dataset_postcard = datasets.DSRTestDataset(join(datadir, 'testing set/SIR2/PostcardDataset'), if_align=opt.if_align)
    eval_dataset_wild = datasets.DSRTestDataset(join(datadir, 'testing set/SIR2/WildSceneDataset'), if_align=opt.if_align)

    eval_dataloader_real = datasets.DataLoader(
        eval_dataset_real, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True)

    eval_dataloader_solidobject = datasets.DataLoader(
        eval_dataset_solidobject, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True)
    eval_dataloader_postcard = datasets.DataLoader(
        eval_dataset_postcard, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True)

    eval_dataloader_wild = datasets.DataLoader(
        eval_dataset_wild, batch_size=1, shuffle=False,
        num_workers=opt.nThreads, pin_memory=True)

    """Main Loop"""
    engine = Engine(opt)
    result_dir = os.path.join(f'./checkpoints/{opt.name}/results',
                              mutils.get_formatted_time())


    def set_learning_rate(lr):
        for optimizer in engine.model.optimizers:
            print('[i] set learning rate to {}'.format(lr))
            util.set_opt_param(optimizer, 'lr', lr)

    def warmup_cosine(current_epoch, max_epoch, lr_min=0, lr_max=0.1, warmup_epoch = 10):
        if current_epoch < warmup_epoch:
            lr = lr_max * current_epoch / warmup_epoch
        else:
            lr = lr_min + (lr_max-lr_min)*(1 + cos(pi * (current_epoch - warmup_epoch) / (max_epoch - warmup_epoch))) / 2
        for optimizer in engine.model.optimizers:
            print('[i] set learning rate to {}'.format(lr))
            util.set_opt_param(optimizer, 'lr', lr)

    # define training strategy
    engine.model.opt.lambda_gan = 0
    set_learning_rate(opt.lr)



    decay_rate = 0.5
    cosAnnealing = False
    while engine.epoch < opt.nEpochs:
        if cosAnnealing==False:
            if opt.fixed_lr == 0:
                if engine.epoch >= opt.nEpochs * 0.2:
                    engine.model.opt.lambda_gan = 0.01  # gan loss is added
                if engine.epoch >= opt.nEpochs * 0.5:
                    set_learning_rate(opt.lr * decay_rate ** 1)  # 0.5
            else:
                set_learning_rate(opt.fixed_lr)
        else:
            warmup_cosine(engine.epoch+1, opt.nEpochs, lr_min=opt.lr*0.01, lr_max=opt.lr, warmup_epoch=opt.nEpochs*0.1)
        print('random_seed: ', opt.seed)
        engine.train(train_dataloader_fusion)
        
        # [新增] 強制清理顯存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if engine.epoch % 1 == 0:
            save_dir = os.path.join(result_dir, '%03d' % engine.epoch)
            os.makedirs(save_dir, exist_ok=True)
            engine.eval(eval_dataloader_real, dataset_name='testdata_real20', savedir=save_dir, suffix='real20')
            engine.eval(eval_dataloader_solidobject, dataset_name='testdata_solidobject', savedir=save_dir,
                        suffix='solidobject')
            engine.eval(eval_dataloader_postcard, dataset_name='testdata_postcard', savedir=save_dir, suffix='postcard')
            engine.eval(eval_dataloader_wild, dataset_name='testdata_wild', savedir=save_dir, suffix='wild')
