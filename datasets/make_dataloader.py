import torch
from .SiamUAV import SiamUAVCenter, SiamUAV_val
import numpy as np



def make_dataset(opt,train=True):
    if train:
        image_datasets = SiamUAVCenter(opt)
        dataloaders =torch.utils.data.DataLoader(image_datasets,
                                                 batch_size=opt.data_config.batchsize,
                                                 shuffle=True,
                                                 num_workers=opt.data_config.num_worker,
                                                 pin_memory=True,
                                                 # collate_fn=train_collate_fn
                                                 )
        dataset_sizes = {x: len(image_datasets) for x in ['satellite', 'drone']}
        return dataloaders, dataset_sizes

    else:
        try:
            dataset_test = SiamUAV_val(opt)
            if len(dataset_test) > 0:
                dataloaders = torch.utils.data.DataLoader(dataset_test,
                                                          batch_size=opt.data_config.val_batchsize,
                                                          shuffle=False,
                                                          num_workers=opt.data_config.num_worker,
                                                          pin_memory=True)
                # 如果验证集样本数小于2000，则使用所有样本
                subset_size = min(len(dataset_test), 2000)
                indices = np.random.choice(range(len(dataset_test)), subset_size)
                dataset_test_subset = torch.utils.data.Subset(dataset_test, indices)
                dataloaders_sub = torch.utils.data.DataLoader(dataset_test_subset,
                                                          batch_size=opt.data_config.val_batchsize,
                                                          shuffle=False,
                                                          num_workers=opt.data_config.num_worker,
                                                          pin_memory=True)
                return dataloaders, dataloaders_sub
            else:
                # 如果验证集为空，返回训练集的一个子集作为验证集
                dataset_test = SiamUAVCenter(opt)
                dataloaders = torch.utils.data.DataLoader(dataset_test,
                                                          batch_size=opt.data_config.val_batchsize,
                                                          shuffle=False,
                                                          num_workers=opt.data_config.num_worker,
                                                          pin_memory=True)
                subset_size = min(len(dataset_test), 2000)
                indices = np.random.choice(range(len(dataset_test)), subset_size)
                dataset_test_subset = torch.utils.data.Subset(dataset_test, indices)
                dataloaders_sub = torch.utils.data.DataLoader(dataset_test_subset,
                                                          batch_size=opt.data_config.val_batchsize,
                                                          shuffle=False,
                                                          num_workers=opt.data_config.num_worker,
                                                          pin_memory=True)
                return dataloaders, dataloaders_sub
        except Exception as e:
            print(f"Error loading validation set: {e}")
            # 发生错误时，返回训练集的一个子集作为验证集
            dataset_test = SiamUAVCenter(opt)
            dataloaders = torch.utils.data.DataLoader(dataset_test,
                                                      batch_size=opt.data_config.val_batchsize,
                                                      shuffle=False,
                                                      num_workers=opt.data_config.num_worker,
                                                      pin_memory=True)
            subset_size = min(len(dataset_test), 2000)
            indices = np.random.choice(range(len(dataset_test)), subset_size)
            dataset_test_subset = torch.utils.data.Subset(dataset_test, indices)
            dataloaders_sub = torch.utils.data.DataLoader(dataset_test_subset,
                                                      batch_size=opt.data_config.val_batchsize,
                                                      shuffle=False,
                                                      num_workers=opt.data_config.num_worker,
                                                      pin_memory=True)
            return dataloaders, dataloaders_sub




