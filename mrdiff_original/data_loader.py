# File: data_loader.py
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler 
import warnings

warnings.filterwarnings('ignore')

class Dataset_ETT_Hour(Dataset):
    """ ETT data loading logic based on authors' etth_dataloader.py """
    def __init__(self, args, flag='train'):
        
        self.args = args
        self.seq_len = args.seq_len
        self.label_len = args.label_len
        self.pred_len = args.pred_len
            
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        
        self.features = args.features
        self.target = args.target # Typically 'OT'
        self.scale = args.use_window_normalization # True if normalization is intended
        
        self.root_path = args.root_path
        self.data_path = args.data_path
        
        self.__read_data__()

    def __read_data__(self):
        # Global Scaling (Used for inverse transform)
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # ETT standard split
        if self.args.dataset.startswith('ETT'):
            border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
            border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        else:
            # Standard 70/10/20 train/val/test split for general datasets
            data_len = len(df_raw)
            train_size = int(data_len * 0.7)
            val_size = int(data_len * 0.1)
            test_size = data_len - train_size - val_size
            
            # Note: We use seq_len and pred_len to adjust borders for safe indexing
            # Train: [0, train_size)
            # Val: [train_size - seq_len, train_size + val_size)
            # Test: [train_size + val_size - seq_len, data_len)
            border1s = [0, train_size - self.seq_len, train_size + val_size - self.seq_len]
            border2s = [train_size, train_size + val_size, data_len]

        
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        # --- Date Column Handling and Feature Selection ---
        
        df_data = df_raw.drop(columns=['date'])


        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            # Univariate case: selects only the target column ('OT')
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        
        # History (X_0)
        seq_x = self.data_x[s_begin:s_end]
        
        # Future ground truth (Y_0)
        seq_y = self.data_y[s_end:s_end + self.pred_len] 
        
        return torch.tensor(seq_x, dtype=torch.float32), torch.tensor(seq_y, dtype=torch.float32)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

def get_dataloader(args, flag):
    data_set = Dataset_ETT_Hour(args, flag)
    
    shuffle_flag = True if flag == 'train' else False
    drop_last = True
    batch_size = args.batch_size if flag == 'train' or flag == 'val' else args.test_batch_size
    
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )
    return data_set, data_loader