import os
import numpy as np
import pandas as pd
import glob
import re
import zlib
import torch
from torch.utils.data import Dataset
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
from data_provider.uea import subsample, interpolate_missing, Normalizer
try:
    from sktime.datasets import load_from_tsfile_to_dataframe
except ImportError:  # only needed by UEAloader
    load_from_tsfile_to_dataframe = None
import warnings
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        print(type(self.data_x))
        print(self.data_x.shape)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):

        s_begin = index
        if self.set_type == 0:
            if index % 2 == 1:
                s_begin = index - 1

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        if self.set_type == 0:
            if index % 2 == 1:
                s_begin = index - 1

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_M4(Dataset):
    def __init__(self, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        # size [seq_len, label_len, pred_len]
        # init
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array([v[~np.isnan(v)] for v in dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit), high=len(sampled_timeseries), size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[cut_point - self.label_len:min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask


class PSMSegLoader(Dataset):
    def __init__(self, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = pd.read_csv(os.path.join(root_path, 'train.csv'))
        data = data.values[:, 1:]
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = pd.read_csv(os.path.join(root_path, 'test.csv'))
        test_data = test_data.values[:, 1:]
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = pd.read_csv(os.path.join(root_path, 'test_label.csv')).values[:, 1:]
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class MSLSegLoader(Dataset):
    def __init__(self, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "MSL_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "MSL_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(os.path.join(root_path, "MSL_test_label.npy"))
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMAPSegLoader(Dataset):
    def __init__(self, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "SMAP_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "SMAP_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        self.val = self.test
        self.test_labels = np.load(os.path.join(root_path, "SMAP_test_label.npy"))
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):

        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMDSegLoader(Dataset):
    def __init__(self, root_path, win_size, step=100, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "SMD_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "SMD_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = np.load(os.path.join(root_path, "SMD_test_label.npy"))

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SWATSegLoader(Dataset):
    def __init__(self, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        train_data = pd.read_csv(os.path.join(root_path, 'swat_train2.csv'))
        test_data = pd.read_csv(os.path.join(root_path, 'swat2.csv'))
        labels = test_data.values[:, -1:]
        train_data = train_data.values[:, :-1]
        test_data = test_data.values[:, :-1]

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        self.val = test_data
        self.test_labels = labels
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class UEAloader(Dataset):
    """
    Dataset class for datasets included in:
        Time Series Classification Archive (www.timeseriesclassification.com)
    Argument:
        limit_size: float in (0, 1) for debug
    Attributes:
        all_df: (num_samples * seq_len, num_columns) dataframe indexed by integer indices, with multiple rows corresponding to the same index (sample).
            Each row is a time step; Each column contains either metadata (e.g. timestamp) or a feature.
        feature_df: (num_samples * seq_len, feat_dim) dataframe; contains the subset of columns of `all_df` which correspond to selected features
        feature_names: names of columns contained in `feature_df` (same as feature_df.columns)
        all_IDs: (num_samples,) series of IDs contained in `all_df`/`feature_df` (same as all_df.index.unique() )
        labels_df: (num_samples, num_labels) pd.DataFrame of label(s) for each sample
        max_seq_len: maximum sequence (time series) length. If None, script argument `max_seq_len` will be used.
            (Moreover, script argument overrides this attribute)
    """

    def __init__(self, root_path, file_list=None, limit_size=None, flag=None):
        self.root_path = root_path
        self.all_df, self.labels_df = self.load_all(root_path, file_list=file_list, flag=flag)
        self.all_IDs = self.all_df.index.unique()  # all sample IDs (integer indices 0 ... num_samples-1)

        if limit_size is not None:
            if limit_size > 1:
                limit_size = int(limit_size)
            else:  # interpret as proportion if in (0, 1]
                limit_size = int(limit_size * len(self.all_IDs))
            self.all_IDs = self.all_IDs[:limit_size]
            self.all_df = self.all_df.loc[self.all_IDs]

        # use all features
        self.feature_names = self.all_df.columns
        self.feature_df = self.all_df

        # pre_process
        normalizer = Normalizer()
        self.feature_df = normalizer.normalize(self.feature_df)
        print(len(self.all_IDs))

    def load_all(self, root_path, file_list=None, flag=None):
        """
        Loads datasets from csv files contained in `root_path` into a dataframe, optionally choosing from `pattern`
        Args:
            root_path: directory containing all individual .csv files
            file_list: optionally, provide a list of file paths within `root_path` to consider.
                Otherwise, entire `root_path` contents will be used.
        Returns:
            all_df: a single (possibly concatenated) dataframe with all data corresponding to specified files
            labels_df: dataframe containing label(s) for each sample
        """
        # Select paths for training and evaluation
        if file_list is None:
            data_paths = glob.glob(os.path.join(root_path, '*'))  # list of all paths
        else:
            data_paths = [os.path.join(root_path, p) for p in file_list]
        if len(data_paths) == 0:
            raise Exception('No files found using: {}'.format(os.path.join(root_path, '*')))
        if flag is not None:
            data_paths = list(filter(lambda x: re.search(flag, x), data_paths))
        input_paths = [p for p in data_paths if os.path.isfile(p) and p.endswith('.ts')]
        if len(input_paths) == 0:
            raise Exception("No .ts files found using pattern: '{}'".format(pattern))

        all_df, labels_df = self.load_single(input_paths[0])  # a single file contains dataset

        return all_df, labels_df

    def load_single(self, filepath):
        df, labels = load_from_tsfile_to_dataframe(filepath, return_separate_X_and_y=True,
                                                             replace_missing_vals_with='NaN')
        labels = pd.Series(labels, dtype="category")
        self.class_names = labels.cat.categories
        labels_df = pd.DataFrame(labels.cat.codes,
                                 dtype=np.int8)  # int8-32 gives an error when using nn.CrossEntropyLoss

        lengths = df.applymap(
            lambda x: len(x)).values  # (num_samples, num_dimensions) array containing the length of each series

        horiz_diffs = np.abs(lengths - np.expand_dims(lengths[:, 0], -1))

        if np.sum(horiz_diffs) > 0:  # if any row (sample) has varying length across dimensions
            df = df.applymap(subsample)

        lengths = df.applymap(lambda x: len(x)).values
        vert_diffs = np.abs(lengths - np.expand_dims(lengths[0, :], 0))
        if np.sum(vert_diffs) > 0:  # if any column (dimension) has varying length across samples
            self.max_seq_len = int(np.max(lengths[:, 0]))
        else:
            self.max_seq_len = lengths[0, 0]

        # First create a (seq_len, feat_dim) dataframe for each sample, indexed by a single integer ("ID" of the sample)
        # Then concatenate into a (num_samples * seq_len, feat_dim) dataframe, with multiple rows corresponding to the
        # sample index (i.e. the same scheme as all datasets in this project)

        df = pd.concat((pd.DataFrame({col: df.loc[row, col] for col in df.columns}).reset_index(drop=True).set_index(
            pd.Series(lengths[row, 0] * [row])) for row in range(df.shape[0])), axis=0)

        # Replace NaN values
        grp = df.groupby(by=df.index)
        df = grp.transform(interpolate_missing)

        return df, labels_df

    def instance_norm(self, case):
        if self.root_path.count('EthanolConcentration') > 0:  # special process for numerical stability
            mean = case.mean(0, keepdim=True)
            case = case - mean
            stdev = torch.sqrt(torch.var(case, dim=1, keepdim=True, unbiased=False) + 1e-5)
            case /= stdev
            return case
        else:
            return case

    def __getitem__(self, ind):
        return self.instance_norm(torch.from_numpy(self.feature_df.loc[self.all_IDs[ind]].values)), \
               torch.from_numpy(self.labels_df.loc[self.all_IDs[ind]].values)

    def __len__(self):
        return len(self.all_IDs)


class Dataset_TDMS(Dataset):
    """Sliding-window loader over the Danfoss winding-fault TDMS recordings.

    Expected layout under ``root_path``::

        <root_path>/<power>kW/current/current/*.tdms      3 ch @ 100 kHz, 120 s
        <root_path>/<power>kW/vibration/vibration/*.tdms  1 ch @  25.6 kHz, 120 s

    The two signals are recorded at different rates, so each one is resampled to
    ``target_fs`` (default 25600 Hz, the vibration rate) with an anti-aliased
    polyphase filter before the channels are concatenated.  Current and
    vibration files are paired on the ``<power>W_<xx>_<yy>_<fault>`` part of the
    name; 3.0kW writes ``intercoil`` as ``coil``, which is normalised here.

    Pre-training is self-supervised, so the fault codes in the file names are
    ignored -- ``__getitem__`` returns the window twice to match the
    ``(batch_x, batch_y, *others)`` signature the pre-training loop expects.
    Only the leading ``max_seconds`` of each recording is held in memory, and
    RevIN normalises each instance inside the model so no scaler is applied.
    """

    RATES = {'current': 100000, 'vibration': 25600}

    def __init__(self, root_path, flag='train', size=None, power_levels=('1.0', '1.5', '3.0'),
                 signals=('current', 'vibration'), stride=0, max_seconds=10.0,
                 target_fs=25600, train_ratio=0.8, **kwargs):
        assert flag in ['train', 'val', 'test']
        self.seq_len = size[0] if size is not None else 512
        self.stride = stride if stride > 0 else self.seq_len
        self.flag = flag
        self.target_fs = target_fs

        if isinstance(power_levels, str):
            power_levels = [p.strip() for p in power_levels.split(',') if p.strip()]
        if isinstance(signals, str):
            signals = [s.strip() for s in signals.split(',') if s.strip()]
        unknown = [s for s in signals if s not in self.RATES]
        if unknown:
            raise ValueError(f'unknown signal(s) {unknown}; expected {list(self.RATES)}')

        groups = self._pair_files(root_path, power_levels, signals)

        self.records = []
        self.index = []
        for key, per_signal in groups:
            arr = self._load_group(per_signal, signals, max_seconds)

            # temporal split: leading train_ratio of each recording trains, tail validates
            n_win = 1 + (len(arr) - self.seq_len) // self.stride
            if n_win <= 0:
                raise ValueError(f'{key}: seq_len {self.seq_len} exceeds the '
                                 f'{len(arr)} samples loaded; raise max_seconds')
            n_train = int(n_win * train_ratio)
            win_range = range(0, n_train) if flag == 'train' else range(n_train, n_win)

            rec = len(self.records)
            self.records.append(arr)
            self.index += [(rec, w * self.stride) for w in win_range]

        if not self.index:
            raise ValueError(f'no {flag} windows built; lower seq_len or raise max_seconds')

        self.enc_in = self.records[0].shape[-1]
        print(f'[tdms] {flag}: {len(self.index)} windows of {self.seq_len} from '
              f'{len(self.records)} recordings, {self.enc_in} channels '
              f'({"+".join(signals)}) @ {target_fs} Hz, stride {self.stride}')

    @staticmethod
    def _fault_key(name, signal):
        """Normalise a file name to a signal-independent pairing key."""
        stem = os.path.splitext(os.path.basename(name))[0]
        stem = stem.replace(f'_{signal}_', '_')
        # 3.0kW vibration abbreviates 'intercoil' to 'coil'
        if stem.endswith('_coil'):
            stem = stem[: -len('_coil')] + '_intercoil'
        return stem

    def _pair_files(self, root_path, power_levels, signals):
        """Return [(key, {signal: path}), ...] for recordings present in every signal."""
        groups = []
        for power in power_levels:
            found = {}
            for signal in signals:
                folder = os.path.join(root_path, f'{power}kW', signal, signal)
                if not os.path.isdir(folder):
                    raise FileNotFoundError(f'TDMS folder not found: {folder}')
                paths = sorted(glob.glob(os.path.join(folder, '*.tdms')))
                if not paths:
                    raise FileNotFoundError(f'no .tdms files under {folder}')
                found[signal] = {self._fault_key(p, signal): p for p in paths}

            shared = set.intersection(*(set(f) for f in found.values()))
            dropped = sorted(set.union(*(set(f) for f in found.values())) - shared)
            if dropped:
                print(f'[tdms] {power}kW: skipping {len(dropped)} unpaired recording(s): {dropped}')
            for key in sorted(shared):
                groups.append((key, {s: found[s][key] for s in signals}))
        return groups

    def _load_group(self, per_signal, signals, max_seconds):
        """Read each signal's leading max_seconds, resample to target_fs, concat channels."""
        from nptdms import TdmsFile
        from scipy.signal import resample_poly
        from math import gcd

        n_target = int(round(max_seconds * self.target_fs))
        columns = []
        for signal in signals:
            fs = self.RATES[signal]
            with TdmsFile.open(per_signal[signal]) as tdms:
                channels = [c for g in tdms.groups() for c in g.channels()]
                if not channels:
                    raise ValueError(f'no channels in {per_signal[signal]}')
                n_read = min(int(round(max_seconds * fs)), len(channels[0]))
                block = np.stack([c[0:n_read] for c in channels], axis=-1)  # [T, C]
            block = np.asarray(block, dtype=np.float64)
            if fs != self.target_fs:
                d = gcd(self.target_fs, fs)
                block = resample_poly(block, up=self.target_fs // d, down=fs // d, axis=0)
            columns.append(block[:n_target])

        n = min(len(c) for c in columns)
        return np.ascontiguousarray(np.concatenate([c[:n] for c in columns], axis=-1),
                                    dtype=np.float32)

    def __getitem__(self, ind):
        rec, start = self.index[ind]
        x = self.records[rec][start:start + self.seq_len]
        return x, x

    def __len__(self):
        return len(self.index)


class Dataset_Archive(Dataset):
    """Sliding-window loader over the ``archive`` winding-fault CSVs.

    Expected layout under ``root_path``::

        <root>/HIL Experiments/HIL_<power>W/Motor_<i>_<mfr>_..._<poles>p/*.csv
        <root>/Physical Motor Experiments/Motor_<i>_<power>W_<type>/*.csv

    Each CSV holds 1-2 s of drive telemetry sampled at 2 kHz, with fault
    severity, supply frequency (or shaft speed) and load encoded in the file
    name.  Six naming variants and six column-naming variants exist across the
    two rigs; both are normalised here.

    HIL records 8 signals and the physical rigs 10-12, so ``channel_set``
    selects from the core that *both* provide -- three phase currents plus the
    drive's flux/torque current percentages.  ``enc_in`` is fixed when the model
    is built, so the set must be the same for every asset in a run.

    Severity is returned for evaluation only.  The density head is fitted on the
    ``severity == 0`` windows of one asset at a time, matching the per-asset
    deployment protocol (healthy data unlimited, fault data absent), so
    ``__getitem__`` yields ``(window, severity, record_id)``.
    """

    FS = 2000.0  # every archive CSV steps time_seconds by 5e-4

    # canonical channel -> regex alternatives, matched against actual column names
    CANONICAL = {
        'Iu': (r'(?<![A-Za-z])Iu', r'U_phase_current'),
        'Iv': (r'(?<![A-Za-z])Iv', r'V_phase_current'),
        'Iw': (r'(?<![A-Za-z])Iw', r'W_phase_current'),
        'UL1L2': (r'U_?L1_?L2',),
        'UL2L3': (r'U_?L2_?L3',),
        'UL3L1': (r'U_?L3_?L1',),
        'Flux': (r'FluxCurrentPct',),
        'Torque': (r'TorqueCurrent(?:Pct)?',),
    }
    CHANNEL_SETS = {
        'currents': ['Iu', 'Iv', 'Iw'],
        'currents_flux': ['Iu', 'Iv', 'Iw', 'Flux', 'Torque'],
        'core': list(CANONICAL),
    }
    GROUP_DIRS = {'HIL': 'HIL Experiments', 'PM': 'Physical Motor Experiments'}

    # the drive's measured stator output frequency, when the rig logs one
    FREQ_COLS = (r'FreqOut', r'Output_Frequency')

    def __init__(self, root_path, flag='train', size=None, channel_set='currents',
                 groups=('HIL', 'PM'), assets=None, stride=128, order_norm=False,
                 n_cyc=4, norm='none', severity_max=None, train_ratio=0.8,
                 budget=0, budget_seed=0, pretrain_all=False, verbose=True,
                 f0_src='name', **kwargs):
        self.seq_len = size[0] if size is not None else 512
        self.stride = stride if stride > 0 else self.seq_len
        self.flag = flag
        self.norm = norm
        self.train_ratio = train_ratio
        self._order_norm, self._n_cyc = order_norm, n_cyc

        if isinstance(groups, str):
            groups = [g.strip() for g in groups.split(',') if g.strip()]
        names = self.CHANNEL_SETS[channel_set] if isinstance(channel_set, str) \
            else list(channel_set)
        if norm == 'common' and names not in (self.CHANNEL_SETS['core'],
                                              self.CHANNEL_SETS['currents_flux']):
            # the factors are defined over channel groups at fixed offsets
            raise ValueError("norm='common' needs channel_set='core' (3 currents, "
                             "3 voltages, flux, torque) or 'currents_flux' (3 "
                             "currents, flux, torque), in that order")
        self.names = names

        index = self._build_index(root_path, groups)
        if assets:
            if isinstance(assets, str):
                assets = [a.strip() for a in assets.split(',') if a.strip()]
            index = index[index['asset'].isin(assets)]
        if severity_max is not None:
            index = index[index['severity'] <= severity_max]
        # f0 drives the order resampling and is the frequency axis of the
        # operating plane.  The file name carries the COMMANDED set point; on
        # five of the six PM machines it sits 2-4 % off the drive's measured
        # output frequency (only Motor_2 matches), and FreqOut agrees with the
        # spectral peak of the phase currents to 0.01 Hz.  A 2-4 % f0 error
        # leaks the fundamental into the order-2 bin at the 1.6-3 % level --
        # the size of the fault itself.  Measured end to end the cost is small
        # (-0.01 to -0.04 c on order-bin readouts) because a healthy and a
        # faulty recording at one set point share the error, but 'drive' is the
        # correct physics.  HIL logs no output frequency and keeps the name.
        # 'name' stays the default so earlier results reproduce bit for bit.
        if f0_src == 'drive':
            index = index.copy()
            index['f0'] = [self._drive_f0(p, f) for p, f in zip(index['path'], index['f0'])]
        elif f0_src != 'name':
            raise ValueError(f"f0_src must be 'name' or 'drive', got {f0_src!r}")
        # A machine at commissioning does not own "all its healthy files"; it
        # owns however many hours it has been running.  `budget` caps the
        # healthy recordings this run is allowed to have EVER seen, and the cap
        # is applied here -- before the train/val split and before the
        # normalisation constants are fitted -- so nothing downstream can see
        # past it.  `bidx` is the budgeted view (all faults + the spent healthy
        # recordings); `index` stays whole, because flag='all' must still be
        # able to score the unspent healthy recordings as genuine held-out data.
        self._spent = self._healthy_budget(index, budget, budget_seed)
        bidx = index[(index['severity'] > 0) | index['path'].isin(self._spent)]
        # kept so `common` normalisation can name its fitting recordings the
        # same way at every stage, whichever split this instance holds
        self._fit_paths = self._train_side_healthy(bidx, train_ratio, pretrain_all)
        self._index_f0 = dict(zip(index['path'], index['f0']))
        if flag in ('train', 'val'):
            # Continued pre-training and density fitting both see healthy data
            # only -- that is the deployment premise, not a convenience.  The
            # split is per *recording*: adjacent windows of one 1-2s recording
            # are near-duplicates, so splitting windows would make the val loss
            # a copy of the train loss.  Stratifying by asset matters because
            # HIL motors have as few as 3 healthy recordings each, and a plain
            # random split would drop whole assets out of one side.
            #
            # `pretrain_all` is the one exception, and it is a different stage
            # rather than a loosening of the premise: a FLEET pre-training pass
            # over one rig is building a corpus, not commissioning a machine.
            # It reads no severity label -- the objective is the same masked
            # reconstruction plus contrastive loss -- so the fault recordings
            # enter purely as more signal.  Whatever rig this pass pools must
            # therefore never be the rig it is later scored on.
            pool = bidx if pretrain_all else bidx[bidx['severity'] == 0]
            fit = pool['path'].isin(self._fit_paths)
            index = pool[fit] if flag == 'train' else pool[~fit]
        if index.empty:
            raise ValueError(f'no {flag} recordings left after filtering')

        self.records, self.meta, self.win, skipped = [], [], [], []
        for row in index.itertuples():
            arr, resolved = self._read(row.path, names)
            if order_norm:
                arr = self._order_normalize(arr, row.f0, n_cyc)
            if arr is None or len(arr) < self.seq_len:
                skipped.append(row.f0)
                continue
            rid = len(self.records)
            self.records.append(np.ascontiguousarray(arr, dtype=np.float32))
            self.meta.append(dict(path=row.path, asset=row.asset, group=row.group,
                                  severity=row.severity, f0=row.f0, pu=row.pu,
                                  load=row.load,
                                  # 'this recording is part of the machine's
                                  # history at this budget'.  Always True for a
                                  # fault (the budget caps healthy history only)
                                  # and always True at budget 0; a False healthy
                                  # recording is held-out healthy data.
                                  spent=row.path in self._spent))
            n = 1 + (len(arr) - self.seq_len) // self.stride
            self.win += [(rid, w * self.stride) for w in range(n)]

        if not self.win:
            raise ValueError('no windows built; lower seq_len/stride or disable order_norm')
        self.channels = resolved
        self.enc_in = self.records[0].shape[-1]
        self.skipped = skipped
        if verbose:
            print(f'[archive] {flag}: {len(self.win)} windows of {self.seq_len} from '
                  f'{len(self.records)} recordings / {index["asset"].nunique()} assets, '
                  f'{self.enc_in} channels ({",".join(names)}), stride {self.stride}, '
                  f'norm={norm}'
                  + (f', order-resampled to {n_cyc} cycles/window '
                     f'(fundamental on bin {n_cyc})' if order_norm else '')
                  + (f', healthy budget {budget}/asset (seed {budget_seed}, '
                     f'{len(self._spent)} recordings spent)' if budget > 0 else ''))
            if skipped:
                finite = [f for f in skipped if np.isfinite(f)]
                rng = f' (f0 {min(finite):.2f}-{max(finite):.2f} Hz)' if finite else ''
                print(f'[archive] {flag}: skipped {len(skipped)} recording(s) too short'
                      f' after resampling{rng}')
        if norm == 'common':
            self._prepare_norm(verbose)

    # ---- index -----------------------------------------------------------

    @classmethod
    def _parse_name(cls, path):
        """Pull severity / supply frequency / load out of a file name.

        Handles every observed variant::

            Motor_1_abb_1500W_400V_4p_46.23Hz_1.08pu_0.021%_16.csv   HIL
            labmotorPMSM_300rpm_0.2pu_0.5847%.csv                    PM rpm+pu+%
            labmotor_7500W_30Hz_20Nm_0.79.csv                        PM bare severity
            labmotor_7500W_1148rpm_21.6Nm_1.58%.csv                  PM rpm+Nm+%
        """
        stem = os.path.splitext(os.path.basename(path))[0]
        hz = re.search(r'_([\d.]+)Hz', stem)
        rpm = re.search(r'_([\d.]+)rpm', stem)
        pu = re.search(r'_([\d.]+)pu', stem)
        nm = re.search(r'_([\d.]+)Nm', stem)
        sev = re.search(r'_([\d.]+)%', stem)
        if sev is None:
            # No '%' anywhere means the PM 'Hz_Nm_<severity>' variant, where the
            # trailing number is the severity -- including the bare '_0' healthy
            # runs.  When '%' is present the trailing integer is a HIL run id.
            sev = re.search(r'_([\d.]+)$', stem) if '%' not in stem else None
        poles = re.search(r'_(\d+)p(?:$|_)', os.path.basename(os.path.dirname(path)))
        f = lambda m: float(m.group(1)) if m else np.nan
        return dict(severity=f(sev), hz=f(hz), rpm=f(rpm), pu=f(pu), nm=f(nm),
                    poles=int(poles.group(1)) if poles else None)

    @staticmethod
    def _healthy_budget(index, budget, seed):
        """The healthy recordings a budget of ``budget`` files per asset spends.

        ``budget <= 0`` spends everything, which is the main protocol.

        NESTED BY CONSTRUCTION: one permutation per (seed, asset), and budget
        ``n`` takes its first ``n`` entries, so the n=4 set contains the n=2 set
        and a rise between them is data being ADDED rather than a different
        draw.  The permutation depends only on the seed and the asset name, not
        on the arm, the budget or the stage, so the pretrained and the random
        arm see byte-identical file sets at every budget and the adapt stage and
        the score stage agree on which files this machine is allowed to own.

        crc32 of the asset name, not ``hash()``: Python salts string hashing per
        process, so ``hash()`` would hand the adapt stage and the score stage --
        separate ``python run.py`` invocations -- different file sets while
        reporting the same budget.
        """
        healthy = index[index['severity'] == 0]
        if budget is None or budget <= 0:
            return set(healthy['path'])
        keep = []
        for asset, grp in healthy.groupby('asset', sort=True):
            order = grp['path'].sort_values().to_numpy()
            rng = np.random.default_rng([int(seed), zlib.crc32(asset.encode())])
            keep += list(order[rng.permutation(len(order))[:budget]])
        return set(keep)

    @staticmethod
    def _train_side_healthy(index, train_ratio, all_severities=False):
        """Paths of the healthy recordings that form the train side.

        ``all_severities`` widens the pool to every recording, which only the
        fleet pre-training stage wants -- see ``pretrain_all`` in ``__init__``.

        Every ``every``-th recording of each asset, ordered by path, goes to
        val.  Splitting per *recording* rather than per window matters because
        adjacent windows of one 1-2 s recording are near-duplicates, so a
        window split would make the val loss a copy of the train loss.
        Stratifying by asset matters because HIL motors have as few as three
        healthy recordings each and a plain random split would drop whole
        assets out of one side.

        The last recording of an asset with fewer than ``every`` of them is
        forced to val.  Without it a budget of 2 or 4 healthy files at
        train_ratio 0.8 leaves the val side empty and the run dies in
        ``_get_data``; with it the small-budget end of a budget sweep is
        reachable.  At full budget every asset has >= 20 healthy recordings
        against every = 5, so the clause never fires and the main protocol's
        split is bit-for-bit what it was.
        """
        healthy = index if all_severities else index[index['severity'] == 0]
        every = max(int(round(1.0 / max(1.0 - train_ratio, 1e-6))), 2)
        keep = []
        for _, grp in healthy.groupby('asset', sort=True):
            order = grp.sort_values('path')['path'].to_numpy()
            if 2 <= len(order) < every:
                keep += list(order[:-1])
            else:
                keep += list(order[np.arange(len(order)) % every != every - 1])
        return set(keep)

    @classmethod
    def _build_index(cls, root_path, groups):
        rows = []
        for g in groups:
            base = os.path.join(root_path, cls.GROUP_DIRS[g])
            if not os.path.isdir(base):
                raise FileNotFoundError(f'missing archive group: {base}')
            for p in sorted(glob.glob(os.path.join(base, '**', '*.csv'), recursive=True)):
                if '.ipynb_checkpoints' in p:
                    continue
                rows.append(dict(path=p, group=g,
                                 asset=os.path.basename(os.path.dirname(p)),
                                 **cls._parse_name(p)))
        idx = pd.DataFrame(rows)
        if idx.empty:
            raise ValueError(f'no archive CSVs found under {root_path}')
        # electrical fundamental: file name Hz when given, else rpm * pole_pairs / 60
        f0 = idx['hz'].copy()
        need = f0.isna() & idx['rpm'].notna()
        # PM rigs are 4-pole and name no pole count.  Test for missing with
        # notna(), not truthiness: as soon as HIL is in `groups` its real pole
        # counts make this column float64, so PM's blanks arrive as NaN -- and
        # NaN is truthy, so `p / 2 if p else 2.0` silently returned NaN, which
        # propagated into f0 and dropped every rpm-named recording.
        pole_pairs = idx['poles'].map(
            lambda p: p / 2 if pd.notna(p) and p else 2.0)
        f0[need] = idx.loc[need, 'rpm'] / 60.0 * pole_pairs[need]
        idx['f0'] = f0
        # Load axis of the operating plane.  Motor_1/2 name it in per-unit,
        # Motor_3-6 in Nm; the two never co-occur and the coverage plane
        # standardises per asset anyway, so a single column is enough.
        idx['load'] = idx['pu'].where(idx['pu'].notna(), idx['nm'])
        return idx.dropna(subset=['severity'])

    # ---- reading ---------------------------------------------------------

    @classmethod
    def _drive_f0(cls, path, fallback):
        """Median of the drive's logged output frequency, else ``fallback``.

        Median, not mean: the column occasionally carries a single-sample
        glitch, and within one steady-state recording its spread is 0.005-0.013
        Hz, so the median is the set-point the resampler wants.
        """
        cols = pd.read_csv(path, nrows=0).columns
        hit = next((c for pat in cls.FREQ_COLS for c in cols if re.search(pat, c)), None)
        if hit is None:
            return fallback
        f = float(np.nanmedian(pd.read_csv(path, usecols=[hit])[hit].to_numpy()))
        return f if np.isfinite(f) and f > 0 else fallback

    @classmethod
    def _read(cls, path, names):
        df = pd.read_csv(path)
        cols, missing = [], []
        for n in names:
            hit = next((c for pat in cls.CANONICAL[n] for c in df.columns
                        if re.search(pat, c)), None)
            (cols.append(hit) if hit else missing.append(n))
        if missing:
            raise KeyError(f'{os.path.basename(path)}: missing channels {missing}; '
                           f'pick a channel_set both rigs provide')
        arr = df[cols].to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            arr = pd.DataFrame(arr).interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        return arr, cols

    def _order_normalize(self, arr, f0, n_cyc):
        """Angular (order) resampling: every window spans exactly ``n_cyc``
        electrical cycles regardless of shaft speed.

        The archive sweeps f0 from 0.19 to 59 Hz, so in a fixed-time window the
        operating point is the dominant axis of variation and FFT bin *k* means a
        different physical frequency in every recording.  Resampling to
        ``fs' = f0 * seq_len / n_cyc`` puts the fundamental on bin ``n_cyc`` for
        every file, so f0 stops being a degree of freedom the encoder can spend
        capacity on, and bin index becomes harmonic order times ``n_cyc``.

        ``n_cyc`` is the resolution knob, and 4 is not arbitrary.  A 512-sample
        window at 2 kHz spans 0.256 s, so below ~4 Hz the +f0 and -f0 components
        share a bin and negative sequence -- the quantity the inter-turn fault
        lives in -- is unresolvable.  Four cycles give 0.25-order resolution,
        putting +1 and -1 eight bins apart at every speed.

        Resampling only re-indexes the spectrum, it cannot create content: the
        1 kHz source Nyquist caps real information at order ``1000 / f0``, so
        high-f0 recordings arrive empty above that order.  Returns ``None`` when
        the result is too short for one window (very low f0).
        """
        from math import gcd
        from scipy.signal import resample_poly
        if not np.isfinite(f0) or f0 <= 0:
            return None
        up, down = int(round(self.seq_len * f0 / n_cyc)), int(self.FS)
        g = gcd(max(up, 1), down)
        if up // g < 1:
            return None
        return resample_poly(arr, up=up // g, down=down // g, axis=0)

    # ---- common-cause normalisation --------------------------------------

    @staticmethod
    def _flux_ratio(w):
        """``|flux DC| / |(flux, torque) DC|`` for a window ``[L, 8]``.

        This is what picks the flux/torque denominator.  Accumulated over an
        asset and reduced with a median, so a caller never holds a whole asset's
        windows at once.
        """
        dc = w[:, 6:8].mean(axis=0)
        return abs(dc[0]) / max(np.hypot(dc[0], dc[1]), 1e-12)

    @staticmethod
    def _common_normalise(w, eps=1e-8):
        """Divide each group of channels by ONE shared, operating-point factor.

        Per-window per-channel z-scoring is wrong on this data in two separate
        ways.  The three phase currents carry the fault as a *relative* asymmetry
        between them, and scaling each phase to unit variance is exactly the
        operation that removes it.  Flux/Torque percent are near-DC and carry the
        fault as the size of their 2*f0 ripple, so dividing by their own standard
        deviation divides by the signal.

        The rule is: divide by something that reflects the operating point, never
        by something that reflects the fault.

            currents  -> shared space-vector RMS   (machine size and load)
            voltages  -> their shared RMS          (mains amplitude)
            flux/trq  -> the DC magnitude of the (flux, torque) vector

        The reference implementation picks between the flux DC level and that
        vector magnitude per asset, preferring flux.  That switch is dropped
        here.  Its statistic is not stable on this data: Motor_2's ratio
        |flux DC| / hypot is *bimodal within the asset* -- half its healthy
        recordings sit near 0.001 because the drive commands the d-axis current
        to zero, half near 0.9 -- so the per-asset median lands either side of
        any threshold depending on which recordings the split happens to hold,
        and the flux branch then divides half the windows by noise (measured:
        the flux channel's constant moved 157.7 -> 29.3 between the train and
        full splits of Motor_2, versus 0.023 -> 0.019 for the vector branch).
        The vector magnitude is >= |flux DC| by construction and cannot
        collapse, so it is the well-conditioned choice for every asset and
        needs no tuning.

        ``w`` is one window, either ``[L, 8]`` in ``CANONICAL`` order or
        ``[L, 5]`` in ``currents_flux`` order (the same without the voltages).
        The 5-channel layout exists because the three line voltages are the
        GRID side of the drive -- their fundamental stays at 49.9 Hz while the
        motor runs 10-50 Hz -- so they have no causal path to the winding
        asymmetry (measured c = 0.50), and after order resampling at the motor's
        f0 their 50 Hz line sweeps across the order axis with the operating
        point.
        """
        w = np.array(w, dtype=np.float32, copy=True)
        if w.shape[1] not in (5, 8):
            raise ValueError(f'common normalisation expects 5 or 8 channels, got {w.shape[1]}')

        iu, iv, iw_ = w[:, 0], w[:, 1], w[:, 2]
        i_alpha = (2 * iu - iv - iw_) / 3.0
        i_beta = (iv - iw_) / np.sqrt(3.0)
        cur = np.sqrt(np.mean(i_alpha ** 2 + i_beta ** 2))
        w[:, 0:3] /= max(cur, eps)

        if w.shape[1] == 8:
            volt = np.sqrt(np.mean(w[:, 3:6] ** 2))
            w[:, 3:6] /= max(volt, eps)

        fq = slice(w.shape[1] - 2, w.shape[1])          # flux, torque: always last
        dc = w[:, fq].mean(axis=0)
        w[:, fq] = (w[:, fq] - dc) / max(np.hypot(dc[0], dc[1]), eps)
        return w

    def _prepare_norm(self, verbose):
        """Resolve the per-channel ``scale`` constant that ``common`` needs.

        ``common`` leaves the flux/torque ripple at ~0.004 of full scale, which
        the encoder would read as a flat line next to the currents, so each
        channel is divided by one constant to bring them to comparable
        amplitude.  It has to be a CONSTANT rather than a per-window figure: a
        constant cannot move information between files, so the relative
        amplitudes that carry the fault survive it.

        The constant is estimated from the TRAIN-SIDE HEALTHY recordings at
        every stage, which is what the bookkeeping below is for.  This method
        runs on whichever split was loaded, so a plain "std over self.win"
        yields one number during adaptation (healthy, 80%) and a different one
        during scoring (every recording) -- the encoder would be adapted on one
        preprocessing and scored on another.  Replaying the same split rule
        here makes the two stages agree exactly, using only what the deployment
        premise grants: healthy measurements from this machine.
        """
        loaded = {m['path']: rid for rid, m in enumerate(self.meta)}
        recs, ids = list(self.records), []
        for path in sorted(self._fit_paths):
            if path in loaded:
                ids.append(loaded[path])
                continue
            # flag='val' holds only the other side of the split, so read the
            # fitting recordings here rather than fall back to the val ones --
            # a val loss measured under a different scale than the train loss
            # is not comparable to it.  These arrays are dropped on return.
            arr, _ = self._read(path, self.names)
            if self._order_norm:
                f0 = self._index_f0.get(path)
                arr = self._order_normalize(arr, f0, self._n_cyc) if f0 else None
            if arr is None or len(arr) < self.seq_len:
                continue
            ids.append(len(recs))
            recs.append(np.ascontiguousarray(arr, dtype=np.float32))

        pool = [(rid, w * self.stride) for rid in ids
                for w in range(1 + (len(recs[rid]) - self.seq_len) // self.stride)]
        rng = np.random.default_rng(0)
        pick = [pool[i] for i in rng.permutation(len(pool))[:min(2048, len(pool))]]
        acc = np.stack([self._common_normalise(recs[rid][s:s + self.seq_len])
                        for rid, s in pick])
        self.scale = np.maximum(acc.std(axis=(0, 1)), 1e-8).astype(np.float32)
        if verbose:
            print(f'[archive] channel scale from {len(pick)} windows of '
                  f'{len(ids)} train-side healthy recordings: '
                  + ' '.join(f'{c}={s:.4g}' for c, s in zip(self.names, self.scale)))

    def _norm_window(self, rid, s, scale=True):
        """One window ``[seq_len, C]``, normalised per ``self.norm``."""
        w = self.records[rid][s:s + self.seq_len]
        if self.norm == 'common':
            w = self._common_normalise(w)
            if scale:
                w = w / self.scale
        elif self.norm == 'zscore':
            w = (w - w.mean(0)) / np.maximum(w.std(0), 1e-8)
        return np.ascontiguousarray(w, dtype=np.float32)

    # ---- torch Dataset ---------------------------------------------------

    def severities(self):
        return np.array([self.meta[r]['severity'] for r, _ in self.win], dtype=np.float32)

    def assets(self):
        return np.array([self.meta[r]['asset'] for r, _ in self.win])

    def record_ids(self):
        return np.array([r for r, _ in self.win])

    def __getitem__(self, i):
        rid, s = self.win[i]
        return (self._norm_window(rid, s),
                np.float32(self.meta[rid]['severity']), rid)

    def __len__(self):
        return len(self.win)
