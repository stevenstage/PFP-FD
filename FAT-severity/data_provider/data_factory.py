from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_M4, PSMSegLoader, \
    MSLSegLoader, SMAPSegLoader, SMDSegLoader, SWATSegLoader, UEAloader, Dataset_TDMS, \
    Dataset_Archive
from data_provider.uea import collate_fn
from torch.utils.data import DataLoader

data_dict = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'Traffic': Dataset_Custom,
    'Exchange': Dataset_Custom,
    'Weather': Dataset_Custom,
    'ECL': Dataset_Custom,
    'ILI': Dataset_Custom,
    'm4': Dataset_M4,
    'PSM': PSMSegLoader,
    'MSL': MSLSegLoader,
    'SMAP': SMAPSegLoader,
    'SMD': SMDSegLoader,
    'SWAT': SWATSegLoader,
    'UEA': UEAloader,
    'tdms': Dataset_TDMS,
    'archive': Dataset_Archive,
}


def data_provider(args, flag):
    Data = data_dict[args.data]

    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        if args.task_name == 'anomaly_detection' or args.task_name == 'classification':
            batch_size = args.batch_size
        else:
            batch_size = args.batch_size  # bsz=1 for evaluation
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    if args.data == 'archive':
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            channel_set=args.archive_channels,
            groups=args.archive_groups,
            assets=args.archive_assets,
            stride=args.archive_stride,
            order_norm=bool(args.archive_order_norm),
            n_cyc=args.archive_n_cyc,
            norm=args.archive_norm,
            train_ratio=args.archive_train_ratio,
            budget=args.archive_budget,
            budget_seed=args.archive_budget_seed,
            pretrain_all=bool(getattr(args, 'archive_pretrain_all', 0)),
            f0_src=getattr(args, 'archive_f0', 'name'),
        )
        # train/val continue pre-training, so shuffle and drop the ragged tail
        # (Pooler_Head carries a BatchNorm).  Any other flag is density scoring,
        # which is per-asset and order-sensitive: every window needs a score, in
        # order, so neither shuffling nor dropping is allowed.
        fitting = flag in ('train', 'val')
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=fitting and flag == 'train',
            num_workers=args.num_workers,
            drop_last=fitting)
        print(flag, len(data_set), len(data_loader))
        return data_set, data_loader
    elif args.data == 'tdms':
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            power_levels=args.tdms_power_levels,
            signals=args.tdms_signals,
            stride=args.tdms_stride,
            max_seconds=args.tdms_max_seconds,
            target_fs=args.tdms_target_fs,
            train_ratio=args.tdms_train_ratio,
        )
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        print(flag, len(data_set), len(data_loader))
        return data_set, data_loader
    elif args.task_name == 'anomaly_detection':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            win_size=args.seq_len,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)
        return data_set, data_loader
    elif args.task_name == 'classification':
        drop_last = False
        data_set = Data(
            root_path=args.root_path,
            flag=flag,
        )
        print(flag, len(data_set))
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last,
            collate_fn=lambda x: collate_fn(x, max_len=args.seq_len)
        )
        return data_set, data_loader
    else:
        if args.data == 'm4':
            drop_last = False

        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            timeenc=timeenc,
            freq=freq,
            seasonal_patterns=args.seasonal_patterns
        )

        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        print(flag, len(data_set), len(data_loader))
        return data_set, data_loader
