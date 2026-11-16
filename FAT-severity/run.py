import argparse
import torch
from exp.exp_fat import Exp_fresim
import random
import numpy as np
import os


fix_seed = 2025
random.seed(fix_seed)
torch.manual_seed(fix_seed)
np.random.seed(fix_seed)

parser = argparse.ArgumentParser(description='FAT')

# basic config
parser.add_argument('--task_name', type=str, required=True, default='pretrain', help='task name, options:[pretrain, finetune]')
parser.add_argument('--task_type', type=str, default='reg', help='task name, options:[pretrain, finetune]')

parser.add_argument('--is_training', type=int, default=1, help='status')
parser.add_argument('--model', type=str, help='model name')

# data loader
parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
parser.add_argument('--root_path', type=str, default='./datasets', help='root path of the data file')
parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
parser.add_argument('--features', type=str, default='M', help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
parser.add_argument('--freq', type=str, default='h', help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
parser.add_argument('--checkpoints', type=str, default='./results/checkpoints/', help='location of model fine-tuning checkpoints')
parser.add_argument('--pretrain_checkpoints', type=str, default='./results/pretrain_checkpoints/', help='location of model pre-training checkpoints')
parser.add_argument('--transfer_checkpoints', type=str, default='ckpt_best_ptmode:{}.pth', help='checkpoints we will use to finetune, options:[ckpt_best.pth, ckpt10.pth, ckpt20.pth...]')
parser.add_argument('--load_checkpoints', type=str, default=None, help='location of model checkpoints')
parser.add_argument('--select_channels', type=float, default=1, help='select the rate of channels to train')

# forecasting task
parser.add_argument('--seq_len', type=int, default=336, help='input sequence length')
parser.add_argument('--label_len', type=int, default=48, help='start token length')
parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

# model define
parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
parser.add_argument('--num_kernels', type=int, default=3, help='for Inception')
parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
parser.add_argument('--c_out', type=int, default=7, help='output size')
parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
parser.add_argument('--factor', type=int, default=1, help='attn factor')
parser.add_argument('--distil', action='store_false', help='whether to use distilling in encoder, using this argument means not using distilling', default=True)
parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
parser.add_argument('--fc_dropout', type=float, default=0, help='fully connected dropout')
parser.add_argument('--head_dropout', type=float, default=0.1, help='head dropout')
parser.add_argument('--embed', type=str, default='timeF', help='time features encoding, options:[timeF, fixed, learned]')
parser.add_argument('--activation', type=str, default='gelu', help='activation')
parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
parser.add_argument('--pct_start', type=float, default=0.3, help='pct_start')
parser.add_argument('--patch_len', type=int, default=12, help='path length')
parser.add_argument('--stride', type=int, default=12, help='stride')

# optimization
parser.add_argument('--num_workers', type=int, default=5, help='data loader num workers')
parser.add_argument('--itr', type=int, default=1, help='experiments times')
parser.add_argument('--pretrain_epochs', type=int, default=100, help='train epochs')
parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
parser.add_argument('--des', type=str, default='test', help='exp description')
parser.add_argument('--loss', type=str, default='MSE', help='loss function')
parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

# GPU
parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
parser.add_argument('--gpu', type=int, default=0, help='gpu')
parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
parser.add_argument('--devices', type=str, default='0', help='device ids of multile gpus')

# Pre-train
parser.add_argument('--lm', type=int, default=3, help='average masking length')
parser.add_argument('--positive_nums', type=int, default=3, help='masking series numbers')
parser.add_argument('--negative_nums', type=int, default=1, help='masking series numbers')
parser.add_argument('--rbtp', type=int, default=1, help='0: rebuild the embedding of oral series; 1: rebuild oral series')
parser.add_argument('--temperature', type=float, default=0.2, help='temperature')
parser.add_argument('--masked_rule', type=str, default='geometric', help='geometric, random, masked tail, masked head')
# parser.add_argument('--augmode', type=str, default='DistortUnmaskedPosition', help='DistortUnmaskedPosition, DistortMaskArea, Mixed')
parser.add_argument('--pretrain_mode', type=str, default='1', help='0:native_masking, 1:contrast_with_noise')
parser.add_argument('--mask_rate', type=float, default=0.5, help='mask ratio')
parser.add_argument('--distort', type=bool, default=True, help='whether_to_distort')
parser.add_argument('--forecastMode', type=str, default='freq', help='freq or unfreq')
parser.add_argument('--use_revin', type=int, default=1, help='1: RevIN instance-normalises each window per channel (the original behaviour); 0: bypass it. Must be 0 with --archive_norm common, whose whole point is to avoid per-channel z-scoring -- RevIN would otherwise re-apply it right before the encoder and undo the normalisation')
parser.add_argument('--pt_select', type=str, default='total', help='validation metric that selects the best checkpoint, options:[total (awl(loss_cl,loss_rb), the original behaviour), rb (reconstruction only -- immune to the learnable AWL sigma drift, which dominates the total over long runs)]')


parser.add_argument('--n_fft', type=int, default=128, help='Number of FFT points for STFT')
parser.add_argument('--hop_length', type=int, default=32, help='Hop length for STFT, typically n_fft // 4')
parser.add_argument('--win_length', type=int, default=128, help='Window length for STFT, usually same as n_fft')
parser.add_argument('--window', type=str, default='hann', help='Type of window function, e.g., hann')
parser.add_argument('--stft_top_k', type=int, default=5, help='Number of top elements to select')

parser.add_argument('--exp_name', type=str, default='test', help='name of exp')
parser.add_argument('--hidden_size', type=int, default=256, help='size of Pai∂ç')
parser.add_argument('--trs', type=int, default = 0, help='1: train_from_scratch, 0 : no')
parser.add_argument('--freeze', type=int, default = 0, help='1: freeze_weight, 0: no')
parser.add_argument('--n_knlg', type=int, default = 8, help='base frequency nums')

# classification
parser.add_argument('--pretrain_dataset', type=str, default='SLG', help='data file')

# Danfoss TDMS (--data tdms)
parser.add_argument('--tdms_power_levels', type=str, default='1.0,1.5,3.0', help='comma separated power levels, each read from <root_path>/<level>kW')
parser.add_argument('--tdms_signals', type=str, default='current,vibration', help='comma separated TDMS signals to concatenate on the channel axis, options:[current, vibration]')
parser.add_argument('--tdms_stride', type=int, default=0, help='window stride; 0 means non-overlapping (stride = seq_len)')
parser.add_argument('--tdms_max_seconds', type=float, default=10.0, help='leading seconds kept per recording; each file holds 120s')
parser.add_argument('--tdms_target_fs', type=int, default=25600, help='rate both signals are resampled to; 25600 is the native vibration rate')
parser.add_argument('--tdms_train_ratio', type=float, default=0.8, help='leading fraction of each recording used for train, remainder for val')

# archive CSVs (--data archive), used by --task_name density
parser.add_argument('--archive_channels', type=str, default='currents', help='channel set both rigs provide, options:[currents (3ch), currents_flux (5ch), core (8ch)]')
parser.add_argument('--archive_groups', type=str, default='HIL,PM', help='comma separated rigs, options:[HIL, PM]')
parser.add_argument('--archive_assets', type=str, default=None, help='comma separated motor dir names; default all')
parser.add_argument('--archive_stride', type=int, default=128, help='window stride; recordings are only 1-2s so keep this well below seq_len')
parser.add_argument('--archive_order_norm', type=int, default=0, help='1: angular (order) resampling so every window spans a fixed number of electrical cycles, putting the fundamental on the same FFT bin at every speed; 0: feed raw 2kHz windows')
parser.add_argument('--archive_n_cyc', type=int, default=4, help='electrical cycles per window when archive_order_norm=1; the fundamental then lands on bin n_cyc. 4 gives 0.25-order resolution, which is what separates the +f0 and -f0 components (negative sequence) at low speed')
parser.add_argument('--archive_norm', type=str, default='none', help='pre-encoder normalisation, options:[none, zscore, common]. common divides each channel group by one shared operating-point-only factor (currents by space-vector RMS, voltages by their RMS, flux/torque by the flux DC level) instead of per-channel z-scoring, which would divide out the fault itself. Requires --archive_channels core or currents_flux, and --use_revin 0')
parser.add_argument('--archive_f0', type=str, default='name', help='where the electrical fundamental comes from, options:[name, drive]. name parses the commanded set point out of the file name (the original behaviour, 2-4%% off on five of six PM motors); drive takes the median of the logged output-frequency column (FreqOut / Output_Frequency), which matches the current spectral peak to 0.01 Hz. HIL logs no output frequency and falls back to the name')
parser.add_argument('--archive_train_ratio', type=float, default=0.8, help='fraction of each asset\'s healthy recordings used for train; the rest are val. Split is per recording, so no window appears on both sides')
parser.add_argument('--archive_budget', type=int, default=0, help='cap on how many healthy recordings PER ASSET this run may ever see; 0 = all (the main protocol). Applied before the train/val split and before the normalisation constants are fitted, so nothing downstream sees past it. Budgets are nested (budget n takes the first n of one per-asset permutation), so a rise from n to 2n is data being added. Pass it to the adapt stage to budget the fine-tuning, to the density stage to budget the head, or to both for the honest commissioning curve; the unspent healthy recordings are then scored as held-out healthy')
parser.add_argument('--archive_pretrain_all', type=int, default=0, help='1: the train/val split spans EVERY recording, not just the healthy ones. Only for a fleet pre-training pass, where the objective is self-supervised (no severity label is read) and the fault recordings are simply more signal. The per-asset protocol must leave this at 0 -- healthy-only is the deployment premise there, not a convenience -- and the rig pooled under this flag must never be the rig the resulting encoder is scored on')
parser.add_argument('--archive_budget_seed', type=int, default=0, help='draw index for --archive_budget. The permutation depends only on this and the asset name, so every arm sees byte-identical file sets at every budget and the pairing across arms is exact')

# unsupervised baselines (--model Baseline)
parser.add_argument('--baseline', type=str, default='cnn', help='which baseline trunk --model Baseline builds, options:[cnn, lstm, transformer, moment (a bottleneck autoencoder over one asset\'s healthy windows -- the same stage, data and epoch budget FAT\'s adapt gets), stats, orderbin (no parameters at all, so the adapt stage is skipped and the row measures preprocessing plus density head alone)]. Supervised versions of these are what the literature reports, but they read the severity label, which does not exist before the fault does')
parser.add_argument('--moment_size', type=str, default='base', help='which MOMENT checkpoint --baseline moment loads from the local HuggingFace cache, options:[small, base, large]. base is 110M against FAT\'s 0.7M. Nothing is downloaded: the T5 backbone is built from the t5_config inside MOMENT\'s own config.json, so every weight comes out of its safetensors. Override the search root with MOMENT_HOME (the momentfm package) and HF_HOME/HF_HUB_CACHE (the weights)')

# density head (--task_name density): unsupervised scoring of a frozen encoder
parser.add_argument('--score', type=str, default='flow,maha', help='comma separated scorers, options:[flow (flow-matching NLL), maha (Mahalanobis control), ocsvm (one-class SVM decision function -- the classical novelty detector, and the only honest unsupervised reading of an SVM baseline since fitting an SVR or SVC would require the severity label)]')
parser.add_argument('--pool', type=str, default='mean', help='temporal pooling of encoder output, options:[mean, last, meanstd]')
parser.add_argument('--ocsvm_nu', type=float, default=0.05, help='one-class SVM nu: the fraction of the fitted healthy windows allowed to fall outside the boundary. Left at the conventional 0.05 rather than tuned, because tuning it needs faulty recordings to score against and this protocol does not have them at fit time')
parser.add_argument('--flow_hidden', type=int, default=256, help='width of the flow-matching velocity MLP')
parser.add_argument('--flow_layers', type=int, default=3, help='depth of the flow-matching velocity MLP')
parser.add_argument('--flow_epochs', type=int, default=200, help='epochs to fit the flow head per asset')
parser.add_argument('--flow_lr', type=float, default=1e-3, help='flow head learning rate')
parser.add_argument('--flow_steps', type=int, default=20, help='ODE steps when integrating log-density')
parser.add_argument('--flow_sigma_min', type=float, default=1e-4, help='conditional OT path width')
parser.add_argument('--feat_pca', type=int, default=0, help='reduce pooled features to this many PCA dims before fitting; 0 disables. Per-asset healthy windows are scarce, so this guards the flow against overfitting')
parser.add_argument('--cover_thr', type=float, default=0.70, help='local c-index a cell of the operating plane must reach to count as covered')
parser.add_argument('--cover_radius', type=float, default=0.75, help='neighbourhood radius on the (f0, load) plane, in units of that asset\'s own standard deviation. Fixed radius rather than k-nearest, because the assets were sampled differently: some stack every severity tap at one operating point, others draw a fresh point per recording')
parser.add_argument('--cover_n_min', type=int, default=8, help='faulty recordings a cell needs before its local c-index is scored')
parser.add_argument('--exp_name_pt', type=str, default='test', help='exp_name the pre-training run used; the encoder is loaded from <pretrain_checkpoints>/<pretrain_dataset>/<exp_name_pt>/')


args = parser.parse_args()


args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')
    args.device_ids = [int(id_) for id_ in device_ids]

print('Args in experiment:')
print(args)

Exp = Exp_fresim

if args.task_name == 'pretrain':
    for ii in range(args.itr):
        # setting record of experiments
        setting = '{}_{}_{}_{}_sl{}_ll{}_pl{}_dm{}_df{}_nh{}_el{}_dl{}_fc{}_dp{}_hdp{}_ep{}_bs{}_lr{}_lm{}_pn{}_mr{}_tp{}'.format(
            args.task_name,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.d_ff,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.factor,
            args.dropout,
            args.head_dropout,
            args.train_epochs,
            args.batch_size,
            args.learning_rate,
            args.lm,
            args.positive_nums,
            args.mask_rate,
            args.temperature
        )

        exp = Exp(args)  # set experiments
        print('>>>>>>>start pre_training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.pretrain()
        torch.cuda.empty_cache()

elif args.task_name == 'density':
    # unsupervised: fit a density on each asset's healthy windows with the
    # pre-trained encoder frozen, then score every window of that asset
    args.load_checkpoints = os.path.join(args.pretrain_checkpoints, args.pretrain_dataset,
                                         args.exp_name_pt, args.transfer_checkpoints.format(args.pretrain_mode))
    exp = Exp(args)
    print('>>>>>>>start density scoring : {}_{}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(args.data, args.exp_name))
    exp.density()
    torch.cuda.empty_cache()

elif args.task_name == 'finetune':
    for ii in range(args.itr):
        setting = '{}_{}_{}_{}_sl{}_ll{}_pl{}_dm{}_df{}_nh{}_el{}_dl{}_fc{}_dp{}_hdp{}_ep{}_bs{}_lr{}_ptmode{}'.format(
            args.task_name,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.d_ff,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.factor,
            args.dropout,
            args.head_dropout,
            args.train_epochs,
            args.batch_size,
            args.learning_rate,
            args.pretrain_mode
        )


        args.load_checkpoints = os.path.join(args.pretrain_checkpoints, args.data, args.exp_name, args.transfer_checkpoints.format(args.pretrain_mode))

        exp = Exp(args)

        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.train(setting)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test()
        torch.cuda.empty_cache()
