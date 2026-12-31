"""
main.py
  pre_train : self-supervised pre-training on TDMS PMSM data
  fine_tune : fine-tune on one motor of archive/Physical Motor Experiments with n_train labelled windows

Examples
  python main.py --training_mode pre_train --kb_mode bg --exp_name bg
  python main.py --training_mode fine_tune --motor Motor_3_7500W_PMSM --n_train 120 \
                 --kb_mode bg --clf_kb 1 --use_pretrain_epoch_dir <ckpt>
"""
import os
import argparse
from datetime import datetime

import numpy as np
import torch

from utils.utils import _logger
from model import ChannelMix, Model, TFC_Encoder, set_finetune_mode
from dataloader import data_generator_pretraining_only, data_generator_motor, TARGETS, DATA_ROOT
from trainer import Trainer
from config_files.Koera_Configs import Config

parser = argparse.ArgumentParser()
# run
parser.add_argument('--training_mode', default='fine_tune', choices=['pre_train', 'fine_tune'])
parser.add_argument('--run_description', default='run1', type=str)
parser.add_argument('--exp_name', default='experiment', type=str)
parser.add_argument('--seed', default=2025, type=int)
parser.add_argument('--device', default='cuda', type=str)
parser.add_argument('--gpu_id', default=0, type=int)
parser.add_argument('--logs_save_dir', default=os.environ.get('PFP_RUNS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'runs')),
                    type=str, help='output root ($PFP_RUNS, default ./runs)')
parser.add_argument('--log_epoch', default=5, type=int)
parser.add_argument('--force_rebuild', action='store_true', default=False)
# data
parser.add_argument('--tdms_source_path', default=None, type=str, help='TDMS pre-training data root (default: dataloader.DATA_ROOT)')
parser.add_argument('--motor', default='Motor_3_7500W_PMSM', type=str, help=f'one of {TARGETS}')
parser.add_argument('--n_train', default=120, type=int, help='labelled fine-tuning windows (class-balanced)')
parser.add_argument('--test_ratio', default=0.2, type=float)
parser.add_argument('--split', default='temporal', choices=['temporal', 'random'],
                    help='temporal: per-file time split, no shared samples (default); random: old leaky split')
parser.add_argument('--input_norm', default=0, type=int,
                    help='1: z-score each window per channel; 2: per-channel standardisation with fine-tune-set stats')
parser.add_argument('--enc_pool', default='flat', choices=['flat', 'gap'],
                    help='Q8: flat = original flatten of conv3 output (h 23552-d); gap = global average pool (h 1024-d)')
parser.add_argument('--recipe', default='orig', choices=['orig', 'bl', 'bl2'],
                    help='Q8 fine-tuning recipe: orig = Adam wd0; bl = AdamW wd1e-4 + grad-clip 5 (as baselines.py; set --lr 5e-4); '
                         'bl2 = bl + cosine schedule on the classifier as well (Q10; bl left it at constant lr)')
parser.add_argument('--ch_mix', default=0, type=int,
                    help='Q7: 1 = cross-channel attention after encoder conv_block1 (model.ChannelMix)')
parser.add_argument('--match_mix_init', action='store_true',
                    help='paired ablation: consume the same CPU initialization draws even with --ch_mix 0')
parser.add_argument('--init', default='pretrained', choices=['pretrained', 'random'])
# optimisation
parser.add_argument('--pretrain_lr', default=1e-4, type=float)
parser.add_argument('--lr', default=1e-4, type=float)
parser.add_argument('--pretrain_epoch', default=20, type=int)
parser.add_argument('--finetune_epoch', default=500, type=int)
parser.add_argument('--save_ft', default=0, type=int, help='1: save best fine-tuned checkpoint (~200 MB)')
parser.add_argument('--save_final_ft', action='store_true',
                    help='save final fine-tuned weights for post-hoc analysis (independent of test peaks)')
parser.add_argument('--save_confusion', action='store_true',
                    help='save test predictions and confusion counts for the first peak and final epoch')
parser.add_argument('--use_pretrain_epoch_dir', default=None, type=str, help='pre-trained checkpoint (.pt); a relative path is resolved against --logs_save_dir')
# pre-training objective
parser.add_argument('--masking_ratio', default=0.5, type=float)
parser.add_argument('--positive_nums', default=3, type=int)
parser.add_argument('--lm', default=3, type=int)
parser.add_argument('--temperature', default=0.2, type=float)
parser.add_argument('--negsel', default='channel', choices=['channel', 'legacy'],
                    help='hard-negative selection: channel = per-channel |FFT| similarity (fixed, Q11); '
                         'legacy = old FFT_sim bug (channels interleaved), only to reproduce pre-Q11 checkpoints')
# encoder
parser.add_argument('--onelayer_out_channels', default=256, type=int)
parser.add_argument('--twolayer_out_channels', default=512, type=int)
parser.add_argument('--final_out_channels', default=1024, type=int)
parser.add_argument('--kernel_size', default=25, type=int)
parser.add_argument('--conv2_kernel_size', default=8, type=int)
parser.add_argument('--conv3_kernel_size', default=8, type=int)
parser.add_argument('--stride', default=3, type=int)
parser.add_argument('--d_ff', default=1024, type=int)
parser.add_argument('--ft_dropout', default=0.0, type=float)
parser.add_argument('--n_knlg', default=64, type=int)
# spectral memory
parser.add_argument('--kb_mode', default='free', choices=['free', 'bg', 'static'],
                    help='free: W=AV (original) | bg: background memory B=|AV| | static: one global learnable W (ablation)')
parser.add_argument('--ch_gain', default=0, type=int,
                    help='1: learnable per-channel gain after the spectral layer (fine-tuning only, init 1)')
parser.add_argument('--gain_lr', default=1e-2, type=float,
                    help='learning rate of the per-channel log-gain (at --lr=1e-4 Adam moves it <~0.75 in 500 epochs, '
                         'too little to rescale channels whose amplitudes differ by ~100x)')
parser.add_argument('--viz', default=0, type=int, help='1: write the frenorm_visualizations/ figures (~33 MB/run)')
parser.add_argument('--lambda_bg', default=1.0, type=float)
parser.add_argument('--kb_eps', default=1e-3, type=float)
parser.add_argument('--kb_scale_inv', default=1, type=int,
                    help='1: retrieval on gain-normalised spectrum (scale-invariant); 0: original')
parser.add_argument('--channels', default='all', choices=['all', 'cur_dq'],
                    help='Q4-A input channels: all | cur_dq = 3 phase currents + Flux/TorqueCurrentPct (Motor_* only)')
parser.add_argument('--ft_mode', default='full', choices=['full', 'head', 'lora'],
                    help='Q4-B fine-tuning regime, see model.set_finetune_mode')
parser.add_argument('--lora_r', default=8, type=int)
parser.add_argument('--lora_alpha', default=16, type=float)
parser.add_argument('--agg', default='se', choices=['se', 'mean', 'attn', 'diag', 'xfmr'],
                    help='Q3 channel aggregation (fine-tuning): se = original SE gate + mean over 23552-d h; '
                         'mean/attn/diag/xfmr = project tokens to --agg_dim, see model.ChannelAgg')
parser.add_argument('--agg_dim', default=128, type=int)
parser.add_argument('--agg_dropout', default=0.1, type=float)
parser.add_argument('--clf_kb', default=0, type=int, help='1: classification path also passes through the memory layer')


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_configs(args):
    c = Config()
    for k in ['onelayer_out_channels', 'twolayer_out_channels', 'final_out_channels', 'kernel_size',
              'conv2_kernel_size', 'conv3_kernel_size', 'stride', 'd_ff', 'ft_dropout', 'n_knlg',
              'positive_nums', 'masking_ratio', 'lm']:
        setattr(c, k, getattr(args, k))
    c.input_channels = 1                      # channel-independent encoder
    c.hidden_dimension = 1                    # placeholder, inferred below
    enc = TFC_Encoder(c, args)
    with torch.no_grad():
        x = torch.zeros(2, 1, c.TSlength_aligned)
        h = enc.conv_block3(enc.conv_block2(enc.conv_block1(x)))
    c.hidden_dimension = h.shape[1] if args.enc_pool == 'gap' else h.reshape(2, -1).shape[1]
    return c


def load_pretrained(model, path, logger):
    sd = torch.load(path, map_location='cpu')['model_state_dict']
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
    model.load_state_dict(ok, strict=False)
    logger.debug(f"Loaded {len(ok)} tensors from {path}")
    logger.debug(f"  skipped (name/shape mismatch): {[k for k in sd if k not in ok]}")
    logger.debug(f"  not in checkpoint: {[k for k in own if k not in ok]}")


def run_tag(args):
    if args.training_mode == 'pre_train':
        return f'pre_train_{args.kb_mode}_si{args.kb_scale_inv}_seed{args.seed}_ep{args.pretrain_epoch}_{args.exp_name}'
    return (f'fine_tune_{args.motor}_n{args.n_train}_{args.kb_mode}_si{args.kb_scale_inv}_clfkb{args.clf_kb}'
            f"{'_g1' if args.ch_gain else ''}{'' if args.agg == 'se' else '_agg' + args.agg}"
            f"{'' if args.channels == 'all' else '_ch' + args.channels}{'' if args.ft_mode == 'full' else '_ft' + args.ft_mode}"
            f"{'_mix1' if args.ch_mix else ''}{'_gap' if args.enc_pool == 'gap' else ''}"
            f"{'' if args.recipe == 'orig' else '_r' + args.recipe}_{args.split}_norm{args.input_norm}_{args.init}_seed{args.seed}_{args.exp_name}")


def main(args):
    if args.save_final_ft and (args.training_mode != 'fine_tune' or args.finetune_epoch < 1):
        raise ValueError('--save_final_ft requires at least one fine-tuning epoch')
    if args.save_confusion and (args.training_mode != 'fine_tune' or args.log_epoch <= 0
                                or args.finetune_epoch <= 0 or args.finetune_epoch % args.log_epoch):
        raise ValueError('--save_confusion requires fine_tune with a logged final epoch')
    set_seed(args.seed)
    if args.tdms_source_path is None:
        args.tdms_source_path = DATA_ROOT
    if args.use_pretrain_epoch_dir and not os.path.isabs(args.use_pretrain_epoch_dir):
        args.use_pretrain_epoch_dir = os.path.join(args.logs_save_dir, args.use_pretrain_epoch_dir)
    device = torch.device(f"cuda:{args.gpu_id}" if args.device == 'cuda' else 'cpu')
    configs = build_configs(args)

    exp_dir = os.path.join(args.logs_save_dir, args.run_description, run_tag(args))
    os.makedirs(exp_dir, exist_ok=True)
    logger = _logger(os.path.join(exp_dir, f"logs_{datetime.now().strftime('%d_%m_%Y_%H_%M_%S')}.log"))
    logger.debug("=" * 45)
    for k, v in sorted(vars(args).items()):
        logger.debug(f"{k}: {v}")
    logger.debug(f"hidden_dimension (inferred): {configs.hidden_dimension}")

    if args.training_mode == 'pre_train':
        train_dl = data_generator_pretraining_only(args.tdms_source_path, configs, args.force_rebuild)
        test_dl = None
        configs.num_classes_target = 2        # unused in pre-training
    else:
        train_dl, test_dl, info = data_generator_motor(args.motor, configs, args.n_train,
                                                       seed=args.seed, test_ratio=args.test_ratio,
                                                       force_rebuild=args.force_rebuild,
                                                       split=args.split, input_norm=args.input_norm,
                                                       channel_set=args.channels)
        configs.num_classes_target = info['n_classes']
        configs.n_vars = info['n_channels']   # ChannelAttention built at init -> trained
        logger.debug(f"data: {info}")
    logger.debug("=" * 45)

    model = Model(configs, args).to(device)
    if args.training_mode == 'fine_tune':
        if args.match_mix_init and not args.ch_mix:
            # ChannelMix is the last module constructed. Match the Full arm's CPU RNG
            # before the shuffled loader and classifier, without registering any weights.
            ChannelMix(configs.n_vars, configs.onelayer_out_channels)
        if args.init == 'pretrained' and args.use_pretrain_epoch_dir:
            load_pretrained(model, args.use_pretrain_epoch_dir, logger)
        else:
            logger.debug("No checkpoint given -> random initialisation")
        n_tr = set_finetune_mode(model, args.ft_mode, r=args.lora_r, alpha=args.lora_alpha, seed=args.seed)
        logger.debug(f"ft_mode={args.ft_mode}: {n_tr} trainable model parameters (classifier excluded), "
                     f"{sum(p.numel() for p in model.parameters())} total")

    lr = args.pretrain_lr if args.training_mode == 'pre_train' else args.lr
    epochs = args.pretrain_epoch if args.training_mode == 'pre_train' else args.finetune_epoch
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(configs.beta1, configs.beta2), weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    return Trainer(model, opt, sched, train_dl, None, test_dl, device, logger,
                   args, configs, exp_dir, args.seed, target_info=info if args.training_mode == 'fine_tune' else None)


if __name__ == '__main__':
    main(parser.parse_args())
