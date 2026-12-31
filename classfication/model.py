from torch import nn
import torch
import torch.nn.functional as F
from loss import AutomaticWeightedLoss
from utils.tools import FFT_sim, generate_CLLabels
from utils.augmentations import augment_positive_test

class ComplexLinear(nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            bias=True):

        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

        self.Linear_real = torch.nn.Linear(in_features, out_features, bias=bias)
        self.Linear_img = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        real_real = self.Linear_real(input.real)
        img_real = self.Linear_img(input.real)
        real_img = self.Linear_real(input.imag)
        img_img = self.Linear_img(input.imag)
        return real_real - img_img + 1j * (real_img + img_real)


class Complex_Dropout(nn.Module):
    def __init__(self, p, inplace=False, size=None, device='cuda'):
        super().__init__()
        self.size = size
        self.device = device
        if self.size is not None:
            self.ones = torch.ones(size)
            if self.device is not None:
                self.ones = self.ones.to(self.device)
        self.real_dropout = nn.Dropout(p=p, inplace=inplace)

    def forward(self, input):
        if self.size is not None:
            return input * self.real_dropout(self.ones)
        else:
            if self.device is not None:
                return input * self.real_dropout(torch.ones(input.size()).to(self.device))
            return input * self.real_dropout(torch.ones(input.size()))


class FreNormLaryer_KB(nn.Module):
    """
    Spectral memory layer.
      mode='free': y = irFFT(X * W),  W = A V             (unconstrained complex filter)
      mode='bg'  : y = irFFT(X / B),  B = g * |A V|       (retrieved background magnitude spectrum)
                   L_bg = || log(|X|/g) - log|A V| ||^2   ties B to the background X_base.
    scale_inv=True: retrieval sees the spectral *shape* only. Each channel-window is divided by its
      RMS gain g before the query, and the gain is put back afterwards (B = g|AV|). Without this,
      Re(QK^H) grows linearly with signal amplitude, so on target motors whose currents/voltages
      are 20-800x larger than the pre-training data the softmax saturates to a near one-hot pick
      that is unrelated to the input (the layer degenerates into a fixed filter).
    mode='static' (ablation): y = irFFT(X * w), one global learnable complex filter w (init 1) shared by
      every channel and every input - no retrieval. The retrieval parameters are still created (unused)
      so that the random-number stream, and hence the initialisation of every module built after this
      layer, is identical across modes for a given seed.
    """
    def __init__(self, n_knlg, input_len, bias=True, mode='free', eps=1e-3, scale_inv=True):
        super(FreNormLaryer_KB, self).__init__()
        self.mode = mode
        self.eps = eps
        self.scale_inv = scale_inv
        self.last_bg_loss = None
        self.embed_dim = input_len // 2 + 1
        self.n_knlg = n_knlg
        self.kb = nn.Parameter(torch.randn(n_knlg, self.embed_dim, dtype=torch.cfloat))
        self.scaling = self.embed_dim ** -0.5
        self.in_proj_q = ComplexLinear(self.embed_dim, self.embed_dim, bias=bias)
        self.in_proj_k = ComplexLinear(self.embed_dim, self.embed_dim, bias=bias)
        self.in_proj_v = ComplexLinear(self.embed_dim, self.embed_dim, bias=bias)
        self.out_proj = ComplexLinear(self.embed_dim, self.embed_dim, bias=bias)
        self.out_dim = input_len
        # created after everything else and from torch.ones -> consumes no random numbers
        self.w_static = nn.Parameter(torch.ones(self.embed_dim, dtype=torch.cfloat)) if mode == 'static' else None

    def gain(self, X):
        """per channel-window RMS gain of the spectrum, shape (..., 1)"""
        if not self.scale_inv:
            return torch.ones_like(X.real[..., :1])
        return torch.sqrt(torch.mean(X.real ** 2 + X.imag ** 2, dim=-1, keepdim=True)) + 1e-8

    def retrieve(self, X):
        """X: complex spectrum (S, D) -> A (S, Nm) real, W = A V (S, D) complex, g (S, 1)"""
        g = self.gain(X)
        q = self.in_proj_q(X / g)
        k = self.in_proj_k(self.kb)
        v = self.in_proj_v(self.kb)
        A = F.softmax(torch.real(torch.matmul(q, torch.conj_physical(k).T)) * self.scaling, dim=-1)
        W = torch.matmul(A.type(torch.complex64), v)
        return A, W, g

    def retrive_w(self, x):            # kept for old callers
        return self.retrieve(x)[1]

    def forward(self, x):
        X = torch.fft.rfft(x, dim=-1, norm='ortho')
        if self.mode == 'static':
            W = self.w_static.expand_as(X)
            return torch.fft.irfft(X * W, n=self.out_dim, dim=-1, norm="ortho"), W
        A, W, g = self.retrieve(X)
        if self.mode == 'bg':
            Bn = torch.abs(W) + self.eps                     # background shape (gain-free units)
            log_xn = torch.log(torch.abs(X) / g + self.eps)
            self.last_bg_loss = torch.mean((log_xn - torch.log(Bn)) ** 2)
            W = (1.0 / (g * Bn)).type(torch.complex64)       # X / B with B = g * Bn
        y = X * W
        out = torch.fft.irfft(y, n=self.out_dim, dim=-1, norm="ortho")
        return out, W


class TFC_Encoder(nn.Module):
    def __init__(self, configs, args):
        super(TFC_Encoder, self).__init__()
        self.training_mode = args.training_mode
        self.pool = getattr(args, 'enc_pool', 'flat')   # Q8: 'gap' = global average pool over time (h dim = conv3 width)

        self.conv_block1 = nn.Sequential(
            nn.Conv1d(configs.input_channels, configs.onelayer_out_channels, kernel_size=configs.kernel_size,
                      stride=configs.stride, bias=False, padding=(configs.kernel_size // 2)),
            nn.BatchNorm1d(configs.onelayer_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
            nn.Dropout(configs.dropout)
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv1d(configs.onelayer_out_channels, configs.twolayer_out_channels, kernel_size=configs.conv2_kernel_size, stride=1, bias=False, padding=configs.conv2_kernel_size // 2),
            nn.BatchNorm1d(configs.twolayer_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv1d(configs.twolayer_out_channels, configs.final_out_channels, kernel_size=configs.conv3_kernel_size, stride=1, bias=False, padding=configs.conv3_kernel_size // 2),
            nn.BatchNorm1d(configs.final_out_channels),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

        self.dense = nn.Sequential(
            nn.Linear(configs.hidden_dimension, configs.d_ff),
            nn.BatchNorm1d(configs.d_ff),
            nn.ReLU(),
            nn.Linear(configs.d_ff, 128)
        )

    def forward(self, x_in_t):
        x = self.conv_block1(x_in_t)
        x = self.conv_block2(x)
        x = self.conv_block3(x)

        h = self.flatten(x)
        z = self.dense(h)

        return h, z

    def flatten(self, x):
        return x.mean(-1) if self.pool == 'gap' else x.reshape(x.shape[0], -1)


class LoRAConv1d(nn.Module):
    """Frozen Conv1d + low-rank residual: y = conv(x; W) + (alpha/r) * conv1x1(conv(x; A); B).
    Equivalent to W + (alpha/r) * B A with A: [r, C_in, k], B: [C_out, r]. B = 0 at init -> starts exactly at the
    pre-trained encoder. A is drawn from a private generator, so building LoRA consumes no global torch RNG.
    The base conv has bias=False (TFC_Encoder) and dilation 1."""

    def __init__(self, base, r, alpha, gen):
        super().__init__()
        assert base.bias is None and base.dilation == (1,) and base.groups == 1
        self.base = base
        c_out, c_in, k = base.weight.shape
        bound = 1.0 / (c_in * k) ** 0.5                       # = default kaiming_uniform(a=sqrt(5)) bound
        A = torch.empty(r, c_in, k).uniform_(-bound, bound, generator=gen)
        self.lora_A = nn.Parameter(A.to(base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(c_out, r, 1, device=base.weight.device))
        self.scale = alpha / r

    def forward(self, x):
        d = F.conv1d(x, self.lora_A, stride=self.base.stride, padding=self.base.padding)
        return self.base(x) + self.scale * F.conv1d(d, self.lora_B)


def set_finetune_mode(model, mode, r=8, alpha=16, seed=0):
    """Q4 fine-tuning regimes. Call AFTER loading the pre-trained weights.
      full : everything trainable (original)
      head : pre-trained parts frozen (KB layer, encoder); trainable = channel_attn_* (new, random init at
             fine-tuning) + the classifier built in the trainer.
             NOT USABLE AS A BASELINE: with the encoder frozen, h has mean ~283 / std ~245 on raw drive signals, so
             the first classifier layer drives 97% of units past |z|>6 and its sigmoid saturates (gradient factor
             0.003). Measured: train accuracy stays at chance (24% on 6 classes) for 500 epochs. Full fine-tuning
             does not have this problem because the encoder's BN adapts. A fair version needs a (non-affine)
             normalisation of h in front of the classifier; not run - the paper reports 'lora' and 'full' only.
      lora : as head, plus rank-r LoRA on the three encoder convs that produce h (the classifier's input)
    BatchNorm affine weights are frozen in head (trainable in lora since Q10); running statistics update in train mode
    (label-free; needed because fine-tuning inputs are raw drive signals, not the pre-training distribution).
    Returns the number of trainable parameters in the model (classifier excluded)."""
    if mode != 'full':
        for n, p in model.named_parameters():
            # channel_attn_* and ch_mix are new (not in the checkpoint) -> must train; ch_mix.out_proj starts at 0,
            # so freezing it would silently disable channel mixing
            p.requires_grad = n.startswith('channel_attn') or n.startswith('ch_mix')
    if mode == 'lora':
        # Q10: encoder BatchNorm affine also trainable (standard LoRA-for-CNN practice; avoids the frozen-feature
        # scale problem described for 'head' above). KB layer and conv weights stay frozen.
        for m in model.encoder.modules():
            if isinstance(m, nn.BatchNorm1d):
                for p in m.parameters():
                    p.requires_grad = True
    if mode == 'lora':
        gen = torch.Generator().manual_seed(seed)
        enc = model.encoder
        for blk in (enc.conv_block1, enc.conv_block2, enc.conv_block3):
            blk[0] = LoRAConv1d(blk[0], r, alpha, gen)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_B_norm(model):
    """Frobenius norm of every LoRA B (0 at init) -> did the adapters move?"""
    return [float(m.lora_B.detach().norm()) for m in model.modules() if isinstance(m, LoRAConv1d)]


class ChannelAgg(nn.Module):
    """Q3 channel aggregation over per-channel encoder tokens h_c (fine-tuning only, random init).

    All modes share: token t_c = proj(h_c) + e_c   (proj: hidden_dim -> d, e_c: learnable per-channel embedding)
      mean : y = mean_c t_c                                        (control for the projection itself)
      attn : y = sum_c a_c t_c, a = softmax_c(score(t_c))          (content-based channel selection, no interaction)
      diag : one pre-LN transformer layer on the tokens with a diagonal attention mask (each token attends only
             to itself -> same depth/params as xfmr, no inter-channel mixing), then attn pooling
      xfmr : same layer with full attention between channel tokens, then attn pooling
    so attn ⊂ diag ⊂ xfmr, and xfmr - diag isolates inter-channel interaction.
    Pooling weights of the last forward passes in eval mode are accumulated in attn_sum / attn_n (read by the trainer,
    no extra pass over the data -> no extra RNG draws).
    """

    def __init__(self, mode, n_vars, in_dim, d=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.mode, self.n_vars = mode, n_vars
        self.proj = nn.Linear(in_dim, d)
        self.ch_emb = nn.Parameter(torch.randn(n_vars, d) * 0.02)
        if mode in ('diag', 'xfmr'):
            self.layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout,
                                                    batch_first=True, norm_first=True)
            # True = not allowed to attend
            self.register_buffer('mask', ~torch.eye(n_vars, dtype=torch.bool) if mode == 'diag'
                                 else torch.zeros(n_vars, n_vars, dtype=torch.bool))
        if mode != 'mean':
            self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.register_buffer('attn_sum', torch.zeros(n_vars))
        self.attn_n = 0

    def forward(self, h):                      # h: [bs, n_vars, in_dim]
        t = self.proj(h) + self.ch_emb[None]
        if self.mode == 'mean':
            return t.mean(1)
        if self.mode in ('diag', 'xfmr'):
            t = self.layer(t, src_mask=self.mask)
        a = torch.softmax(self.score(t).squeeze(-1), dim=1)       # [bs, n_vars]
        if not self.training:
            self.attn_sum += a.detach().sum(0)
            self.attn_n += a.shape[0]
        return (a.unsqueeze(-1) * t).sum(1)

    def pop_attn(self):
        if self.mode == 'mean' or self.attn_n == 0:
            return None
        v = (self.attn_sum / self.attn_n).cpu().numpy()
        self.attn_sum.zero_(); self.attn_n = 0
        return v


class ChannelMix(nn.Module):
    """Q7 arm 2: early cross-channel mixing. Inserted after encoder conv_block1, while the time axis is still
    resolved: at every time step the n_vars channel tokens (dim = conv1 width) attend to each other.
        x <- x + MHA(LN(x + e_c))         e_c = learnable channel embedding
    out_proj is zero-initialised -> identity at init (the pretrained encoder is unchanged until it learns).
    Works for any channel count except for e_c, which is fine-tuning only (n_vars known)."""
    def __init__(self, n_vars, dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.ch_emb = nn.Parameter(0.02 * torch.randn(n_vars, dim))
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, x, bs, n_vars):          # x: [bs*n_vars, dim, T]
        _, d, T = x.shape
        t = x.reshape(bs, n_vars, d, T).permute(0, 3, 1, 2).reshape(bs * T, n_vars, d)
        q = self.norm(t + self.ch_emb)
        t = t + self.attn(q, q, q, need_weights=False)[0]
        return t.reshape(bs, T, n_vars, d).permute(0, 2, 3, 1).reshape(bs * n_vars, d, T)


class target_classifier(nn.Module):  # Classification head
    def __init__(self, configs, in_dim=None):
        super(target_classifier, self).__init__()
        self.logits = nn.Linear(in_dim or configs.hidden_dimension, 64)
        self.dropout = nn.Dropout(configs.ft_dropout)  # Dropout with a probability of 0.5
        self.logits_simple = nn.Linear(64, configs.num_classes_target)

    def forward(self, emb):
        """2-layer MLP"""
        emb_flat = emb.reshape(emb.shape[0], -1)
        emb = torch.sigmoid(self.logits(emb_flat))
        emb = self.dropout(emb)
        pred = self.logits_simple(emb)
        return pred


class ChannelAttention(nn.Module):
    def __init__(self, n_channels=None, reduction=4):
        super(ChannelAttention, self).__init__()
        self.reduction = reduction
        self.n_channels = n_channels
        if n_channels is not None:
            hidden_dim = max(n_channels // self.reduction, 1)
            self.fc = nn.Sequential(
                nn.Linear(n_channels, hidden_dim, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, n_channels, bias=False),
                nn.Sigmoid()
            )

    def forward(self, x):
        bs, feature_dim, n_channels = x.shape
        y = torch.mean(x, dim=1)  # [bs, n_channels]
        
        if not hasattr(self, 'fc') or self.fc[0].in_features != n_channels:
            hidden_dim = max(n_channels // self.reduction, 1)
            self.fc = nn.Sequential(
                nn.Linear(n_channels, hidden_dim, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, n_channels, bias=False),
                nn.Sigmoid()
            ).to(x.device)
            print(f"🔧 Dynamically created ChannelAttention.fc for n_channels={n_channels}")
        
        y = self.fc(y)  # [bs, n_channels]
        y = y.view(bs, 1, n_channels)  # [bs, 1, n_channels]
        return x * y  # [bs, feature_dim, n_channels]

    def get_channel_weights(self, device='cpu'):
        if not hasattr(self, 'fc') or len(self.fc) < 3:
            return None
            
        try:
            last_linear_weight = self.fc[2].weight  # [n_channels, hidden_dim]
            channel_scores = torch.mean(last_linear_weight, dim=1)  # [n_channels]
            channel_weights = torch.sigmoid(channel_scores)  # [n_channels]
            return channel_weights.detach().cpu().numpy()
        except:
            try:
                n_channels = self.fc[0].in_features
                dummy_input = torch.zeros(1, n_channels).to(device)
                y = self.fc(dummy_input)
                return y.squeeze(0).detach().cpu().numpy()
            except:
                return None


class Model(nn.Module):
    def __init__(self, configs, args):
        super(Model, self).__init__()
        self.args = args
        self.configs = configs
        self.kb_mode = getattr(args, 'kb_mode', 'free')
        self.clf_kb = bool(getattr(args, 'clf_kb', 0))
        self.lambda_bg = getattr(args, 'lambda_bg', 1.0)
        self.fre_norm_encoder = FreNormLaryer_KB(self.configs.n_knlg, self.configs.TSlength_aligned,
                                                 mode=self.kb_mode, eps=getattr(args, 'kb_eps', 1e-3),
                                                 scale_inv=bool(getattr(args, 'kb_scale_inv', 1)))
        self.encoder = TFC_Encoder(configs, args)
        self.head = nn.Linear(configs.hidden_dimension, 512)
        self.labels_cl = None
        self.log_softmax = torch.nn.LogSoftmax(dim=-1)
        self.softmax = torch.nn.Softmax(dim=-1)
        self.kl = torch.nn.KLDivLoss(reduction='batchmean')
        self.awl = AutomaticWeightedLoss(2)
        self.mse = torch.nn.MSELoss()

        # ✅ 新增：通道注意力模块（分别用于 h 和 z）
        # n_vars = number of sensor channels of the target data (set in mainn.py); None -> lazy (old behaviour)
        n_vars = getattr(configs, 'n_vars', None)
        self.channel_attn_h = ChannelAttention(n_vars, reduction=4)
        self.channel_attn_z = ChannelAttention(n_vars, reduction=4)

        # optional per-channel learnable gain exp(s_c), s_c init 0 (gain 1). Fine-tuning only: n_vars is the
        # target motor's channel count and is unknown during pre-training. torch.zeros -> no random numbers.
        use_gain = bool(getattr(args, 'ch_gain', 0)) and n_vars is not None
        self.ch_loggain = nn.Parameter(torch.zeros(n_vars)) if use_gain else None

        # Q3 channel aggregation. Built LAST and only when agg != 'se', so agg=se draws exactly the same random
        # numbers as before (reproduces the Q2 identity runs). Fine-tuning only (needs n_vars).
        self.agg = getattr(args, 'agg', 'se')
        self.channel_agg = None
        self.clf_in_dim = None
        if self.agg != 'se':
            assert n_vars is not None, '--agg != se needs configs.n_vars (fine-tuning only)'
            d = getattr(args, 'agg_dim', 128)
            self.channel_agg = ChannelAgg(self.agg, n_vars, configs.hidden_dimension, d=d,
                                          dropout=getattr(args, 'agg_dropout', 0.1))
            self.clf_in_dim = d

        # Q7 arm 2: early cross-channel mixing (fine-tuning only). Built after everything else -> ch_mix=0
        # consumes exactly the same random numbers as before.
        self.ch_mix = None
        if getattr(args, 'ch_mix', 0):
            assert n_vars is not None, '--ch_mix needs configs.n_vars (fine-tuning only)'
            self.ch_mix = ChannelMix(n_vars, configs.onelayer_out_channels)

    def pretrainWithContrast(self, batch_x):
        bs, seq_len, n_vars = batch_x.shape
        x_raw = batch_x.permute(0, 2, 1)
        sim_matrix = FFT_sim(x_raw, legacy=getattr(self.args, 'negsel', 'channel') == 'legacy')
        x_raw = x_raw.reshape(-1, seq_len)
        negative_index = torch.topk(sim_matrix, k=self.configs.negative_nums, dim=1).indices
        x_reformed, _ = self.fre_norm_encoder(x_raw)
        if self.kb_mode == 'bg':
            x_raw = x_reformed
        x_positives = augment_positive_test(x_reformed, self.configs.masking_ratio, self.configs.lm,
                                            k=self.configs.positive_nums)
        x_positives = x_positives.reshape(-1, seq_len)
        x_all = torch.cat([x_raw, x_positives], dim=0)
        h, z = self.encoder(x_all.unsqueeze(1))

        s_enc_out_norm = F.normalize(z, dim=1)
        s_q = s_enc_out_norm[: bs * n_vars]
        s_k = s_enc_out_norm[bs * n_vars:].reshape(bs * n_vars, self.configs.positive_nums, -1)
        if self.labels_cl is None:
            self.labels_cl = generate_CLLabels(x_raw, self.configs.positive_nums, self.configs.negative_nums)
        if self.configs.positive_nums == 1:
            positive_similarity_matrix = torch.matmul(s_q.unsqueeze(1), s_k.permute(0, 2, 1)).squeeze(-1)
        else:
            positive_similarity_matrix = torch.matmul(s_q.unsqueeze(1), s_k.permute(0, 2, 1)).squeeze()
        if self.configs.negative_nums == 1:
            negative_similarity_matrix = torch.matmul(s_q.unsqueeze(1),
                                                      s_k[:, 0, :][negative_index].permute(0, 2, 1)).squeeze(-1)
        else:
            negative_similarity_matrix = torch.matmul(s_q.unsqueeze(1),
                                                      s_k[:, 0, :][negative_index].permute(0, 2, 1)).squeeze()
        similarity_matrix = torch.cat([positive_similarity_matrix, negative_similarity_matrix], dim=-1)
        similarity_normed = self.log_softmax(similarity_matrix / self.args.temperature)

        loss_cl = self.kl(similarity_normed, self.labels_cl)

        positive_enc_out = h[bs * n_vars:].reshape(bs * n_vars, self.configs.positive_nums, -1)
        hardNegative_enc_out = positive_enc_out[:, 0, :][negative_index]
        similarity_matrix /= self.args.temperature
        rebuild_weight_matrix = self.softmax(similarity_matrix)
        rebuild_embed = torch.matmul(rebuild_weight_matrix[:, :self.configs.positive_nums].unsqueeze(1),
                                     positive_enc_out) + torch.matmul(
            rebuild_weight_matrix[:, self.configs.positive_nums:].unsqueeze(1), hardNegative_enc_out)
        pred_x = self.head(rebuild_embed)
        pred_x = pred_x.reshape(bs, n_vars, -1).permute(0, 2, 1)
        loss_rb = self.mse(batch_x, pred_x)
        loss = self.awl(loss_cl, loss_rb)
        if self.kb_mode == 'bg':
            loss = loss + self.lambda_bg * self.fre_norm_encoder.last_bg_loss
        return loss, loss_cl, loss_rb

    def clf(self, batch_x):
        bs, seq_len, n_vars = batch_x.shape
        x_raw = batch_x.permute(0, 2, 1)  # [bs, n_vars, seq_len]
        x_raw = x_raw.reshape(-1, seq_len)  # [bs * n_vars, seq_len]
        if self.clf_kb:
            x_raw, _ = self.fre_norm_encoder(x_raw)
        if self.ch_loggain is not None:
            x_raw = (x_raw.reshape(bs, n_vars, seq_len) * torch.exp(self.ch_loggain)[None, :, None]).reshape(-1, seq_len)
        x_raw = x_raw.unsqueeze(1)  # [bs * n_vars, 1, seq_len]
        
        if self.ch_mix is None:
            enc_out, z = self.encoder(x_raw)  # [bs * n_vars, feature_dim]
        else:
            e = self.encoder
            x = self.ch_mix(e.conv_block1(x_raw), bs, n_vars)
            x = e.conv_block3(e.conv_block2(x))
            enc_out = e.flatten(x)
            z = e.dense(enc_out)

        # Reshape to [bs, n_vars, feature_dim]
        feature_dim_h = enc_out.shape[1]
        feature_dim_z = z.shape[1]
        enc_out = enc_out.reshape(bs, n_vars, feature_dim_h)  # [bs, n_vars, feature_dim_h]
        z = z.reshape(bs, n_vars, feature_dim_z)              # [bs, n_vars, feature_dim_z]
        if self.channel_agg is not None:
            return self.channel_agg(enc_out), z.mean(1)       # z unused by the classifier

        enc_out = enc_out.permute(0, 2, 1)  # [bs, feature_dim_h, n_vars]
        enc_out = self.channel_attn_h(enc_out)  # [bs, feature_dim_h, n_vars]
        enc_out = torch.mean(enc_out, dim=2)    # [bs, feature_dim_h] ← 保留所有通道信息
        
        z = z.permute(0, 2, 1)  # [bs, feature_dim_z, n_vars]
        z = self.channel_attn_z(z)  # [bs, feature_dim_z, n_vars]
        z = torch.mean(z, dim=2)    # [bs, feature_dim_z]
        
        return enc_out, z

    def forward(self, batch_x, pretrain=False):
        batch_x = batch_x.transpose(-1, -2)
        if pretrain:
            return self.pretrainWithContrast(batch_x)
        else:
            return self.clf(batch_x)
