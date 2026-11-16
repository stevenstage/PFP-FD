from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, transfer_weights, get_record
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pandas as pd
from collections import OrderedDict
from torch.optim import lr_scheduler
try:
    from tensorboardX import SummaryWriter
except ImportError:
    class SummaryWriter:
        """No-op stand-in so pre-training runs without tensorboardX installed."""

        def __init__(self, *args, **kwargs):
            pass

        def add_scalars(self, *args, **kwargs):
            pass


warnings.filterwarnings('ignore')


def c_index(score, sev):
    """Concordance over severity-comparable pairs.

    Somers' D(score | severity) drops pairs tied in severity and counts score
    ties as half, so ``(D + 1) / 2`` is exactly the c-index.  This is a rescaled
    Kendall tau-a, *not* Spearman: rho weights how far apart the ranks are, c
    only asks whether each comparable pair is ordered correctly.  Both are
    reported because they can disagree -- one badly misplaced high-severity
    window hurts rho far more than c.
    """
    from scipy.stats import somersd
    if len(np.unique(sev)) < 2:
        return np.nan
    return (somersd(sev, score).statistic + 1.0) / 2.0


def plane_map(score, sev, f0, load, radius, n_min, thr, n=26, stat='c'):
    """Local concordance over one asset's own operating plane.

    A single c-index over a whole machine can be carried entirely by the easy
    corner of its (f0, load) range and still read as success, which is not what
    a commissioning engineer is asking.  So: lay an ``n x n`` grid over the
    machine's own f0/load range, standardise both axes by their own std, and at
    each grid point take the local c-index over every faulty recording within
    ``radius`` standardised units.  Coverage is the fraction of populated cells
    reaching ``thr``; ``worst`` is the weakest cell, which is the number that
    decides deployability.

    FIXED RADIUS, not k-nearest, because the assets were sampled two different
    ways: Motor_1-4 stack all severity taps at ONE operating point, so k
    recordings span k/5 operating points, while Motor_5/6 have one recording per
    randomly drawn point.  K-nearest would make "coverage" mean something
    different on each machine.  A cell also needs >= 2 distinct severities or
    its local c-index has no comparable pair to score.

    Returns ``(M, fg, lg, cover, worst, n_cells)``.  ``M`` is indexed
    ``[load, f0]`` so it drops straight into ``pcolormesh(fg, lg, M)``; unpopulated
    cells are NaN.  The map is returned rather than only its two summary numbers
    so the figure and the table are computed by the same code and cannot drift.

    ``stat`` picks what a cell reports, and the two are NOT on the same scale:

      'c'    local c-index, the original.  Chance is 0.5, so the conventional
             ``thr`` of 0.70 asks for tau = 0.4.
      'rho'  local Spearman rho, the statistic a severity indicator is actually
             judged by.  Chance is 0, so the SAME numeric ``thr`` of 0.70 is a
             markedly stricter bar -- rho 0.70 sits near c 0.76.  Switching stat
             without restating the threshold therefore changes two things at
             once; report which one was used.

    Two cautions specific to 'rho' at this granularity.  A cell holds as few as
    ``n_min`` = 8 recordings, where rho's sampling sd is ~1/sqrt(n-1) = 0.38, so
    single cells are noisy in a way the c-index -- which counts all pairs -- is
    not.  And Motor_1-4 stack every severity tap at ONE operating point, so a
    cell there can hold many tied severities; rho's tie correction is cruder
    than the explicit tie handling in ``c_index``, which is why 'c' stays the
    default rather than being retired.
    """
    if stat not in ('c', 'rho'):
        raise ValueError(f"plane_map stat must be 'c' or 'rho', got {stat!r}")
    M = np.full((n, n), np.nan)
    ok = np.isfinite(f0) & np.isfinite(load)
    if ok.sum() < n_min or len(np.unique(sev[ok])) < 2:
        return M, None, None, np.nan, np.nan, 0
    fq, ld, sv, sc = f0[ok], load[ok], sev[ok], score[ok]
    fg = np.linspace(fq.min(), fq.max(), n)
    lg = np.linspace(ld.min(), ld.max(), n)
    sf, sl = max(fq.std(), 1e-12), max(ld.std(), 1e-12)
    fs, ls = (fq - fq.mean()) / sf, (ld - ld.mean()) / sl
    for j, gf in enumerate((fg - fq.mean()) / sf):
        for i, gl in enumerate((lg - ld.mean()) / sl):
            near = np.hypot(fs - gf, ls - gl) <= radius
            if near.sum() >= n_min and len(np.unique(sv[near])) >= 2:
                if stat == 'c':
                    M[i, j] = c_index(sc[near], sv[near])
                else:
                    # nan when the score is constant across the cell; left as
                    # nan (unpopulated) rather than 0, because "no variation to
                    # rank" is a different statement from "ranked wrongly"
                    from scipy.stats import spearmanr
                    r = spearmanr(sc[near], sv[near])[0]
                    M[i, j] = r if np.isfinite(r) else np.nan
    fin = np.isfinite(M)
    if not fin.any():
        return M, fg, lg, np.nan, np.nan, 0
    return (M, fg, lg, float((M[fin] >= thr).mean()),
            float(np.nanmin(M)), int(fin.sum()))


def fleet_plane(per_asset, k=12, max_dist=0.6, thr=0.70, n=26, stat='c'):
    """Local c-index over the FLEET's pooled operating plane, k-nearest.

    ``plane_map`` above is per-asset and fixed-radius.  That is right for the
    six physical motors, which have 60-200 faulty recordings each.  On the HIL
    rigs it is not merely noisy, it is EMPTY: 6-12 faulty recordings per asset
    put fewer than ``n_min`` inside any radius that is still local, and all 21
    assets come back with zero populated cells.  Measured, not assumed -- so
    ``*_cover`` and ``*_worst`` would be NaN for every HIL asset, and the
    coverage claim would simply be unavailable rather than weak.

    Two changes make it measurable, and both are the classification side's
    (``hil_severity/single_motor.py:plane_geometry``):

      POOLED     every asset's faulty recordings enter ONE plane, so a cell is a
                 neighbourhood of the fleet's operating space and its c-index
                 mixes pairs from different machines.  Scores are made
                 comparable first by within-asset rank normalisation: raw
                 Mahalanobis distances have per-machine scale, ranks do not, and
                 each asset carrying its own threshold is what deployment looks
                 like anyway.
      K-NEAREST  174 pooled faulty recordings are dense enough for k-nearest to
                 be well defined, and a fixed k gives every cell the same
                 standard error, which is what lets the map be read as a map.
                 ``max_dist`` still caps the neighbourhood, so a cell in an
                 empty corner is dropped rather than reaching across the plane.

    This is a DIFFERENT statistic from ``plane_map``'s, not a tuning of it: it
    asks whether the within-machine ranking agrees with severity locally in the
    fleet's operating space, where ``plane_map`` asks it of one machine.  Do not
    put the two in one column without a label.

    ``nmot`` carries how many distinct assets stand behind each cell, because a
    cell whose k neighbours all come from one machine is a single-machine
    statistic wearing a fleet label.

    ``per_asset`` is ``[(score, sev, f0, load), ...]``, one tuple per asset.
    Returns ``(M, fg, lg, cover, worst, n_cells, nmot)`` with ``M`` indexed
    ``[load, f0]`` exactly as ``plane_map`` returns it, so the two drop into the
    same ``pcolormesh`` call.
    """
    S, sev, f0, load, aid = [], [], [], [], []
    for i, (sc, sv, fq, ld) in enumerate(per_asset):
        sc, sv = np.asarray(sc, float), np.asarray(sv, float)
        fq, ld = np.asarray(fq, float), np.asarray(ld, float)
        ok = np.isfinite(sc) & np.isfinite(sv) & np.isfinite(fq) & np.isfinite(ld)
        if ok.sum() < 2:
            continue
        r = np.argsort(np.argsort(sc[ok])) + 1.0
        S.append(r / (ok.sum() + 1.0))     # within-asset quantile, not raw score
        sev.append(sv[ok]); f0.append(fq[ok]); load.append(ld[ok])
        aid.append(np.full(int(ok.sum()), i))
    empty = (np.full((n, n), np.nan), None, None, np.nan, np.nan, 0,
             np.full((n, n), np.nan))
    if not S:
        return empty
    S, sev = np.concatenate(S), np.concatenate(sev)
    f0, load, aid = np.concatenate(f0), np.concatenate(load), np.concatenate(aid)
    if len(S) < k or len(np.unique(sev)) < 2:
        return empty

    fg, lg = np.linspace(f0.min(), f0.max(), n), np.linspace(load.min(), load.max(), n)
    sf, sl = max(f0.std(), 1e-12), max(load.std(), 1e-12)
    fs, ls = (f0 - f0.mean()) / sf, (load - load.mean()) / sl
    M, nmot = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for j, gf in enumerate((fg - f0.mean()) / sf):
        for i, gl in enumerate((lg - load.mean()) / sl):
            dist = np.hypot(fs - gf, ls - gl)
            near = np.argsort(dist)[:k]
            # the cap is on the FARTHEST of the k, so a cell is dropped whenever
            # it had to reach outside its neighbourhood to find k points at all
            if dist[near].max() > max_dist or len(np.unique(sev[near])) < 2:
                continue
            # same 'c' | 'rho' choice plane_map documents; kept in step so a
            # COVER_STAT switch cannot leave the two figures on different
            # statistics while both are labelled the same way
            if stat == 'c':
                M[i, j] = c_index(S[near], sev[near])
            else:
                from scipy.stats import spearmanr
                r = spearmanr(S[near], sev[near])[0]
                M[i, j] = r if np.isfinite(r) else np.nan
            nmot[i, j] = len(np.unique(aid[near]))
    fin = np.isfinite(M)
    if not fin.any():
        return (M, fg, lg, np.nan, np.nan, 0, nmot)
    return (M, fg, lg, float((M[fin] >= thr).mean()),
            float(np.nanmin(M)), int(fin.sum()), nmot)


# The d_cond grid, shared by density() and the summary figure so the printed d*
# and the drawn curve cannot come from different grids.  99 stands for "no
# limit", i.e. every scorable pair -- that point is the per-asset c_rec itself.
DCOND_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 99.0)


def pair_curve(score, sev, f0, load, f0_h, load_h, xs, thr, min_pairs=30):
    """Cumulative pair c-index against the operating distance WITHIN each pair.

    ``plane_map`` puts the distance on the recording -- how far this file's
    operating point sits from the envelope centre.  But a c-index is not a
    property of a recording; it is a property of a PAIR.  So put the distance on
    the pair instead::

        d_cond = || (f0_a - f0_b, load_a - load_b) ||   in calibration sd units

    A pair at ``d_cond = 0`` asks "can the score tell a worse tap from a milder
    one at the SAME operating point"; a pair at ``d_cond = 3`` asks the same
    question across opposite corners of the envelope.  The curve is cumulative
    (all pairs within x), so its rightmost point is every pair, i.e. the single
    ``c_rec`` number reported per asset -- the curve decomposes that number
    rather than replacing it.

    ``d*`` = the largest separation at which the severity ranking still holds
    (c >= ``thr``) over all pairs within it, requiring every smaller x to clear
    the bar too -- a boundary you may only trust if you also trust everything
    inside it.  NaN is an honest outcome: it says this machine has no validated
    comparison radius at this threshold.

    This is the deployable form of the question.  A monitoring system does not
    ask "am I far from the envelope centre"; it asks "may I compare today's
    score with last month's, taken at a different speed and load".

    The sd comes from the HEALTHY recordings (``f0_h``, ``load_h``), so the axis
    is computable at commissioning before a single fault has been seen, and it
    is the same scaling ``plane_map`` uses.

    What this axis does NOT do, and it matters for reading the result: it does
    not separate operating distance from run-to-run nuisance.  On Motor_1-4 a
    ``d_cond ~ 0`` pair is two severity taps recorded back to back at one
    commanded setpoint, so everything except the winding is held fixed in a way
    no independently-drawn pair can match, and part of any decay is therefore
    same-run advantage rather than condition distance.  ``cut`` is returned for
    exactly this reason: it is the same c-index with every pair CLOSER than a cut
    dropped, so no machine is credited with same-setpoint repeats that the
    randomly-sampled ones structurally cannot have.

    Returns ``(cum, n, dstar, sf, sl, dc, ok)`` -- the curve, its pair counts,
    the boundary, the two sd constants, and the raw per-pair distances and
    scorability mask so a caller can cut the pairs itself.
    """
    sf = max(float(np.std(f0_h[np.isfinite(f0_h)])), 1e-12)
    sl = max(float(np.std(load_h[np.isfinite(load_h)])), 1e-12)
    nan = (np.full(len(xs), np.nan), np.zeros(len(xs), int), np.nan, sf, sl,
           np.array([]), np.array([], bool))
    if len(sev) < 2:
        return nan
    a, b = np.triu_indices(len(sev), 1)
    dc = np.hypot((f0[a] - f0[b]) / sf, (load[a] - load[b]) / sl)
    # a pair tied in severity has nothing for a c-index to score; a pair with an
    # unparsed operating point has no distance to place it on
    ok = (sev[a] != sev[b]) & np.isfinite(dc)
    hi = np.where(sev[a] > sev[b], a, b)
    lo = np.where(sev[a] > sev[b], b, a)
    g = score[hi] - score[lo]

    def c_on(mask):
        n = int(mask.sum())
        if n < min_pairs:
            return np.nan, n
        # concordant + half the ties, which is the c-index by definition
        return float(((g[mask] > 0).sum() + 0.5 * (g[mask] == 0).sum()) / n), n

    cum = [c_on(ok & (dc <= x)) for x in xs]
    dstar = np.nan
    for x, (c, _) in zip(xs, cum):
        if not np.isfinite(c):
            continue
        if c >= thr:
            dstar = x
        else:
            break
    return (np.array([c for c, _ in cum]), np.array([n for _, n in cum]),
            dstar, sf, sl, dc, ok)


class Exp_fresim(Exp_Basic):
    def __init__(self, args):
        super(Exp_fresim, self).__init__(args)
        self.writer = SummaryWriter(f"./outputs/logs/{args.data}/{args.model}/{args.pretrain_mode}")

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.load_checkpoints:
            if self.args.trs:
                print("train from scratch")
            else:
              print("Loading ckpt: {}".format(self.args.load_checkpoints))
              model = transfer_weights(self.args.load_checkpoints, model, device=self.device, freeze=self.args.freeze)

        if torch.cuda.device_count() > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!", self.args.device_ids)
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        # print out the model size
        print('number of model params', sum(p.numel() for p in model.parameters() if p.requires_grad))

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def pretrain(self):

        # data preparation
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.args.pretrain_checkpoints, self.args.data, self.args.exp_name)
        if not os.path.exists(path):
            os.makedirs(path)

        # optimizer
        model_optim = self._select_optimizer()
        model_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=model_optim,
                                                                     T_max=self.args.pretrain_epochs)

        # pre-training
        min_vali_loss = None
        for epoch in range(self.args.pretrain_epochs):
            start_time = time.time()
            if self.args.task_type == "clf":
                train_loss, train_cl_loss, train_rb_loss, train_w_loss = self.pretrain_one_epoch(train_loader,
                                                                                                 model_optim,
                                                                                                 model_scheduler)
                vali_loss, valid_cl_loss, valid_rb_loss, valid_w_loss = self.valid_one_epoch(vali_loader)

            else:
                train_loss, train_cl_loss, train_rb_loss, train_w_loss = self.pretrain_one_epoch(train_loader, model_optim, model_scheduler)
                vali_loss, valid_cl_loss, valid_rb_loss, valid_w_loss = self.valid_one_epoch(vali_loader)

            # log and Loss
            end_time = time.time()

            print(
                "Epoch: {0}, Lr: {1:.7f}, Time: {2:.2f}s | Train Loss: {3:.4f}/{4:.4f}/{5:.4f}/{6:.4f} Val Loss: {7:.4f}/{8:.4f}/{9:.4f}/{10:.4f}"
                .format(epoch, model_scheduler.get_lr()[0], end_time - start_time, train_loss, train_cl_loss,
                        train_rb_loss, train_w_loss,
                        vali_loss, valid_cl_loss, valid_rb_loss, valid_w_loss))

            pretrain_txt = path + "/" + "pretrain_loss.txt"
            pretrain_content = "Epoch: {0}, Lr: {1:.7f}, Time: {2:.2f}s | Train Loss: {3:.4f}/{4:.4f}/{5:.4f}/{6:.4f} Val Loss: {7:.4f}/{8:.4f}/{9:.4f}/{10:.4f}\n".format(
                epoch, model_scheduler.get_lr()[0], end_time - start_time, train_loss, train_cl_loss,
                train_rb_loss, train_w_loss,
                vali_loss, valid_cl_loss, valid_rb_loss, valid_w_loss)
            get_record(pretrain_txt, pretrain_content)

            loss_scalar_dict = {
                'train_loss': train_loss,
                'train_cl_loss': train_cl_loss,
                'train_rb_loss': train_rb_loss,
                'vali_loss': vali_loss,
                'valid_cl_loss': valid_cl_loss,
                'valid_rb_loss': valid_rb_loss,
            }

            self.writer.add_scalars(f"/pretrain_loss", loss_scalar_dict, epoch)

            # Checkpoint selection metric.  The default total loss is
            # awl(loss_cl, loss_rb), whose AutomaticWeightedLoss sigmas are
            # *learnable*: across many epochs its drift moves the total by more
            # than the reconstruction term itself does, so selecting on it means
            # measuring with a ruler that is sliding.  loss_cl is also pinned at
            # its KL floor (3*log(3) with the unnormalised target), leaving
            # loss_rb as the only term that tracks representation quality.
            select_loss = valid_rb_loss if self.args.pt_select == 'rb' else vali_loss

            # checkpoint saving
            if not min_vali_loss or select_loss <= min_vali_loss:
                if epoch == 0:
                    min_vali_loss = select_loss

                save_info = "Validation {0} decreased ({1:.4f} --> {2:.4f}).  Saving model epoch{3} ...\n".format(
                    self.args.pt_select, min_vali_loss, select_loss, epoch)
                print(save_info, end='')
                get_record(pretrain_txt, save_info)

                min_vali_loss = select_loss
                self.encoder_state_dict = OrderedDict()
                for k, v in self.model.state_dict().items():
                    if 'encoder' in k or 'enc_embedding' in k:
                        if 'module.' in k:
                            k = k.replace('module.', '')
                        self.encoder_state_dict[k] = v
                encoder_ckpt = {'epoch': epoch, 'model_state_dict': self.encoder_state_dict}
                torch.save(encoder_ckpt, os.path.join(path, f"ckpt_best_ptmode:{self.args.pretrain_mode}.pth"))

            if (epoch + 1) % 10 == 0:
                print("Saving model at epoch {}...".format(epoch + 1))
                get_record(pretrain_txt, "Saving model at epoch {}...\n".format(epoch + 1))

                self.encoder_state_dict = OrderedDict()
                for k, v in self.model.state_dict().items():
                    if 'encoder' in k or 'enc_embedding' in k:
                        if 'module.' in k:
                            k = k.replace('module.', '')
                        self.encoder_state_dict[k] = v
                encoder_ckpt = {'epoch': epoch, 'model_state_dict': self.encoder_state_dict}
                torch.save(encoder_ckpt, os.path.join(path, f"ckpt{epoch + 1}.pth"))

            if epoch == self.args.pretrain_epochs - 1:
                # Control for best-val selection.  On the small assets val is
                # only ~4 recordings, so a minimum over 120 epochs can be
                # sampling noise; cosine anneals the lr to ~0 so the last epoch
                # is a defensible choice on its own.  Scoring both tells us
                # whether the selection mattered.
                self.encoder_state_dict = OrderedDict()
                for k, v in self.model.state_dict().items():
                    if 'encoder' in k or 'enc_embedding' in k:
                        self.encoder_state_dict[k.replace('module.', '')] = v
                torch.save({'epoch': epoch, 'model_state_dict': self.encoder_state_dict},
                           os.path.join(path, f"ckpt_final_ptmode:{self.args.pretrain_mode}.pth"))


    def pretrain_one_epoch(self, train_loader, model_optim, model_scheduler):

        train_loss = []
        train_cl_loss = []
        train_rb_loss = []
        train_w_loss = []

        self.model.train()
        for i, (batch_x, batch_y, *others) in enumerate(train_loader):
            model_optim.zero_grad()


            batch_x = batch_x.float().to(self.device)
            loss, loss_cl, loss_rb, loss_w, _, _, _ = self.model(batch_x)

            # backward
            loss.backward()
            model_optim.step()

            # record
            train_loss.append(loss.item())
            train_cl_loss.append(loss_cl.item())
            train_rb_loss.append(loss_rb.item())
            # FAT folds the weighting into awl and returns loss_w as None
            train_w_loss.append(0.0 if loss_w is None else float(loss_w))

        model_scheduler.step()

        train_loss = np.average(train_loss)
        train_cl_loss = np.average(train_cl_loss)
        train_rb_loss = np.average(train_rb_loss)
        train_w_loss = np.average(train_w_loss)

        return train_loss, train_cl_loss, train_rb_loss, train_w_loss

    def valid_one_epoch(self, vali_loader):
        valid_loss = []
        valid_cl_loss = []
        valid_rb_loss = []
        valid_w_loss = []

        self.model.eval()
        for i, (batch_x, batch_y, *others) in enumerate(vali_loader):


            batch_x = batch_x.float().to(self.device)
            # encoder
            loss, loss_cl, loss_rb, loss_w, _, _, _ = self.model(batch_x)

            # Record
            valid_loss.append(loss.item())
            valid_cl_loss.append(loss_cl.item())
            valid_rb_loss.append(loss_rb.item())
            valid_w_loss.append(0.0 if loss_w is None else float(loss_w))

        vali_loss = np.average(valid_loss)
        valid_cl_loss = np.average(valid_cl_loss)
        valid_rb_loss = np.average(valid_rb_loss)
        valid_w_loss = np.average(valid_w_loss)

        self.model.train()
        return vali_loss, valid_cl_loss, valid_rb_loss, valid_w_loss

    def train(self, setting):

        # data preparation
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, self.args.data, self.args.exp_name)
        if not os.path.exists(path):
            os.makedirs(path)

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        # Optimizer
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        if self.args.freeze == 0:
            scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                                steps_per_epoch=train_steps,
                                                pct_start=self.args.pct_start,
                                                epochs=self.args.train_epochs,
                                                max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            start_time = time.time()
            for i, (batch_x, batch_y, *others) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                # to device
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder
                outputs = self.model(batch_x)

                f_dim = -1 if self.args.features == 'MS' else 0

                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)


                # loss
                loss = criterion(outputs, batch_y)

                # print("loss", loss)
                loss.backward()
                model_optim.step()

                # record
                train_loss.append(loss.item())

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_loader, criterion)
            test_loss = self.vali(test_loader, criterion)

            end_time = time.time()
            print(
            "Epoch: {0}, Steps: {1}, Time: {2:.2f}s | Train Loss: {3:.7f} Vali Loss: {4:.7f} Test Loss: {5:.7f}".format(
                epoch + 1, train_steps, end_time - start_time, train_loss, vali_loss, test_loss))

            finetune_txt = path + '/' + 'finetune_loss.txt'
            finetune_content = "lr_{0}_dp_{1}_{2}_Epoch: {3}, Steps: {4}, Time: {5:.2f}s | Train Loss: {6:.7f} Vali Loss: {7:.7f} Test Loss: {8:.7f} \n".format(
                self.args.learning_rate, self.args.dropout, self.args.pred_len, epoch + 1, train_steps, end_time - start_time, train_loss, vali_loss, test_loss)
            get_record(finetune_txt, finetune_content)

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.freeze == 0:
               adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        self.lr = model_optim.param_groups[0]['lr']

        return self.model

    def vali(self, vali_loader, criterion):
        total_loss = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, *others) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder
                outputs = self.model(batch_x)

                # loss
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()
                loss = criterion(pred, true)

                # record
                total_loss.append(loss)

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def test(self):
        test_data, test_loader = self._get_data(flag='test')

        preds = []
        trues = []
        folder_path = './outputs/test_results/{}'.format(self.args.data)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, *others) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                # encoder
                outputs = self.model(batch_x)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                pred = outputs.detach().cpu().numpy()
                true = batch_y.detach().cpu().numpy()


                preds.append(pred)
                trues.append(true)

        preds = np.array(preds)
        trues = np.array(trues)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('{0}->{1}, mse:{2:.3f}, mae:{3:.3f}'.format(self.args.seq_len, self.args.pred_len, mse, mae))

        path = os.path.join(self.args.checkpoints, self.args.data, self.args.exp_name)
        text_txt = path + '/' + 'test_loss.txt'
        text_content = 'lr_{0}_dp_{1}_{2}___{3}->{4}, {5:.5f}, {6:.5f} \n'.format(self.args.learning_rate, self.args.dropout, self.args.exp_name, self.args.seq_len, self.args.pred_len, mse, mae)
        get_record(text_txt, text_content)


        if self.args.trs:
            filename = "{}/score_{}_train_from_scratch.txt".format(folder_path,self.args.model,)
        else:
            filename = "{}/score_{}_{}_{}.txt".format(folder_path,self.args.model,self.args.lm,self.args.pretrain_mode)
        f = open(filename,'a')
        f.write('lr_{0}_dp_{1}_{2}->{3}, {4:.3f}, {5:.3f} \n'.format(self.args.learning_rate, self.args.dropout, self.args.seq_len, self.args.pred_len, mse, mae))
        f.close()

    # ---- unsupervised density scoring (--task_name density) -----------------

    def _extract_features(self, loader, pool):
        """Pooled frozen-encoder features for every window in ``loader``."""
        feats, sevs, rids = [], [], []
        self.model.eval()
        with torch.no_grad():
            for batch_x, sev, rid in loader:
                f = self.model.encode(batch_x.float().to(self.device), pool=pool)
                feats.append(f.cpu().numpy())
                sevs.append(sev.numpy())
                rids.append(rid.numpy())
        return (np.concatenate(feats), np.concatenate(sevs), np.concatenate(rids))

    def _fit_flow(self, healthy, dim):
        """Fit the flow-matching head on one asset's healthy features."""
        from models.FAT import FlowHead
        head = FlowHead(dim, hidden=self.args.flow_hidden, layers=self.args.flow_layers,
                        sigma_min=self.args.flow_sigma_min).to(self.device)
        opt = optim.Adam(head.parameters(), lr=self.args.flow_lr)
        x1 = torch.as_tensor(healthy, dtype=torch.float32, device=self.device)
        bs = min(256, len(x1))
        head.train()
        for _ in range(self.args.flow_epochs):
            perm = torch.randperm(len(x1), device=self.device)
            for i in range(0, len(x1), bs):
                opt.zero_grad()
                loss = head.loss(x1[perm[i:i + bs]])
                loss.backward()
                opt.step()
        head.eval()
        return head, loss.item()

    @staticmethod
    def _maha_terms(Xs, lw, rid, keys):
        """Split each recording's Mahalanobis score into its two exact halves.

        With ``P`` the healthy precision and ``mu`` the healthy mean, averaging
        the window score over the windows of one recording splits with no
        remainder::

            S_f = mean_w (z_w - mu)' P (z_w - mu)
                = (zbar_f - mu)' P (zbar_f - mu)            =: D_f  displacement
                + mean_w (z_w - zbar_f)' P (z_w - zbar_f)   =: W_f  window scatter

        The two halves are different physical claims.  ``D`` asks how far this
        recording's average feature sits from the healthy baseline -- it needs a
        trustworthy ``mu``, so it is the half that starves when healthy data is
        scarce.  ``W`` asks how much the windows *within* one recording disagree
        with each other, and never touches ``mu`` at all.  For an inter-turn
        short that distinction is not bookkeeping: the fault modulates the
        machine at 2*f0, so windows of one recording sample different phases of
        that ripple and genuinely disagree -- which is why the classification
        work found ``W`` to be the half carrying this fault, while the summed
        score inherited ``D``'s failure corner.

        NOTE the aggregation mismatch: the identity holds for the MEAN over
        windows, while the reported ``maha`` column is their MEDIAN.  ``S`` (=
        D + W) is returned alongside so the split can be checked against the
        aggregation actually used, rather than assumed equal to it.
        """
        P = np.linalg.pinv(lw.covariance_)
        mu = lw.location_
        D = np.empty(len(keys))
        W = np.empty(len(keys))
        for i, k in enumerate(keys):
            Zf = Xs[rid == k]
            zb = Zf.mean(0)
            d = zb - mu
            D[i] = float(d @ P @ d)
            R = Zf - zb
            W[i] = float(np.einsum('ij,jk,ik->i', R, P, R).mean())
        return {'maha_D': D, 'maha_W': W, 'maha_S': D + W}

    def density(self):
        """Score every archive window against its own asset's healthy density.

        Protocol is per-asset: for each motor, the scorers see only that motor's
        ``severity == 0`` windows, then score all of its windows.  Severity is
        used for evaluation only.  Reported per asset:

        * ``spearman`` -- rank correlation of score against severity, the number
          that matters for a severity indicator
        * ``auc`` -- healthy vs faulty separation, the easier question

        ``flow`` is the flow-matching NLL; ``maha`` is a shrinkage Mahalanobis
        distance included as a control.  Mahalanobis is monotone along any ray
        by construction, so if it tracks severity and the flow does not, the
        density head is at fault; if neither does, the representation does not
        encode severity and no head will fix it.
        """
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA

        def by_record(score, rid, keys):
            """Collapse to one score per recording (the deployable unit).

            Windows of a 1-2s recording are near-duplicates sharing one
            severity, so window-level rho/c are dominated by within-recording
            scatter.  A field system reports one number per measurement, so the
            record-level median is the honest granularity.
            """
            return np.array([np.median(score[rid == k]) for k in keys])

        scorers = [s.strip() for s in self.args.score.split(',') if s.strip()]
        all_data, all_loader = self._get_data(flag='all')
        feats, sevs, rids = self._extract_features(all_loader, self.args.pool)
        assets = np.array([all_data.meta[r]['asset'] for r in rids])
        print(f'[density] {feats.shape[0]} windows, {feats.shape[1]}-dim pooled features, '
              f'{len(np.unique(assets))} assets, scorers={scorers}')

        path = os.path.join(self.args.checkpoints, self.args.data, self.args.exp_name)
        os.makedirs(path, exist_ok=True)
        rows, rec_rows = [], []

        # 'spent' is the healthy history a --archive_budget of n grants this
        # machine.  At budget 0 every window is spent and `held` is empty, so
        # the block below is the unbudgeted protocol unchanged.  Below full
        # budget the unspent healthy windows are never fitted on and are scored
        # as genuine held-out healthy data -- the only held-out number in this
        # package, since at full budget the head fits on 100% of the healthy
        # windows it is then asked to separate.
        spent_all = np.array([all_data.meta[r]['spent'] for r in rids])

        for asset in sorted(np.unique(assets)):
            m = assets == asset
            X, y, sp = feats[m], sevs[m], spent_all[m]
            fit_m = (y == 0) & sp
            healthy = X[fit_m]
            n_h, n_f = len(healthy), int((y > 0).sum())
            n_ho = int(((y == 0) & ~sp).sum())
            if n_h < 8 or n_f == 0 or len(np.unique(y)) < 2:
                print(f'[density] skip {asset}: {n_h} healthy / {n_f} faulty windows')
                continue

            # standardise on healthy statistics, then optionally reduce.  Healthy
            # windows per asset are scarce, so an unreduced flow overfits.
            mu, sd = healthy.mean(0), healthy.std(0) + 1e-8
            Xs, Hs = (X - mu) / sd, (healthy - mu) / sd
            if self.args.feat_pca > 0:
                k = min(self.args.feat_pca, Hs.shape[1], max(2, n_h - 1))
                pca = PCA(n_components=k).fit(Hs)
                Xs, Hs = pca.transform(Xs), pca.transform(Hs)

            res = dict(asset=asset, group=all_data.meta[rids[m][0]]['group'],
                       n_healthy=n_h, n_faulty=n_f, n_heldout=n_ho,
                       n_rec_fit=int(len(np.unique(rids[m][fit_m]))),
                       budget=self.args.archive_budget,
                       budget_seed=self.args.archive_budget_seed,
                       dim=Xs.shape[1])

            # the recording axis, resolved once: it depends on the windowing
            # only, so every scorer is collapsed onto exactly the same keys and
            # the per-record table below can hold one column per scorer
            keys = np.unique(rids[m])
            y_rec = np.array([y[rids[m] == k][0] for k in keys])
            recs = pd.DataFrame(dict(
                asset=asset, record=keys, severity=y_rec,
                # dtype=float, not the raw list: an unparsed operating point
                # arrives as None, which makes the column object dtype and
                # np.isfinite in plane_map raise instead of dropping the record
                f0=np.asarray([all_data.meta[k]['f0'] for k in keys], dtype=float),
                load=np.asarray([all_data.meta[k]['load'] for k in keys], dtype=float),
                spent=[bool(all_data.meta[k]['spent']) for k in keys],
                n_win=[int((rids[m] == k).sum()) for k in keys]))
            sp_rec = recs['spent'].to_numpy()
            # the calibration set: the healthy recordings this machine is
            # allowed to own at this budget.  It sets the (f0, load) sd that
            # both the plane and the pair distance are measured in, so the axis
            # stays something a commissioning engineer can compute before a
            # single fault has been seen.
            hm = (y_rec == 0) & sp_rec

            extra = {}
            for s in scorers:
                if s == 'flow':
                    head, fl = self._fit_flow(Hs, Xs.shape[1])
                    xb = torch.as_tensor(Xs, dtype=torch.float32, device=self.device)
                    score = np.concatenate([
                        head.nll(xb[i:i + 512], steps=self.args.flow_steps).cpu().numpy()
                        for i in range(0, len(xb), 512)])
                    res['flow_fit_loss'] = fl
                elif s == 'maha':
                    lw = LedoitWolf().fit(Hs)
                    score = lw.mahalanobis(Xs)
                    extra.update(self._maha_terms(Xs, lw, rids[m], keys))
                elif s == 'ocsvm':
                    # The classical novelty detector, and the only honest
                    # unsupervised reading of an SVM baseline: SVR and SVC both
                    # need the severity label, which does not exist before the
                    # fault does.  Standardised first because an RBF kernel has
                    # ONE bandwidth for all dimensions, so without it the
                    # widest-variance feature would set gamma for every other
                    # one -- the scaler is fitted on the healthy windows only,
                    # like every other statistic in this protocol.
                    from sklearn.svm import OneClassSVM
                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(Hs)
                    oc = OneClassSVM(kernel='rbf', gamma='scale',
                                     nu=self.args.ocsvm_nu).fit(sc.transform(Hs))
                    # negate: decision_function is high for inliers, and every
                    # other scorer here is high for damaged, so the sign has to
                    # be flipped or the c-index comes out as one minus itself
                    score = -oc.decision_function(sc.transform(Xs))
                else:
                    raise ValueError(f'unknown scorer: {s}')

                rho, p = spearmanr(score, y)
                res[f'{s}_spearman'] = rho
                res[f'{s}_p'] = p
                res[f'{s}_c'] = c_index(score, y)
                res[f'{s}_auc'] = roc_auc_score((y > 0).astype(int), score)

                # same three metrics at recording granularity
                s_rec = by_record(score, rids[m], keys)
                recs[s] = s_rec
                res[f'{s}_spearman_rec'] = spearmanr(s_rec, y_rec)[0]
                res[f'{s}_c_rec'] = c_index(s_rec, y_rec)
                res[f'{s}_auc_rec'] = roc_auc_score((y_rec > 0).astype(int), s_rec)

                # `auc_rec` scores faults against the healthy recordings the
                # head was fitted on, so below full budget it is reported next
                # to the version that uses the UNSPENT healthy recordings
                # instead.  The two answer different questions -- "is the fault
                # outside the fitted healthy set" vs "is it outside this
                # machine's healthy behaviour" -- and only the second one
                # generalises.  NaN at full budget, where nothing is held out.
                ho = ~sp_rec & (y_rec == 0)
                res[f'{s}_auc_ho'] = (
                    roc_auc_score(np.r_[np.ones((y_rec > 0).sum()), np.zeros(ho.sum())],
                                  np.r_[s_rec[y_rec > 0], s_rec[ho]])
                    if ho.sum() else np.nan)

                # coverage is over the FAULTY recordings only: a healthy one has
                # no severity to rank against, and mixing them in would let the
                # healthy/faulty gap stand in for a severity trend
                fm = y_rec > 0
                cov, worst, ncell = plane_map(
                    s_rec[fm], y_rec[fm],
                    recs['f0'].to_numpy()[fm], recs['load'].to_numpy()[fm],
                    self.args.cover_radius, self.args.cover_n_min,
                    self.args.cover_thr)[3:]
                res[f'{s}_cover'] = cov
                res[f'{s}_worst'] = worst
                res['n_cells'] = ncell

                # the same faulty recordings, read as pairs instead of as a
                # plane: how far apart may two measurements be taken before
                # their scores stop being comparable
                cum, npair, dstar, sfh, slh = pair_curve(
                    s_rec[fm], y_rec[fm],
                    recs['f0'].to_numpy()[fm], recs['load'].to_numpy()[fm],
                    recs['f0'].to_numpy()[hm], recs['load'].to_numpy()[hm],
                    DCOND_GRID, self.args.cover_thr)[:5]
                res[f'{s}_dstar'] = dstar
                res[f'{s}_dstar_hz'] = dstar * sfh if np.isfinite(dstar) else np.nan
                res['n_pairs'] = int(npair[-1])

            # The two halves of the Mahalanobis score, carried through exactly
            # the same record-level metrics as the scorers themselves so the
            # three rows are read off one table.  These are already per-record
            # (a scatter has no window-level value), so there is no window-level
            # row for them.
            for nm, s_rec in extra.items():
                recs[nm] = s_rec
                res[f'{nm}_spearman_rec'] = spearmanr(s_rec, y_rec)[0]
                res[f'{nm}_c_rec'] = c_index(s_rec, y_rec)
                res[f'{nm}_auc_rec'] = roc_auc_score((y_rec > 0).astype(int), s_rec)
                ho = ~sp_rec & (y_rec == 0)
                res[f'{nm}_auc_ho'] = (
                    roc_auc_score(np.r_[np.ones((y_rec > 0).sum()), np.zeros(ho.sum())],
                                  np.r_[s_rec[y_rec > 0], s_rec[ho]])
                    if ho.sum() else np.nan)
                fm = y_rec > 0
                cov, worst, _ = plane_map(
                    s_rec[fm], y_rec[fm],
                    recs['f0'].to_numpy()[fm], recs['load'].to_numpy()[fm],
                    self.args.cover_radius, self.args.cover_n_min,
                    self.args.cover_thr)[3:]
                res[f'{nm}_cover'] = cov
                res[f'{nm}_worst'] = worst
                res[f'{nm}_dstar'] = pair_curve(
                    s_rec[fm], y_rec[fm],
                    recs['f0'].to_numpy()[fm], recs['load'].to_numpy()[fm],
                    recs['f0'].to_numpy()[hm], recs['load'].to_numpy()[hm],
                    DCOND_GRID, self.args.cover_thr)[2]

            rows.append(res)
            rec_rows.append(recs)
            print('[density] ' + ' '.join(
                f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                for k, v in res.items()))

        df = pd.DataFrame(rows)
        out = os.path.join(path, f'density_{self.args.exp_name}.csv')
        df.to_csv(out, index=False)
        print(f'\n[density] per-asset results -> {out}')

        # One row per recording, with its operating point next to its score.
        # This is what `plane_map` consumes, so the operating-plane figures can
        # be drawn -- and redrawn at a different radius or threshold -- without
        # re-running the encoder, and a per-asset run can be assembled into a
        # fleet figure afterwards.
        if rec_rows:
            rout = os.path.join(path, f'records_{self.args.exp_name}.csv')
            pd.concat(rec_rows, ignore_index=True).to_csv(rout, index=False)
            print(f'[density] per-record scores  -> {rout}')
        for s in scorers:
            if f'{s}_spearman' not in df:
                continue
            for lvl, sfx in (('window', ''), ('record', '_rec')):
                rho, c = df[f'{s}_spearman{sfx}'], df[f'{s}_c{sfx}']
                print(f'  {s:5s} [{lvl}]: median rho {rho.median():+.3f}  '
                      f'median c {c.median():.3f}  '
                      f'median auc {df[f"{s}_auc{sfx}"].median():.3f}  '
                      f'rho>0 {(rho > 0).sum()}/{len(df)}  '
                      f'c>0.5 {(c > 0.5).sum()}/{len(df)}')
            cov, worst = df[f'{s}_cover'], df[f'{s}_worst']
            print(f'  {s:5s} [plane ]: median coverage {cov.median():.3f}  '
                  f'median worst cell {worst.median():.3f}  '
                  f'(local c >= {self.args.cover_thr:.2f}, r={self.args.cover_radius} sd, '
                  f'n>={self.args.cover_n_min})')
        return df
