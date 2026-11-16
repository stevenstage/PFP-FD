import os
import torch
from models import FAT, PaiFilter, PaiFilterOrg, PatchTST, SimMTM, Baseline

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {'FAT': FAT,
                           'PaiFilter': PaiFilter,
                           'PaiFilterOrg': PaiFilterOrg,
                           'PatchTST': PatchTST,
                           'SimMTM': SimMTM,
                           # one module for every unsupervised baseline, picked
                           # apart by --baseline.  Registered here rather than
                           # as five entries because they share the adapt/encode
                           # contract and differ only in the trunk.
                           'Baseline': Baseline,
                           }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
