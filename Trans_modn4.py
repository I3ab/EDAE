import os
import pickle
import time

import scipy.io as sio
import torch
import torch.nn as nn
from fontTools.misc.plistlib import end_string
from torchsummary import summary

import datasets
import plots
import transformerr
import utils
import tra




class FCNett(nn.Module):
    def __init__(self, P, size):
        super(FCNett, self).__init__()
        self.weights = nn.Parameter(torch.randn(1, size**2, P, P))
        self.act = nn.Sigmoid()
    def forward(self, x):
        y = torch.einsum('bnij,bnj->bni', self.weights, x)
        y = self.act(y)
        return y

class AutoEncoder(nn.Module):
    def __init__(self, P, L, size, patch, dim):
        super(AutoEncoder, self).__init__()
        self.P, self.L, self.size, self.dim = P, L, size, dim

        self.encoder = nn.Sequential(
            nn.Conv2d(L, 128, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(128, momentum=0.9),
            nn.Dropout(0.25),
            nn.LeakyReLU(),
            nn.Conv2d(128, 64, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(64, momentum=0.9),
            nn.LeakyReLU(),
            nn.Conv2d(64, (dim * P) // patch ** 2, kernel_size=(1, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d((dim * P) // patch ** 2, momentum=0.9),
        )


        self.vtrans = transformerr.ViT(image_size=size, patch_size=patch, dim=(dim * P), depth=2,
                                      heads=5, mlp_dim=551, pool='cls')

        self.upscale = nn.Sequential(
            nn.Linear(dim, size ** 2),
        )


        self.cnnstream = nn.Sequential(
            nn.Conv2d((dim * P) // patch ** 2, P*2, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(P*2, momentum=0.9),
            nn.LeakyReLU(),
            nn.Conv2d(P*2, P, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(P, momentum=0.9),
            nn.LeakyReLU(),
        )


        self.smooth = nn.Sequential(
            nn.Conv2d(P*2, P, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
        )

        self.calbeta = nn.Sequential(
            nn.Conv2d(P, 24, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.LeakyReLU(),
            nn.Conv2d(24, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.LeakyReLU(),
            nn.Conv2d(128, L, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.LeakyReLU(),
        )


        self.calemd = nn.Sequential(
            nn.Linear(size ** 2,P*200),
            nn.LeakyReLU(),
            nn.Linear(P*200, P*50),
            nn.LeakyReLU(),
            nn.Linear(P*50, P),
            nn.Sigmoid(),
            nn.Conv1d(L, L, kernel_size=3, padding=1),
            nn.Sigmoid(),
            nn.Conv1d(L, L, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )



        self.calpar = FCNett(P, size)

        self.Te = nn.Parameter(torch.ones(1), requires_grad=True)




    @staticmethod
    def weights_init(m):
        if type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight.data, gain=4)



    def forward(self, x):
        abu_out = self.encoder(x)
        cls_emb = self.vtrans(abu_out)
        cls_emb = cls_emb.view(1, self.P, -1)
        abu_est1 = self.upscale(cls_emb).view(1, self.P, self.size, self.size)
        abu_est2 = self.cnnstream(abu_out)
        abu_estall = torch.cat([abu_est1, abu_est2], dim=1)
        abu_est = self.smooth(abu_estall)

        abu_est = torch.exp(self.Te*abu_est)
        partion = abu_est.sum(dim=1)
        abu_est = torch.div(abu_est, partion)

        abu_est_re = abu_est.view(1, self.P, self.size**2)
        re_x = x.view(1, self.L, self.size ** 2)
        emd_est = self.calemd(re_x)
        re_lin = torch.bmm(emd_est, abu_est_re)

        abu_re = abu_est_re.permute(0, 2, 1)
        beta_temp = self.calpar(abu_re)
        beta_temp = beta_temp.view(1, self.size, self.size, self.P)
        beta_temp = beta_temp.permute(0, 3, 1, 2)
        beta_est = self.calbeta(beta_temp)
        beta_est = beta_est.view(1, self.L, self.size**2)

        #K_est = torch.unsqueeze(torch.pow(torch.matmul(torch.squeeze(emd_est), (torch.squeeze(emd_est).T)), 2),0)

        K_est = torch.unsqueeze(torch.pow(torch.matmul(torch.squeeze(emd_est), (torch.squeeze(emd_est).T)), 2) - torch.matmul(torch.pow(torch.squeeze(emd_est), 2),
                                                                               torch.pow((torch.squeeze(emd_est).T), 2)),0)
        '''
        ww = torch.squeeze(emd_est)
        par = 1
        Q = torch.eye(self.P) / (par * par)
        Q = Q.to(ww.device)
        EQE = torch.matmul(ww, torch.matmul(Q, ww.T))
        dEQE = torch.diag(EQE)
        dEQE = dEQE.view(self.L, 1)
        K_est = torch.exp(-0.5 * (torch.matmul(dEQE, torch.ones(1, self.L).to(ww.device)) + torch.matmul(torch.ones(self.L, 1).to(ww.device), dEQE.T) - 2 * EQE))
        K_est = torch.unsqueeze(K_est, 0)
        '''

        re_nonlin = torch.bmm(K_est, beta_est)
        re_result = re_lin + re_nonlin
        re_resultre = re_result.view(1, self.L, self.size, self.size)
        re_lin = re_lin.view(1, self.L, self.size, self.size)
        return abu_est, re_resultre, re_lin, emd_est, beta_est, abu_est1, abu_est2

