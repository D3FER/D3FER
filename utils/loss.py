'''
Aum Sri Sai Ram

Email: darshangera@sssihl.edu.in
'''
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F
import math
eps = 1e-8

ce_loss = torch.nn.CrossEntropyLoss()
class MP_CE(nn.Module):
    def __init__(self, reduction="mean",batch_size=64):
        super(MP_CE, self).__init__()
        self.reduction = reduction
        self.batch_size = batch_size

    def forward(self, logist, label):
        y_pred = F.softmax(logist, dim=1)
        y_pred = torch.clamp(y_pred, eps, 1 - eps)
        y_pred_sort, indx = torch.sort(y_pred, descending=True)  # [128,7]
        # pre_target = y_pred[range(self.batch_size), label]
        pre_second = y_pred_sort[:, 1]
        pre_first= y_pred_sort[:,0]
        margin_pre = pre_first - pre_second
        # margin_pre = pre_target - pre_second
        # print(torch.where(margin_pre>0.0))
        clean_idx = torch.where(margin_pre > 0.0)[0]
        # print(label)
        # print(len(clean_idx))
        if len(clean_idx) != 0:
            prun_targets = torch.index_select(label, dim=0, index=clean_idx)
            # print(prun_targets)
            weighted_loss = F.cross_entropy(torch.index_select(y_pred, 0, clean_idx), prun_targets,
                                            reduction=self.reduction)
        else:
            weighted_loss = F.cross_entropy(y_pred, label)

        return weighted_loss

class MP_CE_0(nn.Module):
    def __init__(self, reduction="mean",T=0.07):
        super(MP_CE_0, self).__init__()
        self.reduction = reduction
        # print(T)
        # self.batch_size = batch_size
        # self.num_class = num_class

        self.T = T

    def forward(self, logist, label,epoch=40):

        B, C = logist.shape
        y_true = F.one_hot(label.type(torch.LongTensor), num_classes=C).float().cuda()
        n_label = torch.sum(y_true,dim=0)/B
        y_pred = F.softmax(logist, dim=1)

        y_pred_sort, _ = torch.sort(y_pred, descending=True,dim=1)  # [128,7]
        pre_target = y_pred[range(B), label]
        pre_first = y_pred_sort[:, 0]
        # margin_pre = torch.softmax(pre_first, dim=0)-torch.softmax(pre_target, dim=0)
        margin_pre = pre_first-pre_target
        # avg = torch.mean(y_pred,dim=0)

        n_label = n_label.reshape(-1,1)
        n_label = F.softmax(n_label, dim=0)
        weight = torch.matmul(y_true.type(torch.float), n_label)
        margin_pre = weight.mul(margin_pre.reshape(-1, 1))
        pred_new = torch.where((margin_pre < self.T), torch.ones_like(margin_pre), torch.zeros_like(margin_pre))

        clean_idx = torch.where(pred_new != 0.)[0]
        alter_idx = torch.where(pred_new == 0.)[0]

        if len(clean_idx) != 0:

            prun_targets = torch.index_select(label, dim=0, index=clean_idx)

            weighted_loss = F.cross_entropy(torch.index_select(y_pred, 0, clean_idx), prun_targets,
                                            reduction=self.reduction)
            # weighted_loss = ce_loss(torch.index_select(logist, 0, clean_idx), prun_targets)

        else:
            weighted_loss = F.cross_entropy(logist, label)
            # weighted_loss = ce_loss(logist, label)

        return weighted_loss, clean_idx, alter_idx





class MP_CE_1(nn.Module):
    def __init__(self, reduction="mean",T=0.03):
        super(MP_CE_0, self).__init__()
        self.reduction = reduction
        # self.batch_size = batch_size
        # self.num_class = num_class

        self.T = T

    def forward(self, logist, label):

        B, C = logist.shape
        y_true = F.one_hot(label.type(torch.LongTensor), num_classes=C).float().cuda()
        n_label = torch.sum(y_true,dim=0)/B
        y_pred = F.softmax(logist, dim=1)
        _,pre_label = torch.max(y_pred,dim=1)
        # print(y_true)
        # print(y_pred)
        y_pred_mean = torch.mean(y_pred,dim=0).expand(B,-1)
        y_pred = y_pred-y_pred_mean
        print(y_pred)
        # y_pred = torch.clamp(y_pred, eps, 1 - eps)
        # y_pred_sort, _ = torch.sort(y_pred, descending=True)  # [128,7]
        # pre_target = y_pred[range(self.batch_size), label]
        # pre_first = y_pred_sort[:, 0]
        # pre_second= y_pred_sort[:,1]
        # margin_pre = pre_first - pre_second
        # avg = torch.mean(y_pred, dim=0)
        # sum_pred = torch.sum(y_pred, dim=0)
        # y_pred_new = y_pred / torch.sum(y_pred, dim=0)
        # y_pred_new = y_pred/sum_pred.expand(B,C)
        y_pred_sort, _ = torch.sort(y_pred, descending=True,dim=1)  # [128,7]
        pre_target = y_pred[range(B), label]
        pre_first = y_pred_sort[:, 0]
        # margin_pre = torch.softmax(pre_first, dim=0)-torch.softmax(pre_target, dim=0)
        margin_pre = pre_first-pre_target
        # avg = torch.mean(y_pred,dim=0)

        # avg = avg.reshape(-1, 1)
        # avg = F.softmax(avg, dim=0)
        # print('+++++++++++++++++++++====')
        # print(avg)
        # avg_ref = torch.matmul(y_true.type(torch.float), avg)
        n_label = n_label.reshape(-1,1)
        n_label = F.softmax(n_label, dim=0)
        weight = torch.matmul(y_true.type(torch.float), n_label)
        margin_pre = weight.mul(margin_pre.reshape(-1, 1))
        # margin_pre = torch.softmax(margin_pre,dim=0)

        # print(margin_pre.mean())
        # print(margin_pre)
        pred_new = torch.where((margin_pre <= self.T), torch.ones_like(margin_pre), torch.zeros_like(margin_pre))

        # sys.exit()
        # pred_new = pred_new.resize(B, 1) + pred
        # pred_new = pred
        clean_idx = torch.where(pred_new != 0.)[0]
        alter_idx = torch.where(pred_new == 0.)[0]
        # print(len(clean_idx))
        # sys.exit()

        # un_pre = torch.unsqueeze(F.sigmoid(margin_pre),dim=1)
        # y_pred = un_pre*y_pred
        # print(y_pred.shape)
        # print(un_pre.shape)
        # sys.exit()
        # print(margin_pre)
        # margin_pre_avg = torch.sum(torch.matmul(torch.diag(margin_pre),y_true),dim=0)/torch.sum(y_true,dim=0).clamp(min=1)
        # margin_pre_avg = torch.matmul(y_true,margin_pre_avg.unsqueeze(1)).reshape(-1)
        # margin_pre_avg = torch.mean(margin_pre)
        # margin_pre_min = torch.min(margin_pre)

        # print(margin_pre_avg)
        # print(y_true)
        # clean_idx = torch.where(margin_pre >= 0.0)[0]
        # margin_pre = torch.where(margin_pre==0.0,1.0,margin_pre)
        # clean_idx = torch.where(margin_pre<=margin_pre.mean())[0]
        # alter_idx = torch.where(margin_pre>margin_pre.mean())[0]
        # print(torch.matmul(y_true.type(torch.float), margin_pre))
        # print(noise_margin_avg)
        # print(len(clean_idx))
        # print(alter_idx)
        # if len(alter_idx) != 0:
        #     _, alter_label = torch.max(torch.index_select(y_pred, 0, alter_idx), dim=1)
        #     label[alter_idx] == alter_label
        # weighted_loss = F.cross_entropy(y_pred, label)


        if len(clean_idx) != 0:

            prun_targets = torch.index_select(label, dim=0, index=clean_idx)
            # print(len(alter_idx))
            # print(alter_idx)
            # print(margin_pre)
            # if len(alter_idx) != 0:
            #     alter_sort, alter_sort_idx = torch.sort(margin_pre[alter_idx], descending=True,dim=0)
                # print(alter_sort)
                # print(alter_idx[alter_sort_idx])
            #     # print(torch.index_select(y_pred, 0, alter_idx))
            #     _,alter_label = torch.max(torch.index_select(y_pred, 0, alter_idx), dim=1)
            #     # print(alter_label)
            #     # print(torch.index_select(label, 0, alter_idx))
            sys.exit()
            #     prun_targets = torch.cat((prun_targets,alter_label),dim=0)
            #     clean_idx = torch.cat((clean_idx, alter_idx), dim=0)
            # print(new_idx)
            # weighted_loss = self.focalLoss(torch.index_select(logist,0,clean_idx), prun_targets)
            weighted_loss = F.cross_entropy(torch.index_select(y_pred, 0, clean_idx), prun_targets,
                                            reduction=self.reduction)
        else:
            weighted_loss = F.cross_entropy(y_pred, label)

        return weighted_loss, clean_idx, alter_idx


class Focal_Loss(nn.Module):
    def __init__(self,reduction='mean',gamma=0.5, eps = 1e-7):
        super(Focal_Loss, self).__init__()
        self.gamma = gamma
        self.eps = eps
        self.nnl = nn.NLLLoss()

    def forward(self,input, target):
        logp = F.log_softmax(input,dim=-1)
        p=F.softmax(input, dim=-1)
        factor = (1-p)**self.gamma
        # factor = torch.pow((1-y_pred),(1-margin_pre).unsqueeze(-1))
        weighted_loss = self.nnl((factor*logp),target)
        return weighted_loss



class DCE(nn.Module):
    """
    Implementing Noise Robust DCE Loss
    """

    def __init__(self, num_class=7, reduction="mean"):
        super(DCE, self).__init__()

        self.reduction = reduction
        self.num_class = num_class
        # self.batch_size = 128

    def forward(self, prediction, target_label,paths, one_hot=True):

        if one_hot:
            # y_true = F.one_hot(target_label, num_classes=self.num_class).float().to(device)
            y_true = F.one_hot(target_label.type(torch.LongTensor), num_classes=self.num_class).float().cuda()
        B,C = prediction.shape
        n_label = torch.sum(y_true,dim=0)/B
        y_pred = F.softmax(prediction, dim=1)

        # y_pred = torch.clamp(y_pred, eps, 1 - eps)

        pred_tmp = torch.sum(y_true * y_pred, axis=-1).reshape(-1, 1)
        avg = torch.mean(y_pred, dim=0)

        # print(y_pred)
        # print(y_pred_new)
        # print(target_label)
        # y_pred_new = y_pred/torch.sum(y_pred,dim=0)
        y_pred_sort, _ = torch.sort(y_pred, descending=True)  # [128,7]
        # y_pred = y_pred_new
        # ll = 1
        # idx0=torch.where(target_label==ll)
        # # print(target_label)
        # # print(idx0)
        # # print(target_label[idx0])
        # # print(y_pred)
        # pre_t = y_pred[idx0][:,ll]
        # pre_f = y_pred_sort[idx0][:,0]
        # pre_magin = pre_f-pre_t
        # ind_f = index_sort[idx0][:,0]
        # print(ind_f)
        # for i in range(C):
        #     # print(i)
        #     # print(ind_f)
        #     idx_i = torch.where(ind_f==i)
        #     # print(idx_i)
        #     # print(len(idx_i))
        #     if len(idx_i)!=0:
        #         print('this is class:', i)
        #         print(pre_magin[idx_i].mean())


        # sys.exit()

        pre_target = y_pred[range(B), target_label]
        pre_first= y_pred_sort[:, 0]
        # tau_avg = avg[index_first]-avg[target_label]
        # print(index_first)
        # print(avg)
        # print(avg[index_first])
        # sys.exit()
        margin_pre = pre_first - pre_target
        n_label = n_label.reshape(-1,1)
        n_label = F.softmax(n_label, dim=0)
        weight = torch.matmul(y_true.type(torch.float), n_label)
        margin_pre = weight.mul(margin_pre.reshape(-1, 1))
        # print(margin_pre)
        # print(tau_avg)
        # print(margin_pre > tau_avg)
        # sys.exit()
        avg = avg.reshape(-1, 1)
        avg_ref = torch.matmul(y_true.type(torch.float), avg)

        pred = torch.where((pred_tmp >= avg_ref), pred_tmp, torch.zeros_like(pred_tmp))
        conf_idx = torch.where(pred != 0.)[0]
        noise_idx = torch.where(pred == 0.)[0]

        pred_new = torch.where((margin_pre <= 0.07),torch.ones_like(margin_pre),torch.zeros_like(margin_pre))
        # print(pred_new.shape)
        pred_new=pred_new.resize(B,1)+pred
        clean_idx = torch.where(pred_new != 0.)[0]
        alter_idx = torch.where(pred_new == 0.)[0]

#################our###################
        # print(len(clean_idx))
        # print(pred.shape)
        # print(pred_new)
        # sys.exit()
        if len(clean_idx)!=0:
            # print(clean_idx)
            mp = margin_pre[clean_idx]
            # clean_noise_idx = torch.where((mp > 0.0), torch.ones_like(mp), torch.zeros_like(mp))
            clean_noise_idx = torch.where(mp >= 0.)[0]
            # print(len(clean_noise_idx))
            # print(y_pred[clean_noise_idx])
            # print(target_label[clean_noise_idx])
            #
            # print(margin_pre[clean_noise_idx])
            # for i in range(len(clean_noise_idx)):
            #     print(paths[clean_noise_idx[i]])

        #print('==========================================================')
        # print(len(alter_idx))
        # # print(pred.shape)
        # # print(pred_new)
        # # sys.exit()
        # if len(alter_idx)!=0:
        #     print(alter_idx)
        #     print(y_pred[alter_idx])
        #     print(margin_pre[alter_idx])
        #     print(margin_pre.mean())
        #     print(target_label[alter_idx])
        #     for i in range(len(alter_idx)):
        #         print(paths[alter_idx[i]])
        # print('-----------------------qita------------------------------')

        #
        # print(len(noise_idx))
        # # sys.exit()
        # if len(noise_idx)!=0:
        #     print(noise_idx)
        #     print(y_pred[noise_idx])
        #     print(avg_ref[noise_idx])
        #     print(target_label[noise_idx])
        #     for i in range(len(noise_idx)):
        #         print(paths[noise_idx[i]])
        #     print(margin_pre[noise_idx])
        # sys.exit()
        # y_pred = y_pred_new
        # conf_idx = alter_idx
        # conf_idx = clean_idx
        if len(clean_idx) != 0:
            prun_targets = torch.argmax(torch.index_select(y_true, 0, clean_idx), dim=1)

            weighted_loss = F.cross_entropy(torch.index_select(y_pred, 0, clean_idx),
                                            prun_targets, reduction=self.reduction)
        else:
            weighted_loss = F.cross_entropy(pred, target_label)

        return weighted_loss, clean_idx, noise_idx


class DCE_new(nn.Module):
    """
    Implementing Noise Robust DCE Loss
    """

    def __init__(self,  num_class=7, reduction="mean"):
        super(DCE_new, self).__init__()

        self.reduction = reduction
        self.num_class = num_class

    def forward(self, prediction, target_label, one_hot=True):

        if one_hot:

            y_true = F.one_hot(target_label.type(torch.LongTensor), num_classes=self.num_class).float().cuda()
            # y_true = F.one_hot(target_label, num_classes=self.num_class).float().to(device)



        y_pred = F.softmax(prediction, dim=1)
        y_pred = torch.clamp(y_pred, eps, 1-eps)


        pred_tmp = torch.sum(y_true * y_pred, axis=-1).reshape(-1, 1)


        avg = torch.mean(y_pred, dim=0)
        avg = avg.reshape(-1, 1)

        # p = 0.5
        # min,_ = torch.min(y_pred, dim=0)
        # max, _ = torch.max(y_pred, dim=0)
        # avg = min+p*(max-min)
        # avg = avg.reshape(-1,1)




        avg_ref = torch.matmul(y_true.type(torch.float), avg)


        pred = torch.where((pred_tmp >= avg_ref ), y_pred, torch.zeros_like(pred_tmp))  #干净样本
        # print(pred)

        conf_idx = torch.where(pred != 0.)[0]
        # conf_idx = conf_idx[0]
        # print(conf_idx[0])

        noise_idx = torch.where(pred == 0.)[0]

        if len(conf_idx) != 0:
            prun_targets = torch.argmax(torch.index_select(y_true, 0, conf_idx), dim=1)
            weighted_loss = F.cross_entropy(torch.index_select(pred, 0, conf_idx),
                            prun_targets, reduction=self.reduction)
        else:
            weighted_loss = F.cross_entropy(pred, target_label)
        # print(torch.index_select(pred, 0, conf_idx))
        return weighted_loss, conf_idx, noise_idx , avg.reshape(-1)




def softmax_kl_loss_sl1(input_logits, target_logits,avg_input,avg_target, eps=0.35, k=-1, tau=1/7, function='softmax', reduction='batchmean'):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    p=0.2
    input_tau = avg_input*p
    target_tau = avg_target*p
    #import pdb; pdb.set_trace()
    assert input_logits.size() == target_logits.size()
    # input_log_softmax = F.softmax(input_logits, dim=1)
    # target_log_softmax = F.softmax(target_logits, dim=1)
    if function == 'softmax':
        input = F.softmax(input_logits,dim=1)
        target = F.softmax(target_logits, dim=1)
    else:
        raise('Unsupported function')

    # 计算input#
    # print(input)

    N, C = target_logits.shape
    input_smooth_labels = input.gt(input_tau).float() * input
    input_smooth_labels = input_smooth_labels / input_smooth_labels.sum(1).unsqueeze(1)
    input_smooth_labels = input_smooth_labels * (1 - eps)

    input_Ks = input.gt(input_tau).sum(1).unsqueeze(1)
    input_Ks = input_Ks + input_Ks.eq(0).int()
    input_small_mask = 1 - input.gt(input_tau).float()
    input_smooth_labels = torch.where((C == input_Ks.float()), input_smooth_labels, input_smooth_labels + input_small_mask * (eps / (C - input_Ks.float())))

    #计算target#um(1))
    # return F.kl_div(inpu

    target_smooth_labels = target.gt(target_tau).float() * target
    target_smooth_labels = target_smooth_labels / target_smooth_labels.sum(1).unsqueeze(1)
    target_smooth_labels = target_smooth_labels * (1 - eps)
    Ks = target.gt(target_tau).sum(1).unsqueeze(1)
    Ks = Ks + Ks.eq(0).int()
    target_small_mask = 1 - target.gt(target_tau).float()
    target_smooth_labels = torch.where((C == Ks.float()), target_smooth_labels, target_smooth_labels + target_small_mask * (eps / (C - Ks.float())))
    # print(Ks.sum(1))
    # print(input_logits.st_log_softmax, target_smooth_labels, reduction=reduction)
    # return symmetric_kl_div(input_smooth_labels, target_smooth_labels).mean()
    return symmetric_kl_div(input, target_smooth_labels).mean()

def softmax_kl_loss_sl3(input_logits,target_logits,K_logits=None, eps=0.3, k=-1, tau=1/7, function='softmax', reduction='batchmean'):

    input_log_softmax = F.log_softmax(input_logits, dim=1)

    if function == 'softmax':
        target = F.softmax(target_logits, dim=1)
    else:
        raise('Unsupported function')
    if K_logits is not None:
        K = F.softmax(K_logits, dim=1)
        tau = torch.mean(K,dim=0)
    else:
        tau=torch.mean(target,dim=0)
    # print(target.shape)
    tau =tau.reshape(1,-1)

    N, C = target_logits.shape
    smooth_labels = target.gt(tau).float() * target

    smooth_labels = smooth_labels / smooth_labels.sum(1).unsqueeze(1)
    smooth_labels = smooth_labels * (1 - eps)
    Ks = target.gt(tau).sum(1).unsqueeze(1)


    small_mask = 1 - target.gt(tau).float()
    smooth_labels = smooth_labels + small_mask * (eps / torch.clamp((C - Ks.float()),min=1))

    return F.kl_div(input_log_softmax, smooth_labels,reduction=reduction)



def softmax_kl_loss_sl2(input_logits, target_logits, eps=0.3, k=-1, tau=1/7, function='softmax', reduction='batchmean'):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    # tau = avg_target
    #import pdb; pdb.set_trace()
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)

    if function == 'softmax':
        target = F.softmax(target_logits, dim=1)
        # print(target)
    else:
        raise('Unsupported function')

    N, C = target_logits.shape
    smooth_labels = target.gt(tau).float() * target
    # print(tau)
    # print(target)
    #
    # print(target.gt(tau))
    # sys.exit()
    smooth_labels = smooth_labels / smooth_labels.sum(1).unsqueeze(1)
    smooth_labels = smooth_labels * (1 - eps)
    Ks = target.gt(tau).sum(1).unsqueeze(1)
    Ks = Ks + Ks.eq(0).int()
    small_mask = 1 - target.gt(tau).float()
    smooth_labels = smooth_labels + small_mask * (eps / (C - Ks.float()))

    return F.kl_div(input_log_softmax, smooth_labels, reduction=reduction)

def cross_entropy(logits, labels, reduction='mean'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'

    log_logits = F.log_softmax(logits, dim=1)
    losses = -torch.sum(log_logits * labels, dim=1)  # (N)

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')

def kl_div(p, q):
    # p, q is in shape (batch_size, n_classes)
    return (p * p.log2() - p * q.log2()).sum(dim=1)


def symmetric_kl_div(p, q):
    return kl_div(p, q) + kl_div(q, p)

def js_div(p_output, q_output, get_softmax=True):
    """
    Function that measures JS divergence between target and output logits:
    """
    KLDivLoss = nn.KLDivLoss(reduction='batchmean')
    if get_softmax:
        p_output = F.softmax(p_output)
        q_output = F.softmax(q_output)
    log_mean_output = ((p_output + q_output )/2).log()
    return (KLDivLoss(log_mean_output, p_output) + KLDivLoss(log_mean_output, q_output))/2

class LabelSmoothingCrossEntropy(nn.Module):

    def __init__(self, smoothing=0.1):
        """
        Constructor for the LabelSmoothing module.
        :param smoothing: label smoothing factor
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        assert smoothing < 1.0
        self.smoothing = smoothing
        self.confidence = 1. - smoothing

    def forward(self, x, target):
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()