import warnings
warnings.filterwarnings("ignore")
import numpy as np
from torchvision import transforms
from data_processing import transform as T
import torch
import argparse
from sklearn.metrics import f1_score
from time import time
from data_processing.sam import SAM
import pandas as pd
import cv2
import torch.nn.functional as F
from data_processing.randaugument import  RandomAugment
import random
import os
from data_processing.ferdatasets import RafDataSet
from models.cnn import resModel
from utils.loss import *
from models.Moco_fram import Moco
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.beta import Beta


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='rafdb', help='dataset')
    parser.add_argument('--pretrained', type=bool, default=True, help='whether use pretrained model')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size.')
    parser.add_argument('--val_batch_size', type=int, default=128, help='Batch size for validation.')
    parser.add_argument('--optimizer', type=str, default="adam", help='Optimizer, adam or sgd.')
    parser.add_argument('--lr', type=float, default=0.0005, help='Initial learning rate for sgd.')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum for sgd')
    parser.add_argument('--workers', default=2, type=int, help='Number of data loading workers (default: 4)')
    parser.add_argument('--epochs', type=int, default=300, help='Total training epochs.')
    parser.add_argument('--gpu', type=str, default='5', help='assign multi-gpus by comma concat')
    parser.add_argument('--K', type=int, default=1024, help='length of K_Queue')
    parser.add_argument('--T', type=float, default=0.07)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--num_class', type=int, default=7, help='num of class')
    parser.add_argument('--m', type=float, default=0.999, help='param of momentum')
    parser.add_argument('--warmup', type=int, default=10, help='warmup epoch')
    parser.add_argument('--flag', type=str, default="MCAS", help='model type')
    parser.add_argument('--theta', type=float, default=0.4, help='model type')
    parser.add_argument('--gamma', type=float, default=0.1, help='model type')
    parser.add_argument('--noise', type=float, default=0, help='model type')
    return parser.parse_args()
args = parse_args()
if args.noise==0.1:
    acc_thre=89.13
elif args.noise==0.2:
    acc_thre=88.08
elif args.noise==0.3:
    acc_thre=87.19
else:
    acc_thre=90.50

theta=args.theta
gama=args.gamma

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def adjust_learning_rate(optimizer, epoch):
    print('\n******************************\n\tAdjusted learning rate: ' + str(epoch) + '\n')
    for param_group in optimizer.param_groups:
        param_group['lr'] *= 0.95
        print(param_group['lr'])
    print('******************************')

def accuracy(logit, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    output = F.softmax(logit, dim=1)
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res[0]

class GCELoss(torch.nn.Module):
    def __init__(self, num_classes, q=0.7, gpu=None):
        super(GCELoss, self).__init__()
        self.device = torch.device('cuda:%s'%gpu) if gpu else torch.device('cpu')
        self.num_classes = num_classes
        self.q = q

    def forward(self, pred, labels):
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)
        label_one_hot = torch.nn.functional.one_hot(labels, self.num_classes).float().cuda()
        gce = (1. - torch.pow(torch.sum(label_one_hot * pred, dim=1), self.q)) / self.q
        return gce.mean()

def CMA_LOSS(features_q, targets, features_k, labels_k,num_class,  K_logits=None ,temperature=0.07):

    if K_logits is not None:
        #print("yes")
        K_log=F.softmax(K_logits,dim=1)
        tau = torch.mean(K_log, dim=0)
        vals = K_log[torch.arange(K_log.size(0)), labels_k]
        thre=tau[labels_k]
        indices = torch.nonzero(vals > thre).squeeze()
        features_k=features_k[:,indices]
        labels_k=labels_k[indices]
    features_q = nn.functional.normalize(features_q, dim=1)
    features_k = nn.functional.normalize(features_k, dim=0)


    similarity = torch.einsum("nc,ck->nk", [features_q, features_k])
    similarity = similarity / temperature

    positive_mask=(targets.unsqueeze(1)==labels_k.unsqueeze(0)).float()
    exp_logits=torch.exp(similarity)
    sum_exp_logits=torch.sum(exp_logits,dim=1,keepdim=True)
    probs=exp_logits/sum_exp_logits

    positive_probs=(probs*positive_mask).sum(dim=1)

    loss=-torch.log(positive_probs+1e-12).mean()

    return loss

def compute_class_mean(distance,labels,num_class):
    # 初始化结果字典
    class_means = torch.zeros(num_class,).cuda()

    # 对每个类别计算平均值
    for cls in range(num_class):
        # 找到属于当前类别的索引
        indices = (labels== cls)

        # 提取属于当前类别的距离值
        class_values = distance[indices]

        # 计算平均值
        class_mean = torch.mean(class_values)

        # 存储结果
        class_means[int(cls)] = class_mean.item()  # 转换为 Python 原生类型

    return class_means

def cal_distance(logits,labels):
    max_values, _ = torch.max(logits, dim=1)
    label_values = logits[torch.arange(logits.size(0)), labels]
    distance = max_values - label_values
    return distance


def Instances_group(output_w, output_s, logits_w, logits_s,labels,K_labels,K_logits):

    num_class=output_w.shape[1]
    output_w,output_s=F.softmax(output_w,dim=1),F.softmax(output_s,dim=1)
    logits_w=F.softmax(logits_w,dim=1)
    logits_s=F.softmax(logits_s,dim=1)

    w_distance=cal_distance(logits_w,K_labels)
    w_class_mean=compute_class_mean(w_distance,K_labels,num_class)
    #w_indices=torch.nonzero(w_distance!=0).squeeze()


    s_distance=cal_distance(logits_s,K_labels)
    s_class_mean=compute_class_mean(s_distance,K_labels,num_class)
    #s_indices=torch.nonzero(s_distance!=0).squeeze()

    # 计算w分支的clean instance
    W_distance=cal_distance(output_w,labels)
    W_thre=w_class_mean[labels]
    #计算s分支的clean instance
    S_distance=cal_distance(output_s,labels)
    S_thre=s_class_mean[labels]
    W_thre=torch.min(W_thre, torch.tensor(gama))
    S_thre=torch.min(S_thre,torch.tensor(gama))
    W_clean_mask = W_distance < W_thre
    S_clean_mask = S_distance < S_thre
    #print(w_class_mean,s_class_mean)




    # 计算两个分支的交集
    intersection_mask = W_clean_mask & S_clean_mask

    union_mask=W_clean_mask | S_clean_mask

    hard_mask=union_mask^intersection_mask

    Union_output=0.5*output_w+0.5*output_s

    U_distance=cal_distance(Union_output,labels)

    U_class_mean=torch.maximum(s_class_mean,w_class_mean)
    U_thre=U_class_mean[labels]
    #U_thre=torch.max(U_thre,torch.tensor(theta))

    relabel_mask=U_distance>theta+U_thre
    dirty_logits=Union_output[relabel_mask]
    pesudo_labels=torch.argmax(dirty_logits,dim=1)

    K_distance = cal_distance(K_logits, K_labels)
    K_thre=U_class_mean[K_labels]
    K_thre = torch.min(K_thre, torch.tensor(gama))
    K_clean_mask=K_distance<K_thre


    return intersection_mask,hard_mask,relabel_mask,pesudo_labels,K_clean_mask


def run_training():

    setup_seed(0)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    print("Work on GPU: ", os.environ['CUDA_VISIBLE_DEVICES'])
    print(f"noise:{args.noise} theta:{args.theta} K:{args.K} gamma:{args.gamma} warmup:{args.warmup} m:{args.m}")

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    trans_weak = T.Compose([
        T.Resize((224, 224)),
        T.PadandRandomCrop(border=4, cropsize=(224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.Normalize(mean, std),
        T.ToTensor(),
    ])

    trans_strong = T.Compose([
        T.Resize((224, 224)),
        T.PadandRandomCrop(border=4, cropsize=(224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        RandomAugment(2, 10),
        T.Normalize(mean, std),
        # transforms.RandomErasing(scale=(0.02, 0.25)),
        T.ToTensor(),
    ])

    data_transforms_val = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    datapath = '/home/Data/RAF/basic'

    train_dataset = RafDataSet(datapath, phase='train', noise=args.noise,transform=[trans_weak, trans_strong])
    val_dataset = RafDataSet(datapath, phase='test', noise=args.noise,transform=[data_transforms_val, data_transforms_val])

    val_num = val_dataset.__len__()
    print('Train set size:', train_dataset.__len__())
    print('Validation set size:', val_dataset.__len__())

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               # sampler=ImbalancedDatasetSampler(train_dataset),
                                               batch_size=args.batch_size,
                                               num_workers=args.workers,
                                               shuffle=True,
                                               pin_memory=True)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=args.val_batch_size,
                                             num_workers=args.workers,
                                             shuffle=False,
                                             pin_memory=True)

    if args.optimizer == 'adamw':
        # base_optimizer = torch.optim.AdamW(params, args.lr, weight_decay=1e-4)
        base_optimizer = torch.optim.AdamW
    elif args.optimizer == 'adam':
        # base_optimizer = torch.optim.Adam(params, args.lr, weight_decay=1e-4)
        base_optimizer = torch.optim.Adam
    elif args.optimizer == 'sgd':
        # base_optimizer = torch.optim.SGD(params, args.lr, momentum=args.momentum, weight_decay=1e-4)
        base_optimizer = torch.optim.SGD
    else:
        raise ValueError("Optimizer not supported.")

    print("batch_size:", args.batch_size)
    print("GPU:", args.gpu)

    basemodel=resModel(args)
    model=Moco(basemodel,momentum=args.m,K=args.K,num_class=args.num_class)
    model=model.cuda()

    ce_loss=torch.nn.CrossEntropyLoss().cuda()
    gce_loss=GCELoss(num_classes=args.num_class)

    lsce_loss=LabelSmoothingCrossEntropy(smoothing=0.2)


    #optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    optimizer=SAM(model.parameters(),torch.optim.Adam,lr=args.lr,rho=0.05,adaptive=False,)

    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=0.98)
    print("OK")

    best_acc1=0
    best_acc2=0
    lambda_c,lambda_h,lambda_m=1,0.2,0.2

    for epoch in range(args.epochs):
        print(f"Epoch :{epoch+1} Training Begin")

        begin_time=time()
        model.train()


        train_total=0
        train_correct=0
        total_clean_num=0
        total_hard_num=0
        total_mix_num=0
        total_noisy_num=0
        total_num=0
        total_uncertain_num=0

        for i,(images1,images2,labels,indexes) in enumerate(train_loader):

            instance_num=images1.shape[0]

            # 第一阶段优化
            optimizer.zero_grad()
            model.training_phase=1
            images1,images2,labels=images1.cuda(),images2.cuda(),labels.cuda()

            output_w, output_s,output_k, logits_w, logits_s, K_logits, features_s, K_features, K_labels = model(images1, images2,
                                                                                                       labels)

            if epoch < args.warmup:

                # loss=ce_loss(logits1,labels)
                loss = ce_loss(output_w, labels) + ce_loss(output_s, labels)+2*lsce_loss(output_w,labels)+2*lsce_loss(output_s,labels)
            else:
                clean_mask, hard_mask, relabel_mask, pesudo_labels, K_clean_mask = Instances_group(output_w, output_s,
                                                                                                   logits_w,
                                                                                                   logits_s, labels,
                                                                                                   K_labels, K_logits)

                new_labels = labels.detach().clone()
                new_labels[relabel_mask] = pesudo_labels

                M_mask = clean_mask |hard_mask| relabel_mask
                U_mask = ~M_mask

                # cma_loss = CMA_LOSS(features_s[M_mask], new_labels[M_mask], K_features[:, K_clean_mask],
                #                     K_labels[K_clean_mask], args.num_class)
                #
                loss_ch = ce_loss(output_w[M_mask], new_labels[M_mask]) + ce_loss(output_s[M_mask], new_labels[M_mask]) \
                          + 2 * lsce_loss(output_w[M_mask], new_labels[M_mask]) + 2 * lsce_loss(output_s[M_mask],
                                                                                                new_labels[M_mask])
                loss_u=(gce_loss(output_s[U_mask],new_labels[U_mask])+gce_loss(output_w[U_mask],new_labels[U_mask]))
                loss =(M_mask.sum()/len(M_mask))* loss_ch+(U_mask.sum()/len(U_mask))*loss_u# + cma_loss

                # cma_loss = CMA_LOSS(features_s, new_labels, K_features,
                #                     K_labels, args.num_class)
                # loss_ch = ce_loss(output_w, new_labels) + ce_loss(output_s, new_labels) \
                #           + 2 * lsce_loss(output_w, new_labels) + 2 * lsce_loss(output_s, new_labels)
                #loss = loss_ch + cma_loss
                #loss=loss_ch+cma_loss
            loss.backward()
            optimizer.first_step(zero_grad=True)



            #第二阶段更新
            model.training_phase=2
            images1, images2, labels = images1.cuda(), images2.cuda(), labels.cuda()

            output_w,output_s,output_k,logits_w,logits_s,K_logits,features_s,K_features,K_labels= model(images1, images2, labels)

            if epoch < args.warmup:
                # loss=ce_loss(logits1,labels)
                loss = ce_loss(output_w,labels)+ce_loss(output_s,labels)+2*lsce_loss(output_w,labels)+2*lsce_loss(output_s,labels)
            else:
                clean_mask, hard_mask, relabel_mask, pesudo_labels, K_clean_mask = Instances_group(output_w, output_s,
                                                                                                   logits_w,
                                                                                                   logits_s, labels,
                                                                                                   K_labels, K_logits)

                new_labels = labels.detach().clone()
                new_labels[relabel_mask] = pesudo_labels

                M_mask = clean_mask| hard_mask| relabel_mask
                U_mask=~M_mask

                # cma_loss = CMA_LOSS(features_s[M_mask], new_labels[M_mask], K_features[:, K_clean_mask],
                #                     K_labels[K_clean_mask], args.num_class)
                #
                clean_num, hard_num, noisy_num, mix_num = clean_mask.sum(), hard_mask.sum(), relabel_mask.sum(), M_mask.sum()
                uncertain_num=U_mask.sum()
                loss_ch = ce_loss(output_w[M_mask], new_labels[M_mask]) + ce_loss(output_s[M_mask], new_labels[M_mask]) \
                          + 2 * lsce_loss(output_w[M_mask], new_labels[M_mask]) + 2 * lsce_loss(output_s[M_mask],
                                                                                                new_labels[M_mask])

                loss_u = (gce_loss(output_s[U_mask], new_labels[U_mask]) + gce_loss(output_w[U_mask],
                                                                                    new_labels[U_mask]))
                loss = (M_mask.sum() / len(M_mask)) * loss_ch + (U_mask.sum() / len(U_mask)) * loss_u# + cma_loss

                # cma_loss = CMA_LOSS(features_s, new_labels, K_features,
                #                     K_labels, args.num_class)
                # loss_ch = ce_loss(output_w, new_labels) + ce_loss(output_s, new_labels) \
                #           + 2 * lsce_loss(output_w, new_labels) + 2 * lsce_loss(output_s,new_labels)
                # loss=loss_ch+cma_loss
                 #print(f"loss_c:{loss_c} loss_h: {loss_h} cma_loss:{cma_loss}")

                total_clean_num+=clean_num
                total_hard_num+=hard_num
                total_mix_num+=mix_num
                total_uncertain_num+=uncertain_num
                total_noisy_num+=noisy_num


            loss.backward()
            optimizer.second_step(zero_grad=True)

            prec1 = accuracy(output_s,labels, topk=(1,))
            train_total+=1
            train_correct+=prec1
            total_num += instance_num

        # if epoch < args.warmup:
        #     model._init_key_branch()
        train_acc1 = float(train_correct) / float(train_total)

        clean_ratio=float(total_clean_num)/float(total_num)
        hard_ratio=float(total_hard_num)/float(total_num)
        noisy_ratio=float(total_noisy_num)/float(total_num)
        mix_ratio=float(total_mix_num)/float(total_num)
        uncertain_ratio=float(total_uncertain_num)/float(total_num)
        print(f"Clean raito : {clean_ratio} Hard ratio: {hard_ratio} Noisy ratio:{noisy_ratio} M_ratio:{mix_ratio} U_ratio:{uncertain_ratio}/n")
        print(f"Epoch :{epoch+1}  Training Accuracy:{train_acc1}")
        print(f"训练时间 {(time()-begin_time)/60} m")

        print("Evaluating ...")

        scheduler.step()

        model.eval()

        correct_test1=0
        correct_test2=0
        total_test=0
        with torch.no_grad():
            model.training_phase=0
            for images1,images2,labels,_ in val_loader:
                images1,images2,labels=images1.cuda(),images2.cuda(),labels.cuda()

                output_w, output_s, output_k,logits_w, logits_s, K_logits, features_s, K_features, K_labels = model(images1, images2,labels)

                outputs2=F.softmax(output_k,dim=1)
                _,pred2=torch.max(outputs2.data,1)

                outputs1=F.softmax(output_w,dim=1)
                _,pred1=torch.max(outputs1.data,1)



                total_test+=labels.size(0)
                correct_test1+=(pred1.cpu() == labels.cpu()).sum()

                correct_test2+=(pred2.cpu()==labels.cpu()).sum()



            acc1=100*float(correct_test1)/float(total_test)
            acc2=100*float(correct_test2)/float(total_test)


        if best_acc1<acc1:
            best_acc1=acc1
            # if best_acc>0.89:
        if best_acc2<acc2:
            best_acc2=acc2
            if best_acc2>=acc_thre:
                #保存参数到checkpoint
                print("保存参数")
                save_path=f"/home/MCNL/Ablation_Checkpoint/Dataset-{args.dataset}-noise-{args.noise}_Epoch-{epoch}_K-{args.K}_theta-{args.theta}_gamma-{args.gamma}_warmup-{args.warmup}_lr-{args.lr}_theta-{theta}_gamma-{gama}_Batchsize-{args.batch_size}_m-{args.m}_acc-{round(best_acc2,2)}.pth"
                K_branch_params={
                    "encoder_K":model.encoder_k.state_dict(),
                    "classifier_K":model.classifier_k.state_dict(),
                    "encoder_Q":model.encoder_q.state_dict(),
                    "classifier_Q":model.classifier_q.state_dict()
                }
                torch.save(K_branch_params,save_path)



        print(f"Epoch :{epoch + 1}  Test Accuracy:{acc1} Best Accuracy:{best_acc1}\n Test Accuracy2:{acc2} Best Accuracy2:{best_acc2}\n\n")

if __name__=="__main__":
    run_training()