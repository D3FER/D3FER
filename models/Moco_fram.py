from models.cnn import resModel
from models.resnet import *
from utils.loss import *
import torch

class Moco(nn.Module):
    def __init__(self,basemodel,momentum=0.999,K=128,num_class=7):
        super(Moco, self).__init__()
        self.encoder_q=torch.nn.Sequential(*list(basemodel.children())[:-1])
        self.classifier_q=basemodel.classifier

        # k分支（键分支），初始化与q分支相同
        K_model=resnet18(num_classes=num_class,pretrained=False)
        self.encoder_k = torch.nn.Sequential(*list(K_model.children())[:-1])
        self.classifier_k = K_model.classifier
        self.training_phase=0
        self.momentum=momentum
        self.K=K
        self.register_buffer("queue",torch.randn(512,self.K))
        #self.queue=nn.functional.normalize(self.queue,dim=0)
        self.register_buffer("queue_ptr",torch.zeros(1,dtype=torch.long))
        self.register_buffer("queue_ferlabel",torch.full((self.K,),9))
        self.register_buffer("queue_logit",torch.randn(self.K,num_class))
        self.register_buffer("queue_logit_w",torch.randn(self.K,num_class))
        self.register_buffer("queue_logit_s", torch.randn(self.K, num_class))

        # 初始化k分支的参数与q分支相同
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)  # 复制权重
            param_k.requires_grad = False  # 冻结k分支的梯度

        for param_q, param_k in zip(self.classifier_q.parameters(), self.classifier_k.parameters()):
            param_k.data.copy_(param_q.data)  # 复制权重
            param_k.requires_grad = False

    @torch.no_grad()
    def _init_key_branch(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)  # 复制权重
            param_k.requires_grad = False  # 冻结k分支的梯度

        for param_q, param_k in zip(self.classifier_q.parameters(), self.classifier_k.parameters()):
            param_k.data.copy_(param_q.data)  # 复制权重
            param_k.requires_grad = False

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

        for param_q, param_k in zip(self.classifier_q.parameters(), self.classifier_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self,keys,logits,logits_w,logits_s,targets):
        batch_size=keys.shape[0]
        ptr=int(self.queue_ptr)

        if ptr+batch_size>self.K:
            overflow = ptr + batch_size - self.K
            self.queue[:, ptr:] = keys[:self.K - ptr].T
            self.queue[:, :overflow] = keys[self.K - ptr:].T

            # 同样处理标签队列
            self.queue_ferlabel[ptr:] = targets[:self.K - ptr]
            self.queue_ferlabel[:overflow] = targets[self.K - ptr:]

            self.queue_logit[ptr:,:]=logits[:self.K-ptr]
            self.queue_logit[:overflow,:]=logits[self.K-ptr:]

            self.queue_logit_w[ptr:, :] = logits_w[:self.K - ptr]
            self.queue_logit_w[:overflow, :] = logits_w[self.K - ptr:]

            self.queue_logit_s[ptr:, :] = logits_s[:self.K - ptr]
            self.queue_logit_s[:overflow, :] = logits_s[self.K - ptr:]
        else:
            # 正常情况：直接填充
            self.queue[:, ptr:ptr + batch_size] = keys.T
            self.queue_ferlabel[ptr:ptr + batch_size] = targets
            self.queue_logit[ptr:ptr + batch_size,:]=logits
            self.queue_logit_w[ptr:ptr + batch_size,:]=logits_w
            self.queue_logit_s[ptr:ptr + batch_size, :] = logits_s

        #更新队列指针
        self.queue_ptr[0]=(ptr+batch_size)%self.K

    @torch.no_grad()
    def _batch_shuffle(self,x):
        batch_size=x.shape[0]
        idx_shuffle=torch.randperm(batch_size).cuda()
        idx_unshuffle=torch.argsort(idx_shuffle)

        x_shuffled=x[idx_shuffle]
        return x_shuffled,idx_unshuffle

    @torch.no_grad()
    def _batch_unshuffle(self,x,idx_unshuffle):
        return x[idx_unshuffle]



    def forward(self,x_w,x_s,targets):
        #更新K分支的参数
        if self.training and self.training_phase==2:
            self._momentum_update_key_encoder()

        batch_size=x_w.shape[0]
        features_w=self.encoder_q(x_w)
        features_w=features_w.view(batch_size,-1)
        output_w=self.classifier_q(features_w)

        features_s=self.encoder_q(x_s)
        features_s=features_s.view(batch_size,-1)
        output_s=self.classifier_q(features_s)


        with torch.no_grad():
            shuffled_x_s,idx_unshuffle=self._batch_shuffle(x_s)
            features_k=self.encoder_k(shuffled_x_s)
            features_k=features_k.view(batch_size,-1)
            output_k=self.classifier_k(features_k)

            features_k=self._batch_unshuffle(features_k,idx_unshuffle)
            output_k=self._batch_unshuffle(output_k,idx_unshuffle)

        if self.training and self.training_phase==1:
            self._dequeue_and_enqueue(features_k,output_k,output_w,output_s,targets)


        K_features=self.queue.clone().detach()
        K_logits=self.queue_logit.clone().detach()
        K_labels=self.queue_ferlabel.clone().detach()
        logits_w=self.queue_logit_w.clone().detach()
        logits_s=self.queue_logit_s.clone().detach()
        return output_w,output_s,output_k,logits_w,logits_s,K_logits,features_s,K_features,K_labels
