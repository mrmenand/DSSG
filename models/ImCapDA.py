from models.clip_da import CLIP, CLIP_T, CMKD
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F



class ImCapDA(nn.Module):
    def __init__(self, args):
        super(ImCapDA, self).__init__()
        self.args = args

        clip_model = CLIP(args)
        self.output_dim = clip_model.clip_model.visual.output_dim
        self.clip_model = clip_model.cuda()

        # define the task head
        self.classifier_layer = nn.Sequential(
            nn.BatchNorm1d(self.output_dim),
            nn.LayerNorm(self.output_dim, eps=1e-6),
            nn.Linear(self.output_dim, args.num_class, bias=False))
        self.classifier_layer.apply(weights_init_classifier)
        self.cmkd = CMKD(args)


    def forward(self, image ):
        self.clip_model.apply(fix_bn)
        image_features, logits_clip = self.clip_model(image)

        logits_fc = self.classifier_layer(image_features)

        return image_features,logits_clip, logits_fc

    def get_parameters(self, initial_lr=1.0):
        params = [
                  {'params': self.clip_model.clip_model.transformer.parameters(), 'lr': initial_lr},
                  {'params': self.clip_model.clip_model.visual.parameters(), 'lr': initial_lr},
                  {'params': self.classifier_layer.parameters(), 'lr': self.args.multiple_lr_classifier * initial_lr}
                  ]
        return params





def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
    elif classname.find('BatchNorm') != -1:
        m.bias.requires_grad_(False)
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()


class LambdaSheduler(nn.Module):
    def __init__(self, gamma=1.0, max_iter=1000, **kwargs):
        super(LambdaSheduler, self).__init__()
        self.gamma = gamma
        self.max_iter = max_iter
        self.curr_iter = 0

    def lamb(self):
        p = self.curr_iter / self.max_iter
        lamb = 2. / (1. + np.exp(-self.gamma * p)) - 1
        return lamb

    def step(self):
        self.curr_iter = min(self.curr_iter + 1, self.max_iter)