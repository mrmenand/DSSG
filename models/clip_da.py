import json

import torch
import torch.nn as nn

from clip import clip


class CLIP(nn.Module):
    def __init__(self, args):
        super().__init__()
        clip_model, _ = clip.load(args.model_name, device="cuda")

        prompt_template = 'an image of a {}'
        # prompt_template = 'a photo of a {}'
        classnames_lower = [name.replace("_", " ").lower() for name in args.classnames]
        naive_prompts = [prompt_template.format(classname) for classname in classnames_lower]
        prompts = torch.cat([clip.tokenize(p) for p in naive_prompts])
        prompts = prompts.to(args.device)

        with torch.no_grad():
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.clip_model = clip_model
        self.text_features = text_features.detach().cuda()

    def forward(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()

        return image_features, logits

    def forward_inference(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()
        return image_features, logits



class CLIP_T(nn.Module):
    def __init__(self, args):
        super().__init__()
        clip_model, _ = clip.load(args.model_name, device="cuda")
        prompt_template = getattr(args, "templates", "an image of a {}")
        classnames_lower = [name.replace("_", " ").lower() for name in args.classnames]
        naive_prompts = [prompt_template.format(classname) for classname in classnames_lower]
        prompts = torch.cat([clip.tokenize(p) for p in naive_prompts])
        prompts = prompts.to(args.device)

        self.prompts = prompts
        with torch.no_grad():
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.clip_model = clip_model
        self.text_features = text_features.detach().cuda()
        # self.text_features = torch.load("utils/zeroshot_weights_gpt_both.pt",weights_only=True).t().cuda()

    def forward(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        # logits = logit_scale * image_features @ self.text_features.t()

        text_features = self.clip_model.encode_text(self.prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        # logits_per_image = logit_scale * image_features @ self.text_features.t()
        # logits_per_text = logit_scale *self.text_features @ image_features.t()
        # logits = (logits_per_image+logits_per_text.t())/2
        return image_features, logits


    def forward_inference(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()
        return image_features, logits




class CLIP_TSG(nn.Module):
    def __init__(self, args):
        super().__init__()
        clip_model, _ = clip.load(args.model_name, device="cuda")
        prompt_template = getattr(args, "templates", "an image of a {}")
        classnames_lower = [name.replace("_", " ").lower() for name in args.classnames]
        naive_prompts = [prompt_template.format(classname) for classname in classnames_lower]
        prompts = torch.cat([clip.tokenize(p) for p in naive_prompts])
        prompts = prompts.to(args.device)

        self.prompts = prompts
        with torch.no_grad():
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.clip_model = clip_model
        self.text_features = text_features.detach().cuda()
        # self.text_features = torch.load("utils/zeroshot_weights_gpt_both.pt",weights_only=True).t().cuda()

    def forward(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        # logits = logit_scale * image_features @ self.text_features.t()

        text_features = self.clip_model.encode_text(self.prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_features = text_features.detach()
        logits = logit_scale * image_features @ text_features.t()

        # logits_per_image = logit_scale * image_features @ self.text_features.t()
        # logits_per_text = logit_scale *self.text_features @ image_features.t()
        # logits = (logits_per_image+logits_per_text.t())/2
        return image_features, logits


    def forward_inference(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ self.text_features.t()
        return image_features, logits



class CLIP_TT(nn.Module):
    def __init__(self, args):
        super().__init__()
        clip_model, _ = clip.load(args.model_name, device="cuda")
        prompt_template = getattr(args, "templates", "an image of a {}")
        classnames_lower = [name.replace("_", " ").lower() for name in args.classnames]
        naive_prompts = [prompt_template.format(classname) for classname in classnames_lower]
        prompts = torch.cat([clip.tokenize(p) for p in naive_prompts])
        prompts = prompts.to(args.device)

        self.prompts = prompts
        with torch.no_grad():
            text_features = clip_model.encode_text(prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        self.clip_model = clip_model
        self.text_features = text_features.detach().cuda()
        # self.text_features = torch.load("utils/zeroshot_weights_gpt_both.pt",weights_only=True).t().cuda()

    def forward(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = self.clip_model.logit_scale.exp()
        # logits = logit_scale * image_features @ self.text_features.t()

        text_features = self.clip_model.encode_text(self.prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = logit_scale * image_features @ text_features.t()

        # logits_per_image = logit_scale * image_features @ self.text_features.t()
        # logits_per_text = logit_scale *self.text_features @ image_features.t()
        # logits = (logits_per_image+logits_per_text.t())/2
        logits_fix = logit_scale * image_features @ self.text_features.t()

        return image_features, logits,logits_fix

import torch.nn as nn
import torch
import torch.nn.functional as F

from utils.loss import get_entropy
from utils.tools import LambdaSheduler

class CMKD(nn.Module):
    def __init__(self,args):
        super().__init__()
        self.lamb = LambdaSheduler(max_iter=args.max_iter)
        self.args = args

    def calibrated_coefficient(self, pred, pred_pretrained):
        distance = F.kl_div(pred.log(), pred_pretrained, reduction='none').sum(-1)
        coe = torch.exp(-distance).detach()
        return coe

    def calibrated_coefficient1(self, pred):
        epsilon = 1e-5
        H = -pred * torch.log(pred + epsilon)
        H = H.sum(dim=1)
        coe = torch.exp(-H).detach()
        return coe

    def gini_impurity(self,pred,coe=1.0):
        sum_dim = torch.sum(pred, dim=0).unsqueeze(dim=0).detach()
        return torch.sum(coe * (1 - torch.sum(pred ** 2 / sum_dim, dim=-1)))

    def regularization_term(self, target_pred_clip, source_logit_clip, source_label,lamb):
        return self.args.lambda2*F.cross_entropy(source_logit_clip, source_label) + \
            self.args.lambda3*lamb*self.gini_impurity(target_pred_clip)

    def forward(self, target_logit, target_logit_clip):
        target_pred = F.softmax(target_logit, dim=1)
        target_pred_clip = F.softmax(target_logit_clip, dim=-1)
        coe = self.calibrated_coefficient(target_pred, target_pred_clip)
        target_pred_mix = 0.5 * (target_pred + target_pred_clip.detach())
        lamb = self.lamb.lamb()

        task_loss = self.args.lambda1 * lamb * self.gini_impurity(target_pred, coe)
        distill_loss = self.args.lambda1 * lamb * self.gini_impurity(target_pred_mix, 1 - coe)
        # reg_loss = self.regularization_term(target_pred_clip, source_logit_clip, source_label, lamb)
        reg_loss = self.args.lambda2 * lamb * self.gini_impurity(target_pred_clip)

        self.lamb.step()
        return task_loss + distill_loss + reg_loss


