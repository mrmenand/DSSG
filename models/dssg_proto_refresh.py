import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from clip import clip
from models.ImCapDA import weights_init_classifier, fix_bn
from models.clip_da import CLIP, CMKD

warnings.filterwarnings("ignore")


class CLIP_T_ProtoRefresh(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        clip_model, _ = clip.load(args.model_name, device="cuda")

        prompt_template = getattr(args, "templates", "an image of a {}")
        classnames_lower = [name.replace("_", " ").lower() for name in args.classnames]
        naive_prompts = [prompt_template.format(classname) for classname in classnames_lower]

        prompts = torch.cat([clip.tokenize(p) for p in naive_prompts])
        prompts = prompts.to(args.device)

        self.clip_model = clip_model
        self.register_buffer("prompts", prompts)

        with torch.no_grad():
            text_features = self.clip_model.encode_text(self.prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            text_features = text_features.float()

        # 缓存 class prototype，不训练
        self.register_buffer("class_prototype", text_features.detach().clone(), )

    @torch.no_grad()
    def refresh_prototype_cache(self):
        text_features = self.clip_model.encode_text(self.prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self.class_prototype.copy_(text_features.float())

    def get_class_prototype(self):
        prototype = F.normalize(self.class_prototype, dim=-1)
        return prototype

    def prototype_regularization(self):
        return torch.tensor(0.0).to(self.args.device)

    def forward(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prototype = self.get_class_prototype()

        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale.float() * image_features.float() @ prototype.t()

        return image_features, logits

    def forward_inference(self, image):
        image_features = self.clip_model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        prototype = self.get_class_prototype()

        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale.float() * image_features.float() @ prototype.t()

        return image_features, logits


class ImCapFusionDAC(nn.Module):
    def __init__(self, args):
        super(ImCapFusionDAC, self).__init__()

        self.args = args

        if args.dssg:
            clip_model = CLIP_T_ProtoRefresh(args)
        else:
            clip_model = CLIP(args)

        self.output_dim = clip_model.clip_model.visual.output_dim
        self.clip_model = clip_model.cuda()

        self.classifier_layer = nn.Sequential(nn.BatchNorm1d(self.output_dim * 2),
            nn.LayerNorm(self.output_dim * 2, eps=1e-6), nn.Linear(self.output_dim * 2, args.num_class, bias=False), )
        self.classifier_layer.apply(weights_init_classifier)

        self.cmkd = CMKD(args)

    def forward(self, image, blip_text):
        self.clip_model.apply(fix_bn)

        image_features, logits_clip = self.clip_model(image)

        blip_texts = torch.cat([clip.tokenize(p, truncate=True) for p in blip_text]).to(self.args.device)

        blip_text_features = self.clip_model.clip_model.encode_text(blip_texts)
        blip_text_features = blip_text_features / blip_text_features.norm(dim=-1, keepdim=True)

        features_combine = torch.cat((image_features, blip_text_features), dim=1, )

        logits_fc = self.classifier_layer(features_combine)

        return image_features, blip_text_features, logits_clip, logits_fc

    def forward_infer(self, image, blip_text):
        self.clip_model.apply(fix_bn)

        image_features, logits_clip = self.clip_model.forward_inference(image)

        blip_texts = torch.cat([clip.tokenize(p, truncate=True) for p in blip_text]).to(self.args.device)

        blip_text_features = self.clip_model.clip_model.encode_text(blip_texts)
        blip_text_features = blip_text_features / blip_text_features.norm(dim=-1, keepdim=True)

        features_combine = torch.cat((image_features, blip_text_features), dim=1, )

        logits_fc = self.classifier_layer(features_combine)

        return image_features, blip_text_features, logits_clip, logits_fc

    @torch.no_grad()
    def refresh_prototype_cache(self):
        if hasattr(self.clip_model, "refresh_prototype_cache"):
            self.clip_model.refresh_prototype_cache()

    def prototype_regularization(self):
        return torch.tensor(0.0).to(self.args.device)

    def get_parameters(self, initial_lr=1.0):
        params = [{"params": self.clip_model.clip_model.transformer.parameters(), "lr": initial_lr, },
            {"params": self.clip_model.clip_model.visual.parameters(), "lr": initial_lr, },
            {"params": self.classifier_layer.parameters(), "lr": self.args.multiple_lr_classifier * initial_lr, }, ]

        return params
