import os
import torch
import torch.nn as nn
from clip import clip
from clip.make_model import weights_init_classifier, fix_bn
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from models.cmkd import CMKD

_tokenizer = _Tokenizer()


# =========================================================================
# 1. Text Encoder
# =========================================================================
class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = clip_model.token_embedding
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        """CoOp 模式：接收可学习 Prompt 矩阵进行前向传播"""
        x = prompts + self.positional_embedding.type(self.dtype)  # [C, 77, D]
        x = x.permute(1, 0, 2)  # [77, C, D]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [C, 77, D]
        x = self.ln_final(x).type(self.dtype)  # [C, 77, D]

        eot_idx = tokenized_prompts.argmax(dim=-1)  # [C]
        text_features = x[torch.arange(x.shape[0], device=x.device), eot_idx] @ self.text_projection  # [C, D]
        return text_features

    def encode_text(self, text):
        """标准模式：接收外部 BLIP 文本进行常规特征提取"""
        x = self.token_embedding(text).type(self.dtype)  # [B, 77, D]
        x = x + self.positional_embedding.type(self.dtype)  # [B, 77, D]
        x = x.permute(1, 0, 2)  # [77, B, D]
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # [B, 77, D]
        x = self.ln_final(x).type(self.dtype)  # [B, 77, D]

        text_features = x[torch.arange(x.shape[0], device=x.device), text.argmax(
            dim=-1)] @ self.text_projection  # [B, D]
        return text_features


# =========================================================================
# 2. Prompt Learner
# =========================================================================
class PromptLearner(nn.Module):
    def __init__(self, args, clip_model, classnames, n_ctx=4, ctx_init="a photo of a"):
        super().__init__()
        self.args = args
        self.dtype = clip_model.dtype
        self.device = args.device

        classnames = [name.replace("_", " ").lower() for name in classnames]
        self.classnames = classnames
        self.n_cls = len(classnames)
        self.n_ctx = n_ctx

        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init is not None and len(ctx_init.strip()) > 0:
            ctx_init = ctx_init.replace("_", " ")
            init_words = ctx_init.split(" ")
            n_init = len(init_words)

            prompt = clip.tokenize(ctx_init).to(self.device)

            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(self.dtype)

            init_vectors = embedding[0, 1: 1 + n_init, :]  # [n_init, D]

            if n_ctx <= n_init:
                ctx_vectors = init_vectors[:n_ctx, :].clone()  # [M, D]
            else:
                random_vectors = torch.empty(n_ctx - n_init, ctx_dim, dtype=self.dtype, device=self.device)
                nn.init.normal_(random_vectors, std=0.02)
                ctx_vectors = torch.cat([init_vectors, random_vectors], dim=0)  # [M, D]
        else:
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=self.dtype, device=self.device)
            nn.init.normal_(ctx_vectors, std=0.02)

        prompt_prefix = " ".join(["X"] * n_ctx)

        self.prompt_prefix = prompt_prefix
        self.ctx = nn.Parameter(ctx_vectors)  # [M, D]
        self.ctx_init_state = ctx_vectors.detach().clone()

        prompts = [prompt_prefix + " " + name  for name in classnames]
        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(self.device)  # [C, 77]

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(self.dtype)  # [C, 77, D]

        self.register_buffer("tokenized_prompts", tokenized_prompts)
        self.register_buffer("token_prefix", embedding[:, :1, :])  # [C, 1, D]
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # [C, 77 - 1 - M, D]

    def reset(self):
        with torch.no_grad():
            self.ctx.copy_(self.ctx_init_state)

    def forward(self):
        ctx = self.ctx  # [M, D]
        ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)  # [C, M, D]

        prompts = torch.cat(
            [
                self.token_prefix,  # [C, 1, D]
                ctx,  # [C, M, D]
                self.token_suffix  # [C, *, D]
            ],
            dim=1
        )  # [C, 77, D]

        return prompts
# =========================================================================
# 2. Prompt Learner: CSC Version
# =========================================================================
# class PromptLearner(nn.Module):
#     def __init__(self, args, clip_model, classnames, n_ctx=4, ctx_init="an image of a"):
#         super().__init__()
#
#         self.args = args
#         self.dtype = clip_model.dtype
#         self.device = args.device
#
#         classnames = [name.replace("_", " ").lower() for name in classnames]
#         self.classnames = classnames
#         self.n_cls = len(classnames)
#         self.n_ctx = n_ctx
#
#         ctx_dim = clip_model.ln_final.weight.shape[0]
#
#         if ctx_init is not None and len(ctx_init.strip()) > 0:
#             ctx_init = ctx_init.replace("_", " ")
#             init_words = ctx_init.split(" ")
#             n_init = len(init_words)
#
#             prompt = clip.tokenize(ctx_init).to(self.device)
#
#             with torch.no_grad():
#                 embedding = clip_model.token_embedding(prompt).type(self.dtype)
#
#             init_vectors = embedding[0, 1: 1 + n_init, :]  # [n_init, D]
#
#             if n_ctx <= n_init:
#                 ctx_vectors = init_vectors[:n_ctx, :].clone()  # [M, D]
#             else:
#                 random_vectors = torch.empty(
#                     n_ctx - n_init,
#                     ctx_dim,
#                     dtype=self.dtype,
#                     device=self.device
#                 )
#                 nn.init.normal_(random_vectors, std=0.02)
#
#                 ctx_vectors = torch.cat(
#                     [init_vectors, random_vectors],
#                     dim=0
#                 )  # [M, D]
#         else:
#             ctx_vectors = torch.empty(
#                 n_ctx,
#                 ctx_dim,
#                 dtype=self.dtype,
#                 device=self.device
#             )
#             nn.init.normal_(ctx_vectors, std=0.02)
#
#         prompt_prefix = " ".join(["X"] * n_ctx)
#
#         self.prompt_prefix = prompt_prefix
#
#         # CSC: each class owns an independent context
#         # [M, D] -> [C, M, D]
#         ctx_vectors = ctx_vectors.unsqueeze(0).repeat(self.n_cls, 1, 1)
#
#         self.ctx = nn.Parameter(ctx_vectors)  # [C, M, D]
#
#         self.register_buffer(
#             "ctx_init_state",
#             ctx_vectors.detach().clone()
#         )
#
#         prompts = [
#             prompt_prefix + " " + name
#             for name in classnames
#         ]
#
#         tokenized_prompts = torch.cat(
#             [clip.tokenize(p) for p in prompts]
#         ).to(self.device)  # [C, 77]
#
#         with torch.no_grad():
#             embedding = clip_model.token_embedding(
#                 tokenized_prompts
#             ).type(self.dtype)  # [C, 77, D]
#
#         self.register_buffer("tokenized_prompts", tokenized_prompts)
#         self.register_buffer("token_prefix", embedding[:, :1, :])  # [C, 1, D]
#         self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # [C, 77 - 1 - M, D]
#
#     def reset(self):
#         with torch.no_grad():
#             self.ctx.copy_(self.ctx_init_state)
#
#     def forward(self):
#         ctx = self.ctx  # [C, M, D]
#
#         prompts = torch.cat(
#             [
#                 self.token_prefix,  # [C, 1, D]
#                 ctx,                # [C, M, D]
#                 self.token_suffix   # [C, *, D]
#             ],
#             dim=1
#         )  # [C, 77, D]
#
#         return prompts

# =========================================================================
# 3. CLIP Wrapper
# =========================================================================
class CLIP_T(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        clip_model, _ = clip.load(args.model_name, device=args.device)

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype

        self.prompt_learner = PromptLearner(
            args=args,
            clip_model=clip_model,
            classnames=args.classnames,
            n_ctx=getattr(args, "n_ctx", 4),
            ctx_init=getattr(args, "ctx_init", "an image of a")
        )

    def get_text_features(self):
        prompts = self.prompt_learner()  # [C, 77, D]
        tokenized_prompts = self.prompt_learner.tokenized_prompts  # [C, 77]

        text_features = self.text_encoder(prompts, tokenized_prompts)  # [C, D]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features  # [C, D]

    def encode_text(self, text):
        return self.text_encoder.encode_text(text)

    def forward(self, image):
        image_features = self.image_encoder(image.type(self.dtype))  # [B, D]
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        text_features = self.get_text_features()  # [C, D]

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()  # [B, C]

        return image_features, logits


# =========================================================================
# 4. Main Model Container
# =========================================================================
class ImCapFusionDAC(nn.Module):
    def __init__(self, args):
        super(ImCapFusionDAC, self).__init__()
        self.args = args

        self.clip_model = CLIP_T(args).cuda()
        self.output_dim = self.clip_model.image_encoder.output_dim

        self.classifier_layer = nn.Sequential(
            nn.BatchNorm1d(self.output_dim * 2),
            nn.LayerNorm(self.output_dim * 2, eps=1e-6),
            nn.Linear(self.output_dim * 2, args.num_class, bias=False)
        )
        self.classifier_layer.apply(weights_init_classifier)
        self.cmkd = CMKD(args)

    def forward(self, image, blip_text):
        self.clip_model.apply(fix_bn)

        image_features, logits_clip = self.clip_model(image)  # [B, D], [B, C]

        blip_texts = torch.cat([clip.tokenize(p, truncate=True) for p in blip_text]).to(self.args.device)  # [B, 77]
        blip_text_features = self.clip_model.encode_text(blip_texts)  # [B, D]
        blip_text_features = blip_text_features / blip_text_features.norm(dim=-1, keepdim=True)

        features_combine = torch.cat((image_features, blip_text_features), dim=1)  # [B, 2D]
        logits_fc = self.classifier_layer(features_combine)  # [B, C]

        return image_features, blip_text_features, logits_clip, logits_fc

    def forward_infer(self, image, blip_text):
        self.clip_model.apply(fix_bn)

        image_features, logits_clip = self.clip_model(image)  # [B, D], [B, C]

        blip_texts = torch.cat([clip.tokenize(p, truncate=True) for p in blip_text]).to(self.args.device)  # [B, 77]
        blip_text_features = self.clip_model.encode_text(blip_texts)  # [B, D]
        blip_text_features = blip_text_features / blip_text_features.norm(dim=-1, keepdim=True)

        features_combine = torch.cat((image_features, blip_text_features), dim=1)  # [B, 2D]
        logits_fc = self.classifier_layer(features_combine)  # [B, C]

        return image_features, blip_text_features, logits_clip, logits_fc

    def get_parameters(self, initial_lr=1.0):
        prompt_lr = getattr(self.args, "multiple_lr_prompt", self.args.multiple_lr_classifier)
        params = [
            {"params": self.clip_model.text_encoder.transformer.parameters(), "lr": initial_lr},
            {"params": self.clip_model.image_encoder.parameters(), "lr": initial_lr},
            {"params": self.classifier_layer.parameters(), "lr": self.args.multiple_lr_classifier * initial_lr},
            {"params": [self.clip_model.prompt_learner.ctx], "lr":  initial_lr}
        ]
        return params

