# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
import math
from functools import partial
from typing import Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from fast_pytorch_kmeans import KMeans

from dinov3.layers import SelfAttentionBlock, SwiGLUFFN
from dinov3.models.vision_transformer import init_weights_vit
from dinov3.utils import named_apply

logger = logging.getLogger("dinov3")


def _agglomerative_clustering(X: torch.Tensor, tau: float) -> torch.Tensor:
    """Partition patches with cosine-distance agglomerative clustering."""
    try:
        from sklearn.cluster import AgglomerativeClustering
    except ImportError as exc:
        raise ImportError(
            "Agglomerative clustering requires scikit-learn to be installed."
        ) from exc

    similarity = (X @ X.T).clamp(-1, 1)
    distance = (1.0 - similarity).float().cpu().numpy()
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=float(1.0 - tau),
    ).fit_predict(distance)
    return torch.from_numpy(labels).long().to(X.device)


class VisionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        num_heads: int,
        num_blocks: int,
        blocks_drop_path: float,
        use_class_token: bool,
        use_patch_tokens: bool,
        use_linear_projection: bool,
    ):
        super().__init__()
        block_list = [nn.Identity()]
        self.ln_final = nn.Identity()
        if num_blocks > 0:
            block_list = [
                SelfAttentionBlock(
                    input_dim,
                    num_heads,
                    ffn_layer=partial(SwiGLUFFN, align_to=64),
                    init_values=1e-5,
                    drop_path=blocks_drop_path,
                )
                for _ in range(num_blocks)
            ]
            self.ln_final = nn.LayerNorm(input_dim)
        self.blocks = nn.ModuleList(block_list)
        self.num_blocks = num_blocks

        multiplier = 2 if use_class_token and use_patch_tokens else 1
        self.linear_projection = nn.Identity()
        if multiplier * input_dim != embed_dim or use_linear_projection:
            logger.info(
                f"Vision Tower: Using a linear projection from {input_dim} to {embed_dim}"
            )
            assert embed_dim % multiplier == 0, (
                f"Expects {embed_dim} to be divisible by {multiplier}"
            )
            self.linear_projection = nn.Linear(
                input_dim, embed_dim // multiplier, bias=False
            )
        
        self.patch_size = 21
        self.cluster_method = "agglomerative"
        self.cluster_num_clusters = 16
        self.cluster_tau = 0.5


    def init_weights(self):
        if self.num_blocks > 0:
            for i in range(self.num_blocks):
                block = self.blocks[i]
                named_apply(init_weights_vit, block)
            self.ln_final.reset_parameters()
        if isinstance(self.linear_projection, nn.Linear):
            nn.init.normal_(
                self.linear_projection.weight,
                std=self.linear_projection.in_features**-0.5,
            )

    def forward(self, image_tokens, dino_feat) -> torch.Tensor:   
        orig_feat = image_tokens.clone()

        if 1:  # 使用DINOv3 backbone的特征来做cos sim作为proxy attention
            for block in self.blocks:
                proxy_tokens = self.proxy_attn(
                    block.attn, block.norm1(image_tokens), dino_feat
                )
                image_tokens = image_tokens + block.ls1(proxy_tokens)
                image_tokens = image_tokens + block.ls2(block.mlp(block.norm2(image_tokens)))
        else:  # 使用DINOv3 backbone的特征，先聚类，再从mask上来做proxy attention
            mask_attn, _ = self.get_dino_attn(dino_feat)
            for block in self.blocks:
                proxy_tokens = self.proxy_mask_attn(
                    block.attn, block.norm1(image_tokens), mask_attn
                )
                image_tokens = image_tokens + block.ls1(proxy_tokens)
                image_tokens = image_tokens + block.ls2(block.mlp(block.norm2(image_tokens)))

        for block in self.blocks:
            if isinstance(block, nn.Identity):
                orig_feat = block(orig_feat)
                continue
            orig_feat_list, _ = block([orig_feat])
            orig_feat = orig_feat_list[0]

        image_tokens = self.ln_final(image_tokens)
        orig_feat = self.ln_final(orig_feat)
        return self.linear_projection(image_tokens), self.linear_projection(orig_feat)

    def _apply_proxy_attn(self, attn_layer, x, similarity):
        num_heads = attn_layer.num_heads
        bsz, _, embed_dim = x.size()
        head_dim = embed_dim // num_heads

        global_tokens = x[:,:5].clone()
        x = x[:,5:]
        
        B, N, C = x.shape
        qkv = attn_layer.qkv(x).reshape(B, N, 3, num_heads, C // num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        v = v.squeeze(0).contiguous()

        # DINO mask attention
        similarity = similarity.clone()
        similarity[similarity <= 0.0] = float("-inf")

        mask = similarity.to(q.dtype).unsqueeze(1).repeat(1, num_heads, 1, 1)
        mask = mask.reshape(bsz * num_heads, mask.shape[2], mask.shape[3])
        attn_weights = F.softmax(mask, dim=-1)

        v = v.reshape(bsz*num_heads, self.patch_size, self.patch_size, head_dim).permute(0, 3, 1, 2)
        v = F.interpolate(v, size=(self.patch_size, self.patch_size), mode='bilinear', align_corners=False)
        v = v.permute(0, 2, 3, 1).reshape(bsz*num_heads, self.patch_size*self.patch_size, head_dim)

        attn_output = torch.bmm(attn_weights, v)
        attn_output = attn_output.transpose(0, 1).contiguous().view(bsz, -1, embed_dim)
        attn_output = attn_layer.proj_drop(attn_layer.proj(attn_output))
        return torch.cat((global_tokens, attn_output), dim=1)

    def proxy_attn(self, attn_layer, x, ex_feats):
        ex_feats = ex_feats.permute(0, 2, 1)
        q_k = F.normalize(ex_feats, dim=1)
        similarity = torch.einsum("b c m, b c n -> b m n", q_k, q_k)
        similarity = (similarity - torch.mean(similarity) * 1.5) * 0.5
        return self._apply_proxy_attn(attn_layer, x, similarity)

    def proxy_mask_attn(self, attn_layer, x, mask_attn):
        return self._apply_proxy_attn(attn_layer, x, mask_attn)

    def get_dino_attn(self, dino_feat):
        # dino_feat = F.normalize(dino_feat, dim=-1)

        dino_mask = self.get_dino_masks(dino_feat).float() # b,n,h,w
        bs = dino_mask.shape[0]
        mask_flat = dino_mask.view(bs, dino_mask.shape[1], -1).float()  # [b, n, hw]
        
        mask_attn = torch.bmm(mask_flat.permute(0, 2, 1), mask_flat)

        return mask_attn, dino_mask
    
    def get_dino_masks(
        self,
        dino_features,
        cluster_method: Optional[str] = None,
        cluster_num_clusters: Optional[int] = None,
        cluster_tau: Optional[float] = None,
    ):
        bs = dino_features.shape[0]
        num_patches = dino_features.shape[1]
        self.patch_size = int(math.sqrt(dino_features.shape[1]))
        h = w = self.patch_size

        cluster_method = cluster_method or self.cluster_method
        cluster_num_clusters = cluster_num_clusters or self.cluster_num_clusters
        cluster_tau = cluster_tau or self.cluster_tau
        if cluster_method not in ("kmeans", "agglomerative"):
            raise ValueError(f"Unknown cluster method: {cluster_method}")
        if cluster_num_clusters <= 0:
            raise ValueError("cluster_num_clusters must be positive")

        cluster_labels = []
        num_clusters = 0
        if cluster_method == "kmeans":
            kmeans = KMeans(
                n_clusters=cluster_num_clusters,
                max_iter=150,
                mode="cosine",
            )
            for dino_feature in dino_features:
                labels = kmeans.fit_predict(dino_feature)
                cluster_labels.append(labels)
            num_clusters = cluster_num_clusters
        else:
            for dino_feature in dino_features:
                labels = _agglomerative_clustering(
                    F.normalize(dino_feature, dim=-1),
                    cluster_tau,
                )
                cluster_labels.append(labels)
                num_clusters = max(num_clusters, int(labels.max().item()) + 1)

        dino_masks = torch.zeros(
            (bs, num_clusters, num_patches),
            dtype=torch.bool,
            device=dino_features.device,
        )
        patch_indices = torch.arange(num_patches, device=dino_features.device)
        for batch_idx, labels in enumerate(cluster_labels):
            dino_masks[batch_idx, labels, patch_indices] = True
        dino_masks = dino_masks.reshape(bs, num_clusters, h, w)
        
        return dino_masks


class VisionTower(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        freeze_backbone: bool,
        embed_dim: int,
        num_head_blocks: int,
        head_blocks_block_drop_path: float,
        use_class_token: bool,
        use_patch_tokens: bool,
        patch_token_layer: int,
        patch_tokens_pooler_type: str,
        use_linear_projection: bool,
    ):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        self.use_class_token = use_class_token
        self.use_patch_tokens = use_patch_tokens
        self.patch_token_layer = patch_token_layer
        self.patch_tokens_pooler_type = patch_tokens_pooler_type
        self.num_register_tokens = 0
        if hasattr(self.backbone, "num_register_tokens"):
            self.num_register_tokens = self.backbone.num_register_tokens
        elif hasattr(self.backbone, "n_storage_tokens"):
            self.num_register_tokens = self.backbone.n_storage_tokens
        backbone_out_dim = self.backbone.embed_dim
        logger.info(f"Visual backbone embedding dimension: {backbone_out_dim}")
        self.head = VisionHead(
            backbone_out_dim,
            embed_dim,
            self.backbone.num_heads,
            num_head_blocks,
            head_blocks_block_drop_path,
            use_class_token,
            use_patch_tokens,
            use_linear_projection,
        )

    def init_weights(self):
        self.backbone.init_weights()
        self.head.init_weights()

    def get_backbone_features(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, attn_list = self.backbone.get_intermediate_layers(
            images,
            n=self.patch_token_layer,
            return_class_token=True,
            return_extra_tokens=True,
        )
        class_token = tokens[-1][1]
        patch_tokens = tokens[-1][0]
        register_tokens = tokens[-1][2]

        inter_patch = [tok[0] for tok in tokens]
        inter_feats = torch.cat(inter_patch, dim=0)
        return class_token, patch_tokens, register_tokens, inter_feats, attn_list

    def get_class_and_patch_tokens(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:


        class_token, patch_tokens, register_tokens, inter_feat, attn_list = self.get_backbone_features(images)

        image_tokens, orig_tokens = self.head(
            torch.cat([class_token.unsqueeze(1), register_tokens, patch_tokens], dim=1), patch_tokens
        )
        return (
            image_tokens[:, 0],
            image_tokens[:, self.num_register_tokens + 1 :],
            patch_tokens,
            inter_feat,
            attn_list
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        class_token, patch_tokens, backbone_patch_tokens, inter_feat, attn_list = (
            self.get_class_and_patch_tokens(images)
        )
        features = []
        if self.use_class_token:
            features.append(class_token)
        if self.use_patch_tokens:
            if self.patch_tokens_pooler_type == "mean":
                features.append(torch.mean(patch_tokens, dim=1))
            elif self.patch_tokens_pooler_type == "max":
                features.append(torch.max(patch_tokens, dim=1).values)
            else:
                raise ValueError(
                    f"Unknown patch tokens pooler type: {self.patch_tokens_pooler_type}"
                )
        return torch.cat(features, dim=-1), patch_tokens, backbone_patch_tokens, inter_feat, attn_list


def build_vision_model(
    embed_dim: int,
    backbone_model_config: str,
    freeze_backbone: bool,
    num_head_blocks: int,
    blocks_drop_path: float,
    use_class_token: bool,
    use_patch_tokens: bool,
    patch_token_layer: int,
    patch_tokens_pooler_type: str,
    use_linear_projection: bool,
    backbone: Optional[nn.Module] = None,
):
    if backbone is None:
        if backbone_model_config is not None:
            from omegaconf import OmegaConf

            from dinov3.models import build_model_from_cfg as build_vision_backbone

            cfg = OmegaConf.load(backbone_model_config)
            backbone, _ = build_vision_backbone(cfg, only_teacher=True)
        else:
            raise RuntimeError(
                "Failed to create, vision backbone, either backbone or backbone_model_config should be not None"
            )
    return VisionTower(
        backbone,
        freeze_backbone,
        embed_dim,
        num_head_blocks,
        blocks_drop_path,
        use_class_token,
        use_patch_tokens,
        patch_token_layer,
        patch_tokens_pooler_type,
        use_linear_projection,
    )
