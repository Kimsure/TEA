import runpy
import torch
import torch.nn.functional as F
from mmseg.registry import MODELS
from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmengine.structures import PixelData
from dinov3.hub.dinotxt import dinov3_vitl16_dinotxt_tet1280d20h24l
from dinov3.utils.utils import UnNormalize, PAMR, propagate_aff_cam_with_bkg
from torchvision import transforms
from torchvision.transforms import Compose, Resize, CenterCrop
from torchvision.transforms import InterpolationMode
ALIAS_AGGS = ('logsumexp', 'max')

def _safe_normalize(tensor, dim=-1, eps=1e-06):
    dtype = tensor.dtype
    normalized = F.normalize(tensor.float(), dim=dim, eps=eps)
    return normalized.to(dtype)


def _sinkhorn_template_weights(affinity, iterations, mass_weight, temperature):
    """Return one template weight vector per image from its patch affinities."""
    eps = 1e-8
    transport = affinity
    for _ in range(iterations):
        transport = transport / transport.sum(dim=1, keepdim=True).clamp_min(eps)
        # End on the patch marginal so finite-iteration template masses can vary.
        transport = transport / transport.sum(dim=2, keepdim=True).clamp_min(eps)
    mass = transport.sum(dim=1)
    response = (transport * affinity).sum(dim=1) / (mass + eps)
    return ((response + mass_weight * mass.clamp_min(eps).log()) / temperature).softmax(dim=-1)


@MODELS.register_module()
class DinotxtSegmentation(BaseSegmentor):

    def __init__(self, ckpt_path, name_path, template_file, cfg=None, background=False, pamr_steps=0, pamr_stride=(8, 16), prob_thd=0.0, logit_scale=40, area_thd=None, slide_stride=112, slide_crop=336, tau=4.0, tem=1.0, template_agg='adaptive', alias_agg='logsumexp',
                 allocation_iters=4, allocation_lambda2=0.5, allocation_temperature=1.5):
        if template_agg != 'adaptive':
            raise ValueError(f'Only adaptive template aggregation is supported, got {template_agg!r}')
        data_preprocessor = SegDataPreProcessor(mean=[122.771, 116.746, 104.094], std=[68.501, 66.632, 70.323], bgr_to_rgb=True)
        super().__init__(data_preprocessor=data_preprocessor)
        device = torch.device('cuda')
        self.cfg = cfg
        self.query_words, self.query_idx = get_cls_idx(name_path)
        self.num_queries = len(self.query_words)
        self.num_classes = max(self.query_idx) + 1
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)
        if alias_agg not in ALIAS_AGGS:
            raise ValueError(f'Unknown alias_agg: {alias_agg}')
        self.alias_agg = alias_agg
        if allocation_iters < 1 or allocation_temperature <= 0:
            raise ValueError('Allocation needs at least one iteration and a positive temperature')
        self.allocation_iters = allocation_iters
        self.allocation_lambda2 = allocation_lambda2
        self.allocation_temperature = allocation_temperature
        self.text_template = runpy.run_path(template_file)['TEMPLATES']
        if not self.text_template or not all((isinstance(t, str) for t in self.text_template)):
            raise ValueError('TEMPLATES must be a nonempty list of prompt strings')
        model, tokenizer = dinov3_vitl16_dinotxt_tet1280d20h24l(ckpt_path)
        self.dinotxt = model.to(device).half()
        self.tokenizer = tokenizer
        self.unnorm = UnNormalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        query_features = []
        with torch.autocast(dtype=torch.float16, device_type='cuda'):
            with torch.no_grad():
                for i, qw in enumerate(self.query_words):
                    text_prompt = [template.format(qw) for template in self.text_template]
                    query = self.tokenizer.tokenize(text_prompt).to(device)
                    total_feat = self.dinotxt.encode_text(query)
                    feature = total_feat[:, 1024:].clone()
                    feature = _safe_normalize(feature, dim=-1)
                    query_features.append(feature.unsqueeze(0))
        self.query_features = torch.cat(query_features, dim=0).detach()
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.area_thd = area_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.background = background
        self.tau = tau
        self.tem = tem
        self.intra_score = torch.zeros_like(self.query_idx).to(torch.float16)
        self.inter_score = torch.zeros_like(self.query_idx).to(torch.float16)
        self.entropy = torch.zeros_like(self.query_idx).to(torch.float16)
        self.sim = torch.zeros_like(self.query_idx).to(torch.float16)
        self.cls_score = torch.zeros_like(self.query_idx).to(torch.float16)
        self.img_count = torch.zeros_like(self.query_idx).to(torch.float16)
        if self.background:
            self.num_bkg_prompts = 1
        else:
            self.num_bkg_prompts = 0
        if pamr_steps > 0:
            self.dtype = self.query_features.dtype
            self.pamr = PAMR(pamr_steps, dilations=pamr_stride).to(device)
        else:
            self.pamr = None

    def _cls_scores_for_template_indices(self, avg_feat, template_indices):
        text_feat = self.query_features[:, template_indices, :].mean(dim=1)
        text_feat = _safe_normalize(text_feat, dim=-1)
        return avg_feat @ text_feat.T / self.tem

    def _aggregate_alias_map_logits(self, query_logits, cls_scores, height, width):
        batch_size = query_logits.shape[0]
        prob_logits = query_logits.permute(0, 2, 1).reshape(batch_size, query_logits.shape[-1], height, width)
        prob_logits = prob_logits * self.logit_scale
        map_logits = prob_logits.new_zeros((batch_size, self.num_classes, height, width))
        for class_idx in range(self.num_classes):
            class_mask = self.query_idx == class_idx
            alias_logits = prob_logits[:, class_mask, :, :].clone()
            alias_scores = cls_scores[:, class_mask]
            map_logits[:, class_idx, :, :] = self._reduce_alias_map_logits(alias_logits, alias_scores)
        return map_logits

    def _aggregate_alias_cls_logits(self, cls_scores):
        batch_size = cls_scores.shape[0]
        class_logits = cls_scores.new_zeros((batch_size, self.num_classes))
        for class_idx in range(self.num_classes):
            class_mask = self.query_idx == class_idx
            alias_scores = cls_scores[:, class_mask]
            class_logits[:, class_idx] = self._reduce_alias_cls_scores(alias_scores)
        return class_logits

    def _reduce_alias_map_logits(self, alias_logits, alias_scores):
        if alias_logits.shape[1] == 1:
            return alias_logits[:, 0, :, :]
        if self.alias_agg == 'max':
            return alias_logits.max(dim=1).values
        weights = torch.softmax(alias_scores, dim=1)
        scale = 1 / weights.mean(dim=1, keepdim=True)
        alias_logits = alias_logits * weights[:, :, None, None] * scale[:, :, None, None]
        return 1 / self.tau * torch.logsumexp(self.tau * alias_logits, dim=1)

    def _reduce_alias_cls_scores(self, alias_scores):
        if alias_scores.shape[1] == 1:
            return alias_scores[:, 0]
        if self.alias_agg == 'max':
            return alias_scores.max(dim=1).values
        weights = torch.softmax(alias_scores, dim=1)
        scale = 1 / weights.mean(dim=1, keepdim=True)
        weighted_scores = alias_scores * weights * scale
        return 1 / self.tau * torch.logsumexp(self.tau * weighted_scores, dim=1)

    def _class_logits_for_template_indices(self, template_logits, avg_feat, template_indices, height, width,
                                           template_weights):
        selected_logits = template_logits[:, :, :, template_indices]
        query_logits = (selected_logits.float() * template_weights[:, None, None, :]).sum(dim=-1)
        query_logits = query_logits.to(selected_logits.dtype)
        cls_scores = self._cls_scores_for_template_indices(avg_feat, template_indices)
        map_logits = self._aggregate_alias_map_logits(query_logits, cls_scores, height, width)
        cls_logits = self._aggregate_alias_cls_logits(cls_scores)
        return (map_logits, cls_logits)

    def _output_template_indices(self):
        return list(range(self.query_features.shape[1]))

    def _allocation_affinity(self, template_logits):
        # The strongest query gives each patch's evidence for a template.
        return (template_logits.float().amax(dim=2) * self.logit_scale).softmax(dim=-1)

    def _allocation_weights(self, affinity):
        return _sinkhorn_template_weights(
            affinity, self.allocation_iters, self.allocation_lambda2, self.allocation_temperature)

    def _encode_template_logits(self, img):
        if type(img) == list:
            img = img[0]
        if self.slide_crop == 0:
            device = img.device
            img = _transform1(336)(img).to(device)
        imgs_norm = [self.norm(self.unnorm(img[i])) for i in range(len(img))]
        imgs_norm = torch.stack(imgs_norm, dim=0)
        imgs_norm = imgs_norm.half()
        with torch.autocast(dtype=torch.bfloat16, device_type='cuda'):
            image_class_tokens, image_features, dino_feat, inter_feat, attn_list = self.dinotxt.encode_image_with_patch_tokens(imgs_norm)
            image_features = _safe_normalize(image_features, dim=-1)
            patch_size = self.dinotxt.visual_model.backbone.patch_size
            I, J = (imgs_norm.shape[-2] // patch_size, imgs_norm.shape[-1] // patch_size)
            avg_feat = image_features.mean(dim=1)
            avg_feat = _safe_normalize(avg_feat, dim=-1)
            template_logits = torch.einsum('bnd,qkd->bnqk', image_features, self.query_features)
        return template_logits, avg_feat, I, J, img.shape[-2:]

    def _decode_template_logits(self, encoded, template_weights, logit_size=None):
        template_logits, avg_feat, height, width, input_size = encoded
        with torch.autocast(dtype=torch.bfloat16, device_type='cuda'):
            logits, _ = self._class_logits_for_template_indices(
                template_logits, avg_feat, self._output_template_indices(), height, width, template_weights)
            return F.interpolate(
                logits.float(), size=input_size if logit_size is None else logit_size, mode='bilinear')

    @torch.inference_mode()
    def forward_feature(self, img, logit_size=None, img_metas=None, gt_masks=None):
        encoded = self._encode_template_logits(img)
        weights = self._allocation_weights(self._allocation_affinity(encoded[0]))
        return self._decode_template_logits(encoded, weights, logit_size)

    def _merge_crop_logits(self, preds, count_mat, crop_logits, box, pad):
        y1, y2, x1, x2 = box
        left, _, top, _ = pad
        crop_logits = crop_logits.detach()[:, :, top:top + y2 - y1, left:left + x2 - x1]
        torch.cuda.empty_cache()
        preds += F.pad(crop_logits, (x1, preds.shape[3] - x2, y1, preds.shape[2] - y2))
        count_mat[:, :, y1:y2, x1:x2] += 1

    def forward_slide(self, img, img_metas, stride=112, crop_size=224, gt_masks=None):
        """Inference by sliding-window with overlap.
        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.
        """
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)
        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_classes
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))
        pending_crops = []
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                H, W = crop_img.shape[2:]
                pad = self.compute_padsize(H, W, 56)
                if any(pad):
                    crop_img = F.pad(crop_img, pad)
                box = (y1, y2, x1, x2)
                pending_crops.append((self._encode_template_logits(crop_img), box, pad))
        # The windows share weights derived from the full image's tiled evidence.
        affinity = torch.cat([self._allocation_affinity(encoded[0]) for encoded, _, _ in pending_crops], dim=1)
        weights = self._allocation_weights(affinity)
        for encoded, box, pad in pending_crops:
            crop_logits = self._decode_template_logits(encoded, weights)
            self._merge_crop_logits(preds, count_mat, crop_logits, box, pad)
        assert (count_mat == 0).sum() == 0
        preds = preds / count_mat
        img_size = img_metas[0]['ori_shape'][:2]
        logits = F.interpolate(preds, size=img_size, mode='bilinear')
        torch.cuda.empty_cache()
        return logits

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
        else:
            batch_img_metas = [dict(ori_shape=inputs.shape[2:], img_shape=inputs.shape[2:], pad_shape=inputs.shape[2:], padding_size=[0, 0, 0, 0])] * inputs.shape[0]
        if self.slide_crop > 0:
            seg_logits = self.forward_slide(inputs, batch_img_metas, self.slide_stride, self.slide_crop, None)
        else:
            seg_logits = self.forward_feature(inputs, batch_img_metas[0]['ori_shape'], batch_img_metas[0], None)
        if self.pamr:
            img_size = batch_img_metas[0]['ori_shape']
            img = F.interpolate(inputs, size=img_size, mode='bilinear', align_corners=False)
            seg_logits = self.pamr(img, seg_logits.to(img.dtype)).to(self.dtype)
        return self.postprocess_result(inputs, seg_logits, data_samples)

    def postprocess_result(self, image, seg_logits, data_samples):
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            seg_logits = seg_logits[i]
            seg_logits = seg_logits.softmax(0)
            seg_pred = seg_logits.argmax(0, keepdim=True)
            low_conf = 255
            if self.background == True:
                low_conf = 0
            seg_pred[seg_logits.max(0, keepdim=True)[0] < self.prob_thd] = low_conf
            data_samples[i].set_data({'seg_logits': PixelData(**{'data': seg_logits}), 'pred_sem_seg': PixelData(**{'data': seg_pred})})
        return data_samples

    def compute_padsize(self, H: int, W: int, patch_size: int):
        l, r, t, b = (0, 0, 0, 0)
        if W % patch_size:
            lr = patch_size - W % patch_size
            l = lr // 2
            r = lr - l
        if H % patch_size:
            tb = patch_size - H % patch_size
            t = tb // 2
            b = tb - t
        return (l, r, t, b)

    def _forward(data_samples):
        """
        """

    def inference(self, img, batch_img_metas):
        """
        """

    def encode_decode(self, inputs, batch_img_metas):
        """
        """

    def extract_feat(self, inputs):
        """
        """

    def loss(self, inputs, data_samples):
        """
        """

def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)
    class_names, class_indices = ([], [])
    for idx in range(num_cls):
        names_i = name_sets[idx].split(', ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return (class_names, class_indices)

def _transform1(n_px):
    BICUBIC = InterpolationMode.BICUBIC
    return Compose([Resize(n_px, interpolation=BICUBIC), CenterCrop(n_px)])
