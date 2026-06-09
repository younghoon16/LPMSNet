# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from peft import LoraConfig, get_peft_model

from mmseg.models.utils import resize
from mmseg.models import builder
from mmcv.cnn import ConvModule
from mmseg.models.utils.se_layer import SELayer_v2 as SELayer
from mmseg.models.utils.clip_func import clip_infer, init_clip

from ..utils.untils import tokenize

from mmseg.registry import MODELS
from mmseg.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         OptSampleList, SampleList, add_prefix)
from .base import BaseSegmentor
from mmseg.models.utils.visualizer import *


@MODELS.register_module()
class LPMSNet(BaseSegmentor):
    """Encoder Decoder segmentors.

    EncoderDecoder typically consists of backbone, decode_head, auxiliary_head.
    Note that auxiliary_head is only used for deep supervision during training,
    which could be dumped during inference.

    1. The ``loss`` method is used to calculate the loss of model,
    which includes two steps: (1) Extracts features to obtain the feature maps
    (2) Call the decode head loss function to forward decode head model and
    calculate losses.

    .. code:: text

     loss(): extract_feat() -> _decode_head_forward_train() -> _auxiliary_head_forward_train (optional)
     _decode_head_forward_train(): decode_head.loss()
     _auxiliary_head_forward_train(): auxiliary_head.loss (optional)

    2. The ``predict`` method is used to predict segmentation results,
    which includes two steps: (1) Run inference function to obtain the list of
    seg_logits (2) Call post-processing function to obtain list of
    ``SegDataSample`` including ``pred_sem_seg`` and ``seg_logits``.

    .. code:: text

     predict(): inference() -> postprocess_result()
     infercen(): whole_inference()/slide_inference()
     whole_inference()/slide_inference(): encoder_decoder()
     encoder_decoder(): extract_feat() -> decode_head.predict()

    3. The ``_forward`` method is used to output the tensor by running the model,
    which includes two steps: (1) Extracts features to obtain the feature maps
    (2)Call the decode head forward function to forward decode head model.

    .. code:: text

     _forward(): extract_feat() -> _decode_head.forward()

    Args:

        backbone (ConfigType): The config for the backnone of segmentor.
        decode_head (ConfigType): The config for the decode head of segmentor.
        neck (OptConfigType): The config for the neck of segmentor.
            Defaults to None.
        auxiliary_head (OptConfigType): The config for the auxiliary head of
            segmentor. Defaults to None.
        train_cfg (OptConfigType): The config for training. Defaults to None.
        test_cfg (OptConfigType): The config for testing. Defaults to None.
        data_preprocessor (dict, optional): The pre-process config of
            :class:`BaseDataPreprocessor`.
        pretrained (str, optional): The path for pretrained model.
            Defaults to None.
        init_cfg (dict, optional): The weight initialized config for
            :class:`BaseModule`.
    """  # noqa: E501

    def __init__(self,
                 backbone: ConfigType,
                 text_encoder: ConfigType,
                 context_decoder: ConfigType,
                 decode_head: ConfigType,
                 objects_dict=None,
                 visualization_dir: str = None,
                 visualization_dir2: str = None,
                 freeze_te: bool = False,
                 class_names=['remote sensing images', 'remote sensing images change area'],  #farmland change_area
                 context_length=5,
                 ref_classes: list = None,
                 save_prediction: bool = False,
                 use_dts: bool = False,
                 use_mtc: bool = False,
                 mtc_dims=[256, 512, 1024],
                 context_feature='attention',
                 score_concat_index=3,
                 text_head=False,
                 tau=0.07,
                 identity_head=None,
                 token_embed_dim=512, text_dim=1024,
                 minus_channel=[256, 512, 1024, 2050],
                 neck: OptConfigType = None,
                 auxiliary_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 pretrained: Optional[str] = None,
                 init_cfg: OptMultiConfig = None):
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if pretrained is not None:
            assert backbone.get('pretrained') is None, \
                'both backbone and segmentor set pretrained weight'
            backbone.pretrained = pretrained

            assert text_encoder.get('pretrained') is None, \
                'both text encoder and segmentor set pretrained weight'

            if 'RN50' not in pretrained and 'RN101' not in pretrained and 'ViT-B' not in pretrained:
                print('not CLIP pre-trained weight, using CLIP ViT-B-16')
                text_encoder.pretrained = 'pretrained/ViT-B-16.pt'
            else:
                text_encoder.pretrained = pretrained

        self.backbone = MODELS.build(backbone)
        self.text_encoder = MODELS.build(text_encoder)

        if freeze_te:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            for name, param in self.text_encoder.named_parameters():
                if "c_proj.bias" in name:
                    param.requires_grad = True

        self.context_decoder = MODELS.build(context_decoder)
        self.text_length = context_length
        self.score_concat_index = score_concat_index
        self.minus_channel = minus_channel

        assert context_feature in ['attention', 'backbone']
        self.context_feature = context_feature

        self.text_head = text_head
        self.tau = tau
        self.ref_classes = ref_classes
        self.save_prediction = save_prediction
        self.objects_dict = objects_dict
        self.visualization_dir = visualization_dir
        self.visualization_dir2 = visualization_dir2
        self.use_dts = use_dts
        self.use_mtc = use_mtc

        if neck is not None:
            self.neck = MODELS.build(neck)
        self._init_decode_head(decode_head)
        self._init_auxiliary_head(auxiliary_head)

        self.with_identity_head = False
        self.identity_head = None
        self._init_identity_head(identity_head)

        self._cosine_similarity_calculated = False

        self.texts = torch.cat([tokenize(c, context_length=self.text_length) for c in class_names])
        self.num_classes = len(class_names)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.context_length = self.text_encoder.context_length - self.text_length
        if self.context_length > 0:
            # self.contexts = nn.Parameter(torch.randn(1, context_length, token_embed_dim))
            self.contexts2 = nn.Parameter(torch.randn(1, 1, self.context_length, token_embed_dim))
            nn.init.trunc_normal_(self.contexts2)
        self.gamma = nn.Parameter(torch.ones(text_dim) * 1e-4)
        self.minus_conv = nn.Sequential(ConvModule(
            in_channels=self.minus_channel[0],
            out_channels=256,
            kernel_size=1),
            ConvModule(
                in_channels=self.minus_channel[1],
                out_channels=256,
                kernel_size=1),
            ConvModule(
                in_channels=self.minus_channel[2],
                out_channels=256,
                kernel_size=1),
            ConvModule(
                in_channels=self.minus_channel[3],
                out_channels=256,
                kernel_size=1)
        )
        self.channel_att = nn.Sequential(SELayer(768, 256), SELayer(768, 256), SELayer(768, 256), SELayer(768, 256))

        if self.use_dts:
            self.dts = DynamicThresholdScoring()
        if self.use_mtc:
            self.mtc = MultiScaleTextCorrector(mtc_dims, 128)
        assert self.with_decode_head

    def _init_decode_head(self, decode_head: ConfigType) -> None:
        """Initialize ``decode_head``"""
        self.decode_head = MODELS.build(decode_head)
        self.align_corners = self.decode_head.align_corners
        self.num_classes = self.decode_head.num_classes
        self.out_channels = self.decode_head.out_channels

    def _init_auxiliary_head(self, auxiliary_head: ConfigType) -> None:
        """Initialize ``auxiliary_head``"""
        if auxiliary_head is not None:
            if isinstance(auxiliary_head, list):
                self.auxiliary_head = nn.ModuleList()
                for head_cfg in auxiliary_head:
                    self.auxiliary_head.append(MODELS.build(head_cfg))
            else:
                self.auxiliary_head = MODELS.build(auxiliary_head)

    def _init_identity_head(self, identity_head):
        """Initialize ``auxiliary_head``"""
        if identity_head is not None:
            self.with_identity_head = True
            self.identity_head = builder.build_head(identity_head)

    def extract_feat(self, inputs: Tensor) -> List[Tensor]:
        """Extract features from images."""
        x = self.backbone(inputs)
        return x

    def encode_decode(self, inputs: Tensor,
                      batch_img_metas: List[dict]) -> Tensor:
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""

        inputsA = inputs[:, :3, :, :]
        inputsB = inputs[:, 3:, :, :]
        xA = self.extract_feat(inputsA)
        xB = self.extract_feat(inputsB)

        x_g = xA[-1][0] + xB[-1][0]
        x_l = xA[-1][1] + xB[-1][1]
        x_cat = [torch.cat((xA[i], xB[i]), dim=1) for i in range(len(xA) - 1)]
        x_cat.append([x_g, x_l])

        if self.ref_classes is not None:
            textA, textB = self.get_cls_text_dynamic(xA, xB, batch_img_metas, train=False)
        elif self.objects_dict is None:
            textA, textB = self.get_cls_text_o(batch_img_metas, False)
        else:
            textA, textB = self.get_cls_text(batch_img_metas, False)

        text_embeddingsA, x_clipA, score_mapA = self.after_extract_feat_clip(xA, textA)
        text_embeddingsB, x_clipB, score_mapB = self.after_extract_feat_clip(xB, textB)

        if self.use_mtc:
            multiscale_text_embeddingsA = self.mtc(xA[0:3], text_embeddingsA)
            multiscale_text_embeddingsB = self.mtc(xB[0:3], text_embeddingsB)

        score_map_diff = torch.abs(score_mapA - score_mapB)

        if self.use_dts:
            if self.use_mtc:
                x_clipA, multi_score_mapA = self.dts(x_clipA, score_mapA, multiscale_text_embeddingsA,
                                                     score_map_diff)
                x_clipB, multi_score_mapB = self.dts(x_clipB, score_mapB, multiscale_text_embeddingsB,
                                                     score_map_diff)
            else:
                x_clipA, multi_score_mapA = self.dts(x_clipA, score_mapA, score_map_diff, train=False)
                x_clipB, multi_score_mapB = self.dts(x_clipB, score_mapB, score_map_diff, train=False)

            if self.visualization_dir is not None:
                multi_score_mapA.append(score_mapA)
                multi_score_mapB.append(score_mapB)
                visualize(batch_img_metas, multi_score_mapA, multi_score_mapB, self.visualization_dir)

        x_orig = [torch.cat([x_clipA[i], x_clipB[i]], dim=1) for i in range(len(x_clipA))]

        x_minus = [self.minus_conv[i](torch.abs(x_clipA[i] - x_clipB[i])) for i in range(len(x_clipA))]
        x_diff = [F.sigmoid(1 - torch.cosine_similarity(x_clipA[i], x_clipB[i], dim=1)).unsqueeze(1) for i in
                  range(len(x_clipA))]

        if self.with_neck:
            x_orig = list(self.neck(x_orig))
            _x_orig = x_orig

        losses = dict()
        if self.text_head:
            x = [text_embeddingsA, ] + x_orig
        else:
            x = x_orig

        x = [torch.cat([x[i] * x_diff[i], x_minus[i], x[i]], dim=1) for i in range(len(x))]
        x = [self.channel_att[i](x[i]) for i in range(len(x))]

        # if self.use_mtc:
        #     seg_logits = self.decode_head.predict_with_text(x, multiscale_text_embeddingsA, multiscale_text_embeddingsB, batch_img_metas,
        #                                                 self.test_cfg)
        # else:
        seg_logits, e1, e2, e3, e4, d1, d2, d3 = self.decode_head.predict_with_text_visualize(x, text_embeddingsA, text_embeddingsB, batch_img_metas,
                                                            self.test_cfg)

        if self.visualization_dir2 is not None:
            features_dict = {
                "x1_1": xA[0],
                "x1_2": xA[1],
                "x1_3": xA[2],
                "x1_4": xA[3],
                "x2_1": xB[0],
                "x2_2": xB[1],
                "x2_3": xB[2],
                "x2_4": xB[3],
                "e1":e1,
                "e2":e2,
                "e3":e3,
                "e4":e4,
                "d1":d1,
                "d2":d2,
                "d3":d3
            }

            visualize_features_flow(batch_img_metas, features_dict, save_path=self.visualization_dir2)

        return seg_logits

    def _decode_head_forward_train(self, inputs: List[Tensor],
                                   data_samples: SampleList) -> dict:
        """Run forward function and calculate loss for decode head in
        training."""
        losses = dict()
        loss_decode = self.decode_head.loss(inputs, data_samples,
                                            self.train_cfg)

        losses.update(add_prefix(loss_decode, 'decode'))
        return losses

    def _decode_head_forward_train_with_text(self, x, textA, textB: List[Tensor],
                                             data_samples: SampleList) -> dict:
        """Run forward function and calculate loss for decode head in
        training."""
        losses = dict()
        loss_decode = self.decode_head.loss_changeclip(x, textA, textB, data_samples, self.train_cfg)
        losses.update(add_prefix(loss_decode, 'decode'))
        return losses

    # def _decode_head_forward_test_with_text(self, x, textA, textB, img_metas):
    #     """Run forward function and calculate loss for decode head in
    #     inference."""
    #     seg_logits = self.decode_head.forward_test_with_text(x, textA, textB, img_metas, self.test_cfg)
    #     return seg_logits

    def _auxiliary_head_forward_train(self, inputs: List[Tensor],
                                      data_samples: SampleList) -> dict:
        """Run forward function and calculate loss for auxiliary head in
        training."""
        losses = dict()
        if isinstance(self.auxiliary_head, nn.ModuleList):
            for idx, aux_head in enumerate(self.auxiliary_head):
                loss_aux = aux_head.loss(inputs, data_samples, self.train_cfg)
                losses.update(add_prefix(loss_aux, f'aux_{idx}'))
        else:
            loss_aux = self.auxiliary_head.loss(inputs, data_samples,
                                                self.train_cfg)
            losses.update(add_prefix(loss_aux, 'aux'))

        return losses

    def _identity_head_forward_train(self, x, data_samples, loss_id):
        """Run forward function and calculate loss for auxiliary head in
        training."""
        losses = dict()
        loss_aux = self.identity_head.loss(
            x, data_samples, self.train_cfg)
        losses.update(add_prefix(loss_aux, loss_id))
        return losses

    def forward_dummy(self, img):
        """Dummy forward function."""
        seg_logit = self.encode_decode(img, None)

        return seg_logit

    def after_extract_feat(self, x):
        x_orig = list(x[0:4])
        global_feat, visual_embeddings = x[4]

        B, C, H, W = visual_embeddings.shape
        if self.context_feature == 'attention':
            visual_context = torch.cat([global_feat.reshape(B, C, 1), visual_embeddings.reshape(B, C, H * W)],
                                       dim=2).permute(0, 2, 1)  # B, N, C

        # (B, K, C)
        text_embeddings = self.text_encoder(self.texts.to(global_feat.device), self.contexts).expand(B, -1, -1)
        # update text_embeddings by visual_context!
        # (B, 1, C)
        text_diff = self.context_decoder(text_embeddings, visual_context)
        # (B, K, C)
        text_embeddings = text_embeddings + self.gamma * text_diff

        # compute score map and concat
        B, K, C = text_embeddings.shape
        visual_embeddings = F.normalize(visual_embeddings, dim=1, p=2)
        text = F.normalize(text_embeddings, dim=2, p=2)
        score_map = torch.einsum('bchw,bkc->bkhw', visual_embeddings, text)
        x_orig[self.score_concat_index] = torch.cat([x_orig[self.score_concat_index], score_map], dim=1)
        return text_embeddings, x_orig, score_map

    def after_extract_feat_cat(self, x):
        x_orig = list(x[0:4])
        global_feat, visual_embeddings = x[4]

        B, C, H, W = visual_embeddings.shape
        if self.context_feature == 'attention':
            visual_context = torch.cat([global_feat.reshape(B, C, 1), visual_embeddings.reshape(B, C, H * W)],
                                       dim=2).permute(0, 2, 1)  # B, N, C

        # (B, K, C)
        text_embeddings = self.text_encoder(self.texts.to(global_feat.device), self.contexts).expand(B, -1, -1)
        # update text_embeddings by visual_context!
        # (B, 1, C)
        text_diff = self.context_decoder(text_embeddings, visual_context)
        # (B, K, C)
        text_embeddings = text_embeddings + self.gamma * text_diff

        # compute score map and concat
        B, K, C = text_embeddings.shape
        visual_embeddings = F.normalize(visual_embeddings, dim=1, p=2)
        text = F.normalize(text_embeddings, dim=2, p=2)
        score_map = torch.einsum('bchw,bkc->bkhw', visual_embeddings, text)
        x_orig[self.score_concat_index] = torch.cat([x_orig[self.score_concat_index], score_map], dim=1)
        return text_embeddings, x_orig, score_map

    def after_extract_feat_clip(self, x, text):
        x_orig = list(x[0:4])
        global_feat, visual_embeddings = x[4]

        B, C, H, W = visual_embeddings.shape

        if self.context_feature == 'attention':
            visual_context = torch.cat([global_feat.reshape(B, C, 1), visual_embeddings.reshape(B, C, H * W)],
                                       dim=2).permute(0, 2, 1)  # B, N, C

        if self.context_length > 0:
            # (B, K, C)
            contexts_ = torch.cat([self.contexts2] * int(x[0].size()[0]), dim=0)
            text_embeddings = self.text_encoder(text.to(global_feat.device), contexts_).expand(B, -1, -1)
            # text_embeddings = self.text_encoder(self.texts.to(global_feat.device), self.contexts).expand(B, -1, -1)

            # update text_embeddings by visual_context!
            # (B, 1, C)
            text_diff = self.context_decoder(text_embeddings, visual_context)
            # (B, K, C)
            text_embeddings = text_embeddings + self.gamma * text_diff
        else:
            text_embeddings = self.text_encoder(text.to(global_feat.device)).expand(B, -1, -1)
        # compute score map and concat
        B, K, C = text_embeddings.shape
        visual_embeddings = F.normalize(visual_embeddings, dim=1, p=2)
        text = F.normalize(text_embeddings, dim=2, p=2)
        score_map = torch.einsum('bchw,bkc->bkhw', visual_embeddings, text)
        x_orig[self.score_concat_index] = torch.cat([x_orig[self.score_concat_index], score_map], dim=1)
        return text_embeddings, x_orig, score_map

    def get_cls_text(self, img_infos, train=True):

        textA = []
        textB = []
        for i in range(len(img_infos)):
            foreA, foreB = [], []
            backA, backB = [], []

            try:
                objectsA = img_infos[i].jsonA
                objectsB = img_infos[i].jsonB
            except:
                objectsA = img_infos[i]['jsonA']
                objectsB = img_infos[i]['jsonB']

            for j in range(len(objectsA)):
                if self.objects_dict[objectsA[j]]:
                    backA.append(objectsA[j])
                else:
                    foreA.append(objectsA[j])
                if self.objects_dict[objectsB[j]]:
                    backB.append(objectsB[j])
                else:
                    foreB.append(objectsB[j])

            backA, backB = ','.join(backA), ','.join(backB)
            foreA, foreB = ','.join(foreA), ','.join(foreB)
            foreA = 'remote sensing image foreground objects' + foreA
            foreB = 'remote sensing image foreground objects' + foreB
            backA = 'remote sensing image background objects' + backA
            backB = 'remote sensing image background objects' + backB

            textA.append(torch.cat([tokenize(c, context_length=self.text_length)
                                    for c in [backA, foreA]]).unsqueeze(0))
            textB.append(torch.cat([tokenize(c, context_length=self.text_length)
                                    for c in [backB, foreB]]).unsqueeze(0))
        return torch.cat(textA, dim=0), torch.cat(textB, dim=0)

    def get_cls_text_o(self, img_infos, train=True):

        textA = []
        textB = []
        for i in range(len(img_infos)):
            try:
                foreA = ', '.join(['remote sensing image foreground objects'] + img_infos[i].jsonA)
                foreB = ', '.join(['remote sensing image foreground objects'] + img_infos[i].jsonB)
            except:
                foreA = ', '.join(['remote sensing image foreground objects'] + img_infos[i]['jsonA'])
                foreB = ', '.join(['remote sensing image foreground objects'] + img_infos[i]['jsonB'])
            backA = ', '.join(['remote sensing image background objects'])
            backB = ', '.join(['remote sensing image background objects'])

            textA.append(
                torch.cat([tokenize(c, context_length=self.text_length) for c in [backA, foreA]]).unsqueeze(0))
            textB.append(
                torch.cat([tokenize(c, context_length=self.text_length) for c in [backB, foreB]]).unsqueeze(0))
        return torch.cat(textA, dim=0), torch.cat(textB, dim=0)

    def get_cls_text_dynamic(self, xA, xB, img_infos, train=True):
        textA = []
        textB = []
        classes_info = self.class_inference(xA, xB, img_infos)
        for i in range(len(img_infos)):
            foreA = ', '.join(['remote sensing image foreground objects'] + classes_info[i]['classes_A'])
            foreB = ', '.join(['remote sensing image foreground objects'] + classes_info[i]['classes_B'])
            backA = ', '.join(['remote sensing image background objects'])
            backB = ', '.join(['remote sensing image background objects'])

            textA.append(
                torch.cat([tokenize(c, context_length=self.text_length) for c in [backA, foreA]]).unsqueeze(0))
            textB.append(
                torch.cat([tokenize(c, context_length=self.text_length) for c in [backB, foreB]]).unsqueeze(0))
        return torch.cat(textA, dim=0), torch.cat(textB, dim=0)

    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            inputs (Tensor): Input images.
            data_samples (list[:obj:`SegDataSample`]): The seg data samples.
                It usually includes information such as `metainfo` and
                `gt_sem_seg`.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """

        inputsA = inputs[:, :3, :, :]
        inputsB = inputs[:, 3:, :, :]
        xA = self.extract_feat(inputsA)
        xB = self.extract_feat(inputsB)

        x_g = xA[-1][0] + xB[-1][0]
        x_l = xA[-1][1] + xB[-1][1]
        x_cat = [torch.cat((xA[i], xB[i]), dim=1) for i in range(len(xA) - 1)]
        x_cat.append([x_g, x_l])

        if self.ref_classes is not None:
            textA, textB = self.get_cls_text_dynamic(xA, xB, data_samples, train=False)
        elif self.objects_dict is None:
            textA, textB = self.get_cls_text_o(data_samples, False)
        else:
            textA, textB = self.get_cls_text(data_samples)

        text_embeddingsA, x_clipA, score_mapA = self.after_extract_feat_clip(xA, textA)
        text_embeddingsB, x_clipB, score_mapB = self.after_extract_feat_clip(xB, textB)

        if self.use_mtc:
            multiscale_text_embeddingsA = self.mtc(xA[0:3], text_embeddingsA)
            multiscale_text_embeddingsB = self.mtc(xB[0:3], text_embeddingsB)

        score_map_diff = torch.abs(score_mapA - score_mapB)

        if self.use_dts:
            x_clipA, multi_score_mapA = self.dts(x_clipA, score_mapA, score_map_diff)
            x_clipB, multi_score_mapB = self.dts(x_clipB, score_mapB, score_map_diff)

        x_orig = [torch.cat([x_clipA[i], x_clipB[i]], dim=1) for i in range(len(x_clipA))]

        x_minus = [self.minus_conv[i](torch.abs(x_clipA[i] - x_clipB[i])) for i in range(len(x_clipA))]
        x_diff = [F.sigmoid(1 - torch.cosine_similarity(x_clipA[i], x_clipB[i], dim=1)).unsqueeze(1) for i in
                  range(len(x_clipA))]

        if self.with_neck:
            x_orig = list(self.neck(x_orig))
            _x_orig = x_orig

        losses = dict()
        if self.text_head:
            x = [text_embeddingsA, ] + x_orig
        else:
            x = x_orig

        x = [torch.cat([x[i] * x_diff[i], x_minus[i], x[i]], dim=1) for i in range(len(x))]
        x = [self.channel_att[i](x[i]) for i in range(len(x))]

        losses = dict()

        if self.use_mtc:
            loss_decode = self._decode_head_forward_train_with_text(x, multiscale_text_embeddingsA,
                                                                    multiscale_text_embeddingsB, data_samples)
        else:
            loss_decode = self._decode_head_forward_train_with_text(x, text_embeddingsA,
                                                                    text_embeddingsB, data_samples)

        losses.update(loss_decode)

        return losses

    def predict(self,
                inputs: Tensor,
                data_samples: OptSampleList = None) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            inputs (Tensor): Inputs with shape (N, C, H, W).
            data_samples (List[:obj:`SegDataSample`], optional): The seg data
                samples. It usually includes information such as `metainfo`
                and `gt_sem_seg`.

        Returns:
            list[:obj:`SegDataSample`]: Segmentation results of the
            input images. Each SegDataSample usually contain:

            - ``pred_sem_seg``(PixelData): Prediction of semantic segmentation.
            - ``seg_logits``(PixelData): Predicted logits of semantic
                segmentation before normalization.
        """
        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            batch_img_metas = [
                                  dict(
                                      ori_shape=inputs.shape[2:],
                                      img_shape=inputs.shape[2:],
                                      pad_shape=inputs.shape[2:],
                                      padding_size=[0, 0, 0, 0])
                              ] * inputs.shape[0]

        seg_logits = self.inference(inputs, batch_img_metas)

        return self.postprocess_result(seg_logits, data_samples)

    def _forward(self,
                 inputs: Tensor,
                 data_samples: OptSampleList = None) -> Tensor:
        """Network forward process.

        Args:
            inputs (Tensor): Inputs with shape (N, C, H, W).
            data_samples (List[:obj:`SegDataSample`]): The seg
                data samples. It usually includes information such
                as `metainfo` and `gt_sem_seg`.

        Returns:
            Tensor: Forward output of model without any post-processes.
        """
        import time
        torch.cuda.synchronize()
        start = time.time()
        inputsA = inputs[:, :3, :, :]
        inputsB = inputs[:, 3:, :, :]
        xA = self.extract_feat(inputsA)
        xB = self.extract_feat(inputsB)

        x_g = xA[-1][0] + xB[-1][0]
        x_l = xA[-1][1] + xB[-1][1]
        x_cat = [torch.cat((xA[i], xB[i]), dim=1) for i in range(len(xA) - 1)]
        x_cat.append([x_g, x_l])

        textA = []
        textB = []
        foreA = ', '.join(
            ['remote sensing image foreground objects'] + ['mountain', 'bare land', 'ground track field', 'road',
                                                           'farmland', 'dense residential', 'island', 'highway',
                                                           'fertile land'])
        backA = ', '.join(['remote sensing image background objects'])
        foreB = ', '.join(
            ['ground track field', 'farmland', 'bare land', 'wetland', 'golf course', 'island', 'fertile land',
             'interchange', 'pond'])
        backB = ', '.join(['remote sensing image background objects'])
        textA.append(torch.cat([tokenize(c, context_length=self.text_length) for c in [backA, foreA]]).unsqueeze(0))
        textB.append(torch.cat([tokenize(c, context_length=self.text_length) for c in [backB, foreB]]).unsqueeze(0))
        textA, textB = torch.cat(textA, dim=0), torch.cat(textB, dim=0)

        text_embeddingsA, x_clipA, score_mapA = self.after_extract_feat_clip(xA, textA)
        text_embeddingsB, x_clipB, score_mapB = self.after_extract_feat_clip(xB, textB)

        score_map_diff = torch.abs(score_mapA - score_mapB)

        x_clipA, multi_score_mapA = self.dts(x_clipA, score_mapA, score_map_diff, text_embeddingsA)
        x_clipB, multi_score_mapB = self.dts(x_clipB, score_mapB, score_map_diff, text_embeddingsB)

        x_orig = [torch.cat([x_clipA[i], x_clipB[i]], dim=1) for i in range(len(x_clipA))]

        x_minus = [self.minus_conv[i](torch.abs(x_clipA[i] - x_clipB[i])) for i in range(len(x_clipA))]
        x_diff = [F.sigmoid(1 - torch.cosine_similarity(x_clipA[i], x_clipB[i], dim=1)).unsqueeze(1) for i in
                  range(len(x_clipA))]

        if self.with_neck:
            x_orig = list(self.neck(x_orig))
            _x_orig = x_orig

        if self.text_head:
            x = [text_embeddingsA, ] + x_orig
        else:
            x = x_orig

        x = [torch.cat([x[i] * x_diff[i], x_minus[i], x[i]], dim=1) for i in range(len(x))]
        x = [self.channel_att[i](x[i]) for i in range(len(x))]
        data_samples = [{'img_shape': (256, 256)}]

        seg_logits = self.decode_head.predict_with_text(x, text_embeddingsA, text_embeddingsB, data_samples,
                                                        self.test_cfg)
        torch.cuda.synchronize()
        end = time.time()
        total_time = end - start
        print('total_time:{:.2f}'.format(total_time))
        return seg_logits

    def class_inference(self, xA, xB, img_infos, top_n=9):
        # 只对一个批次进行处理
        with torch.no_grad():
            global_featA, visual_embeddingsA = xA[4]
            global_featB, visual_embeddingsB = xB[4]

            B, C, H, W = visual_embeddingsA.shape

            base_prompt = 'remote sensing image foreground objects '
            text_prompts = [base_prompt + cls for cls in self.ref_classes]

            textA_cls = torch.cat([tokenize(c, context_length=77)
                                   for c in text_prompts]).unsqueeze(0)  # [1, 56, context_length]
            textB_cls = torch.cat([tokenize(c, context_length=77)
                                   for c in text_prompts]).unsqueeze(0)  # [1, 56, context_length]

            visual_contextA = torch.cat([global_featA.reshape(B, C, 1), visual_embeddingsA.reshape(B, C, H * W)],
                                       dim=2).permute(0, 2, 1)  # B, N, C
            visual_contextB = torch.cat([global_featB.reshape(B, C, 1), visual_embeddingsB.reshape(B, C, H * W)],
                                        dim=2).permute(0, 2, 1)  # B, N, C

            # 扩展为batch size
            textA_batch = textA_cls.expand(B, -1, -1)  # [B, 56, context_length]
            textB_batch = textB_cls.expand(B, -1, -1)  # [B, 56, context_length]

            # contexts_ = torch.cat([self.contexts2] * B, dim=0)
            text_embeddingA = self.text_encoder(textA_batch.to(global_featA.device))
            text_embeddingB = self.text_encoder(textB_batch.to(global_featB.device))

            text_diffA = self.context_decoder(text_embeddingA, visual_contextA)
            text_embeddingA = text_embeddingA + self.gamma * text_diffA

            text_diffB = self.context_decoder(text_embeddingB, visual_contextB)
            text_embeddingB = text_embeddingB + self.gamma * text_diffB

            global_featA_norm = F.normalize(global_featA, dim=1, p=2)
            global_featB_norm = F.normalize(global_featB, dim=1, p=2)
            textA = F.normalize(text_embeddingA, dim=2, p=2)
            textB = F.normalize(text_embeddingB, dim=2, p=2)
            scoreA = torch.einsum('bc,bkc->bk', global_featA_norm, textA)
            scoreB = torch.einsum('bc,bkc->bk', global_featB_norm, textB)

            # 变成概率分布
            probsA = F.softmax(scoreA, dim=1)
            probsB = F.softmax(scoreB, dim=1)
            top_probsA, top_indicesA = torch.topk(probsA, k=top_n, dim=1)
            top_probsB, top_indicesB = torch.topk(probsB, k=top_n, dim=1)

        results = []
        for i in range(B):
            if self.save_prediction:
                import json
                import os

                # 构建A批次的数据
                batch_data_A = []
                for j in range(B):
                    batch_data_A.append({
                        "image_path": img_infos[j]['img_path'],
                        **{
                            self.ref_classes[idx]: f"{prob:.4f}"
                            for idx, prob in sorted(
                                enumerate(probsA[j]),
                                key=lambda x: x[1],
                                reverse=True
                            )
                        }
                    })

                # 构建B批次的数据
                batch_data_B = []
                for j in range(B):
                    batch_data_B.append({
                        "image_path": img_infos[j]['img_path'],
                        **{
                            self.ref_classes[idx]: f"{prob:.4f}"
                            for idx, prob in sorted(
                                enumerate(probsB[j]),
                                key=lambda x: x[1],
                                reverse=True
                            )
                        }
                    })

                # 保存批次A（先读取，再追加）
                file_path_A = 'predictions_A_sorted.json'
                all_data_A = []

                # 如果文件存在，先读取
                if os.path.exists(file_path_A):
                    try:
                        with open(file_path_A, 'r', encoding='utf-8') as f:
                            all_data_A = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        all_data_A = []

                # 追加新数据
                all_data_A.extend(batch_data_A)

                # 写入文件
                with open(file_path_A, 'w', encoding='utf-8') as f:
                    json.dump(all_data_A, f, indent=4, ensure_ascii=False)

                # 保存批次B（先读取，再追加）
                file_path_B = 'predictions_B_sorted.json'
                all_data_B = []

                if os.path.exists(file_path_B):
                    try:
                        with open(file_path_B, 'r', encoding='utf-8') as f:
                            all_data_B = json.load(f)
                    except (json.JSONDecodeError, FileNotFoundError):
                        all_data_B = []

                all_data_B.extend(batch_data_B)

                with open(file_path_B, 'w', encoding='utf-8') as f:
                    json.dump(all_data_B, f, indent=4, ensure_ascii=False)

            score_info = {}
            score_info['classes_A'] = [self.ref_classes[idx] for idx in top_indicesA[i].cpu().numpy()]
            score_info['classes_B'] = [self.ref_classes[idx] for idx in top_indicesB[i].cpu().numpy()]
            results.append(score_info)

        return results

    def mm_slide_inference(self, inputs: Tensor,
                           batch_img_metas: List[dict]) -> Tensor:
        """Inference by sliding-window with overlap.

        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.

        Args:
            inputs (tensor): the tensor should have a shape NxCxHxW,
                which contains all images in the batch.
            batch_img_metas (List[dict]): List of image metainfo where each may
                also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                'ori_shape', and 'pad_shape'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

        Returns:
            Tensor: The segmentation results, seg_logits from model of each
                input image.
        """
        inputs = inputs[0].unsqueeze(0)
        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        batch_size, _, h_img, w_img = inputs.size()
        out_channels = self.out_channels
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))

        imgA_pil = Image.open(batch_img_metas[0]['img_path'])
        imgB_pil = Image.open(batch_img_metas[0]['img_path'].replace('/A', '/B'))

        model, preprocess = init_clip()

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = inputs[:, :, y1:y2, x1:x2]
                cropA = imgA_pil.crop((x1, y1, x2, y2))
                cropB = imgB_pil.crop((x1, y1, x2, y2))
                jsonA, jsonB = clip_infer(cropA, cropB, model, preprocess)
                # change the image shape to patch shape
                batch_img_metas[0]['img_shape'] = crop_img.shape[2:]
                batch_img_metas[0]['jsonA'] = jsonA
                batch_img_metas[0]['jsonB'] = jsonB
                # the output of encode_decode is seg logits tensor map
                # with shape [N, C, H, W]
                crop_seg_logit = self.encode_decode(crop_img, batch_img_metas)
                preds += F.pad(crop_seg_logit,
                               (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0
        seg_logits = preds / count_mat

        return seg_logits

    def slide_inference(self, inputs: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        """Inference by sliding-window with overlap.

        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.

        Args:
            inputs (tensor): the tensor should have a shape NxCxHxW,
                which contains all images in the batch.
            batch_img_metas (List[dict]): List of image metainfo where each may
                also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                'ori_shape', and 'pad_shape'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

        Returns:
            Tensor: The segmentation results, seg_logits from model of each
                input image.
        """
        h_stride, w_stride = self.test_cfg.stride
        h_crop, w_crop = self.test_cfg.crop_size
        batch_size, _, h_img, w_img = inputs.size()
        out_channels = self.out_channels
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = inputs[:, :, y1:y2, x1:x2]
                # change the image shape to patch shape
                batch_img_metas[0]['img_shape'] = crop_img.shape[2:]
                # the output of encode_decode is seg logits tensor map
                # with shape [N, C, H, W]
                crop_seg_logit = self.encode_decode(crop_img, batch_img_metas)
                preds += F.pad(crop_seg_logit,
                               (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0
        seg_logits = preds / count_mat

        return seg_logits

    def whole_inference(self, inputs: Tensor,
                        batch_img_metas: List[dict]) -> Tensor:
        """Inference with full image.

        Args:
            inputs (Tensor): The tensor should have a shape NxCxHxW, which
                contains all images in the batch.
            batch_img_metas (List[dict]): List of image metainfo where each may
                also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                'ori_shape', and 'pad_shape'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

        Returns:
            Tensor: The segmentation results, seg_logits from model of each
                input image.
        """

        seg_logits = self.encode_decode(inputs, batch_img_metas)

        return seg_logits

    def inference(self, inputs: Tensor, batch_img_metas: List[dict]) -> Tensor:
        """Inference with slide/whole style.

        Args:
            inputs (Tensor): The input image of shape (N, 3, H, W).
            batch_img_metas (List[dict]): List of image metainfo where each may
                also contain: 'img_shape', 'scale_factor', 'flip', 'img_path',
                'ori_shape', 'pad_shape', and 'padding_size'.
                For details on the values of these keys see
                `mmseg/datasets/pipelines/formatting.py:PackSegInputs`.

        Returns:
            Tensor: The segmentation results, seg_logits from model of each
                input image.
        """
        assert self.test_cfg.get('mode', 'whole') in ['slide', 'whole', 'mm_slide'], \
            f'Only "slide" or "whole" test mode are supported, but got ' \
            f'{self.test_cfg["mode"]}.'
        ori_shape = batch_img_metas[0]['ori_shape']
        assert all(_['ori_shape'] == ori_shape for _ in batch_img_metas)
        if self.test_cfg.mode == 'slide':
            seg_logit = self.slide_inference(inputs, batch_img_metas)
        elif self.test_cfg.mode == 'mm_slide':
            seg_logit = self.mm_slide_inference(inputs, batch_img_metas)
        else:
            seg_logit = self.whole_inference(inputs, batch_img_metas)

        return seg_logit

    def aug_test(self, inputs, batch_img_metas, rescale=True):
        """Test with augmentations.

        Only rescale=True is supported.
        """
        # aug_test rescale all imgs back to ori_shape for now
        assert rescale
        # to save memory, we get augmented seg logit inplace
        seg_logit = self.inference(inputs[0], batch_img_metas[0], rescale)
        for i in range(1, len(inputs)):
            cur_seg_logit = self.inference(inputs[i], batch_img_metas[i],
                                           rescale)
            seg_logit += cur_seg_logit
        seg_logit /= len(inputs)
        seg_pred = seg_logit.argmax(dim=1)
        # unravel batch dim
        seg_pred = list(seg_pred)
        return seg_pred

class MultiScaleTextCorrector(nn.Module):
    """多尺度文本特征修正器 - 为每个尺度生成独立的修正量"""

    def __init__(self, visual_dims, text_dim, correction_dim=256, num_scales=3):
        super().__init__()
        self.visual_dims = visual_dims
        self.text_dim = text_dim
        self.num_scales = num_scales
        self.correction_dim = correction_dim

        # 尺度特定的修正量生成器
        self.scale_correctors = nn.ModuleList([
            ScaleSpecificCorrector(
                visual_dim=visual_dims[i],
                text_dim=text_dim,
                correction_dim=correction_dim,
                scale_type=i
            ) for i in range(num_scales)
        ])

        # 可学习的修正量缩放因子（每个尺度独立）
        self.scale_gammas = nn.Parameter(torch.ones(num_scales) * 0.1)

    def forward(self, multi_scale_features, text_embeddings):
        """
        multi_scale_features: List[Tensor] - 多尺度特征 [B, C_i, H_i, W_i]
        text_embeddings: [B, K, text_dim] - 基础文本嵌入
        return: List[Tensor] - 每个尺度的修正后文本特征 [B, K, text_dim]
        """
        B, K, _ = text_embeddings.shape
        scale_corrected_texts = []
        scale_corrections = []

        # 为每个尺度生成独立的修正量
        for i, (feat, corrector) in enumerate(zip(multi_scale_features, self.scale_correctors)):
            # 生成当前尺度的修正量
            correction = corrector(feat, text_embeddings)  # [B, K, text_dim]
            scale_corrections.append(correction)

            # 应用尺度特定的gamma系数
            gamma = torch.sigmoid(self.scale_gammas[i])
            corrected_text = text_embeddings + gamma * correction

            scale_corrected_texts.append(corrected_text)

        return scale_corrected_texts


class ScaleSpecificCorrector(nn.Module):
    """尺度特定的修正量生成器"""

    def __init__(self, visual_dim, text_dim, correction_dim, scale_type):
        super().__init__()
        self.scale_type = scale_type  # 0:高层, 1:中层, 2:底层
        self.visual_dim = visual_dim
        self.text_dim = text_dim

        # 根据尺度类型配置不同的网络结构
        if scale_type == 2:
            self.correction_net = self._build_detail_corrector(visual_dim, text_dim, correction_dim)
        else:  # 中层尺度 - 平衡结构
            self.correction_net = self._build_balanced_corrector(visual_dim, text_dim, correction_dim)

    def _build_detail_corrector(self, visual_dim, text_dim, correction_dim):
        """底层细节修正器 - 关注局部细节"""
        return nn.Sequential(
            # 使用空间金字塔池化保留空间信息
            SpatialPyramidPooling(visual_dim, correction_dim),
            nn.Linear(correction_dim * 3, correction_dim),  # 3级金字塔
            nn.ReLU(),
            nn.Linear(correction_dim, text_dim),
            nn.Tanh()
        )

    def _build_balanced_corrector(self, visual_dim, text_dim, correction_dim):
        """中层平衡修正器"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(4),  # 中等粒度池化
            nn.Flatten(),
            nn.Linear(visual_dim * 16, correction_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(correction_dim, text_dim),
            nn.Tanh()
        )

    def forward(self, visual_feat, text_embeddings):
        B, K, _ = text_embeddings.shape
        B, C, H, W = visual_feat.shape

        # 生成修正量 [B, text_dim]
        correction_vector = self.correction_net(visual_feat)

        # 扩展到每个文本token [B, K, text_dim]
        correction = correction_vector.unsqueeze(1).expand(-1, K, -1)

        return correction


class SpatialPyramidPooling(nn.Module):
    """空间金字塔池化 - 保留多尺度空间信息"""

    def __init__(self, visual_dim, output_dim):
        super().__init__()
        self.pyramid_levels = [1, 2, 4]  # 3级金字塔

        # 为每个金字塔级别创建池化层
        self.pools = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(level),
                nn.Flatten()
            ) for level in self.pyramid_levels
        ])

        # 特征投影器
        self.projectors = nn.ModuleList([
            nn.Linear(visual_dim * level * level, output_dim)
            for level in self.pyramid_levels
        ])

    def forward(self, x):
        pyramid_features = []
        for pool, proj in zip(self.pools, self.projectors):
            pooled = pool(x)
            projected = proj(pooled)
            pyramid_features.append(projected)

        # 拼接多级特征
        return torch.cat(pyramid_features, dim=1)

class DynamicThresholdScoring(nn.Module):
    def __init__(self,
                 visual_dims=[256, 512, 1024],
                 scale_factor=0.5,
                 base_thresh=0.3
                 ):
        super().__init__()

        # 修正量生成网络
        self.couplers = nn.ModuleList([
            RegionDeltaCoupling(dim)
            for dim in visual_dims
        ])

        # 动态阈值参数
        self.base_thresh = base_thresh
        self.scale_factor = scale_factor

    def forward(self, x_orig, score_map8x8, score_map_diff, train=True):
        base_scores = [
            F.interpolate(score_map8x8, size=feat.shape[2:], mode='bilinear')
            for feat in x_orig[:3]
        ]

        # --- 先检查是否有需要处理的点 ---
        with torch.no_grad():
            if not train:
                dynamic_thresh = torch.tensor(0, device=score_map8x8.device)
            else:
                max_score = score_map_diff.amax(dim=(2, 3), keepdim=True)
                dynamic_thresh = torch.maximum(
                    torch.tensor(self.base_thresh, device=score_map8x8.device),
                    self.scale_factor * max_score
                )

            mask = (score_map_diff > dynamic_thresh)
            batch_idx, class_idx, h8, w8 = torch.where(mask)

        # --- 如果没有需要处理的点，直接返回 ---
        if len(batch_idx) == 0:
            for i in range(len(x_orig[:3])):
                x_orig[i] = torch.cat([x_orig[i], base_scores[i]], dim=1)
            return x_orig, base_scores

        # --- 多尺度处理 ---
        output_scores = []
        for i, (feat, coupler) in enumerate(zip(x_orig[:3], self.couplers)):
            H, W = feat.shape[2:]
            scale_ratio = H // 8
            score_map = base_scores[i].clone()

            # 扩展索引
            batch_exp, class_exp, h_exp, w_exp = expand_indices(
                batch_idx, class_idx, h8, w8, scale_ratio
            )

            # 计算delta
            delta = coupler(
                feat[batch_exp, :, h_exp, w_exp]
            )

            # 更新score_map
            score_map.index_put_(
                indices=(batch_exp, class_exp, h_exp, w_exp),
                values=delta,
                accumulate=True
            )

            x_orig[i] = torch.cat([x_orig[i], score_map], dim=1)
            output_scores.append(score_map)

        return x_orig, output_scores


class RegionDeltaCoupling(nn.Module):
    def __init__(self, visual_dim=256, hidden_dim=256):
        super().__init__()
        # 特征-修正量映射网络
        self.mapping_net = nn.Sequential(
            nn.Linear(visual_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 输出delta
        )

        # 动态权重系数
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, region_feat):
        """
        输入:
            region_feat: [N_valid, C_vis] 区域平均特征
            text_embed: [N_valid, D_text] 对应文本嵌入
        输出:
            delta: [N_valid] 区域修正量
        """
        # 预测delta (初始范围约[-0.5,0.5])
        delta = torch.tanh(self.mapping_net(region_feat)).squeeze(1)
        return delta * torch.sigmoid(self.alpha)  # 控制修正强度


def get_target_region(h8, w8, scale_ratio, H, W):
    """计算目标区域边界坐标"""
    h_start = h8 * scale_ratio
    w_start = w8 * scale_ratio
    h_end = min(h_start + scale_ratio, H)
    w_end = min(w_start + scale_ratio, W)
    return slice(h_start, h_end), slice(w_start, w_end)


def expand_indices(batch_idx, token_idx, h8, w8, scale_ratio):
    """
    输入:
        batch_idx: [N], token_idx: [N], h8/w8: [N] (原始8x8网格坐标)
        scale_ratio: 扩展比例 (如2表示8x8→16x16)
    输出:
        batch_exp: [N*scale_ratio**2], token_exp: [N*scale_ratio**2]
        h_exp: [N*scale_ratio**2], w_exp: [N*scale_ratio**2]
    """
    N = len(batch_idx)

    # 1. 生成所有可能的偏移组合 [s*s]
    offsets = torch.stack(torch.meshgrid(
        torch.arange(scale_ratio, device=batch_idx.device),
        torch.arange(scale_ratio, device=batch_idx.device)
    ), dim=-1).reshape(-1, 2)  # [s*s, 2]

    # 2. 扩展batch和token索引 [N] → [N*s*s]
    batch_exp = batch_idx.repeat_interleave(scale_ratio ** 2)
    token_exp = token_idx.repeat_interleave(scale_ratio ** 2)

    # 3. 计算扩展后的h/w坐标 [N*s*s]
    h_exp = (h8.unsqueeze(1) * scale_ratio + offsets[:, 0]).reshape(-1)
    w_exp = (w8.unsqueeze(1) * scale_ratio + offsets[:, 1]).reshape(-1)

    return batch_exp, token_exp, h_exp, w_exp
