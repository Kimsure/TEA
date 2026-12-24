<div align="center">

# *<span style="color:#3C8D5A">TEA</span>*: Template Evolution-and-Allocation for Open-Vocabulary Domain Generalized Segmentation in Urban Scenes

<p align="center">
  <a href="https://arxiv.org/abs/2612.28023"><img src="https://img.shields.io/badge/Paper-arXiv-red?style=flat-square&labelColor=444444" alt="Paper on arXiv"></a>
  <a href="https://kimsure.github.io/TEA"><img src="https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square&labelColor=444444" alt="Project Page"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-F9AB00?style=flat-square&labelColor=444444" alt="Citation"></a>
</p>

✨ **AAAI 2027** ✨

**Shuo Jin<sup>1,2</sup> · Hao Zhu<sup>3</sup> · Siyue Yu<sup>1,∗</sup> · Yi Dong<sup>2</sup> · Meiqin Liu<sup>4</sup> · Chao Yao<sup>5</sup> · Jimin Xiao<sup>1</sup>**

<sup>∗</sup> Corresponding author

<sup>1</sup> Academy of Artificial Intelligence and Advanced Technology, Xi’an Jiaotong-Liverpool University  
<sup>2</sup> School of Computer Science and Informatics, University of Liverpool  
<sup>3</sup> Institute of Computing Technology, Chinese Academy of Sciences  
<sup>4</sup> Institute of Information Science, Beijing Jiaotong University  
<sup>5</sup> School of Computer & Communication Engineering, University of Science and Technology Beijing

</div>


🚀 **Training-free** — TEA requires no fine-tuning or annotated masks for template selection.  
🔍 **Template evolution** — An LLM proposes descriptions of urban scenes. Anchor-gated selection keeps templates that improve on a set of generic prompts.   
📈 **SOTA Results** — TEA averages **48.7% mIoU** across seven benchmarks, **5.4 points** above the reimplemented VIP baseline.

<br>
<img width="100%" alt="TEA" src="./docs/TEA.png">


> - 🎊🎊🎊 *TEA* is a follow-up work to our [*VIP*](https://arxiv.org/abs/2605.12325), accepted by ICML 2026. 
> - **Primary contact**: Shuo Jin (shuo.jin@liverpool.ac.uk).


## Abstract

> *Open-vocabulary domain generalization in semantic segmentation (OVDG-SS) aims to segment objects under unseen categories and domains. Previous methods primarily address domain shifts by optimizing visual representations, either through source-domain training or training-free refinement. However, as visual representations become increasingly reliable, little attention is paid to whether text guidance remains reliable for image-text alignment under domain shifts. We therefore propose a simple yet effective Template Evolution-and-Allocation (TEA) framework, building on dino.txt paradigm, to address text guidance limitation. TEA first uses a large language model (LLM) to generate diverse candidate text templates, and then performs anchor-gated selection to construct a compact evolved template pool without annotated supervision.*

## Get Started

### Environment

TEA builds on [DINOv3 and dino.txt](https://github.com/facebookresearch/dinov3) and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). We tested evaluation on a CUDA GPU with Python 3.9, PyTorch 2.0.0, torchvision 0.15.1, CUDA 11.8, MMCV 2.0.1, MMEngine 0.8.4, and MMSegmentation 1.2.2.

From the repository root, install PyTorch and a matching MMCV build, then install the remaining dependencies.

```bash
python -m pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install mmcv==2.0.1 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
python -m pip install -r requirements.txt
```

### Checkpoints

Obtain the ViT-L/16 backbone, dino.txt head and text encoder, and tokenizer vocabulary following the [DINOv3 instructions](https://github.com/facebookresearch/dinov3). Place all three files directly under the directory passed to `--checkpoint-dir`.

```text
checkpoints/
├── dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
├── dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth
└── bpe_simple_vocab_16e6.txt.gz
```

### Data Preparations

Prepare only the target benchmark you plan to evaluate. Paths below are relative to `--data-dir`. Use masks encoded with the training IDs expected by the [dataset configurations](./configs/datasets/) and [class vocabularies](./configs/vocab/).

<details>
<summary>Cityscapes-19 benchmarks</summary>

| Target | Images | Masks |
| --- | --- | --- |
| `acdc19` | `ACDC/rgb_anon/train` | `ACDC/gt/train` |
| `bdd19` | `BDD/bdd100k/images/10k/val` | `BDD/bdd100k/labels/val` |
| `mapi19` | `mapillary/validation/images` | `mapillary/validation/labels_TrainIds` |

</details>

<details>
<summary>ACDC-41, BDD-41, Mapillary-30, and Roadwork-10</summary>

| Target | Images | Masks |
| --- | --- | --- |
| `acdc41` | `ACDC/ACDC_inpaint41/images` | `ACDC/ACDC_inpaint41/labels` |
| `bdd41` | `BDD/bdd_inpaint41/images` | `BDD/bdd_inpaint41/labels` |
| `mapi30` | `mapillary/OV_30/images` | `mapillary/OV_30/labels` |
| `roadwork10` | `ROADWork_Data/images` | `ROADWork_Data/gtFine_10/val` |

</details>

## Usage

For example, evaluate the ACDC template pool on BDD-19 using one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --experiment acdc_selection_to_bdd19 \
  --data-dir /path/to/data \
  --checkpoint-dir /path/to/checkpoints
```

For a quick check, append `--indices 0 1` to evaluate only the first two images. Omit it for the full split. You can also replace `--experiment acdc_selection_to_bdd19` with `--config configs/experiments/acdc_selection_to_bdd19.py`.

To try your own templates, edit a pool in [prompts](./prompts/) or point `model.template_file` in [configs/templates](./configs/templates/) to a Python file defining `TEMPLATES`.

## Citation

If you find TEA useful in your research, please cite our paper.

```bibtex
@inproceedings{jin2026tea,
  title={{TEA}: Template Evolution-and-Allocation for Open-Vocabulary Domain Generalized Segmentation in Urban Scenes},
  author={Jin, Shuo and Zhu, Hao and Yu, Siyue and Dong, Yi and Liu, Meiqin and Yao, Chao and Xiao, Jimin},
  booktitle={AAAI},
  year={2027}
}

@inproceedings{zhu2026vip,
  title={{VIP}: Visual-guided Prompt Evolution for Efficient Dense Vision-Language Inference},
  author={Zhu, Hao and Jin, Shuo and Liao, Wenbin and Xiao, Jiayu and Zhu, Yan and Yu, Siyue and Dai, Feng},
  booktitle={ICML},
  year={2026}
}
```

## Acknowledgement

We thank the authors of [DINOv3](https://github.com/facebookresearch/dinov3), [MMEngine](https://github.com/open-mmlab/mmengine), and [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) for making their code and models available.
