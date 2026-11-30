# Bridging the Gap in Exam Handwritten Text Recognition: Dataset, Benchmark, and Modeling

Official repository for our [IEEE TPAMI 2026 paper](https://doi.org/10.1109/TPAMI.2026.3721731).

## Overview

**BNU-Exam-HTR** contains handwritten Chinese and English text lines from real exam papers. **BNU-Exam-Benchmark** evaluates recognition across 12 challenges in each language, including crossed-out text, insertions, and text squeezed in at the end of a line.

**EduOCR** uses two decoding branches. The Sequential Symbol Module (SSM) decodes text autoregressively when edits disrupt the reading order. The Permutation-Aware Prediction Head (PPH) perturbs attention queries to help the shared encoder distinguish characters from editing marks.

<div style="display: flex; justify-content: space-between;">
  <img src="assets/Pasted image 20251107050834.png" alt="Image 1" style="width: 40%; height: auto;">
  <img src="assets/Pasted image 20251107050622.png" alt="Image 2" style="width: 25%; height: auto;">
  <img src="assets/Pasted image 20251107050648.png" alt="Image 3" style="width: 25%; height: auto;">
</div>

---

# Download Exam-Scene Dataset

## Trainning Set

| Language | Dataset         |   Size | Language | Dataset           | Size  |
| -------- | --------------- | -----: | -------- | ----------------- | ----- |
| English  | BNU-Exam-HTR-EN |    27K | Chinese  | BNU-Exam-HTR-ZH   | 264K  |
|          | TAL-OCR-ENG     |    10K |          | CASIA-HWDB2.x     | 52.2K |
|          | GNHK (line)     |   4.6K |          | TAL-OCR-CHN-train | 10.4K |
|          | GNHK (word)     |  31.2K |          | SCUT-EPT-train    | 40K   |
|          | IAM             |   6.5K |          | BCTR-hw (train)   | 74.6K |
|          | IMGUR5K (word)  | 157.9K |          | BCTR-hw (val)     | 18.6K |
|          | Synthetic data  |    60K |          | Synthetic data    | 60K   |
|          | Total           |   296K |          | Total             | 520K  |

+ For the **SCUT-EPT** and **BCTR-hw (SCUT-HCCDoc)**, please first downloaded at [SCUT-EPT](https://github.com/HCIILAB/SCUT-EPT_Dataset_Release) and [SCUT-HCCDoc](https://github.com/HCIILAB/SCUT-HCCDoc_Dataset_Release). Then divide **SCUT-HCCDoc** into training/validation/testing set following [BCTR-hw setting](https://github.com/FudanVI/benchmarking-chinese-text-recognition?tab=readme-ov-file).

In the end, The trainning set is organized in the following directory format:

```
├── zh_train
    ├── bnu-exam-htr-zh
    │   ├── data.mdb
    │   │── lock.mdb
    ├── CAISA-HWDB2x
    ├── SCUT-EPT_train
	├── TAL_OCR_CHN_train
	├── bctr_hw
	├── syn_comp
	├── syn_supp
    └── syn_swit
├── en_train
    ├── bnu-exam-htr-en
    │   ├── data.mdb
    │   │── lock.mdb
    ├── GNHK_train_line_processed
    ├── GNHK_train_word_processed
	├── IAM_train
	├── TAL_OCR_ENG
	├── imgur5k_train
	├── syn_comp
	├── syn_supp
    └── syn_swit
```

## BNU-Exam-Benchmark

| Challenge Type                      | English | Chinese |
| ----------------------------------- | :-----: | :-----: |
| --- 11 Common Challenges ---        |        |        |
| common                              |  6723  |  1403  |
| long                                |  1256  |  1121  |
| ultra long                          |  1414  |  1046  |
| illegible                           |  1663  |  1098  |
| hard erasure                        |  1256  |  1289  |
| soft erasure                        |  1263  |  1196  |
| supplement                          |  1004  |  1084  |
| switching                           |   507   |   380   |
| replacement                         |  1073  |  1147  |
| Compressed Text at Line End         |  1039  |   354   |
| multi-type                          |  1073  |  1057  |
| --- Language-Specific Challenge --- |        |        |
| unspaced (EN-specific)              |   887   |   --   |
| wrong (ZH-specific)                 |   --   |  1010  |
| Total                               |  19173  |  12185  |

Download [BNU-Exam-Benchmark from Baidu Netdisk](https://pan.baidu.com/s/1tzDEZqWVffQfsAsC0NdNxA?pwd=se9c) (extraction code `se9c`).

```
├── bnu_zh_benchmark_lmdb
    ├── common_0
    │   ├── data.mdb
    │   │── lock.mdb
    ├── LongText_1
    ├── UltraLongText_2
	...
	└── complexText_11
├── bnu_en_benchmark_lmdb
    ├── common_0
    │   ├── data.mdb
    │   │── lock.mdb
    ├── LongText_1
    ├── UltraLongText_2
	...
	└── complexText_11
```

---

# EduOCR

## Installation

```
git clone https://github.com/BNU-ERC-ITEA/BNU-Exam-HTR
conda create -n eduocr_env python=3.8
conda activate eduocr_env
pip install -r requirements.txt
```

## Pretrained weights

Download the English and Chinese EduOCR weights from [Baidu Netdisk](https://pan.baidu.com/s/1jew96KhmETSqWwWAYWqwQA?pwd=jrcj) (extraction code `jrcj`). Place the downloaded `eduocr` folder under `weights/` in the repository root.

```text
weights/eduocr/
├── en/best.pth
└── zh/best.pth
```

## Evaluation

Before running the evaluation commands from the repository root, install PyTorch, torchvision, Pillow, timm, and einops, and update the Benchmark paths in both the YAML configuration and the matching evaluation script to point to your local LMDB directories.

```bash
# On bnu_en_benchmark
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master-port=25071 tools/eval_rec_all_bnu_en_benchmark_lmdb.py -c configs_bnu_en/rec/eduocr/eduocr.yml --infer_branch gtc

# On bnu_zh_benchmark
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master-port=25071 tools/eval_rec_all_bnu_zh_benchmark_lmdb.py -c configs_bnu_zh/rec/eduocr/eduocr.yml
```

## Acknowledgments

+ Thank all collaborators who helped with the collection and annotation of this dataset and benchmark!
+ EduOCR is built based on the [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [PytorchOCR](https://github.com/WenmuZhou/PytorchOCR), [OpenOCR](https://github.com/Topdu/OpenOCR/tree/main) and [MMOCR](https://github.com/open-mmlab/mmocr). We sincerely appreciate their awesome work!

## Citation

```
@ARTICLE{11644318,
  author={Li, Runrui and Zhu, Lin and Huang, Hua},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={Bridging the Gap in Exam Handwritten Text Recognition: Dataset, Benchmark, and Modeling}, 
  year={2026},
  volume={48},
  number={11},
  pages={15180-15197},
  doi={10.1109/TPAMI.2026.3721731}}
```
