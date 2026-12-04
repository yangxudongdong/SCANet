# SCANet: Spatial-Channel Attention Network for Lightweight and Detail-Aware Image Deraining

**Authors:** Mengkun Liu, Tao Gao, Junhui Guan, and Licheng Jiao

## Abstract

Image deraining is a fundamental low-level vision task, which is a significant challenge due to the irregular rain patterns and the spatial variability of the rain streaks. Despite remarkable success achieved through deep learning, they are still constrained by single-paradigm, insufficient details and heavy-weight network architecture. To alleviate the above challenges, the spatial-channel attention network (SCANet) is proposed for lightweight and detail-aware image restoration. The SCANet consists of an end-to-end encoder-decoder architecture with the refined transformer-like convolutional block (RCB), the convolution gated connection (CGC) and the detail refinement unit (DRU). First, the RCB is designed with the space channel coupling attention block (SCCAB) and the multi-level parallel feed-forward network (MLPFFN), which achieves joint spatial-channel attention and complementary fusion of hierarchical features. Second, in order to enhance image detail information, the DRU is proposed with the multi-scale aggregate block (MSAB) and the space pixel-wise attention block (SPWAB). Third, the CGC between the encoder and decoder is designed to suppress redundant information for effective restoration, and the hybrid loss function is developed to ensure training stability and guarantee the details of images. Experiments on six synthetic outdoor datasets and the real-world dataset Real300 demonstrate the superiority of the proposed model quantitatively and qualitatively.


This repository contains model, training, and evaluation code. The correspondence between the current implementation and the paper's final architecture requires verification.

## Requirements

- Python 3.10
- PyTorch 2.0.1 and torchvision 0.15.2
- NumPy < 2, Pillow, OpenCV, THOP
- BasicSR 1.4.2 for NIQE evaluation

For an NVIDIA GPU with CUDA 11.8:

```bash
conda create -n scanet python=3.10 -y
conda activate scanet
conda install pytorch=2.0.1 torchvision=0.15.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install "numpy<2" pillow opencv-python thop basicsr==1.4.2
```

## Datasets

For paired data, put input and target images in separate directories with matching relative filenames. Nested folders are supported. For example:

```text
dataset/
  Rain13K/train/input/part_1/
  Rain13K/train/input/part_2/
  Rain13K/train/target/part_1/
  Rain13K/train/target/part_2/
  Rain100L/input/
  Rain100L/target/
```


| Dataset | Purpose | Download |
| --- | --- | --- |
| Rain13K | Training | [Training ZIP](https://drive.usercontent.google.com/download?id=1nnnC4ympoh37OxxdxAJQl72t-iKo5nde&export=download&confirm=t) / [file directory](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/train) |
| Rain100H | Paired evaluation | [File directory](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/test/Rain100H) |
| Rain100L | Paired evaluation | [File directory](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/test/Rain100L) |
| Test100, Test1200, Test2800 | Paired evaluation | [File directories](https://huggingface.co/datasets/dronefreak/Rain13K/tree/main/test) |
| Outdoor-Rain | Training | [Original training data ZIP](https://www.dropbox.com/scl/fo/3c7wutxxmnvd4pwyiwvk8/AM3FAJcvKImc-rgaRUBhr5Q?rlkey=16vbvckaeg9wwk20fww8s9ubd&dl=1) |
| Outdoor-Rain Test1 | Paired evaluation | [Test1 ZIP](https://huggingface.co/datasets/lime-j/AllWeather/resolve/main/test/Outdoor-Rain-Test1.zip?download=true) |
| Real300 | Real-world evaluation | [Real300 ZIP](https://xueyangfu.github.io/paper/2019/tnnls/dataset.zip) |

The Rain13K ZIP is a third-party archive; the Rain100 and Test directories contain individual files. To download the Hugging Face files in bulk:

```bash
pip install -U huggingface_hub
hf download dronefreak/Rain13K --repo-type dataset --include 'train/**' 'test/**' --local-dir dataset/Rain13K
```

The available Rain13K mirror contains 13,711 training pairs, whereas the manuscript states 13,712. Verify the dataset version before comparing results. The original Outdoor-Rain training data overlaps with Test1; remove overlapping samples and check scene-level splits before using Test1 for independent evaluation.


## Training

```bash
python train.py --train-input dataset/Rain13K/train/input --train-target dataset/Rain13K/train/target --output runs/scanet
```

Optional validation uses `--val-input` and `--val-target`. The script saves `latest.pth` after each epoch and `best.pth` when validation PSNR improves. Resume with `--resume runs/scanet/latest.pth` and the same `--model` and `--epochs` values.

## Evaluation

```bash
python test.py --weights runs/scanet/latest.pth --input dataset/Rain100L/input --target dataset/Rain100L/target
```

For images without references, use `--unpaired --input PATH --weights CHECKPOINT` to report NIQE. The computational cost is estimated with THOP; unsupported operations may be omitted. Runtime depends on the hardware and evaluation setup.

Restored images are saved as PNG files under `results/scanet` by default. Use `--output PATH` to select another output directory. Existing output files are not overwritten.
