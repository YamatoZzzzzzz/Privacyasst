# 真实公开数据集接入说明

本说明对应已经集成到代码中的 `privacyasst_sim/real_datasets.py`。

## 1. MNIST

将官方 IDX gzip 文件放入：

```text
data/mnist/
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz
```

运行：

```bash
python -m privacyasst_sim.cli --exp enc --enc_dataset mnist --mnist_root data/mnist --real_he --he_eval_samples 20 --hidden_dim 8 --epochs 20 --out outputs/enc_mnist_real_he
```

## 2. Framingham Heart Study

将 Kaggle CSV 放入：

```text
data/framingham/framingham.csv
```

运行：

```bash
python -m privacyasst_sim.cli --exp enc --enc_dataset framingham --framingham_csv data/framingham/framingham.csv --real_he --he_eval_samples 50 --hidden_dim 8 --epochs 80 --out outputs/enc_framingham_real_he
```

## 3. CelebA

目录应包含属性文件和图像目录：

```text
data/celeba/
├── list_attr_celeba.txt
└── img_align_celeba/
```

运行：

```bash
python -m privacyasst_sim.cli --exp shuffle --real_face_source celeba --celeba_root data/celeba --d 100 --out outputs/shuffle_celeba_d100
```

注意：CelebA 没有可靠 race/skin_color/eye_color 标签，本代码会将缺失属性记为 unknown。

## 4. WIDER FACE

目录应包含：

```text
data/widerface/
└── WIDER_train/images/...
```

运行：

```bash
python -m privacyasst_sim.cli --exp shuffle --real_face_source wider --wider_root data/widerface --wider_split train --d 100 --out outputs/shuffle_wider_d100
```

注意：WIDER FACE 主要是检测数据集，不含性别、种族、肤色等属性标签。
