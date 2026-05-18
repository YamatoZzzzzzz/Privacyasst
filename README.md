# PrivacyAsst-Simulation-CN

这是针对论文 **PrivacyAsst: Safeguarding User Privacy in Tool-Using Large Language Model Agents** 的中文注释版仿真实验代码。

本项目按照论文中的两条方案进行复现式仿真：

1. **方案一：Encryption-Based Solution（加密式方案）**  
   用户用 CKKS 同态加密加密输入，工具端在密文上执行 HE-friendly 神经网络推理，用户解密结果。

2. **方案二：Shuffling-Based Solution（打乱式方案）**  
   系统先基于隐私属性库生成 `d` 张伪造图像，再把真实图像和伪造图像混合打乱，工具处理全部图像，用户取回真实图像对应结果，并计算 `t-closeness`。

> 注意：为了保证无网络环境也能运行，本仓库默认使用本地合成数据和本地伪图像生成器。
> 如果安装了 TenSEAL，可以打开 `--real_he` 运行真实 CKKS 密文推理。

---

## 1. 项目结构

```text
PrivacyAsst-Simulation-CN/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── privacyasst_sim/
│   ├── __init__.py
│   ├── cli.py
│   ├── common.py
│   ├── crypto_ckks.py
│   ├── encrypted_mlp.py
│   ├── experiment_encryption.py
│   ├── attributes.py
│   ├── fake_image_generator.py
│   ├── segmentation_tool.py
│   ├── t_closeness.py
│   └── visualization.py
├── scripts/
│   └── run_all.py
├── docs/
│   └── method_notes.md
└── tests/
    └── test_basic.py
```

---

## 2. 安装依赖

建议使用 Python 3.9+。

```bash
pip install -r requirements.txt
```

如果你希望运行真实 CKKS 同态加密推理：

```bash
pip install tenseal
```

TenSEAL 在不同系统和 Python 版本下安装兼容性可能不同。如果没有安装 TenSEAL，程序会自动使用 `HE-MOCK` 模式跑通流程，但 `HE-MOCK` 不提供真实隐私保护。

---

## 3. 一键运行两个实验

```bash
python -m privacyasst_sim.cli --exp all --out outputs/demo
```

或者：

```bash
python scripts/run_all.py --exp all --out outputs/demo
```

运行完成后会生成：

```text
outputs/demo/
├── summary_results.json
├── experiment_1_encryption_based/
│   ├── metrics.json
│   ├── training_history.json
│   ├── model_params.json
│   └── sample_predictions.json
└── experiment_2_shuffling_based/
    ├── metrics.json
    ├── t_closeness_summary.json
    ├── t_closeness_details.csv
    ├── submitted_images_grid_user_view.png
    ├── segmentation_overlay_grid_user_view.png
    ├── phase_i/
    └── phase_ii/
```

---

## 4. 运行方案一：加密式方案

默认使用合成分类数据：

```bash
python -m privacyasst_sim.cli --exp enc --out outputs/enc_demo
```

尝试使用 sklearn digits 数据：

```bash
python -m privacyasst_sim.cli --exp enc --enc_dataset digits --out outputs/enc_digits
```

如果本地安装了 TenSEAL，可以使用真实 CKKS：

```bash
python -m privacyasst_sim.cli --exp enc --real_he --he_eval_samples 50 --out outputs/enc_real_he
```

方案一对应核心公式：

```math
Dec(f_\theta^{HE}(Enc(x))) \approx f_\theta(x)
```

其中：

- `Enc(x)`：用户用 CKKS 加密后的输入；
- `f_theta^HE`：工具端支持密文计算的模型；
- `Dec`：用户本地解密；
- `≈`：CKKS 是近似同态加密，实数计算存在少量误差。

---

## 5. 运行方案二：打乱式方案

```bash
python -m privacyasst_sim.cli --exp shuffle --d 30 --out outputs/shuffle_demo
```

增大伪造图像数量：

```bash
python -m privacyasst_sim.cli --exp shuffle --d 100 --out outputs/shuffle_d100
```

方案二输出重点：

- `phase_i_attribute_constraints_and_prompts.csv`：伪造图像属性约束与模拟 LLM prompt；
- `decrypted_forged_images/`：用户解密后得到的伪造图像；
- `phase_ii_shuffled_request_metadata_user_view.csv`：打乱后的请求元数据；
- `t_closeness_summary.json`：t-closeness 汇总结果；
- `submitted_images_grid_user_view.png`：提交给工具的 d+1 图像网格；
- `segmentation_overlay_grid_user_view.png`：工具返回的分割结果。

---

## 6. 与论文实验的对应关系

| 论文实验 | 本项目实现 |
|---|---|
| MNIST / Framingham 加密式实验 | 合成数据 / sklearn digits + SquareMLP + CKKS/TenSEAL 或 HE-MOCK |
| TenSEAL / CKKS 密文推理 | `crypto_ckks.py` + `encrypted_mlp.py` |
| Midjourney / Stable Diffusion 生成伪造图像 | 本地 PIL 伪人脸生成器 |
| BiSeNet 人脸分割 | 本地简单椭圆分割工具 |
| pyCANON 计算 t-closeness | 本项目自实现简化 EMD 与 t-closeness |

---

## 7. 重要说明

本项目是论文方法的教学仿真版，不是生产级隐私保护系统。

尤其注意：

1. `HE-MOCK` 模式不是加密，只是为了跑通流程。
2. `ToyStreamCipher` 和 `DiffieHellmanToy` 仅用于演示方案二的密钥交换与加密返回逻辑。
3. 本地伪图像生成器不能代表真实 Midjourney / Stable Diffusion 的生成质量。
4. 本地分割工具不能代表 BiSeNet 的真实分割精度。
5. 如果用于科研复现，应进一步接入真实数据集、真实 TenSEAL、真实生成模型和真实分割模型。

---

## 8. 建议后续升级方向

1. 将 `draw_pseudo_face()` 替换为 Stable Diffusion 或 Midjourney API。
2. 将 `segment_tool_simple()` 替换为 BiSeNet / SAM / MediaPipe。
3. 将合成数据替换为 MNIST、Framingham Heart Study。
4. 进一步统计不同 `d`、不同准标识符数量下的 t-closeness。
5. 加入伪造图像检测器，评估真实图像是否会被反推出。
6. 加入 LLM 与工具串谋情况下的攻击仿真。

### 真实 CKKS 运行时报 `ValueError: scale out of bounds` 的说明

如果运行 `--real_he` 时看到 `ValueError: scale out of bounds`，通常不是数据集或 Python 语法问题，而是 CKKS 参数中的 `global_scale` 与 `coeff_mod_bit_sizes` 不匹配。
密文网络包含 `Linear -> Square -> Linear`，平方激活会消耗一层乘法深度。若使用 `global_scale=2**40` 且模数链过短，第二个密文矩阵乘法前 scale 可能超出 TenSEAL/SEAL 允许范围。

本仓库已将默认参数调整为：

```python
poly_modulus_degree = 8192
coeff_mod_bit_sizes = (31, 26, 26, 26, 26, 26, 26, 31)
global_scale_power = 26
```

这是一组更适合本教学密文网络的参数。真实部署时仍应结合安全等级、乘法深度和精度需求重新选参。


## 使用真实公开数据集

本版本已经集成 `privacyasst_sim/real_datasets.py`，支持把默认的 synthetic / pseudo face 替换为论文中提到的公开数据集。

### 推荐目录结构

```text
PrivacyAsst-Simulation-CN/
├── data/
│   ├── mnist/
│   │   ├── train-images-idx3-ubyte.gz
│   │   ├── train-labels-idx1-ubyte.gz
│   │   ├── t10k-images-idx3-ubyte.gz
│   │   └── t10k-labels-idx1-ubyte.gz
│   ├── framingham/
│   │   └── framingham.csv
│   ├── celeba/
│   │   ├── list_attr_celeba.txt
│   │   └── img_align_celeba/
│   └── widerface/
│       └── WIDER_train/images/...
```

### 方案一：MNIST + CKKS/TenSEAL

```bash
python -m privacyasst_sim.cli --exp enc --enc_dataset mnist --mnist_root data/mnist --real_he --he_eval_samples 20 --hidden_dim 8 --epochs 20 --out outputs/enc_mnist_real_he
```

MNIST 展平后是 784 维，真实 CKKS 推理明显慢于 synthetic。建议先用较小的 `--he_eval_samples`、`--hidden_dim` 和 `--epochs`。

### 方案一：Framingham Heart Study + CKKS/TenSEAL

```bash
python -m privacyasst_sim.cli --exp enc --enc_dataset framingham --framingham_csv data/framingham/framingham.csv --real_he --he_eval_samples 50 --hidden_dim 8 --epochs 80 --out outputs/enc_framingham_real_he
```

程序默认识别 `TenYearCHD` / `tenYearCHD` 作为二分类标签，并按论文描述默认剔除部分高度不均衡字段。

### 方案二：用 CelebA 真实人脸作为用户私有图像

```bash
python -m privacyasst_sim.cli --exp shuffle --real_face_source celeba --celeba_root data/celeba --d 100 --out outputs/shuffle_celeba_d100
```

### 方案二：用 WIDER FACE 真实人脸作为用户私有图像

```bash
python -m privacyasst_sim.cli --exp shuffle --real_face_source wider --wider_root data/widerface --wider_split train --d 100 --out outputs/shuffle_wider_d100
```

### 数据属性说明

- CelebA 有 40 个二值属性，可直接粗略映射 `gender`、`age_group`、`hair_color` 等属性，但没有可靠的 `race`、`skin_color`、`eye_color` 标签。
- WIDER FACE 主要提供真实人脸图像和人脸框，不提供 `gender/race/skin_color` 等属性。因此本代码会把缺失属性记为 `unknown`。
- 如果要严格复现论文中关于 `race` 的 t-closeness，需要额外人脸属性分类器、人工标注或其他带 race/skin_color 标签的数据源。

### 重要说明

本仓库仍然是本地仿真实验框架：

1. 方案一可以使用真实 CKKS/TenSEAL 跑密文 MLP 推理。
2. 方案二可以使用 CelebA/WIDER FACE 的真实公开人脸作为“用户真实图像”。
3. 方案二的伪造图像仍由本地伪人脸生成器生成；如需更贴近论文，可将 `draw_pseudo_face()` 替换为 Stable Diffusion / Midjourney 生成接口。
4. 方案二的分割工具仍为轻量模拟分割器；如需更贴近论文，可将 `run_segmentation_on_paths()` 替换为 BiSeNet。
