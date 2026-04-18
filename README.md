# HW4 Diffusion / VAE / GAN / Flow（AFHQ）

本项目基于 PyTorch，在 AFHQ 数据集上训练并比较四类生成模型：

- Diffusion（DDPM，支持 CFG）
- VAE
- GAN
- Flow（RealNVP）

最终通过统一的 FID 评测流程比较生成质量。

---

## 1. 项目结构

```text
hw4-diffusion/
├─ README.md
├─ requirements.txt
├─ code/
│  ├─ train.py / sampling.py               # Diffusion 训练与采样
│  ├─ train_vae.py / sampling_vae.py       # VAE 训练与采样
│  ├─ train_gan.py / sampling_gan.py       # GAN 训练与采样
│  ├─ train_flow.py / sampling_flow.py     # Flow 训练与采样
│  ├─ diffusion.py / scheduler.py / module.py
│  ├─ vae.py / gan.py / flow.py
│  ├─ dataset.py                            # AFHQ 数据加载 + eval 集构建
│  └─ fid/measure_fid.py                    # FID 计算入口
├─ data/
│  └─ afhq/
└─ results/
```

---

## 2. 环境安装

建议 Python 3.9+。

```bash
pip install -r requirements.txt
```

`requirements.txt` 主要依赖：`torch`、`torchvision`、`pytorch-lightning`、`numpy`、`matplotlib`、`Pillow` 等。

---

## 3. 数据集说明

- 默认数据根目录：`./data/afhq`
- 训练脚本会从 `train/` 读取训练图像，验证集来自 `val/`
- 标签从 `1` 开始，`0` 预留给 CFG 的空条件（null class）

> 注意：`code/dataset.py` 中自动下载流程使用了 `wget/unzip`，在 Windows PowerShell 下可能不可用。若你当前已具备 `data/afhq` 目录，可直接训练；否则建议手动下载并解压到 `data/`。

---

## 4. 训练

以下命令均在项目根目录执行。

### 4.1 Diffusion（无条件）

```bash
python code/train.py --gpu 0
```

### 4.2 Diffusion（CFG 条件训练）

```bash
python code/train.py --gpu 0 --use_cfg --cfg_dropout 0.1
```

### 4.3 VAE

```bash
python code/train_vae.py --gpu 0
```

### 4.4 GAN

```bash
python code/train_gan.py --gpu 0
```

### 4.5 Flow

```bash
python code/train_flow.py --gpu 0
```

训练输出会保存在 `results/`，每次运行自动创建时间戳目录，通常包含：

- `config.json`
- `loss.png`
- `step=xxx-x.png`
- `last.ckpt`

---

## 5. 采样

每个采样脚本默认生成 500 张图像。

### 5.1 Diffusion（无条件）

```bash
python code/sampling.py --gpu 0 --ckpt_path results/diffusion-.../last.ckpt --save_dir samples_diffusion
```

### 5.2 Diffusion（CFG）

```bash
python code/sampling.py --gpu 0 --ckpt_path results/cfg_diffusion-.../last.ckpt --save_dir samples_cfg --use_cfg --cfg_scale 7.5
```

### 5.3 VAE

```bash
python code/sampling_vae.py --gpu 0 --ckpt_path results/vae-.../last.ckpt --save_dir samples_vae
```

### 5.4 GAN

```bash
python code/sampling_gan.py --gpu 0 --ckpt_path results/gan-.../last.ckpt --save_dir samples_gan
```

### 5.5 Flow

```bash
python code/sampling_flow.py --gpu 0 --ckpt_path results/flow-.../last.ckpt --save_dir samples_flow
```

---

## 6. FID 评测

### 6.1 构建参考集（仅需一次）

```bash
python code/dataset.py
```

执行后会把验证集缩放后写入：`data/afhq/eval`。

### 6.2 计算 FID

```bash
python code/fid/measure_fid.py data/afhq/eval <generated_dir>
```

示例：

```bash
python code/fid/measure_fid.py data/afhq/eval samples_gan
```

请分别评测 Diffusion / VAE / GAN / Flow 四种模型，并做横向比较。

---

## 7. 常用脚本对照

- Diffusion 训练：`code/train.py`
- Diffusion 采样：`code/sampling.py`
- VAE 训练/采样：`code/train_vae.py` / `code/sampling_vae.py`
- GAN 训练/采样：`code/train_gan.py` / `code/sampling_gan.py`
- Flow 训练/采样：`code/train_flow.py` / `code/sampling_flow.py`
- FID 计算：`code/fid/measure_fid.py`

---

## 8. 建议汇报内容

1. 四类模型关键实现点（网络结构、损失函数、训练策略）
2. 主要训练超参数
3. 各模型采样结果可视化
4. 四类模型 FID 对比与简要分析

可进一步讨论：

- 为什么 DDPM 常用噪声预测目标
- CFG 中 `guidance_scale` 对多样性与清晰度的影响
- VAE / GAN / Flow / Diffusion 在稳定性、速度、质量上的权衡
