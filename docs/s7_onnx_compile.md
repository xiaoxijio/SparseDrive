# S7 单 ONNX（不固定外参）优化与 LQ560ProV200 ORTM 编译

本文按 3090 服务器上的实际执行结果编写。目标：**一个 ONNX、一个 ORTM**，不再使用 front/occ 两段式，也不保留 S8 的 single 实验分支。

- 模型：`/home/fjm/tong/SparseDrive/ckpt/s7.pth`
- 配置：`projects/configs/ep1/s7_det_occ_decoder4_fpn3_indexpool.py`
- 导出：`tools/export_ep1_npu.py --model s7`（单 ONNX）
- 编译：LQ560ProV200，Ortitek NPU Toolchain 2.1.6
- 产物：`onnx/s7/s7.onnx`、`models/s7.ortm`

> 结论：S8 相对 S7 只改了检测 FFN（1024→512），在 202M cycles 里只值约 0.35M（0.17%），不是瓶颈。本次直接在 S7 的单 ONNX 上优化检测采样和关键点投影，**整图从 220.3852 ms 降到 195.0200 ms（-11.5%）**。OCC 索引池化本身不变。这是 SDK 单核模拟估计，不是实体板实测。

---

## 1. 为什么是单 ONNX

S7 的 OCC 分支是 indexpool：检测/深度网络输出 `occ_depth_context`，OCC 的 BEV 特征由主机根据当前帧 `occ_img2ego` 生成 `coors_depth_* / coors_img_* / coors_bev`，再在同一个图内查表、加权、求和，最后接 OCC encoder/head。

所以单 ONNX 的输入除了图像、检测投影和历史缓存外，还包括每帧的 coors 索引。这就是《LQ560V200 NPU工具使用指南》里的**不固定外参**形式：图内不固化标定，换标定只需要主机重新生成索引，不需要重新编译。

旧的 `s7_front.ortm` + `s7_occ.ortm` 两段式已经移除；S8 的 `s8_single` 和旧的 `s7_single` 命名也一并清理。现在 S7 就是这一个 ONNX。

---

## 2. 优化前的 profile

旧 S7 单 ONNX：202,754,578 cycles / 220.3852 ms。

主要开销：

| kernel | cycles | 占比 | 对应图节点 |
|---|---:|---:|---|
| Concat | 29.87M | 14.8% | 4× `/det_head/layers.*/Concat_5/8`，`[6,3,256,450,13]` |
| Div | 23.60M | 11.7% | 4× `/det_head/layers.*/Div`，关键点透视除法 |
| Multiply | 22.32M | 11.0% | 采样权重加权、OCC 桶加权 |
| Transpose | 18.10M | 8.9% | 采样布局和 OCC 布局 |
| Gather | 13.99M | 6.9% | OCC 桶索引 |
| Conv | 70.29M | 34.7% | backbone/FPN/OCC encoder |
| 其他 | — | — | tensorcopy、select、add、GEMM 等 |

FFN 的 GEMM 只有约 1.7M cycles，不是瓶颈；本次只改检测采样和关键点投影。

---

## 3. 本次两项优化

### 3.1 去掉 level Concat，改成逐 level 加权求和

旧导出：

```text
3 × [6,1,256,450,13] --Concat--> [6,3,256,450,13]
  -> [144,32,5850] 加权乘法 -> sum cameras -> sum levels
```

4 个检测 block 各有一个约 6.94M cycles 的 Concat，合计 27.8M。

新导出在 `tools/export_ep1_npu.py` 的 S7 分支里：

- `optimized_boundary_sampling`：每个 level 单独 GridSample，返回 `[cams, C, q, points]` 布局的 list，不堆 level、不转置大特征；
- `optimized_rank_six_fusion`：每个 level 单独乘权重、对 camera 求和，再把 3 个 level 结果相加；只有小的 weights 张量和最终 `[256,5850]` 结果需要转置。

这样大 Concat 消失，也避免了对 27MB 特征做逐 level 转置。

### 3.2 关键点投影：折掉 image_wh 和 `*2`，大除法减半

旧代码：

```python
points_2d = (projection_mat @ pts)[..., :2] / clamp(z, 1e-5)
points_2d = points_2d / image_wh
grid = points_2d * 2 - 1
```

新代码：

```python
# projection rows 0/1 pre-scaled by 2/width, 2/height
scale = [2.0 / image_wh, ones(..., 2)]        # [b, cams, 4]
matrix = projection_mat * scale[..., :, None]  # tiny 4x4 multiply
points = (matrix @ pts)[..., :2]
inverse = torch.div(torch.ones_like(z), clamp(z, 1e-5))
points = points * inverse                       # 2*x_norm, 2*y_norm
grid = points - 1                               # no separate *2 Mul
```

要点：

1. `2/image_wh` 折进 4×4 投影矩阵，省掉逐帧 `points_2d / image_wh`；
2. `grid = points - 1`，省掉原来的 `*2` 乘法；
3. 透视除法从“两个通道 `xy/z`”变成“一个通道 `1/z` + 一个 Mul”；
4. **必须用 `torch.div(torch.ones_like(z), z)`**。Python 的 `1.0 / z` 会被 PyTorch 导出成 ONNX `Reciprocal`，而 OMG 2.1.6 不支持 `Reciprocal`，`01_check` 会直接报 4 个未支持节点。用 tensor 作分子才会导出成受支持的 `Div`。

训练模型、损失、checkpoint 都没有改；这些改动只发生在导出适配器里。

---

## 4. 导出的代码

### 4.1 `tools/export_ep1_npu.py`

S7 是唯一导出分支，`--model s7` 保留为兼容参数：

- 构建 S7 模型、读取 `occ_img2ego`、用 `pack_indices` 生成 4 帧校准索引；
- `Single`、`OnnxIndexedOcc`、`optimized_boundary_sampling`、`optimized_rank_six_fusion`、`export_module`、`write_frame` 都在这一个文件里；
- 输出 `s7.onnx`、`calibration/`、`host_geometry.npz`、`buckets.json`、`validation.txt`。

S7 相关函数：

- `project_points_export`：2/image_wh 缩放、`Div(ones,z)` + Mul；
- `optimized_boundary_sampling`：逐 level GridSample；
- `optimized_rank_six_fusion`：逐 level 加权、sum camera、sum level；
- `export_module` / `write_frame`：导出、简化、校验和校准文件写出。

### 4.2 `tools/prepare_runtime_inputs.py`

合并了原来的 `export_ep_geometry.py` 和 `s7_runtime_indices.py`，提供两个子命令：

```bash
# 从验证集 pipeline 导出每帧几何（原来的 export_ep_geometry.py）
python tools/prepare_runtime_inputs.py geometry --config <cfg> --output val/geometry

# 从 occ_img2ego 生成 S7 coors 索引（原来的 s7_runtime_indices.py）
python tools/prepare_runtime_inputs.py s7-indices \
  --geometry onnx/s7/host_geometry.npz --buckets onnx/s7/buckets.json \
  --occ-img2ego frame_occ_img2ego.npy --output frame_indices --format ortm
```

`s7-indices` 的 `--format ortm` 写 FP32，`--format onnx` 写 INT32。`geometry` 分支的重量级数据集导入是延迟到子命令内部的，`s7-indices` 只依赖 NumPy。

### 4.3 `Compilation/app/sparse/prepare_lq560.py`

S7 单图只做通用编译改写：高维广播下降、数值比较掩码、几何张量 FP16 选择，然后做四帧 ORT 对比。S6 的 `move_sampling_mask` 和 `avoid_qat_pattern` 已随 S6 适配删除，不再出现在 S7 流程里。改写函数放在 `graph_rewrites.py`（由 `s6_graph.py` 重命名）。

---

## 5. 导出

```bash
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_ep1_npu.py --model s7 --output onnx/s7 --frames 4
```

实际输出：

```text
onnx/s7/
├── s7.onnx                # 140,181,859 字节
├── calibration/
│   ├── 0000/ ... 0003/    # 4 帧，每帧 25 个输入
│   └── dataset.txt        # 每行一帧，按 ONNX 输入顺序
├── host_geometry.npz      # 运行时生成索引所需几何
├── buckets.json           # 桶容量
├── validation.txt
└── export.log
```

本次 `validation.txt`：

```text
Checkpoint: ckpt/s7.pth
frame=0 history=False max_occ_logit_error=0.00012207031 category_changes=0
frame=1 history=True max_occ_logit_error=0.00011444092 category_changes=0
frame=2 history=True max_occ_logit_error=9.9182129e-05 category_changes=1
frame=3 history=True max_occ_logit_error=0.00010490417 category_changes=0
validation_passed=True
```

第 2 帧有 1 个 OCC 体素类别变化，是 near-tie；脚本已验证该位置的 top-2 logit 差在误差范围内，不是普通类别翻转。4 帧检测输出、缓存和 OCC logits 均通过 `rtol=atol=3e-3`。

### 5.1 ONNX 接口

`onnx/s7/s7.onnx` 有 **25 个输入、7 个输出**。

输入：

| # | 名称 | 形状 | ONNX 类型 | 说明 |
|---|---|---|---|---|
| 1 | `img` | `1×6×3×256×704` | FP32 | 已完成项目归一化的六路图像 |
| 2 | `projection_mat` | `1×6×4×4` | FP32 | 检测用 lidar→image，**传原始矩阵**（2/image_wh 在图内完成） |
| 3 | `history_feature` | `1×300×256` | FP32 | 上一帧缓存 |
| 4 | `history_anchor` | `1×300×11` | FP32 | 上一帧 anchor |
| 5 | `history_confidence` | `1×300` | FP32 | 上一帧置信度 |
| 6 | `history_transform` | `1×4×4` | FP32 | 上一帧 lidar→当前帧 lidar 的运动补偿 |
| 7 | `time_interval` | `1` | FP32 | 秒 |
| 8 | `history_valid` | `1` | FP32 | 首帧/切场景/无效间隔为 0，正常为 1 |
| 9–24 | `coors_depth_*` / `coors_img_*` | 见下表 | INT32 | 各桶深度索引 / 图像像素索引 |
| 25 | `coors_bev` | `16384` | INT32 | BEV 网格的桶编号反查表，空格/未占用为 0 |

默认 `buckets.json`：

```json
[[8, 3600], [16, 3000], [32, 800], [64, 320], [128, 112], [256, 40], [512, 8], [1024, 2]]
```

对应输入名和偏移：

| 桶 | width×rows | 槽数 | 输入名后缀（offset） |
|---|---|---|---|
| 1 | 8×3600 | 28800 | `coors_depth_1` / `coors_img_1` |
| 2 | 16×3000 | 48000 | `coors_depth_3601` / `coors_img_3601` |
| 3 | 32×800 | 25600 | `coors_depth_6601` / `coors_img_6601` |
| 4 | 64×320 | 20480 | `coors_depth_7401` / `coors_img_7401` |
| 5 | 128×112 | 14336 | `coors_depth_7721` / `coors_img_7721` |
| 6 | 256×40 | 10240 | `coors_depth_7833` / `coors_img_7833` |
| 7 | 512×8 | 4096 | `coors_depth_7873` / `coors_img_7873` |
| 8 | 1024×2 | 2048 | `coors_depth_7881` / `coors_img_7881` |

偏移量由前面桶的行数累加（从 1 开始）。改 `--buckets` 后名字和形状都会变，务必以当前 `s7.onnx` 输入列表和 `buckets.json` 为准。

输出：

| 名称 | 形状 | 说明 |
|---|---|---|
| `det_logits` | `1×450×10` | 检测分类 logits |
| `det_boxes` | `1×450×11` | 检测框 |
| `det_quality` | `1×450×2` | 质量 |
| `occ_logits` | `1×128×128×16×18` | OCC logits，最后一维 argmax 得类别 |
| `next_history_feature` | `1×300×256` | 下一帧缓存 |
| `next_history_anchor` | `1×300×11` | 下一帧 anchor |
| `next_history_confidence` | `1×300` | 下一帧置信度 |

### 5.2 可选：OCC label 输出（方案 A）

如果只需要 OCC 类别标签，可使用：

```bash
PYTHONPATH=. python tools/export_ep1_npu.py --model s7   --config projects/configs/ep3/d1.py --checkpoint ckpt/d1.pth   --output onnx/d1_label --occ-output label --frames 4
```

此时 OCC head 使用两个 1×1 Conv（保持 channel-first），并在图内执行 ArgMax；不再有 128 通道的 head transpose。输出变为：

```text
occ_label  [1,16,128,128]  INT32
```

而不是 `occ_logits [1,128,128,16,18]`。主机不需要再做 argmax，但不能再拿到 18 类 logits；需要 logits 时保持默认 `--occ-output logits`。

---

## 6. 编译

```bash
cd /home/fjm/tong/Compilation/app/sparse
export EP1_VARIANT=s7
export EP1_CALIBRATION_DIR=/home/fjm/tong/SparseDrive/onnx/s7/calibration

bash 00_init.sh /home/fjm/tong/SparseDrive/onnx/s7/s7.onnx
bash 02_preprocess.sh
bash 03_omg.sh
```

说明：

- `EP1_VARIANT` / `EP1_CALIBRATION_DIR` / `EP1_RUN_DIR` 分别是模型名、校准输入目录和当前编译批次目录。
- `00_init.sh` 通过输入中的 `coors_bev` 识别单 ONNX，生成 25 个 `Binary/FP32` 输入定义。
- 本流程不需要 `01_check.sh`；`02_preprocess.sh` 内含改写后的 SDK 算子检查。
- `00_init.sh` 生成的 `input_cfg.yml` 指向 `dataset.txt`，而 `dataset.txt` 里是导出时写下的绝对 `.bin` 路径。**不要移动 `onnx/s7` 目录**；如果移动了，必须同步修正 `dataset.txt` 里的绝对路径。

本次结果：

| 阶段 | 算子检查 | ORTM |
|---|---|---|
| s7 | 1443 个，全部 NPU Supported | `models/s7.ortm` |

`02_preprocess.sh` 的改写校验：

```text
S7 compiler rewrites: numeric masks=8, FP16 geometry tensors=202
frame=0000 max_output_error=7.9154968e-05
frame=0001 max_output_error=4.6789646e-05
frame=0002 max_output_error=8.9645386e-05
frame=0003 max_output_error=7.3075294e-05
```

实际 ORTM：

```text
results/s7/20261208T083822Z_42tsFq/s7.ortm
81,877,174 字节
SHA256 b69ca9fd2747411113f83256b3f5116e6f43253555a108bbc1b03875cbf413d1
```

快捷链接：

```text
models/s7.ortm -> ../results/s7/20261208T083822Z_42tsFq/s7.ortm
```

---

## 7. 性能对比

```bash
cd /home/fjm/tong/Compilation/app/sparse
bash 04_build.sh
bash 05_inference.sh models/s7.ortm
```

| 模型 | 旧 cycles | 新 cycles | 旧时延 | 新时延 | 变化 |
|---|---:|---:|---:|---:|---:|
| S7 单 ONNX | 202,754,578 | 179,418,516 | 220.3852 ms | **195.0200 ms** | **-11.5%** |

本次性能报告：

```text
results/s7/20261208T084605Z_perf_4_2ei8d6/summary.txt
```

新整图 profile 的主要变化：

- Concat 组 29.87M → 2.10M；
- 关键点 Div 组 23.60M → 约 0.4M；
- Multiply 组 22.32M → 32.98M（逐 level 乘法/Expand 有增加）；
- Transpose 组 18.10M → 18.88M（逐 level 权重和结果转置抵消了一部分收益）；
- 最终整图仍从 202.75M 降到 179.42M cycles。

下一步如果还要压：

1. Transpose 18.88M：继续合并逐 level 的权重/结果转置；
2. Multiply 32.98M：尝试把采样权重乘加和 ReduceSum 融合，减少中间张量；
3. Conv 约 85M：剩余最大项，属于 backbone/FPN/OCC encoder 的结构或分辨率问题，需要重新训练/精度评估。

---

## 8. 板端运行时：每帧生成索引

单 ONNX 的外参不固定：每帧由主机根据当前 `occ_img2ego` 生成 coors。

```bash
cd /home/fjm/tong/SparseDrive
python tools/prepare_runtime_inputs.py s7-indices \
  --geometry onnx/s7/host_geometry.npz \
  --buckets onnx/s7/buckets.json \
  --occ-img2ego /path/to/frame_occ_img2ego.npy \
  --output /path/to/frame_indices \
  --format ortm
```

注意：

- `occ_img2ego` 形状 `[1,6,4,4]`，方向是 image→ego（与训练数据接口一致）。数据集单样本给的是 `[6,4,4]`，保存时要补 batch 维。
- `--format ortm` 写 FP32 二进制，数值是精确可表示的整数；`--format onnx` 写 INT32，给 ONNX Runtime 或 OMG 校准用。
- 输入顺序必须与 ONNX `graph.input`/`input_cfg.yml` 一致：`img, projection_mat, history_*, coors_depth_1, coors_img_1, ..., coors_bev`。
- 输出 `next_history_feature/anchor/confidence` 作为下一帧的 `history_*`。首帧、切场景、`dt<=0`、`dt>2` 或时间非有限时，`history_valid=0` 并按训练接口准备零历史/单位变换。
- `occ_logits` 形状 `[1,128,128,16,18]`，最后一维 argmax 得 OCC 类别图。

---

## 9. 本次清理

已删除：

- S6/FastBEV 代码、配置、Q3/Q4 配置、测试和文档；S6 的 ONNX/ORTM/val 产物；
- S1 固定标定 NPU 导出适配及其文档/验证脚本；
- 两段式 `s7_front` / `s7_occ` 的导出代码、ORTM、结果目录和 symlink；
- 旧 `s7_single` / `s8_single` 的 ONNX、ORTM、结果目录、文档和脚本；
- 合并/删除的独立小文件：`tools/export_s7_npu.py`、`tools/s7_occ_pool.py`、`tools/export_s7_single.py`、`tools/export_s7.py`、`tools/s7_export_common.py`、`tools/s6_sampling_layout.py`、`tools/s7_runtime_indices.py`、`tools/export_ep_geometry.py`。

保留：

- `tools/export_ep1_npu.py`（S7 单 ONNX 导出）
- `tools/prepare_runtime_inputs.py`（`geometry` 和 `s7-indices` 两个子命令）
- `Compilation/app/sparse/prepare_lq560.py`（S7 通用改写和四帧 ORT 对比）
- `Compilation/app/sparse/graph_rewrites.py`（原 `s6_graph.py`，只保留 S7 需要的通用改写）

---

## 10. 注意事项

1. 4 帧校准只用于打通编译流程，**INT8 量化精度尚未验收**；正式交付需要代表性校准集和完整验证集评估 mAP/NDS/mIoU，并用实体板验证。
2. SDK 模拟器的 FPS/ms 是单核模型估计，不包含主机索引生成、输入准备、传输和后处理，不是实体板端到端时延。
3. OMG 2.1.6 不支持 `Reciprocal`；导出关键点除法时必须用 `torch.div(torch.ones_like(z), z)`。
4. `projection_mat` 仍传原始 lidar→image 矩阵；`2/image_wh` 的缩放已经在图内完成。
5. 图像尺寸固定为 704×256；换分辨率需要重新导出、重新编译。
6. 换车型/标定范围导致桶容量不够时，`python tools/prepare_runtime_inputs.py s7-indices ...` 会显式报错（`S7 index capacity exceeded`），需要调整 `--buckets` 后重新导出和编译。
7. 换 checkpoint 只需重跑第 5 节导出；训练代码和权重结构未变。

---

## 11. 一键复现

```bash
# 导出
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_ep1_npu.py --model s7 --output onnx/s7 --frames 4
cat onnx/s7/validation.txt

# 编译
cd /home/fjm/tong/Compilation/app/sparse
export EP1_VARIANT=s7
export EP1_CALIBRATION_DIR=/home/fjm/tong/SparseDrive/onnx/s7/calibration
bash 00_init.sh /home/fjm/tong/SparseDrive/onnx/s7/s7.onnx
bash 02_preprocess.sh
bash 03_omg.sh

# 测速
bash 04_build.sh
bash 05_inference.sh models/s7.ortm

# 每帧运行时索引
cd /home/fjm/tong/SparseDrive
python tools/prepare_runtime_inputs.py s7-indices \
  --geometry onnx/s7/host_geometry.npz \
  --buckets onnx/s7/buckets.json \
  --occ-img2ego /path/to/frame_occ_img2ego.npy \
  --output /path/to/frame_indices \
  --format ortm
```
