# S7 单 ONNX（默认方案 A + 算子优化）与 LQ560ProV200 编译

本文描述当前默认流程：**一个 ONNX、一个 ORTM**，OCC head 使用方案 A 的 `occ_label` 输出，并启用紧密 OCC 桶、attention 算术 mask 和此前的检测采样优化。

> 当前默认不是旧的 `occ_logits [1,128,128,16,18]` 接口。旧 logits 导出仍可用 `--occ-output logits` 复现，但新模型默认输出 `occ_label [1,16,128,128] INT32`。

---

## 1. 当前默认接口

```text
OCC head:
  final_conv
  Conv 1x1
  Softplus
  Conv 1x1
  Reshape [B,18,16,Y,X]  (内部顺序)
  ArgMax(axis=channel)
  Cast INT32
  occ_label [B,16,Y,X]

检测头:
  det_logits / det_boxes / det_quality
历史输出:
  next_history_feature / next_history_anchor / next_history_confidence
```

默认输出：

| 输出 | 形状 | 类型 | 说明 |
|---|---|---|---|
| `det_logits` | `[1,Q,10]` | FP32 | Q 由模型决定 |
| `det_boxes` | `[1,Q,11]` | FP32 | |
| `det_quality` | `[1,Q,2]` | FP32 | |
| `occ_label` | `[1,16,128,128]` | INT32 | 轴顺序 `[B,Dz,Y,X]`，图内已 argmax |
| `next_history_feature` | `[1,H,256]` | FP32 | H 由模型决定 |
| `next_history_anchor` | `[1,H,11]` | FP32 | |
| `next_history_confidence` | `[1,H]` | FP32 | |

主机侧：

- 默认不再对 OCC 做 argmax；
- 如果下游需要原来的 `[B,X,Y,Dz,C]` logits，使用 `--occ-output logits`；
- `occ_label` 的轴是 `[B,Dz,Y,X]`，不是 `[B,X,Y,Dz]`；需要旧轴顺序时在主机做 `permute(0,3,2,1)`。

---

## 2. 导出

### 2.1 默认命令

```bash
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_ep1_npu.py --model s7 \
  --config projects/configs/ep3/d1.py \
  --checkpoint ckpt/d1.pth \
  --output onnx/d1 \
  --frames 4
```

不传 `--occ-output` 时默认是 `label`；不传 `--buckets` 时使用默认紧密桶：

```json
[[8, 2550], [16, 2820], [32, 700], [64, 240],
 [128, 90], [256, 24], [512, 2]]
```

需要旧 logits 接口时：

```bash
--occ-output logits
```

需要覆盖桶容量时：

```bash
--buckets /path/to/buckets.json
```

每个桶必须满足：

- `width > 0`、`rows > 0`；
- `width * rows <= 65535`；
- 4 帧标定索引不能超出容量，否则导出时直接报错。

### 2.2 输出目录

以 d1 为例：

```text
onnx/d1/
├── d1.onnx
├── calibration/
│   ├── 0000/ ... 0003/
│   └── dataset.txt
├── host_geometry.npz
├── buckets.json
└── validation.txt
```

`dataset.txt` 中保存的是绝对 `.bin` 路径；移动 `onnx/<model>` 后必须同步修正路径。

---

## 3. ONNX 输入

默认 23 个输入：

```text
8 个基础输入
+ 7 对 coors_depth_* / coors_img_*
+ 1 个 coors_bev
= 23
```

基础输入：

| 名称 | 形状 | 说明 |
|---|---|---|
| `img` | `1×6×3×256×704` | 项目归一化后的六路图像 |
| `projection_mat` | `1×6×4×4` | 检测用 lidar→image，原始矩阵 |
| `history_feature` | `1×H×256` | 上一帧缓存；H 由模型决定 |
| `history_anchor` | `1×H×11` | 上一帧 anchor |
| `history_confidence` | `1×H` | 上一帧置信度 |
| `history_transform` | `1×4×4` | 上一帧 lidar→当前 lidar |
| `time_interval` | `1` | 秒 |
| `history_valid` | `1` | 首帧/切场景/无效间隔为 0 |

默认桶：

| width | rows | 槽位数 | 输入后缀 |
|---:|---:|---:|---|
| 8 | 2550 | 20400 | `1` |
| 16 | 2820 | 45120 | `2551` |
| 32 | 700 | 22400 | `5371` |
| 64 | 240 | 15360 | `6071` |
| 128 | 90 | 11520 | `6311` |
| 256 | 24 | 6144 | `6401` |
| 512 | 2 | 1024 | `6425` |

每个桶对应：

```text
coors_depth_<offset>  [rows*width] INT32
coors_img_<offset>    [rows*width] INT32
```

最后：

```text
coors_bev [16384] INT32
```

相比旧的 8 桶/25 输入接口，总槽位从 **153,600 降到 121,968（-20.6%）**。新模型和旧索引文件不兼容，必须使用每个输出目录里的 `buckets.json` 重新生成索引。

---

## 4. 方案 A 和算子优化

### 4.1 OCC head：去掉 128 通道 transpose

旧 head：

```text
final_conv [B,C,Y,X]
  -> permute(0,3,2,1) [B,X,Y,C]   # 4.45M cycles 的大 transpose
  -> Linear -> Softplus -> Linear
  -> [B,X,Y,Dz,C] logits
```

新 head：

```text
final_conv [B,C,Y,X]
  -> Conv 1x1 -> Softplus -> Conv 1x1
  -> reshape [B,Dz,C,Y,X]
  -> ArgMax(channel)
  -> occ_label [B,Dz,Y,X] INT32
```

1×1 Conv 的权重从原 `Linear` 精确转换，不改变训练权重；只改变导出布局。d1 中 head transpose 从约 5.2M cycles 降到 0。

### 4.2 紧密桶：减少 Gather padding

原桶总槽位 153,600；默认紧密桶 121,968。d1 中 Gather 从约 `11.73M` 降到 `10.90M` cycles。更多/更窄的桶可以继续减少 padding，但会增加输入数量和主机索引生成开销。

### 4.3 attention：Where 改为算术 mask

`single_temporal_attention` 中：

```python
k = hk * valid + q * (1 - valid)
v = hv * valid + q * (1 - valid)
scores = scores * keep + (keep - 1) * 1e4
```

避免 NPU 的 Select 路径。d1 中 Select 从约 `2.51M` 降到 `0.09M`，但 Multiply 有增加；总体仍净收益。

### 4.4 之前的采样优化仍保留

- 逐 level GridSample，去掉大的 level Concat；
- 投影矩阵行缩放 `2/image_wh`，省掉逐帧除法；
- `grid = points - 1`，省掉一次乘 2；
- `torch.div(torch.ones_like(z), z)` 避免 OMG 不支持的 `Reciprocal`。

### 4.5 还没完成的项

- bucket 内 `MatMul` 融合尝试过，OMG 编译超过 9 分钟并出现 signature 错误，已回滚；
- 剩余 transpose 约 8.1M，主要是检测 FFN/attention 的 layout，需要改 channel-first FFN；
- Multiply 约 23M、tensorcopy 约 3M 还没有安全优化。

---

## 5. 编译

```bash
cd /home/fjm/tong/Compilation/app/sparse
export EP1_VARIANT=d1
export EP1_CALIBRATION_DIR=/home/fjm/tong/SparseDrive/onnx/d1/calibration

bash 00_init.sh /home/fjm/tong/SparseDrive/onnx/d1/d1.onnx
bash 01_check.sh          # 可选：检查原始导出图
bash 02_preprocess.sh
bash 03_omg.sh
```

说明：

- `EP1_VARIANT` 是模型名；
- `EP1_RUN_DIR` 由 `00_init.sh` 创建；
- `00_init.sh` 根据 ONNX 真实输入生成 `input_cfg.yml`，并用 `coors_bev` + `occ_label/occ_logits` 校验接口；
- `02_preprocess.sh` 做高维广播、数值比较掩码、几何 FP16 选择，并做四帧 ORT 对比；
- `03_omg.sh` 在独立目录编译，中间文件固定为 `model.ortm`，成功后更新 `models/<EP1_VARIANT>.ortm`。

测速：

```bash
bash 04_build.sh
bash 05_inference.sh models/d1.ortm
```

---

## 6. 当前结果

所有新结果均为默认 label + 紧密桶 + attention 算术 mask：

| 模型 | 改动 | cycles | 时延 | FPS | 备注 |
|---|---|---:|---:|---:|---|
| S7 label | 450/300, 13 pts, 3 FPN, 4 decoder | 171,676,035 | 186.6044 ms | 5.35893 | 新默认 S7 |
| d1 label | 300/150 | 127,581,355 | **138.6753 ms** | **7.21109** | mAP 36 |
| d7 label | 300/150 + 9 pts + 3 decoder | 92,396,949 | 100.4315 ms | 9.95704 | 精度待验证 |
| d8 label | 250/100 + 9 pts + 3 decoder | 84,897,583 | **92.2800 ms** | **10.83659** | 精度待验证 |
| d2 label | 9 pts | 142,672,266 | 155.0784 ms | 6.44835 | mAP 35 |
| d3 label | 3 decoder | 139,261,831 | 151.3716 ms | 6.60626 | mAP 34 |
| d4 label | 2 FPN levels | 145,493,632 | 158.1453 ms | 6.32330 | mAP 22.8，不可接受 |
| d5 label | backbone lite | 169,469,075 | 184.2055 ms | 5.42872 | 精度待确认 |
| d6 label | d1+d2+d3+d4 | 82,928,798 | **90.1400 ms** | 11.09385 | 含 d4 FPN2，精度不可接受 |

参考：旧 S7 logits 单图是 `195.0200 ms / 179,418,516 cycles / 5.12768 FPS`。

当前判断：

- **d1 是已验证精度的最佳折中**；d7/d8 速度更快，但精度还要全量验证；
- d2 少 1 点 mAP，d3 少 2 点；
- d4 的 FPN2 把 mAP 拉到 22.8，不能接受；
- d6 速度最快，但包含 d4 的结构，精度不可用；
- d5 只比 S7 快约 2.4 ms，精度尚未确认；
- d8 的 92.28 ms 已经接近 d6 的 90.14 ms，但保留了 3 层 FPN，精度预期明显好于 d6。

导出四帧 label 变化：

```text
S7: 0 / 0 / 1 / 0（near-tie）
d1: 0 / 0 / 0 / 0
d2: 1 / 0 / 2 / 2（near-tie，已通过）
d3: 0 / 0 / 0 / 0
d4: 0 / 0 / 0 / 0
d5: 0 / 0 / 0 / 0
d6: 0 / 0 / 0 / 0
d7: 0 / 0 / 0 / 0
d8: 0 / 0 / 0 / 0
```

这些只是导出数值检查，不是全量 mAP/NDS/mIoU。

---

## 7. 板端每帧索引

```bash
cd /home/fjm/tong/SparseDrive
python tools/prepare_runtime_inputs.py s7-indices \
  --geometry onnx/d1/host_geometry.npz \
  --buckets onnx/d1/buckets.json \
  --occ-img2ego /path/to/frame_occ_img2ego.npy \
  --output /path/to/frame_indices \
  --format ortm
```

- `--format ortm` 写 FP32；`--format onnx` 写 INT32；
- 索引文件的后缀和数量由当前 `buckets.json` 决定；
- 默认 label 模型是 23 个输入，不是旧的 25 个输入；
- `occ_label` 轴为 `[B,Dz,Y,X]`；需要旧 logits 轴 `[B,X,Y,Dz,C]` 时必须显式导出 logits 接口。

---

## 8. 注意事项

1. 四帧校准只用于打通编译和数值对比，**不代表全量 INT8 精度**；
2. SDK 模拟器时延不包含主机索引生成、输入准备、传输和后处理，不是实体板端到端时延；
3. d4/d6 的精度结论来自实测 mAP，结构上 FPN2 不可接受；
4. d1 的 ONNX/ORTM 使用 `ckpt/d1.pth`（meta iter 2343）；如果最终 d1 使用 iter 3515 权重，需要重新导出；
5. d2/d3/d4/d5/d6/d7/d8 的 checkpoint 均为 iter 3515；
6. 旧的 `onnx/s7/s7.onnx` 和旧 logits ORTM 仍保留为历史产物；新的默认链接指向 label 版本。

---

## 9. 一键复现

```bash
# 导出 d1
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_ep1_npu.py --model s7 \
  --config projects/configs/ep3/d1.py --checkpoint ckpt/d1.pth \
  --output onnx/d1 --frames 4

# 编译
cd /home/fjm/tong/Compilation/app/sparse
export EP1_VARIANT=d1
export EP1_CALIBRATION_DIR=/home/fjm/tong/SparseDrive/onnx/d1/calibration
bash 00_init.sh /home/fjm/tong/SparseDrive/onnx/d1/d1.onnx
bash 02_preprocess.sh
bash 03_omg.sh

# 测速
bash 05_inference.sh models/d1.ortm
```


## 量化调优记录（d8）

### 校准集与算法

- 原先 4 帧 MaxMin 校准只用于打通流程；扩充到 16 帧（16 个不同 scene）后，纯 MaxMin 反而变差：离群帧会拉大 per-tensor scale，使正常值量化等级变少。
- 16 帧 + `percentile(percent=0.9999)` 在 4 帧留出验证上比 4 帧 MaxMin 更好：
  - sorted score corr `0.970 -> 0.977`
  - top-50 匹配 box 中心距离 `22.67m -> 11.37m`
  - OCC label match `0.931 -> 0.947`
  - logits MAE `1.085 -> 0.994`
  - 代价：SDK 单核模拟 `91.67ms -> 95.43ms`（约 +3.8ms）
- 编译时可通过环境变量选择：
  - `EP1_ACTIVATION_ALGORITHM=percentile EP1_PERCENT=0.9999`
  - 可用 `EP1_CALIB_DATA_NUM` 限制参与校准的帧数。
- 仅增加校准帧数而不换算法（MaxMin）不建议直接上线。

### 量化友好的计算形式

已把等价但更适合量化的写法同步到训练/导出路径：

- `blocks.py:project_points`：把 `1/image_wh` 预先折入投影矩阵，用一次带界限的除法替代两次除法，限制投影中间值范围。
- `blocks.py:feature_sampling`：边界 mask 改为算术 0/1 mask。
- `deployment.py:single_temporal_attention`：用 softmax 后置 0/1 mask + 归一化替代 `-1e4` 有限哨兵；数学上等价于只在有效 key 上做 softmax，避免 1e4 离群值破坏 S8 score 量化。
- `temporal.py:PaddedSparse4DHead.graph_model`：用算术选择替代 `torch.where`。
- `detection3d_blocks.py` / `ep1/box_blocks.py`：`sigmoid(x)-0.5` 改写为等价的 `0.5*tanh(0.5*x)`，输出居中、更利于对称量化。
- 这些改动已通过 `onnx/d8_v3` 的 4 帧导出校验与 OMG NPU 算子检查（1160 个算子全部 Supported）；旧 checkpoint 权重无需重新加载不同结构。

### FP16 数量与放宽

- 当前 163 个 FP16 张量中约 88 个是 Reshape/Transpose/Slice/Squeeze/Unsqueeze/Concat/Gather/Flatten 之类的视图张量，其余约 75 个是几何坐标/kps/投影实际算术路径。
- 直接删除这 88 个视图 FP16 配置会导致 OMG 编译失败（几何 FP16 无法沿视图传播，出现 Convolution 格式/内核初始化错误），不能简单放宽。
- 额外把 attention score/softmax/context 标 FP16（+23 个张量）没有改善 4 帧留出结果，反而模拟时延从 `91.7ms` 增至 `97.0ms`，已回退，不纳入默认配置。
- 当前主要时延仍在卷积、tensorcopy、argmax 与大 Gather；FP16 几何子图是小张量路径，不能只按 FP16 数量判断收益。
