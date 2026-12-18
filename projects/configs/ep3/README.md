# EP3：S7 模型级加速消融

本目录从已训练好的 S7（`projects/configs/ep1/s7_det_occ_decoder4_fpn3_indexpool.py`）出发，分别修改一个结构点，用于评估速度/精度。**不是**联合训练配置；建议先逐个训练、评估，再决定是否用 `d7.py` 组合。`d6.py` 包含已实测不可用的 d4，不要使用。

本轮不包含：

- S4 的 OCC-small（`bev_channels=[64,128,256]`）：OCC 精度下降较多，暂不采用；
- 输入分辨率修改：当前保持 704×256；
- OCC 分支的其它缩减：暂缓。

## 配置

| 配置 | 修改 | 初始化 | 预期影响 | 风险 |
|---|---|---|---|---|
| `d1.py` | `num_anchor 450→300`，`num_temp_instances 300→150`（保留 150 个新实例 query，历史 150） | `ckpt/d1_from_s7_init.pth` | 采样/注意力随 query 数下降；约 10–15 ms | 中：远小目标/遮挡 |
| `d2.py` | `num_pts 13→9`（保留 7 个固定点，learnable 6→2） | `ckpt/d2_from_s7_init.pth` | deformable 采样约降 30%；约 10–12 ms | 中：采样精度 |
| `d3.py` | decoder 4→3 轮（layer 共享，无参数形状变化） | `ckpt/d3_from_s7_init.pth` | 检测 decoder 约降 25%；约 10–15 ms | 中：检测精度 |
| `d4.py` | FPN levels 3→2，去掉 stride32（保留 8/16） | `ckpt/d4_from_s7_init.pth` | 已实测 mAP≈22.8，精度不可接受 | 不可用：不要部署 |
| `d5.py` | B0-noSE 深度剪枝：stage3/4/5 的 block 数 3/3/4→2/2/3 | `ckpt/d5_from_s7_init.pth` | backbone 约减 15–20%（实验性） | 高：backbone 本来就小 |
| `d6.py` | 组合 d1+d2+d3+d4 | `ckpt/d6_from_s7_init.pth` | d4 的 2 层 FPN 已实测 mAP≈22.8，整体不可用 | 不可用：不要部署 |
| `d7.py` | 组合 d1+d2+d3（保留 3 层 FPN） | `ckpt/d7_from_s7_init.pth` | 300/150 query + 9 点 + 3 decoder；ORTM 实测 100.43 ms | 中：三项叠加，需联合 fine-tune |
| `d8.py` | 在 d7 基础上 query 300→250（150 新 + 100 历史）；decoder top-k 250 | `ckpt/d8_from_s7_init.pth` | 9 点 + 3 decoder + 3 层 FPN；ORTM 实测 92.28 ms | 中高：历史进一步缩短 |
| `d9.py` | 在 d8 基础上历史 100→50，总 query 200（150 新 + 50 历史） | `ckpt/d9_from_s7_init.pth` | 新实例保持 150；预计约 82–88 ms | 高：历史只剩 50 |
| `d10.py` | 在 d8 基础上当前帧新实例 150→100，历史保持 100，总 query 200（100 新 + 100 历史）；decoder top-k 200 | `ckpt/d10_from_s7_init.pth` | 与 d9 同为 200 query，保留更多历史；预计约 82–88 ms | 高：新实例 query 减少，可能影响当前帧召回 |

说明：

- `d4.py` 去掉 stride32 的实测 mAP 只有约 22.8，已经不可接受；`d6.py` 包含 d4，因此也不可用。`d7.py` 是 d1+d2+d3 的安全组合，保留 3 层 FPN。
- `d4.py` / `d6.py` 的 FPN 用 `start_level=1, end_level=2, num_outs=2`，只取 stride8/16；同时 `depth_branch.num_depth_layers=2`，避免第三个 depth 层未使用导致 DDP 报 unused parameters。
- `d5.py` 需要 `EfficientNetB0NoSELite`，已加入 `projects/mmdet3d_plugin/models/ep1/backbone.py`。它保持各 stage 输出通道/stride 不变，只减少 block 数，所以 FPN 配置不用改。
- `d3.py` 的 decoder 层是复用的，4→3 不改变参数形状；init 文件只是把 S7 中多出来的 layer 条目去掉，便于 strict load。

### d7 说明

`d7.py` 组合以下三项：

- d1：300 anchors / 150 history；
- d2：9 个采样点（7 fixed + 2 learnable）；
- d3：3 轮 decoder。

它**不包含 d4**，因此仍保留 stride 8/16/32 三层检测 FPN。当前 d7 已实际导出/编译，ORTM 单核模拟为 **100.43 ms / 9.957 FPS**（SDK 单核，非实体板）。

### d8 说明

`d8.py` 继承 `d7.py`，只再改两处：

- `num_anchor 300→250`，`num_temp_instances 150→100`，因此仍然是 **150 个新实例 query + 100 个历史 query**；
- `decoder.num_output 300→250`，避免 decoder 从 250 个 query 里 top-k 300。

它保留 d7 的 9 个采样点、3 轮 decoder 和 3 层检测 FPN，不包含 d4。当前 ORTM 实测为 **92.28 ms / 10.837 FPS**；精度还需要全量验证。250 个 anchor 必须使用 `data/kmeans/kmeans_det_250.npy`。

### d9 说明

`d9.py` 继承 `d8.py`，继续减**历史 query**，不减当前/新实例 query：

- `num_anchor 250→200`，`num_temp_instances 100→50`；
- 仍然是 **150 个新实例 query + 50 个历史 query**；
- `decoder.num_output 250→200`；
- 保留 d7/d8 的 9 个采样点、3 轮 decoder 和 3 层检测 FPN。

之所以优先减历史而不是当前 query：d1/d8 已经说明历史 query 的冗余较大，而当前 150 个新实例 query
直接决定当前帧的检测召回；继续砍新实例 query 风险更大。需要 `data/kmeans/kmeans_det_200.npy`。
预计 ORTM 时延约 **82–88 ms**，精度待训练验证。

### d10 说明

`d10.py` 继承 `d8.py`，改为减**当前/新实例 query**，历史保持 d8 的 100：

- `num_anchor 250→200`，`num_temp_instances` 保持 100；
- 因此是 **100 个新实例 query + 100 个历史 query**，总数 200；
- `decoder.num_output 250→200`；
- 保留 d7/d8 的 9 个采样点、3 轮 decoder 和 3 层检测 FPN。

d10 与 d9 的总 query 数相同（200），用于对比“减历史（d9：150 新 + 50 历史）”和
“减当前新实例（d10：100 新 + 100 历史）”的精度代价。新实例 query 直接决定当前帧召回，
因此 d10 的检测召回风险比 d9 更高，但历史时序信息更完整。共用 `data/kmeans/kmeans_det_200.npy`。

## 训练环境

目标机器：4×vGPU-32GB，48 vCPU（`nproc` 可能显示更多，按实际 cgroup），248GB 内存。训练参数沿用 S7：

- 4 卡，每卡 batch 12，global batch 48；
- 每轮 `28130 // (4*12) = 586` 步；
- 6 轮，共 3516 步；
- LR `1e-5`，warmup 167；
- `workers_per_gpu=8`；
- 每 586 步保存，保留最近 3 份；
- 启动脚本：`scripts/train_ep1.sh`（内部 `torch.distributed.run --nproc_per_node=4`）。

这些 d 配置继承 S7 的 schedule；如果某一项在 6 轮后验证集还在明显提升，可以手工延长：

```python
num_epochs = 10
runner = dict(max_iters=586 * num_epochs)
checkpoint_config = dict(interval=586, max_keep_ckpts=3)
```

所有 d 配置在 6 轮内与 S7 使用相同 batch/LR，便于做单项对比；不要单独把某一个配置的 batch 改成 16 后直接和 S7 比较。

## 准备工作

### 1. S7 checkpoint

训练机器上 S7 的最终权重在：

```text
work_dirs/ep1/s7_det_occ_decoder4_fpn3_indexpool/iter_3516.pth
```

建立快捷方式（如果还没有）：

```bash
cd /root/SparseDrive
ln -sfn ../work_dirs/ep1/s7_det_occ_decoder4_fpn3_indexpool/iter_3516.pth ckpt/s7.pth
```

### 2. 300 anchors（d1/d6/d7）

`kmeans_det_300.npy` 已生成；d1/d6/d7 需要它。如果换机器或数据，重新生成：

```bash
python tools/prepare/prepare_ep1_anchors.py \
  --clusters 300 --output data/kmeans/kmeans_det_300.npy
```

### 2.1 250 anchors（d8）

```bash
python tools/prepare/prepare_ep1_anchors.py \
  --clusters 250 --output data/kmeans/kmeans_det_250.npy
```

如果机器上已有 `kmeans_det_250.npy`，脚本会检查形状后直接保留。

### 2.2 200 anchors（d9/d10）

```bash
python tools/prepare/prepare_ep1_anchors.py \
  --clusters 200 --output data/kmeans/kmeans_det_200.npy
```

如果机器上已有 `kmeans_det_200.npy`，脚本会检查形状后直接保留。d9 和 d10 共用该文件。

### 3. S7 派生初始化（d1/d2/d3/d4/d5/d6/d7）

所有 d 配置都从 S7 派生 init（d3 只是去掉多余 layer 条目）：

```bash
cd /root/SparseDrive
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sparsedrive

for d in d1 d2 d3 d4 d5 d6 d7 d8 d9 d10; do
  python tools/prepare/prepare_ep3_weights.py \
    --config projects/configs/ep3/${d}.py \
    --source ckpt/s7.pth
done
```

脚本会：

- 按配置构建目标模型；
- 从 S7 复制形状完全一致的张量；
- 对以下变化做显式裁剪/映射：
  - `instance_bank.instance_feature`：450→300 取前 300 行；
  - `instance_bank.anchor`：保留目标 300-anchor 文件（新 k-means），不复制 S7 的 450 文件；
  - `kps_generator.learnable_fc`：6→2 个 learnable point，取前 2 组；
  - `deformable_model.weights_fc`：按 `[level, point, group]` 重排后裁剪 level/point；
  - FPN `lateral_convs`/`fpn_convs`：按 `ep3_init.fpn_levels` 取源 level；
  - B0-lite backbone：同 stage/block 名称映射，丢弃被剪掉的 block；
- 对没有映射规则的张量保留目标模型的随机初始化；
- 用 `strict=True` 校验最终 state dict，并保存 `ckpt/dX_from_s7_init.pth` 和对应 `.report.json`。

## 启动训练

```bash
cd /root/SparseDrive
source /root/miniconda3/etc/profile.d/conda.sh
conda activate sparsedrive

# 例：d1
bash scripts/train_ep1.sh projects/configs/ep3/d1.py

bash scripts/train_ep1.sh projects/configs/ep3/d2.py
bash scripts/train_ep1.sh projects/configs/ep3/d3.py
bash scripts/train_ep1.sh projects/configs/ep3/d4.py   # 已淘汰，仅复现
bash scripts/train_ep1.sh projects/configs/ep3/d5.py   # 已淘汰，仅复现
bash scripts/train_ep1.sh projects/configs/ep3/d6.py   # 已淘汰，仅复现
bash scripts/train_ep1.sh projects/configs/ep3/d7.py
bash scripts/train_ep1.sh projects/configs/ep3/d8.py
bash scripts/train_ep1.sh projects/configs/ep3/d9.py   # 已淘汰，仅复现
bash scripts/train_ep1.sh projects/configs/ep3/d10.py  # 已淘汰，仅复现
```

`scripts/train_ep1.sh` 会先跑默认的 450-anchor 生成脚本（不会覆盖已存在的 300-anchor 文件），然后启动 4 卡训练。d1/d6/d7 依赖 `kmeans_det_300.npy`；d8 依赖 `kmeans_det_250.npy`；d9/d10 依赖 `kmeans_det_200.npy`，都要提前存在。

## 评估

训练完成后，用完整 nuScenes val 评估检测 mAP/NDS 和 OCC mIoU：

```bash
PYTHONPATH=. python tools/val_ep.py \
  work_dirs/ep3/d1_query300/iter_3516.pth \
  --config projects/configs/ep3/d1.py \
  --output val/ep3_d1
```

参考基线：

- S7 当前检测 mAP/NDS 和 OCC mIoU（用同一 `val_ep.py` 复测）；
- 速度：导出/编译/`05_inference.sh` 后的 ORTM 单核估计；模拟器不是实体板。

建议接受线：每项相对 S7 的 mAP/NDS/OCC mIoU 绝对下降不超过约 1 个百分点；如果某一项超线，先延长训练或调 LR，再决定是否保留。

## 建议顺序

1. **d3**（decoder 3）：无参数形状变化，最干净的消融；先确认 4→3 的精度代价。
2. **d2**（points 9）和 **d1**（query 300/150）：采样成本直接下降，通常是性价比最高的两项。
3. **d4**（FPN 2）：已实测 mAP≈22.8，淘汰；不要再作为候选。
4. **d5**（backbone lite）：实验性，最后再试；如果掉点明显，放弃。
5. **d7**：d1+d2+d3 的安全组合，保留 3 层 FPN；在 d1/d2/d3 都确认后再联合 fine-tune。
6. **d8**：在 d7 基础上把历史 query 从 150 降到 100，验证 query 继续下降的精度代价。
7. **d9**：历史 100→50、新实例保持 150；更激进地压历史 query。
8. **d10**：新实例 150→100、历史保持 100；与 d9 同为 200 query，用于对比减新实例和减历史的精度差异。
9. **d6**：包含 d4 的 2 层 FPN，d4 实测 mAP 22.8，d6 不作为可用模型。

## 备注

- 这些配置只改训练结构；导出/编译仍用 `tools/export_ep1_npu.py --model s7` 和 LQ560 编译流程。训练后的 checkpoint 需要重新导出、量化、编译，速度以 ORTM 为准。
- 训练/验证使用完整 nuScenes val；4 帧校准只用于编译流程，不能作为精度依据。
- `d5.py` 的 `EfficientNetB0NoSELite` 是深度剪枝，不改变 FPN 输入通道；不要把它和通道剪枝混在一起。
- 如果后续要试 S4 OCC-small 或输入分辨率，建议另开 `d10/d11`，不要混进本轮配置。
