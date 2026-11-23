# S7 动态外参导出和 LQ560 编译

S7 单次 ORTM 调用见 [单图部署流程](s7_single_onnx_compile.md)。

S7 从 `ckpt/s7.pth` 导出两个 ONNX。每帧依次运行前段 ORTM、主机索引池化、OCC 后段 ORTM。投影矩阵随帧传入，图像尺寸固定。

| 环节 | 输入 | 输出 |
|---|---|---|
| `s7_front.ortm` | 图像、当帧 `projection_mat`、历史缓存和运动补偿 | 检测结果、下一帧缓存、`occ_depth_context` FP32，形状 `[6,108,16,44]` |
| 主机池化 | `occ_depth_context`、当帧 `occ_img2ego`、`host_geometry.npz` | `occ_bev` FP32，形状 `[1,64,128,128]` |
| `s7_occ.ortm` | `occ_bev` | `occ_logits`，对最后一维取 argmax 得到 OCC 类别 |

`occ_img2ego` 使用训练数据接口的 image→ego 方向，形状 `[1,6,4,4]`。主机计算保留每个有效采样项，输出稠密 BEV。`host_geometry.npz` 只保存采样网格、边界和张量形状，板端每帧重新使用实际外参。Python/NumPy 参考入口为 `tools/s7_occ_pool.py`。

## 1. 导出和生成校准数据

```bash
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_s7_npu.py --checkpoint ckpt/s7.pth --frames 4
```

输出在 `onnx/s7/`。`validation.txt` 记录整条浮点链路与原 PTH 的比较，`calibration/front/` 和 `calibration/occ/` 分别保存两段校准数据。四帧用于编译验证，全量精度评估需要另行运行。

## 2. 编译两段

```bash
cd /home/fjm/tong/Compilation/app/sparse
SRC=/home/fjm/tong/SparseDrive/onnx/s7
for part in front occ; do
  export S6_VARIANT="s7_$part"
  export S6_CALIBRATION_DIR="$SRC/calibration/$part"
  bash 00_init.sh "$SRC/${S6_VARIANT}.onnx" &&
  bash 02_preprocess.sh &&
  bash 03_omg.sh || break
done
```

`02` 内含浮点对照和 SDK 算子检查。输出是 `models/s7_front.ortm`、`models/s7_occ.ortm`。每段报告按模型和批次归档。

## 3. 测速和接入

```bash
bash 04_build.sh
bash 05_inference.sh models/s7_front.ortm
bash 05_inference.sh models/s7_occ.ortm
```

两份 `summary.txt` 分别给出 SDK 单核估计。实体板端到端耗时还包含主机池化、两段间的数据传输、输入准备及后处理。

接入时可以用以下参考命令把前段输出转换为后段输入：

```bash
python tools/s7_occ_pool.py --geometry onnx/s7/host_geometry.npz \
  --prediction occ_depth_context.bin --occ-img2ego occ_img2ego.npy --output occ_bev.bin
```

## 本次 3090 验证

`ckpt/s7.pth` 的两段 ONNX 都通过 OMG 2.1.6 的 LQ560ProV200 编译。前段 SDK 单核估计 190.99 ms，后段 20.03 ms。四帧浮点 NumPy 链路的 OCC logits 最大绝对差约 1.30e-4，类别一致，详细记录见 `onnx/s7/host_validation.txt`。PC 模拟器的真实输入数值运行在后段单帧超过三分钟后停止，本次未测得完整量化链路的数值结果或实体板时延。
