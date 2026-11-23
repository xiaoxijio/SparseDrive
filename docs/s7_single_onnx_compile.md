# S7 单 ONNX、单 ORTM 动态标定

从现有 `ckpt/s7.pth` 导出。应用每帧按实际 `occ_img2ego` 生成索引并调用一次 ORTM。图内完成检测、深度预测、图像特征和深度查表、逐格求和、BEV 编码及 OCC 预测。

参考 `streampetr_occ.onnx` 的运行时索引接口。S7 额外传入 `coors_bev`，将各桶求和结果 Gather 回 BEV 网格。空格和桶内补齐使用零深度哨兵。相机标定可以逐帧变化，图像大小、网格和桶容量由导出确定。超过容量时主机明确报错。使用新车型或新的标定范围时，应检查容量，必要时调整桶配置重新导出和编译。

## 导出、校准和编译

```bash
cd /home/fjm/tong/SparseDrive
conda activate sparsedrive
PYTHONPATH=. python tools/export_s7_single.py --checkpoint ckpt/s7.pth --frames 4
cd /home/fjm/tong/Compilation/app/sparse
export S6_VARIANT=s7_single
export S6_CALIBRATION_DIR=/home/fjm/tong/SparseDrive/onnx/s7_single/calibration
bash 00_init.sh /home/fjm/tong/SparseDrive/onnx/s7_single/s7_single.onnx &&
bash 02_preprocess.sh &&
bash 03_omg.sh
```

输出 ONNX、校准二进制、`host_geometry.npz`、`buckets.json` 和验证报告。`--buckets` 可指定 JSON 配置，每项为 `[每行槽位数, 行数]`，按槽位数升序。四帧校准用于编译验证。

## 单次调用

从当帧预处理后的 `occ_img2ego.npy` 生成索引。矩阵形状为 `[1,6,4,4]`，沿用 S7 训练接口。

```bash
cd /home/fjm/tong/SparseDrive
python tools/s7_runtime_indices.py \
  --geometry onnx/s7_single/host_geometry.npz \
  --buckets onnx/s7_single/buckets.json \
  --occ-img2ego occ_img2ego.npy --output frame_indices
```

默认生成 ORTM 外部输入用的 FP32 二进制，其中每个数是精确表示的整数。ONNX 和 OMG 校准使用 INT32，准备这两种输入时用 `--format onnx`。各输入顺序以编译图和配置为准，传入图像、动态 `projection_mat`、历史缓存、运动补偿和生成的索引。`occ_logits` 的最后一维是 18 类，应用取 argmax 得到 OCC 类别。

```bash
cd /home/fjm/tong/Compilation/app/sparse
bash 04_build.sh
bash 05_inference.sh models/s7_single.ortm
```

SDK 报告保存在 `results/s7_single/<批次>/summary.txt`。宿主索引计算、输入传输和应用后处理需要在实机上另行计时。

当前容量覆盖了 nuScenes 验证集 6,019 帧的标定。四个连续帧的 PTH 与单 ONNX 浮点校验通过，OCC logits 最大绝对差约 1.22e-4，合计一个近并列类别变化。索引接口已用同一探针 ORTM 交换两份索引验证，包含大于 65,535 的索引位置。每次运行要使用同一帧图像、投影矩阵和 OCC 索引。

## 本次 3090 验证

四帧浮点对比和 6,019 帧索引容量检查都通过。OMG 2.1.6 为 LQ560ProV200 生成 `app/sparse/models/s7_single.ortm`。SDK 单核估计 220.39 ms / 4.54 FPS，报告为 `app/sparse/results/s7_single/20261123T070951Z_perf_o6237hmv/summary.txt`。

首帧 SDK fake-quant 诊断的 OCC 类别一致率为 80.45%，最大 logits 绝对差约 17.92。该一致率是与浮点 ONNX 的单帧比较，量化精度及实体板推理尚待验收。
