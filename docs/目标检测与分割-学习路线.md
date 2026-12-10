# 目标检测与图像分割 · 系统学习路线（PyTorch）

> **适用对象**：会 Python / NumPy / Pandas，PyTorch 能跑通训练脚本，学过吴恩达 ML，但没做过检测分割。
> **时间假设**：每周 5 小时，总投入约 **215 小时**，标准周期 **43 周（约 10 个月）**。
> **换算**：`周数 ≈ 215 ÷ 每周小时数`。每周 10h → 约 22 周；每周 15h → 约 15 周。下文每个阶段都给了小时数，可自行折算。
> **技术栈**：PyTorch 2.x + torchvision + Ultralytics/MMDetection（对照）+ transformers + TensorRT。
> **版本**：2026-12。领域迭代快，第 8 节的论文清单建议每年替换 20%。

---

## 0. 开课前：3 个准备 + 1 个自检

### 准备 1：环境

```bash
conda create -n detseg python=3.10 -y && conda activate detseg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy opencv-python pillow matplotlib scipy scikit-image \
            pycocotools albumentations timm einops wandb tensorboard \
            onnx onnxruntime-gpu onnxsim supervision fiftyone
# 检测/分割框架（按需，二选一即可，不要同时装两套 mmcv）
pip install ultralytics
# mmdet 建议用 mim 装，版本与 torch/cuda 严格对齐
pip install -U openmim && mim install "mmengine>=0.10" "mmcv>=2.0" "mmdet>=3.3" "mmsegmentation>=1.2"
```

### 准备 2：算力

- 本地 **≥ 8GB 显存**（RTX 3060/4060Ti 够跑完阶段一到五的全部作业）。
- 无卡：Kaggle（每周 ~30h T4×2，最适合跑消融）、Colab（T4，易断）、AutoDL（3090/4090 约 1–3 元/h）。
- 阶段六部署部分只需 CPU + ONNXRuntime 即可验证，TensorRT 可选。

### 准备 3：仓库骨架

一次搭好，后面五个阶段往里填：

```
detseg/
├─ configs/          # 一实验一 YAML（hydra 或 argparse 皆可）
├─ data/             # Dataset、COCO/VOC 解析、增强、collate_fn
├─ models/           # backbone / neck / head / loss，按模块拆文件
├─ engine/           # train_one_epoch / evaluate / EMA / checkpoint
├─ metrics/          # 自写 mAP、mIoU、PQ
├─ tools/            # 转 COCO 格式、导出 ONNX、benchmark、可视化
├─ notebooks/        # 只放探索性分析，正式代码不进 notebook
├─ docs/             # 论文笔记（一篇一页）、实验记录表
└─ tests/            # IoU/NMS/mAP 的单测
```

### 自检（不达标先补 1 周）

- 30 分钟内在 CIFAR-10 上把 ResNet18 训到 93%+；
- 能手算卷积输出尺寸与感受野，能解释 BN 训练/推理差异、AMP 的 GradScaler 作用；
- 能读懂一个开源检测仓库的 `train.py` 主循环，指出数据、模型、loss、评测分别在哪个文件。

---

## 1. 路线总览

| 阶段 | 主题 | 小时 | 周数@5h | 关键产出 |
|---|---|---|---|---|
| 一 | 任务体系、评测指标与训练地基 | 25 | 5 | 自写 mAP 库 + 通用 Trainer |
| 二 | 检测主线：两阶段 → 单阶段 → anchor-free | 50 | 10 | 手写 RetinaNet（VOC mAP≥0.65） |
| 三 | 分割主线：语义 → 实例 → 全景 | 40 | 8 | 手写 U-Net + Mask R-CNN 落地 |
| 四 | 端到端范式：DETR 家族 + SAM 系 | 40 | 8 | 手写 mini-DETR + 开放词汇流水线 |
| 五 | 工程化：部署、量化、数据闭环、前沿 | 20 | 4 | TensorRT 服务 + 选型报告 |
| 六 | 综合项目：工业缺陷检测分割系统 | 40 | 8 | 可复现系统 + 技术报告 |
| **合计** | | **215** | **43** | |

### 三条贯穿全程的原则

1. **先手写核心，再用框架。** 只跑通 `model.train()` 学不会检测——90% 的坑在标签分配、坐标变换、后处理。每个阶段至少手写一个"最小可用版本"，再用 MMDet/Ultralytics 对照，差异就是你的理解缺口。
2. **指标先于模型。** 不会自己算 mAP/mIoU 的人，调参全靠玄学。阶段一必须把评测闭环打通，后面所有实验才可信。
3. **每阶段以"能复现 + 能解释 + 能改进"收尾。** 改一处结构或损失，给出假设，用消融证明——这三件事就是工业界与论文的共同语言。

---

## 2. 阶段一｜任务体系、评测指标与训练地基（25h / 5 周）

### 2.1 核心目标

建立"检测/分割到底在预测什么"的形式化理解；能独立实现 IoU、NMS、mAP、mIoU 并与官方库对齐；搭出一套能复用的训练脚手架。**这一阶段不追精度，追"可信"。**

### 2.2 必学知识点

**核心掌握**

1. **任务边界**：图像分类 / 目标检测 / 语义分割 / 实例分割 / 全景分割（thing + stuff）各自输出什么、解决什么问题、典型工业场景。
2. **标注格式**：COCO json 结构（`images / annotations / categories`）、VOC XML、YOLO txt；三种 bbox 约定（`xywh` 左上原点、`cxcywh` 归一化、`xyxy`）及其相互转换——**这是 bug 第一高发区**。
3. **IoU 与 NMS**：IoU 计算、greedy NMS 流程、score/IoU 双阈值、soft-NMS、batched NMS；NMS 的复杂度与它为什么是端到端检测的痛点。
4. **AP 的三种算法**：VOC2007 的 11 点插值、VOC2010+ 的全点插值、COCO 的 101 点插值；`AP@[.5:.95]` 是 10 个 IoU 阈值的平均；`APs/APm/APl` 按面积分档，`maxDets=100` 的影响。
5. **分割指标**：mIoU、per-class IoU、Dice/F1、像素准确率（为什么 PA 会骗人）、Boundary IoU（了解）；全景质量 `PQ = SQ × RQ`。
6. **数据管线**：letterbox 等比缩放 + padding、坐标同步变换（翻转/裁剪/仿射）、mosaic 四图拼接后的框裁剪、collate_fn 处理变长 GT、忽略区域（ignore index 255）。
7. **训练地基**：AMP + GradScaler、cosine/warmup、EMA、梯度裁剪、种子与 `cudnn.deterministic`、断点续训、wandb 记录、显存估算（≈ batch × 分辨率² × 模型系数）。
8. **torchvision.ops 的正确用法**：`box_iou`、`nms`、`roi_align`、`generalized_box_iou`，以及它们与自写实现的数值对齐。

**拓展了解**

- 传统路线：HOG+SVM、DPM、Selective Search、滑动窗口+图像金字塔（理解"为什么需要 RPN"）；
- Anchor 的本质与 k-means 聚类定 anchor；
- 旋转框（OBB）、3D 检测、弱监督/半监督检测的基本设定。

### 2.3 推荐资源

- **教程**：Stanford CS231n Lecture 8（Detection & Segmentation）与 Lecture 11，笔记免费：<https://cs231n.github.io/>
- **教程**：《动手学深度学习》d2l.ai 第 14 章（计算机视觉），中文免费，PyTorch 版：<https://d2l.ai/>
- **书籍**：Szeliski,《Computer Vision: Algorithms and Applications》2nd ed. 第 6 章（Recognition），免费 PDF：<https://szeliski.org/Book/>
- **书籍**：Prince,《Understanding Deep Learning》第 18 章，免费 PDF，把 CNN/训练细节讲透：<https://udlbook.github.io/udlbook/>
- **论文**：*Object Detection in 20 Years: A Survey*（Zou et al., 2019, arXiv:1905.05055）；COCO 原始论文（Lin et al., ECCV 2014）的评测章节；*A Survey on Performance Metrics for Object-Detection Algorithms*（Padilla et al., 2020）。
- **仓库**：`pycocotools`（评测金标准）：<https://github.com/cocodataset/cocoapi>
- **仓库**：`torchvision` references/detection（训练脚本简洁，适合当模板）
- **仓库**：`FiftyOne`（错误分析与可视化，阶段五还会用）：<https://github.com/voxel51/fiftyone>
- **仓库**：`supervision`（画框/掩码/跟踪的高层封装，省掉大量样板代码）

### 2.4 实操作业

**作业 1：IoU / NMS 手写库（6h）**

用 NumPy 实现 `box_iou`（支持 N×M 广播）、`nms`、`soft_nms`、`batched_nms`（按类别偏移）。用 pytest 与 `torchvision.ops` 对齐，误差 < 1e-6；再实现一个"朴素 Python 循环版"对比，测 10k 框的耗时差。

- 交付：`metrics/boxes.py` + 单测 + 一段耗时对比表。
- 验收：能口头推导 NMS 的时间复杂度，并解释为什么工业部署里 NMS 常占总延迟 20%+。

**作业 2：mAP 从零实现（8h）**

自己实现 VOC 全点 AP 与 COCO 风格 `AP@[.5:.95]`（含面积分档、maxDets、101 点插值）。用 pycocotools 的 `COCOeval` 在 COCO val 的一个子集上跑官方结果，与自写实现对比，误差 < 1e-3。再构造 3 个"人造预测"小例子（漏检、重复框、类别错），手算 AP 并与代码核对。

- 交付：`metrics/map.py` + 对比报告 + 3 个手算例子。
- 验收：不看资料能在白板上写出 AP 计算全流程；能解释"为什么 AP50 高但 AP75 低"意味着什么。

**作业 3：通用 Trainer（7h）**

写一个 config 驱动的训练模板：Dataset/DataLoader、AMP、warmup+cosine、EMA、checkpoint 保存/恢复、wandb 记录、`--resume`、固定种子。先在 CIFAR-10 上验证可复现（两次运行 loss 曲线一致），后续阶段直接复用。

- 交付：`engine/` + 一条 `python train.py --config configs/cifar.yaml` 命令跑通。
- 验收：中途 kill 进程后 `--resume` 能续上且指标连续；同一 seed 两次跑 top-1 差异 < 0.2%。

**作业 4：数据体检（4h）**

解析 COCO2017 标注，统计类别分布、目标尺度分布（按 COCO 面积档）、长宽比分布、每图目标数，画 4 张图；再检查 20 张图的框是否贴合。写 300 字结论：这批数据该用什么输入分辨率、要不要 P2 层、哪些类需要重采样。

- 交付：`notebooks/eda_coco.ipynb` + 一页结论。
- 验收：结论能落到具体的 anchor/分辨率/增强决策上，而不是"数据分布不均"这种废话。

### 2.5 验收标准

- 能在 20 分钟内手算一个 5 张图、2 类的 AP，并与代码结果一致；
- 自写 mAP 与 pycocotools 在真实数据上误差 < 1e-3；
- Trainer 能一键复现、断点续训；
- 拿到一份新数据集，能在 2 小时内完成"解析 → 体检 → 可视化 → 划分"。

---

## 3. 阶段二｜检测主线：两阶段 → 单阶段 → Anchor-Free（50h / 10 周）

### 3.1 核心目标

吃透 2014–2024 检测器的设计动机链条；**手写一个 RetinaNet 并在 VOC 上训到可用精度**；能读懂 MMDet/Ultralytics 的配置与源码；能针对业务做正确的选型与消融。

### 3.2 必学知识点

**核心掌握**

1. **两阶段演进**：R-CNN（SS + CNN + SVM）→ Fast R-CNN（RoI Pooling + 多任务）→ Faster R-CNN（RPN + anchor + 端到端）→ FPN（top-down + lateral，多尺度）→ Cascade R-CNN（IoU 递增 0.5/0.6/0.7 级联）。
2. **RPN 细节**：anchor 生成（9 组 scale×ratio）、正负样本判定（IoU>0.7 正 / <0.3 负）、采样比例 1:3、回归参数化 `t=(dx,dy,dw,dh)` 与解码、RPN loss 组成。
3. **RoIAlign vs RoIPooling**：双线性插值消除量化误差，为什么对 mask 精度影响巨大（+3~4 AP）。
4. **单阶段 anchor-based**：RetinaNet 的 Focal Loss（`FL = -α(1-p)^γ log p`，α=0.25、γ=2）、正负样本失衡的量级（1:1000）、共享头 vs 分离头、GN 的使用。
5. **正负样本分配演进（本阶段最重要的一条线）**：固定 IoU 阈值 → ATSS（按中心距离取 top-k，自适应阈值 mean+std）→ OTA/SimOTA（把分配变成最优传输，成本矩阵 + top-k 动态）→ TOOD 的 TAL（任务对齐度量）→ YOLOv10 的一致双分配。**理解"分配决定上限"**。
6. **Anchor-free**：FCOS（逐像素回归 + 层级范围 + center sampling + centerness）、CenterNet（热图 + 尺寸回归）、CornerNet（了解）。
7. **回归损失**：Smooth L1 → IoU → GIoU → DIoU → CIoU → EIoU；GFL 的 Quality Focal Loss 与 DFL（把框回归变成分布积分）。
8. **YOLO 工程线**：v1（网格、无 anchor）→ v2（anchor + k-means）→ v3（3 尺度 + 多标签 BCE）→ v5（CSP、PANet、Mosaic、CIoU）→ v8（decoupled head、anchor-free、TAL）→ v10（NMS-free 双分配、rank-guided block）→ v11/26（C3k2/PSA、去 DFL、端到端）。
9. **训练配方**：多尺度训练、Mosaic/MixUp/Copy-Paste、warmup、EMA、GN、长尾重采样、冻结 backbone 微调策略。
10. **小目标与工程技巧**：提高输入分辨率、加 P2 层、SAHI 切片推理、TTA（hflip/multiscale）的收益与代价。

**拓展了解**

- FCOS 的 center-ness 与 ATSS 的统计假设差异；
- DETR 系（阶段四详讲，此处只需知道"为什么它要革 NMS 的命"）；
- 旋转框检测（Oriented R-CNN、RTMDet-R）、3D 检测（PointPillars）；
- 知识蒸馏在检测上的难点（Teacher/Student 的标签分配不一致）。

### 3.3 推荐资源

- **论文**（按顺序精读 8 篇）：Faster R-CNN（arXiv:1506.01497）、FPN（1612.03144）、RetinaNet/Focal Loss（1708.02002）、FCOS（1904.01355）、ATSS（1912.02424）、YOLOv3（1804.02767）、YOLOX（2107.08430）、TOOD（2108.07755）。选读：GFL（2006.04388）、YOLOv10（2405.14458）。
- **教程**：李沐「论文精读」B 站系列（Faster R-CNN / YOLO / RetinaNet 三讲），中文，建立直觉最快。
- **教程**：同济子豪兄 B 站 MMDetection 实战系列，中文，配置体系讲得最细（免费）。
- **教程**：Ultralytics 官方文档（Train/Val/Export 全流程 + 超参说明）：<https://docs.ultralytics.com/>
- **教程**：MMDetection 官方文档「Learn about Configs」「Customize Dataset」：<https://mmdetection.readthedocs.io/>
- **仓库**：`mmdetection`（工业界事实标准，config 继承体系值得学）：<https://github.com/open-mmlab/mmdetection>
- **仓库**：`ultralytics`（工程最顺，适合快速基线）：<https://github.com/ultralytics/ultralytics>
- **仓库**：`YOLOX`（代码干净，适合逐行读）：<https://github.com/Megvii-BaseDetection/YOLOX>
- **仓库**：`torchvision/references/detection`（最简 Faster R-CNN/RetinaNet 实现）
- **仓库**：`SAHI`（切片推理，小目标必用）：<https://github.com/obss/sahi>

### 3.4 实操作业

**作业 1：手写 RetinaNet（22h，本阶段核心）**

不调用任何检测框架，用 ResNet18 + FPN（P3–P5）+ 分离头实现 RetinaNet：anchor 生成、IoU 匹配（或 ATSS）、Focal Loss、GIoU Loss、解码 + NMS、COCO 格式提交。在 VOC2007 trainval 上训练（输入 512，batch 8，~50 epoch），在 test 上评 mAP@0.5。

- 及格线：**mAP@0.5 ≥ 0.65**；优秀线：≥ 0.72。
- 交付：完整可训练代码 + 日志 + 指标 + 20 张可视化。
- 验收：能逐行解释每个 loss 项的梯度行为；能定位"loss 不降"的 5 种可能原因并逐一排查。

**作业 2：三组消融（10h）**

固定 seed 与总 epoch，做：① Focal γ∈{0,1,2}；② 固定 IoU 分配 vs ATSS；③ 输入 512 vs 800。每组只改一个变量，产出表格 + 3 条解释。

- 验收：能说清 γ 变大对小目标召回的影响机制；能解释 ATSS 在哪些数据上反而不如固定阈值。

**作业 3：框架对照与选型（12h）**

用 MMDetection 训 Faster R-CNN（R50-FPN），用 Ultralytics 训 YOLOv8s/YOLO11s，在你自建的 300–500 张单类数据集（自己拍或用公开小数据集）上微调。统一评测：mAP@0.5、APs、单图延迟（同分辨率同设备）、参数量、训练时长。

- 交付：一张选型对比表 + 一页结论（什么场景选谁，为什么）。
- 验收：结论必须包含"精度-速度-标注成本-调参难度"四个维度，而不是只比 mAP。

**作业 4：错误分析（6h）**

用 FiftyOne 或自写脚本，把作业 3 最优模型的错检分成 4 类：定位不准、漏检（小目标/遮挡/低对比）、误检（背景混淆）、重复框。每类挑 5 张图，给出可执行的改进假设。

- 验收：至少 2 条假设在后续实验中验证有效。

### 3.5 验收标准

- 白板画出 Faster R-CNN 与 RetinaNet 的完整数据流（含张量形状与 loss 位置）；
- 手写 RetinaNet 达到 mAP@0.5 ≥ 0.65，且能解释每个模块的贡献；
- 能在 MMDet 里新增一个自定义 head 或 loss，并跑通训练；
- 能对一份新数据给出"选哪个检测器、为什么、预期指标多少"的判断。

---

## 4. 阶段三｜分割主线：语义 → 实例 → 全景（40h / 8 周）

### 4.1 核心目标

打通三条分割路线；手写 U-Net 并达到可用 mIoU；能微调 Mask R-CNN 做实例分割；理解"mask 表示"从像素分类到 mask classification 的演进，为阶段四的 Mask2Former 铺路。

### 4.2 必学知识点

**核心掌握**

1. **语义分割基础**：FCN（全卷积 + 1×1 + skip）、上采样三法（双线性 / 转置卷积 / PixelShuffle）的精度与棋盘伪影、`align_corners` 陷阱。
2. **U-Net**：encoder-decoder、skip concat（不是 add）、每层双卷积、输入尺寸需被 16 整除。
3. **DeepLab 系列**：空洞卷积与感受野、ASPP（rate 6/12/18 + image pooling）、output stride=16、v3+ 的 encoder-decoder 与低层特征融合、深度可分离卷积。
4. **分割损失**：CE（ignore_index=255）、Dice、Focal、OHEM、Lovász-Softmax（了解）；类别极不平衡时 Dice/CE 组合的实践经验。
5. **Mask R-CNN**：RoIAlign 7×7 → 4 层 conv → 14×14 → 反卷积 28×28；**per-class sigmoid（非 softmax）**、只在正 RoI 上算 mask loss、mask 分支与分类分支解耦。
6. **实例分割进阶**：Mask Scoring、Cascade Mask R-CNN、PointRend（了解）。
7. **全景分割**：thing/stuff 合并、重叠消解、PQ/SQ/RQ 的计算；Panoptic FPN 的结构。
8. **现代分割**：SegFormer（MiT 分层编码器、无位置编码的 Mix-FFN、轻量 MLP 解码器）、ViT 系（SETR）、Mask2Former 的 mask classification 范式（阶段四展开）。
9. **数据与标注**：Cityscapes/ADE20K/VOC2012/COCO-Stuff 的类别与规模；CVAT/Labelme 标注流程；用 SAM 做半自动预标注再人工修正（效率提升 3–5 倍）。
10. **评测规范**：mIoU 的 per-class 平均、忽略类、多尺度/TTA 评测、边界指标。

**拓展了解**

- 实时分割：BiSeNet、STDC、PIDNet；
- 视频分割：STM、SAM2 的 memory 机制（阶段四）；
- 弱监督/半监督分割、域自适应分割；
- 3D 医学分割：nnU-Net 的自配置思想。

### 4.3 推荐资源

- **论文**：FCN（arXiv:1411.4038）、U-Net（1505.04597）、DeepLabv3+（1802.02611）、Mask R-CNN（1703.06870）、Panoptic FPN（1901.02446）、SegFormer（2105.15203）、Mask2Former（2112.01527）。
- **教程**：《动手学深度学习》语义分割与转置卷积章节（中文，转置卷积讲得最清楚）。
- **教程**：MMSegmentation 官方文档「Quick Run」「Customize Datasets」。
- **书籍**：Szeliski 第 6 章 segmentation 部分（传统方法视角，帮助理解 CRF/图割的历史）。
- **仓库**：`mmsegmentation`：<https://github.com/open-mmlab/mmsegmentation>
- **仓库**：`segmentation_models.pytorch`（U-Net/DeepLab 即插即用，适合快速基线）：<https://github.com/qubvel-org/segmentation_models.pytorch>
- **仓库**：`detectron2`（Mask R-CNN 参考实现）
- **仓库**：`CVAT`（标注，支持 SAM 交互式分割）：<https://github.com/cvat-ai/cvat>
- **仓库**：`segment-anything`（预标注用，阶段四细讲）

### 4.4 实操作业

**作业 1：手写 U-Net + 指标（14h）**

从零实现 U-Net（不用 `segmentation_models`），在 Oxford-IIIT Pet（trimap 三分类）或 VOC2012 子集上训练；自写 mIoU/Dice 并与 `torchmetrics` 对齐。

- 及格线：Pet mIoU ≥ 0.72，或 VOC 子集 mIoU ≥ 0.60。
- 附加：对比 CE / Dice / CE+Dice 三种损失（固定其他变量）。
- 验收：能解释 Dice 在极小目标上为什么比 CE 稳；能说清 skip connection 去掉后 mIoU 掉多少。

**作业 2：DeepLabv3+ vs SegFormer（10h）**

用 MMSegmentation 在 Cityscapes（或 1/4 子集，512×1024）训练 DeepLabv3+(R50) 与 SegFormer-B0。对比 mIoU、参数量、单图延迟、显存。产出表格 + 结论。

- 验收：能解释 SegFormer 去掉位置编码仍能工作的原因（Mix-FFN 的 3×3 深度卷积提供隐式位置信息）；能解释 DeepLabv3+ 在边界上的优势来源。

**作业 3：Mask R-CNN 实例分割落地（10h）**

自建 100–300 张实例分割数据集（推荐：货架商品/零件/细胞，用 CVAT 标 30 张，其余用 SAM 预标注 + 人工修正）。微调 Mask R-CNN（detectron2 或 MMDet），跑通训练→推理→mask 可视化→COCO mask AP。同时报告"纯人工标注 vs SAM 预标注"的单张耗时。

- 验收：mask AP ≥ 0.35（小数据集），能定位 mask 边缘误差的来源（RoIAlign 分辨率 / 上采样 / 标注质量）。

**作业 4：全景分割体验（6h）**

用 Mask2Former 官方权重在 COCO 全景上推理 10 张图，可视化 panoptic 结果；手算一张图的 PQ（给定 GT 与预测），并与官方 `panopticapi` 对齐。

- 验收：能解释 PQ 为什么用 `SQ×RQ` 而不是简单 IoU 平均。

### 4.5 验收标准

- 白板画出 U-Net / DeepLabv3+ / Mask R-CNN / SegFormer 的结构与关键设计；
- 能解释"语义分割的输出是 C×H×W logits，实例分割的输出是 N×28×28 mask"背后的建模差异；
- 手写 U-Net + Mask R-CNN 两个作业达标；
- 能对"缺陷检测要框还是要掩码"这类业务问题给出成本-收益判断。

---

## 5. 阶段四｜端到端范式：DETR 家族与 SAM 系（40h / 8 周）

### 5.1 核心目标

掌握"集合预测 + 匈牙利匹配"这一范式（去 NMS 的理论基础），以及"可提示分割 + 基础模型"这一范式（标注成本革命）。**这是 2020 年后所有前沿工作的公共语言。**

### 5.2 必学知识点

**核心掌握**

1. **DETR**：CNN backbone + 1×1 降维 + 2D 正弦位置编码 → Transformer encoder/decoder（各 6 层）→ 100 个 object query → FFN 输出类别 + 归一化 `(cx,cy,w,h)`；**匈牙利匹配**（cost = 分类项 + L1 + GIoU）；no NMS、no anchor；为什么收敛慢（500 epoch）——一对一监督太稀疏、query 初始化随机、cross-attention 需从头学"看哪里"。
2. **Deformable DETR**：多尺度可变形注意力（每层每头采样 K=4 个点）、reference point、两阶段与迭代精修；50 epoch 达到 DETR 500 epoch 的精度。
3. **DAB-DETR**：把 query 显式解释为 4D anchor（x,y,w,h）+ content query；modulated attention。
4. **DN-DETR**：去噪训练（给 GT 加噪声作为 denoising query，attention mask 防信息泄漏），把匹配难度降下来，收敛快 2 倍。
5. **DINO**：对比去噪（正/负噪声）、混合 query 选择（用 encoder 输出初始化 anchor）、look forward twice；仍是 COCO 精度标杆之一。
6. **实时端到端**：RT-DETR（高效混合编码器 AIFI+CCFM、IoU-aware query selection、不确定性最小化）、D-FINE（Fine-grained Distribution Refinement + 自蒸馏）、DEIM（Dense O2O 增加正样本 + 匹配度感知损失）、RF-DETR（DINOv2 backbone + NAS 思路）；YOLOv10/YOLO26 的 NMS-free 双分配与去 DFL。
7. **SAM**：ViT-H 图像编码器（1024×1024 输入）、prompt encoder（点/框/掩码/文本）、轻量 mask decoder（2 层 + 4× 上采样）、多掩码输出 + IoU 预测 token、歧义感知；SA-1B（1100 万图、11 亿掩码）；zero-shot 迁移与 "everything mode"（32×32 网格点提示）。
8. **SAM2**：Hiera 分层编码器、memory attention + memory bank（历史帧 + prompted 帧）、流式视频分割与掩码传播；SAM 2.1 的改进。
9. **SAM3（2025.11）**：从"promptable segmentation"到"**promptable concept segmentation**"——用名词短语/示例做概念提示，检测+分割+跟踪统一，配套 SA-Co 基准；开集概念分割能力较前代大幅提升。这是当前最值得跟的一条线。
10. **开放词汇检测**：CLIP 的图文对齐、GLIP（把检测当 phrase grounding）、Grounding DINO（深早期融合 + 文本提示）、YOLO-World（重参数化的开放词汇 YOLO）。
11. **自监督 backbone**：DINOv2/v3（Gram anchoring、高分辨率稠密特征）、MAE；用冻结特征 + 轻量 head 的做法（线性探测、ViT-Adapter）。

**拓展了解**

- Mask2Former/Mask DINO 在视频与全景上的统一；
- EoMT（CVPR 2025，"Your ViT is Secretly an Image Segmentation Model"，纯 encoder 的 mask transformer）；
- VLM 直接做定位（Qwen2.5-VL、Florence-2、Molmo 的 grounding 能力）；
- 3D 高斯/NeRF 与分割的结合、开放世界 3D 检测。

### 5.3 推荐资源

- **论文**（精读 7 篇 + 泛读 5 篇）：DETR（2005.12872）、Deformable DETR（2010.04159）、DAB-DETR（2201.12329）、DN-DETR（2203.01305）、DINO（2203.03605）、RT-DETR（2304.08069）、SAM（2304.02643）；泛读：Mask2Former（2112.01527）、Grounding DINO（2303.05499）、SAM2（2408.00714）、SAM3（2511.16719）、DINOv3（2508.10104）、D-FINE（2410.13842）。
- **教程**：DETR 官方 Colab（一步步看匹配与 loss 的实现）：<https://github.com/facebookresearch/detr>
- **教程**：李沐「DETR 论文精读」B 站；Hugging Face 的 Object Detection / Segmentation 任务页（`DetrForObjectDetection`、`Mask2Former` 用法）。
- **教程**：SAM2 官方 demo 与 notebook：<https://github.com/facebookresearch/sam2>
- **仓库**：`transformers`（DETR/RT-DETR/GroundingDINO/SAM2 统一 API，最适合做基线）
- **仓库**：`rf-detr`（Roboflow，实时检测 Transformer 的强基线）：<https://github.com/roboflow/rf-detr>
- **仓库**：`YOLO-World`、`GroundingDINO`、`segment-anything`
- **仓库**：`supervision`（标注/框/掩码可视化，做流水线 demo 极快）

### 5.4 实操作业

**作业 1：手写 mini-DETR（16h）**

ResNet18 + 3 层 encoder/decoder + 100 query，自己实现：正弦位置编码、`scipy.optimize.linear_sum_assignment` 匈牙利匹配、分类 CE + L1 + GIoU 的组合损失。在 VOC 上训练 50 epoch。

- 通过线：训练/验证 loss 正常下降，mAP@0.5 ≥ 0.25（**不追精度，追"机制正确"**）。
- 对照实验：把匈牙利匹配换成"固定 grid 分配"，观察是否崩溃——理解匹配为什么不可省。
- 交付：代码 + 收敛曲线 + 一页分析（DETR 慢在哪、如果只给你 1 张卡怎么加速）。

**作业 2：RT-DETR / D-FINE 实战（10h）**

在阶段二作业 3 的自建数据集上训练 RT-DETR-l 或 D-FINE-S，与 YOLO11s 对比：mAP、APs、延迟（T4 或本地 GPU）、训练 epoch 数、显存。

- 交付：对比表 + 选型结论（端到端模型在什么条件下值得选）。
- 验收：能解释 RT-DETR 的 query selection 比 DETR 的随机 query 好在哪。

**作业 3：文本→框→掩码流水线（10h）**

搭 `Grounding DINO / YOLO-World → SAM2` 流水线：输入自然语言 prompt（如 "scratch on metal surface"），输出框 + 像素掩码。在 20 张自建图上跑，评估零样本可用性；再用 SAM2 的视频模式处理一段 10s 视频，统计 ID 切换次数。

- 交付：`tools/openvocab_demo.py` + Gradio 界面 + 评估表（零样本 vs 微调后的差距）。
- 验收：能说清 "检测式开放词汇" 与 "概念分割（SAM3）" 的差异与适用场景。

**作业 4：论文简报（4h）**

选 1 篇（SAM3 / DINOv3 / D-FINE），按"问题-假设-方法-实验-局限"五段写 1 页笔记，并在组会式口述 5 分钟（录音自查）。

### 5.5 验收标准

- 能推导匈牙利匹配的代价矩阵构造，并解释"一对一"与"一对多"分配的利弊；
- 能说清 DETR → Deformable → DN → DINO 每一步在解决什么具体问题；
- 能独立跑通 SAM2 的点/框/视频提示，并解释 memory bank 的作用；
- mini-DETR 能收敛，且你能指出它比官方 DETR 差在哪几处工程细节。

---

## 6. 阶段五｜工程化：部署、量化、数据闭环与前沿（20h / 4 周）

### 6.1 核心目标

把模型变成能上线的服务；建立"数据-模型-评估"的闭环意识；形成可持续的前沿跟进机制。**这一阶段决定你是"能训模型"还是"能做项目"。**

### 6.2 必学知识点

**核心掌握**

1. **导出**：PyTorch → ONNX（opset 17、dynamic axes、NMS 是否入图）、`onnxsim` 简化、常见不支持的 op（可变形注意力、自定义 RoIAlign）及绕法；Ultralytics/MMDet 的 export 差异。
2. **推理加速**：ONNXRuntime（CPU/GPU EP）、TensorRT（FP16 / INT8 PTQ + 校准集、`trtexec` 压测）、OpenVINO（Intel CPU）；batch/分辨率对吞吐的影响曲线。
3. **量化掉点分析**：敏感层定位、逐层对比 FP32/INT8 的 cosine 相似度、混合精度（部分层保 FP16）、QAT（了解）。
4. **前后处理一致性**：letterbox 的 padding 值/缩放比、坐标还原、NMS 阈值、类别顺序——**导出后掉点 80% 来自这里，不是模型**。
5. **服务化**：FastAPI + uvicorn、批处理与动态 batching、GPU 显存池化、健康检查、Docker 镜像瘦身、日志与耗时打点（p50/p95）。
6. **训练工程**：DDP、梯度累积、`channels_last`、`num_workers/persistent_workers`、数据加载瓶颈定位（`nvidia-smi` + profiler）、实验管理（hydra + wandb）、数据集版本化（DVC/LFS）。
7. **数据闭环**：主动学习（熵/边缘采样、core-set）、半自动标注（SAM 预标注 + 人工修正）、难例挖掘、合成数据（Copy-Paste、Blender、扩散模型生成缺陷）。
8. **业务评估**：固定过杀率下的漏检率、按 slice（尺度/光照/类别）分层评估、置信度阈值选择（PR 曲线 + 业务成本矩阵）、模型卡（Model Card）。
9. **前沿地图（2025–2026）**：开放词汇/概念分割（SAM3）、实时端到端检测（D-FINE/DEIM/RF-DETR/YOLO26）、自监督稠密特征（DINOv3）、VLM 定位、视频分割跟踪、3D/多模态融合。

**拓展了解**

- 剪枝/蒸馏（LD、FGD）、NAS；
- 边缘部署（Jetson Orin、RK3588、NPU 工具链）；
- 联邦学习/隐私场景下的检测；
- 检测的不确定性估计与拒识。

### 6.3 推荐资源

- **教程**：TensorRT 官方 Developer Guide + `trtexec` 文档；ONNXRuntime 官方 Performance Tuning。
- **教程**：Ultralytics「Export」与「Benchmark」模式文档（最快的端到端导出体验）。
- **论文**：Grounding DINO（2303.05499）、GLIP（2112.03857）、SAM3（2511.16719）、DINOv3（2508.10104）；综述 *Object Detection with Multimodal Large Vision-Language Models: An In-depth Review*（2025）。
- **仓库**：`onnxruntime`、`TensorRT`、`openvino`、`triton-inference-server`
- **仓库**：`FiftyOne`（slice 评估与难例库）
- **仓库**：`label-studio` / `CVAT`（半自动标注闭环）
- **仓库**：`Anomalib`（无监督异常检测，工业缺陷的必看工具箱，阶段六进阶会用）：<https://github.com/openvinotoolkit/anomalib>

### 6.4 实操作业

**作业 1：端到端部署（8h）**

把阶段四作业 2 的最优模型导出 ONNX + TensorRT（FP16 与 INT8 PTQ），写 benchmark 脚本：p50/p95 延迟、FPS、显存、mAP 掉点。要求 FP16 掉点 ≤ 0.3 AP，INT8 掉点 ≤ 1.5 AP。

- 交付：`tools/export.py`、`tools/benchmark.py`、对比表、3 个踩坑记录。
- 验收：能定位掉点来自"量化 / 导出 / 前后处理"中的哪一类，并给出证据（逐层 cosine、单图 diff）。

**作业 2：服务化（4h）**

FastAPI 包一层 `/predict`（支持 base64 与 multipart），Gradio 做前端，Dockerfile 构建可运行镜像，压测 100 次请求给出 p95。

**作业 3：数据闭环（5h）**

用 FiftyOne 建 500 张图的难例库：按类别/尺度/亮度切片评估，找出最差 slice；针对它补数据或加增强，重训并验证提升（要求有对照）。

- 验收：能画出"最差 slice 的 AP 从 x 提升到 y"的证据链。

**作业 4：前沿简报（3h）**

写 2 页"2025–2026 检测/分割趋势"：3 篇论文 + 2 个开源项目，每篇给"解决什么问题 / 核心 trick / 我能怎么用"。在团队内讲 10 分钟。

### 6.5 验收标准

- 能在 1 天内把一个训练好的检测模型变成可压测的 HTTP 服务；
- 能解释 ONNX 与 TensorRT 掉点的典型来源，并有一份自己的排查清单；
- 能设计一个"数据→训练→评估→补数据"的闭环，并用实验证明它有效；
- 对 2025–2026 的 5 个关键词（概念分割、NMS-free、DINOv3 特征、VLM 定位、分布回归）能各讲 3 分钟。

---

## 7. 阶段六｜综合项目：工业表面缺陷检测与分割系统（40h / 8 周）

### 7.1 选题

**主推：PCB / 金属表面缺陷的"检测 + 分割 + 部署"一体化系统。**

理由（务实版）：

- 数据公开可得、规模适中（DeepPCB 1500 张、PKU-Market-PCB 693 张），不用等标注；
- 天然具备工业界的三个难点：**小目标、极端长尾、样本极少**；
- 框（定位）与掩码（面积/形态）都有业务价值，能把阶段二、三、四的技术全用上；
- 可完整覆盖"数据—训练—调优—评估—部署"全流程，简历上能讲 20 分钟。

**备选（按兴趣换，技术栈不变）**：

| 备选 | 数据 | 特点 |
|---|---|---|
| 遥感建筑/道路提取 | LoveDA、WHU-Building | 大幅面、切片推理、域偏移 |
| 街景全景分割 | Cityscapes | 多任务、实时性要求 |
| 医学息肉/眼底分割 | Kvasir-SEG、DRIVE | 极小样本、类别不平衡、可解释性 |
| 货架商品检测 | RPC、SKU-110K | 密集小目标、计数 |

### 7.2 技术栈

- **训练**：PyTorch 2.x、torchvision、timm；对照框架 MMDetection / Ultralytics
- **数据**：albumentations、CVAT（含 SAM 交互标注）、FiftyOne（分析）、pandas（统计）
- **实验**：hydra + wandb、Git + DVC（数据版本）
- **模型**：YOLO11/RT-DETR（检测）、U-Net/SegFormer（分割）、SAM2（预标注与对比）
- **部署**：ONNX → TensorRT FP16、FastAPI + Gradio、Docker
- **可选**：Anomalib（无监督异常检测对照）、Label Studio

### 7.3 实现步骤（8 周 × 5h）

| 周 | 任务 | 交付物 | 通过标准 |
|---|---|---|---|
| W1 | 需求与指标定义：缺陷类别、业务指标（漏检率/过杀率）、延迟预算、验收协议 | 一页 PRD | 指标可量化、可复现 |
| W2 | 数据工程：下载、去重（pHash）、清洗、**按板子/批次划分**（防泄漏）、EDA | 数据卡 + 划分脚本 | 训练/测试无同板泄漏 |
| W3 | 标注：CVAT 标 150–200 张，其余用 SAM2 预标注 + 修正；统计标注一致性 | 标注集 + 规范文档 | 双人复标 IoU > 0.85 |
| W4 | Baseline：YOLO11s / Faster R-CNN 两条线，跑通训练-评测-可视化 | baseline 报告 | mAP@0.5 ≥ 0.55 |
| W5 | 调优：分辨率、增强（Mosaic/Copy-Paste 稀有类）、损失（Focal/WIoU）、TTA；做消融表 | 消融表 + 最优 config | 较 baseline +5 AP |
| W6 | 分割支线：检测框裁剪 → 轻量 U-Net 分割缺陷区域（或直接 Mask R-CNN 一路），评 IoU | 分割模型 + 面积统计 | 缺陷 IoU ≥ 0.55 |
| W7 | 部署：ONNX/TensorRT FP16、FastAPI + Gradio、Docker、压测 | 可运行服务 | 单图 p95 < 50ms（GPU） |
| W8 | 复盘：技术报告（10 页）、模型卡、复现脚本、README、Demo 视频 | 仓库 + 报告 | 他人按 README 能复现数字 |

### 7.4 关键工程细节（决定项目成败）

1. **划分必须按"板子/批次/场景"**，不能按图随机划分——同一块板的缺陷高度相似，随机划分会让指标虚高 10+ AP。
2. **稀有类优先**：先统计每类实例数，<50 的类单独做 Copy-Paste 增强与重采样，否则 mAP 被多数类掩盖。
3. **小目标**：缺陷常只有十几像素，优先加 P2 层或提高输入到 1024，SAHI 切片推理作为兜底。
4. **评估要分层**：报告 mAP@0.5、APs、per-class AP、固定过杀率下的漏检率——只报一个 mAP 在工业界会被追问。
5. **推理一致性**：训练与部署的 letterbox、归一化、颜色通道必须完全一致，写单测比对同一张图的输出差异 < 1e-4。
6. **可解释性**：输出热力图/Grad-CAM 或掩码叠加，缺陷检测的客户一定要看"模型在看哪里"。

### 7.5 进阶方向（做完主线再挑 1–2 个）

- **无监督异常检测对照**：PatchCore / EfficientAD / WinCLIP，在"只有 OK 样本"的场景下与有监督方案比召回率与标注成本；
- **少样本**：SAM3 概念提示 + 10 张样本微调，量化"标注量 vs 精度"曲线；
- **生成式数据增广**：用扩散模型/Blender 合成缺陷，验证在真实测试集上的增益（注意 domain gap）；
- **边缘部署**：Jetson Orin / RK3588，INT8 + 多流推理，给出功耗与吞吐；
- **主动学习闭环**：不确定性采样 → 人工只标 5% → 重训，画出"标注预算-精度"曲线；
- **多模态**：可见光 + 红外/深度图融合，处理反光与低对比缺陷；
- **论文化**：把"稀有类 Copy-Paste + 分布回归头"的组合做成消融充分的短论文，投 workshop。

---

## 8. 资源总表（精选，不要贪多）

| 类型 | 资源 | 用途 |
|---|---|---|
| 教程 | CS231n（cs231n.github.io） | 检测/分割的直觉与历史 |
| 教程 | 《动手学深度学习》d2l.ai（中文） | 卷积/转置卷积/语义分割基础 |
| 教程 | 李沐「论文精读」B 站 | Faster R-CNN / YOLO / DETR 入门最快 |
| 教程 | 同济子豪兄 MMDetection 系列（B 站） | 中文实操，配置体系 |
| 教程 | Ultralytics Docs | 最快跑通训练-评测-导出 |
| 书 | Szeliski《Computer Vision: Algorithms and Applications》2nd（免费） | 传统方法全景 |
| 书 | Prince《Understanding Deep Learning》（免费） | 训练细节与理论补课 |
| 论文 | Faster R-CNN / FPN / Focal Loss / FCOS / ATSS | 检测主干必读 |
| 论文 | DETR / Deformable DETR / DN-DETR / DINO / RT-DETR | 端到端范式必读 |
| 论文 | U-Net / DeepLabv3+ / Mask R-CNN / SegFormer / Mask2Former | 分割必读 |
| 论文 | SAM / SAM2 / SAM3 / DINOv3 / Grounding DINO | 基础模型与开放词汇 |
| 仓库 | mmdetection / mmsegmentation | 工业界标准框架，读配置学工程 |
| 仓库 | ultralytics | 快速基线 + 部署一条龙 |
| 仓库 | detectron2 / torchvision references | 干净的参考实现 |
| 仓库 | sam2 / segment-anything / rf-detr / YOLO-World | 前沿能力直接调用 |
| 仓库 | FiftyOne / supervision / SAHI / Anomalib | 分析、可视化、切片推理、异常检测 |
| 数据 | COCO / VOC / Cityscapes / ADE20K / DeepPCB / Kvasir-SEG | 从通用到垂直 |

---

## 9. 避坑清单与每周节奏

### 9.1 十个高频坑

1. **用 test 调参**，或按图随机划分导致数据泄漏（多帧视频、同板缺陷）——指标虚高，上线崩盘。
2. **只看 mAP**，不看 per-class AP 与 PR 曲线——长尾类被平均掉，业务上就是漏检。
3. **一上来读 30 篇综述**——精读 12 篇主线足够，其余靠"用到再查"。
4. **抄配置不改**——每个超参至少单独改一次并记录，否则永远不知道它在干什么。
5. **忽略 baseline 与延迟**——工业选型是"精度-速度-成本"三角，不是刷榜。
6. **跳过可视化**——90% 的 bug 在数据解析与坐标变换，不在模型。
7. **盲目复现 SOTA**——优先官方 repo + 预训练权重 + 官方训练配方，复现失败多半是配方缺失。
8. **把时间全花在训模型**——数据分析与错误分析的投入产出比高 5 倍。
9. **直接拿框架 `val` 的数字对外**——增强/TTA/阈值不同，数字不可比。
10. **环境地狱**：mmcv 与 CUDA/torch 版本强绑定，建议每个项目一个 Docker 或 conda 环境，并锁版本。

### 9.2 每周 5 小时的分配模板

- **1.5h**：读论文/教程 + 写笔记（一篇一页：问题/假设/方法/实验/局限）；
- **3h**：写代码、跑实验（尽量放到一个连续时段，避免环境切换成本）；
- **0.5h**：复盘——更新实验记录表（改了什么、指标变化、下一步假设）。

> 关键：**每周必须有可运行的东西产出**，哪怕只是"跑通了一个新 baseline"。纯看视频的周等于没学。

### 9.3 实验记录表模板（每阶段复用）

| 日期 | 实验 ID | 改动（单一变量） | mAP/mIoU | 延迟 | 结论/下一步 |
|---|---|---|---|---|---|
| | exp-001 | baseline | | | |

### 9.4 前沿跟进机制（每周 30 分钟，长期）

- 固定看 3 个来源：`Papers with Code` 的 detection/segmentation 榜、`Hugging Face Daily Papers`、CVPR/ICCV/ECCV 的 best paper 候选；
- 每篇只回答三个问题：解决什么真问题？核心 trick 能否迁移到我的场景？复现成本多大？
- 每季度做一次"技术雷达"更新：把新方法分成"可用 / 观望 / 淘汰"三档，写进 `docs/radar.md`。

---

## 10. 一页速查：什么时候该学什么

| 你现在的状态 | 下一步 |
|---|---|
| 能跑通 YOLO demo，但说不清 loss | 回阶段二作业 1，手写 RetinaNet |
| mAP 上不去，不知道改哪 | 阶段二作业 4 + 阶段五作业 3（错误分析/切片评估） |
| 想做分割但只会调库 | 阶段三作业 1，手写 U-Net 并自写 mIoU |
| 想跟前沿但读不懂 DETR | 阶段四作业 1，手写 mini-DETR |
| 模型训好了但上不了线 | 阶段五作业 1 + 2 |
| 要找工作/做项目 | 直接进阶段六，边做边补前面缺的 |
