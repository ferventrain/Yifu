# LSA-DL v2 验收记录（进行中）

对应任务书：`S:\napari-unet-workflow.md` v2.0。旧 `lsa`/RF 入口保留；新工作流位于 `lsa_dl`，状态在 `<workspace>/lsa_dl/`，不改旧 `lsa` 状态。

## 已实测（2026-12-21，本机）
- 核心自动化：`tests/test_lsa_dl_selection.py tests/test_lsa_dl_workbench.py` → **8 passed in 14.87s**
  - 三 ROI：标注→冻结快照→训练 v0001→三块完整预测→确认参考 r0001→更新 r0002→C 加笔画训练 v0002→同网格新增/丢失差异→回滚 v0001→草稿保存→重载→从 v1 分叉 v0003→恢复草稿；旧参考不变。
  - 后台 `TrainingTask`：同步快照、迟到笔画不进当前版本、重复启动被拒、取消长任务不产生半成品。
  - 自动选区 toy 有/无 overview；画布移出/找回不丢标注；真实 foundation 权重初始化兼容；版本导出清单。
- v2 UI 持久回归（缩小的 toy 网络）：
  - `test_v2_deep_workbench_ui_confirm_guard_and_background_train_smoke` → **1 passed in 23.65s**：确认门禁、后台训练、后台预测刷新、确认 r0001、槽位切换。
  - `test_v2_deep_workbench_ui_stop_button_cancels_without_version` → **1 passed in 19.56s**：UI 停止后取消、无半成品版本、按钮复位。
  - 合并回归（核心 9 项 + v2 UI 2 项）：**`11 passed in 29.44s`**（2026-12-21，最终代码状态；含初始化切换分支测试与 v2 UI 基础功能）。
  - 全仓库 LSA 旧流程 + v2 回归：`tests/test_lsa_core.py tests/test_lsa_ui.py tests/test_lsa_smart_next.py tests/test_lsa_dl_selection.py tests/test_lsa_dl_workbench.py` → **`59 passed in 160.38s`**（旧入口与 v2 均无测试回归；共含 3 个 v2 UI 测试）。
- 真实 YF2026072101 overview 选区（只读）：`ch0` 3 块 0.37 s、`ch1` 3 块 0.38 s、`ch1` 9 块 0.21 s；均从 36 个分层候选取得，选定块唯一、`tissue_confirmed=True`。
- 真实 foundation 初始化：`student_encoder.*` 载入 v2 MONAI 3D U-Net；`kept=140`，`dropped=8`（全部 `model.2.*` 分割输出头重建），`missing=8`，`newly_initialized=8`，参数 18,368,016，CPU 初始化约 10.6 s。
- 真实块默认 U-Net 工程烟测（临时工作区，**合成块内方框标注，不代表质量**）：
  - 1 块 `ch1 z0026_y0007_x0001`、1 epoch：训练 10.64 s，预测 1.12 s；GPU 峰值训练 0.35 GB / 预测 0.21 GB；输出 `(32,512,512)`。
  - 3 块（`ch1` 自动选 3 块）、1 epoch：训练 11.09 s，三块完整 3D 滑窗预测合计 3.14 s；GPU 峰值 0.35/0.27 GB。
  - 真实块预训练初始化训练（1 块、1 epoch、合成标注）：kept=140/dropped=8 后训练 11.41 s、GPU 峰值 0.35 GB，成功保存 v0001（仍不代表微调质量）。
- 真实 overview v2 UI 首版隐藏窗口加载：`ch1` 9 槽、9 个按钮、4 层（原图/训练标注/预测/参考差异），截图 `v2_workbench_real_overview.png`（`V2_UI_REAL_SMOKE_OK`）。
- toy 隐藏窗口冒烟：槽位缩略图、移出/找回、UI 训练→预测刷新→确认→再训练→回滚自动闭环（`UI_LOOP_SMOKE_OK`）、确认门禁（`CONFIRM_GUARD_SMOKE_OK`）。

## SAM 框选预览（2026-12-22，本机）
- 新增独立 `sam_preview.py`（micro-SAM `get_sam_model` 包装）：灰度切片→RGB、XYXY 框坐标限制、3 个 SAM 候选按分数排序并过滤空候选、同 slice 重新用 embedding。
- 自动化：`tests/test_lsa_dl_sam.py` → **2 passed in 6.47s**；三种 v2 核心/选区/SAM（`test_lsa_dl_workbench.py test_lsa_dl_selection.py test_lsa_dl_sam.py`）→ **11 passed in 15.31s**；`tests/test_lsa_ui.py -k v2` → **6 passed, 15 deselected in 38.52s**。
- 加入 SAM 后完整 LSA 旧流程 + v2 套件：`tests/test_lsa_core.py tests/test_lsa_ui.py tests/test_lsa_smart_next.py tests/test_lsa_dl_selection.py tests/test_lsa_dl_workbench.py tests/test_lsa_dl_sam.py` → **66 passed in 152.73s**（2026-12-22，含训练前预检）。
- 新 UI 回归用 fake SAM 验证：当前层矩形自动出预览、不改训练标注/版本/参考；`换个候选`；改框自动重算；`采用为阳性/阴性` 只写对应训练标注；非当前层采用按钮禁用；切回预览清除 SAM helper layers；快速连续改框时旧结果不会覆盖新框。
- 真实 `vit_b_lm` 只读冒烟（复制真实 state 到临时工作区，真实 ROI `z0039_y0001_x0002`，shape `32×512×512`，z=16，框 `[96,96,416,416]`）：首次加载+embedding+预测到界面 **6.407 s**；同层换框到 `[120,120,400,400]` 从发事件到结果界面 **0.203 s**，`_image_key` 保持同一 ROI/z；返回 3 个非空候选（面积 37,805 / 56,588 / 22,220 px）；预览后 `annotation_after_preview=0 / versions=0 / refs=0`。**只验证了 API/UI 接线和速度，未让人眼判定分割质量；未点采用、未在真实工作区写任何训练标注。**
- 尚未做：真实鼠标拖动/缩放框的交互验收、3D 传播/3D 框、大块全量预测、边界/异常候选的视觉验收；SAM 只作为人工标注辅助，不自动训练。

## 训练前预检（2026-12-22 11:05）
- 故障现场只读核查：真实工作区 `active_version=None / versions={} / references={}`；`working/annotations` 下 6 个 zarr 全为 `32×512×512 uint8`，逐体素统计 **全部 0**；`ui_error.log` 不存在；Windows Application 事件与 CrashDumps 没有 10:54–10:56 的新 python 崩溃记录。
- 用真实 state/annotations 的临时副本复现了 3 条路径：预览直接点训练、进入标注后点训练、先真实 SAM 预览再点训练；三条都得到 `WorkbenchError(no_annotations)`（后台任务耗时 2.49 s / 2.76 s / 0.04 s），手动事件循环和真实 `napari.run()` 事件循环进程均继续存活、退出码 0；未能复现“点击训练后窗口自己关闭”。先前的后台失败已被 UI 捕获并显示“训练失败：没有任何有效训练标注…”，不是 U-Net 进入模型后的崩溃。
- 改动：`DeepWorkbench.start_training()` 在创建 `TrainingTask` 前检查标注全空/只有一类，提前抛结构化 `no_annotations` / `need_both_classes`；UI 立即提示且不设置 `_task`。新增核心/UI 回归（无标注与单类预检、预览/标注模式点训练窗口仍存活、`ui_runtime.log` 中 train_click requested/rejected 落盘），完整套件 **66 passed in 152.73s**。
- 正式入口新增 `<workspace>/lsa_dl/ui_runtime.log`（生命周期记录）+ `faulthandler` 致命错误日志（仅 app 入口启用，测试默认关闭）。**窗口关闭根因尚未被日志证实**；若再次发生，优先取 `ui_runtime.log` 和 `ui_error.log`。

## 稀疏标注训练优化（2026-12-22 12:35）
- 现场诊断（v0001/v0002，真实工作区只读）：v0002 在 9 个 ROI 的偶数 Z 层平均阳性面积 29.7%、奇数层 75.0%（比 1.85–3.18），相邻层 IoU 0.351；标注只落在偶数层（z=6/16/24），奇数层没有 loss。原图 Z 均值仅 0.22–0.25 平缓变化；但模型在恒定输入上仍有奇偶差，3D U-Net 的 `ConvTranspose3d(stride=2,k=3)` 解码器存在棋盘格偏置。训练量也低：1 ROI×1 patch/epoch×40=40 次更新。
- 改动：默认 `upsample_mode=interpolate_conv`（三线性插值+普通 Conv3d，替换 stride-2 转置卷积上采样）；新架构不套用旧转置卷积核，重初始化 8 个上采样参数项；加载版本始终用该版本自身 `meta.model_config`（旧版本仍 transposed）；同架构同初始化时严格 warm-start 当前父版本权重（`init.resumed_from`），旧架构到新架构首次记录 `init.architecture_reset_from` 且不复用旧权重。每 epoch 每 ROI 默认 8 个 patch，按阳/阴性锚点 50/50、中心抖动、XY 翻转/90°旋转/轻度亮度抖动；masked focal BCE+soft Dice 内按阳性/阴性分别归一化；默认 epochs 80。
- 自动化：`tests/test_lsa_dl_workbench.py` **11 passed in 14.53s**，`tests/test_lsa_ui.py -k v2` **7 passed in 41.92s**；完整旧 LSA + v2/SAM 套件 **69 passed in 153.50s**。新增覆盖：新旧上采样结构与 state_dict 形状一致、旧版本按自己的转置解码器加载、新架构首次重置但不丢 parent、同架构严格 warm-start（lr=0 时学习参数与父版本完全一致，仅 BN buffer 变化）、多 patch 步数、稀疏阳/阴锚点采样。
- 真实工作区副本训练试验（临时目录，未写生产工作区；真实当前有标注的 3 个 ROI；v0003）：80 epoch × 8 patch/ROI，24 步/epoch，约 **51 s**，loss 0.2718→0.0032。相邻 Z 层 IoU：v0002 **0.31–0.38** → v0003 **0.87–0.91**；奇/偶层阳性面积比 **1.85–3.18** → **1.03–1.10**。z0039/z0047 的阴性特异度 1.0；z0012 的 z=6/16/24 阴性特异度 0.505/0.818/0.869，阳性 recall 1.0。**不足**：三块仍预测 53–60% 体素为前景，z6 特异度低，标注仍只在偶数层；不能把这次优化当作分割质量验收，必须人眼看预测并继续补 1/2（优先稀疏区域的边界/背景及奇数层）。

## 标注闪退修复：pandas 延迟导入（2026-12-22 13:40）
- 现场真实 `lsa_dl/ui_runtime.log` 的 13:15/13:18 两次致命栈都在 `viewer.add_labels`（`ui.py` `_load_current` → `napari.layers.labels.labels.__init__` → `layer_utils._validate_features` → `_LazyPandas.__getattr__` → `import pandas`），`faulthandler` 输出 **Windows fatal exception: stack overflow**；没有 `ui_error.log`、事件日志无 Python 崩溃事件，故此前的普通异常钩子抓不到。
- 程序化复现：复制真实 state 到临时目录，在 headless 直接 `dock.annotate_mode_button.click()` 不崩；同一个 `WorkbenchDock` 在真实 `napari.run()` 事件循环里由 `QTimer` 调同一点击，稳定复现 `EXIT=-1073741819`，点击前 `pandas` 不在 `sys.modules`。`tests/test_lsa_ui.py` 顶层 `sklearn` 已提前导入 pandas，因此旧测试没有触发。
- 修复：`ui.py` 模块导入阶段预加载 pandas（早于 Qt 事件循环）；用同样 fresh-process/真实 runloop 脚本重跑 `EXIT=0`（pandas 已预加载），窗口进入 annotate 后四层都在。在用户真实工作区启动正式入口，用 CUA 通过窗口控件实际点「标注当前 ROI」→「预览 9 槽」→「标注当前 ROI」，进程保持运行且层列表显示 `DL 训练标注/当前预测/参考差异/原图`；用户窗口保留在标注模式供继续操作。
- 回归：新增 `test_v2_ui_annotate_in_fresh_process_real_runloop_does_not_crash`（独立子进程、真实 napari.run、无 pre-import pandas 环境），完整套件 **70 passed in 167.61s**。

## 边界切片上下文 padding（2026-12-22 15:10；2026-12-23 已撤回默认）
- 真实 `v0003` 逐 Z 统计：9 个 ROI 前 4/后 4 层平均阳性面积 **0.928**、中间 **0.363**，多块前 3 层约 0.99；当前工作标注只覆盖 z=6/14/16/22/24，边界 z=0–2/29–31 无标注/无 loss。原 `predict_roi` 的 `np.pad` 仅用于 stride 对齐：真实 block `32×512×512` 对 factor 8 整除，pads=[0,0,0]，未执行任何填充；问题来自卷积零边界上下文 + 边界无监督 + Z 窗 32 无额外上下文。
- 试验（只读模型，对 v0003 三个 ROI 重算）：原态边缘均值 0.91–0.97；Z 两端 reflect pad 16 + full-Z=64 窗 + 裁回后边缘均值 0.12–0.36，同模型在标注点阳性 recall 仍 0.998–1.0；但中间层平均前景也从约 0.21–0.46 降至 0.03–0.18，说明它是整体更保守的上下文变化，**不是经金标准证明更准确**。仅边缘银标准缺失，需用户眼睛验收；后续应在边界层补标 1/2。
- （历史试验，已被下节修正）曾把 `inference_context_pad_zyx=[16,0,0]`、`inference_full_z_window=True` 设为默认；预测侧车 `<roi>.inference.json` 记录设置摘要/shape，旧缓存 sidecar 缺失触发启动后台重算，`export_version` manifest 记录 inference 设置。v0003 上真实更新后 9 ROI 边界均值 **0.928→0.239**，中间 **0.363→0.164**；标注体素计数未变。该改动应视为被 2026-12-23 v0007 对照推翻。

## 2026-12-23：撤回错误上下文 padding，v0007 首层问题定位
- 用户标到 v0007 后仍见靠前切片误分割增多：protocol-1 预测 v0007 时 first5 平均前景 0.120、中间 0.046、last5 0.042；z0021_y0013 的 z2/z3 阴性特异度仅 0.251/0.242，z0012_y0006 的 z2/z3 为 0.293/0.143。
- 对照（只读同一 v0007 权重，临时推理）：无上下文 pad + 32 层窗时，三块示例 ROI 的 z2–z4 预测前景≈0、阴性特异度 1.0；z0012_y0006 的 z10 仍有个别过预测（特异度 0.102），但边界 z2–z4 没问题。variant sweep（pad4/8/16 × tiled/full-Z）没有任何 pad 同时保住所有 z 层，说明上下文 padding 与训练分布不匹配，是 inference 问题而非标注量或网络容量。
- 代码改为 `inference_protocol_version=2`、默认 `inference_context_pad_zyx=[0,0,0]`、`inference_full_z_window=False`；保留旧版本 sidecar 摘要机制；v0004–v0007 元数据中遗留的 pad16/fullz 在 protocol<2 时自动忽略。导出 manifest 的 `inference` 使用迁移后的生效设置。
- 真实工作区自动化重启后，v0007 的 9 个 `.inference.json` 全部刷新为 protocol2（pad zeros, 32 层窗）。重算后 9 ROI 均值：`first 5 slices [0.999, 0.884, 0.000, 0.000, 0.002]`、`middle 0.082`、`last5 0.025`；z2–z4 已标注阴性特异度 1.0；**只剩未标注的 z0/z1 仍大面积误报**（当前 working 标注最早从 z2 开始，z0/z1 无标注）。z0012_y0006 的 z10 等个别中间层仍有残留误分。预览叠加已自动更新为 v0007（实际窗口层名 `DL 9槽预测叠加 · v0007（只读，橙色）`、状态 9/9 完成）。

## 2026-12-23 09:25：v0008/v0009 误报带在未标注区间“搬家”
- v0008（补了 z0/1 等标签后）9 ROI 平均前景在 z17–21 达 **0.946/0.988/0.992/0.988/0.868**，而这 5 层在 v0008 快照中没有任何标签（缺失 Z 集合含 17–21）。其余已标注点基本拟合。
- 用户只在 `z0039_y0001_x0002` 的 z18 补阴性（+56,288 neg）后生成 v0009：z17–21 误报带被压掉，但 z6–11 平均前景变成 **0.270/0.514/0.648/0.631/0.428/0.112**。其中 z8/9 完全无任何标注，z7 只有 1 个 ROI 的阴性、z11 只有 1 个 ROI 阴性，更多是整片未标注区域。v0009 在已有标注体素上仍 recall≈0.99–1.0、阴性特异度多数≈0.99–1.0。
- 结论：不是网络容量或总标注体素数不够，而是当前 masked loss 把 `0=未标注` 完全排除（符合任务书协议）；未标注的 Z 层/空间区域没有梯度，补哪一层/区域就把误报推向另一个仍未被约束的相似组织区域。建议停止“追着误报带补笔触”的方式，改为在一些代表性 ROI/切片上做**稠密标注**（覆盖整个视野的阳性结构和明确阴性背景，并覆盖未被标注的 Z 层）；或需用户明确同意后增加可选的未标注弱负样本/一致性正则以利用未标注区域。**截至本条未改动训练损失或标签。**

## 2026-12-23 09:36：对照 `3D_UNet_SPARSE_ANNOTATION_GUIDE.md`
- 指南核心（其正式 V2）：**slice-level sparse supervision**——只要某个 z 层有任意 label 1/2，该层**所有未涂体素（label0）都作为背景参与 loss**；完全没涂过的 z 层才全部 ignore；target=(mask==1)，层激活权重按整层广播。其 V3 正是改用纯体素 `mask>0` ignore，结果显式标注 Dice 0.89 但 layer precision 0.027，被拒绝。我们当前 `workbench.py` 的 `mask=y>0` 纯体素 masked focal BCE+Dice 属于指南中被否决的 V3 语义，这解释了 v8/v9 的误报带搬家。
- 其它差异：指南使用 `SimpleUNet3D(base_channels=8)` 随机初始化、不加载基础权重；训练 crop 48×128×128，70% 概率围绕 label1 否则随机 crop，z/y/x 翻转+xy swap+gamma；每 z 层 1–99.5% 归一化；固定 12 训练/4 验证、验证用 layer Dice/P/R 并优先控假阳性。我们当前是 MONAI 3D U-Net 32..512 + foundation 初始化，整块 1–99% 归一化，50/50 正负笔触锚点，XY 翻转/旋转，无固定验证集。两者不是只差 loss 一行。
- 只在临时副本试过把 loss 换成 slice-active 权重 + 70% 正样本/否则随机 crop（未保留改动）：v0009 标签上 z6–11/边界误报被压掉、已标层背景 acc 高；但在完全无标注的 z19–21 出现新整层过预测带（9 ROI 均值 0.86–0.95），同时原阳性 recall 从≈1 降到若干层 0–0.9。说明在我们的数据/架构/覆盖下只换 loss 会再次把问题搬到未激活层，不能直接上生产。应连同激活层覆盖（每 ROI 每 3–6 层至少一标）、逐层归一化/增强、固定验证一起对齐后再切换；本轮真实生产代码/模型/标签均未改。

## 2026-12-23 10:00：正式切换为 slice-level sparse supervision，并改标注界面
- `workbench.py` 当前默认 `loss=slice_active_focal_dice_v2`：`active_slices=np.any(arr>0,axis=(1,2))` 按 ROI 的 Z 层计算；`_crop_sparse_patch` 返回广播到整层的 `layer_weight`；加权 focal BCE(gamma=2)+soft Dice 按 w 归一，target=(y==1)，label0 与 label2 在已激活层都作背景，整个未激活层 w=0（ignore）。采样对齐指南：70% 围绕随机 label-1 体素，否则随机 crop（并有中心抖动、XY 翻转/90° 旋转/轻微亮度扰动）。旧版本 v0001–v0009 权重/快照/预测保持不变，只有后续新训练用新 loss。
- `ui.py`：`DL 训练标注` 设明确配色（1=红阳性，2=蓝难负样本，0透明）；新增 `slice_status_label` 实时显示 `z=… 已激活/未激活 · 已激活 n/32 层 · 未激活层: …`；监听 annotation layer `events.data` 与 viewer `current_step`，画第一笔或滚动 Z 时即时更新；切回预览清空该行。训练状态提示与 README 同步改为“已激活层未涂 0 全按背景、未激活层整层忽略”。
- 自动化：新增 `test_slice_activation_supervises_whole_active_layer_and_ignores_unpainted_layers`（验证 label0/2 在已激活层权重=1、纯 label2 层也激活、未激活层 w=0、无正锚点 ROI 的随机 crop 回退）和 `test_v2_ui_slice_activation_indicator_reflects_whole_slice_semantics`（验证激活/未激活文本、刷新/绘画后从3→4层、预览清空）。完整旧 LSA + v2/SAM 套件 **74 passed in 185.45s**。
- 真实桌面：关闭旧进程后重启正式入口；进入「标注当前 ROI」（当前 ROI `z0039_y0001_x0002`，z=18）后 accessibility tree 实际显示 `z=18 已激活：本层未涂的 0 全部作为背景参与训练 · 已激活 2/32 层 · 未激活层: 0,1,...,17,19,...31`；窗口保留在标注模式供用户按新规则重新标记。旧 working 标注与 v0001–v0009 全部保留，没有自动清空；后续首次点训练将生成 v0010（warm-start v0009，新 loss 首次生效）。

## 2026-12-23 14:45：v0010 仍差的原因核对
- v0010 的标注快照与 v0009 **逐 ROI 计数完全相同**；所有 working annotation 文件最后修改时间为 09:22 或更早，而 v0010 训练在 14:42 触发。即 v0010 是在**没有重新标记**的旧 v0009 标注上切换新 loss 训练的结果。
- v0010 预测：`MEAN_PER_Z` 在 z19–21 为 **0.859/0.928/0.755**，这三个层在全部 8 个有标注 ROI 都是 inactive（整层无注释→weight0）。已激活层上 label fit 好（多数 recall≈0.9–1.0、negative specificity≈0.99–1.0），但每个 ROI 的 active layer 只有 12/4/6/8/8/2/1/1 层（合计 42/256），离指南建议的每 ROI 每3–6层激活一层仍有大量空洞。结论：v0010 仍是“不完整的层激活覆盖”，不能用它评价 slice-level loss 是否失败；需要用户先按新 UI 的 `未激活层` 提示补足激活层，再重训新版本。

## 2026-12-23 14:53：按用户要求清空 working 标注，准备重标
- 先关闭运行中的工作台，完整备份 `working/annotations` 与 `state_before.json` 到 `<lsa_dl>/backups/annotations_before_relabel_20261223_145301/`；随后清空 `working/annotations` 下 15 个 zarr、移除全部 `annotation_sha256`。旧版本 v0001–v0010 的快照/权重/预测全部保留（共10个版本），references 为空、drafts 为空；active_version 仍为 v0010。
- 重启正式入口后通过 UI Automation 进入「标注当前 ROI」，真实窗口显示 `z=18 未激活：整层 0 忽略；画任意一笔 1/2 即可激活整层 · 已激活 0/32 层 · 未激活层: 0..31`，annotation 层为空。窗口留给用户按层激活规则重新标注；下次训练默认从 v0010 warm-start 生成 v0011（若想从 foundation 重来需另行建分支）。

## 2026-12-23 15:20：修复“只画了阳性仍被要求两类标注”
- 现场核查：用户新标注的 `z0012_y0006_x0003`（pos=6745，active z=0/12/28）和 `z0039_y0001_x0002`（pos=14530，active z=0/6/17/25/31）都只有 label1、没有 label2；`ui_runtime.log` 15:12/15:19 两次 `train_click rejected error=WorkbenchError code=need_both_classes`。这是 slice-level 语义引入后遗留的旧体素级 preflight，错误地要求显式 label2。
- 修复：`train_version` 与 `start_training` 现在只要求至少一个 `label1` 阳性标注；没有阳性才抛 `need_positive`，全空为 `no_annotations`。激活层内未涂 0 与 label2 自动作为背景，label2 变成可选难负样本。UI 拒绝提示和 README 同步更新。
- 回归：`test_start_training_rejects_empty_or_negative_only_annotations_before_spawning_task`、`test_start_training_accepts_positive_only_with_implicit_active_layer_background`（仅 label1 无 label2，train 成功生成 v0001，loss=`slice_active_focal_dice_v2`）、UI 无标注阻断测试通过；重启真实工作台（新 PID）保留用户新画的 2 个块，未改它们的标注。完整套件 **75 passed in 175.93s**。

## 2026-12-23 15:35：v0011 未激活层误报，加入 Z 连续性先验
- 当前真实 v0011：仅 2 个 ROI 有标注，`z0012_y0006` active 3/32 层（z0/12/28），`z0039_y0001` active 5/32 层（z0/6/17/25/31），全部 label1、无 label2；其余 7 个 ROI 无标注。v0011 在 active 层 recall .82–.95、unpainted specificity≥.998，但均值 z19/20/21=**0.333/0.367/0.119**，这些层全 ROI inactive。
- 临时副本补实验（模拟用户每 ROI 约 10 个均匀激活层：z0012 加 label2@z4/8/16/20/24/31 → active [0,4,8,12,16,20,24,28,31]；z0039 加 z3/9/13/21/28 → active [0,3,6,9,13,17,21,25,28,31]）：train 80 epoch 31.1s，z19–21 的带消失，但在仍 inactive 的 z26 出现均值 **0.528**（9 ROI 0.33–0.73）的整层误报带。说明在“当前预训练大 U-Net + 整块归一化”下，仅靠少于全层的稀疏层覆盖仍会把问题移向未激活空隙，不能把“10层均匀”当保证。
- 新可选正则（已设默认）：`z_smooth_weight=0.3`，loss 增加 `0.3 * mean((sigmoid(logits)[z+1]-sigmoid(logits)[z])²)`，对未激活层也生效。真实 v0011 临时副本训练 v0012（80 epoch、约32s）：全 9 ROI 前景均值 .042→.023；per-z mean z19/20/21 **.333/.367/.119→.027/.027/.021**；active 层阳性 recall .803–.948（v11 .82–.95），unpainted specificity .998–1.0。z0047 无标注 ROI 的前景约 .08–.11（平坦但未清零）。**不是指南条款，未做独立验证集/人眼验收；若真实单层细结构被平滑需调低权重。** 新训练（v0012）默认用 z_smooth_weight=0.3、旧版本权重不受影响。

## 2026-12-23 16:40：新增「推理」按钮，换批次后可用当前版本重算新块
- 现场：v0012 已训练完成并激活（loss slice_active_focal_dice_v2, z_smooth_weight=0.3），用户点「换一批」后画布变为 9 个新 ROI；旧 9 块缓存里有预测，新画布 8 个 ROI 没有预测文件，UI 没有手动推理入口。
- 实现：主操作行增加 `推理` 按钮（tooltip：用当前激活版本给画布内可见块做完整3D预测；不训练，不改标注/参考）。`_predict_clicked()` 在无 active version、训练中或已有预测刷新时给出状态提示；否则调用现有 `_refresh_visible_predictions()`（后台线程，按当前槽+已确认块+画布可见块顺序，`wb.predict_roi` 有缓存则复用、缺失则计算；完成后自动重绘当前预览/差异）。`predict_button` 随 active version 是否可用启用/禁用；「换一批」状态提示用户点「推理」。
- 测试：新增 `test_v2_ui_inference_button_predicts_new_batch_without_training`（toy：已训练/预测两块→模拟换一批到第三块无预测→点推理→第三块预测 zarr 生成且 shape 正确、版本集合不变、不产生训练任务、预览叠加更新）；完整套件 **76 passed in 180.65s**。
- 真实窗口验证：重启加载新代码后，画布已切到新一批 9 个 ROI；启动时缺缓存检测自动用 v0012 补齐其余 8 块（最终 9/9 有预测）。通过窗口自动化确认主操作行出现 `Button "推理"`，预览层名 `DL 9槽预测叠加 · v0012（只读，橙色）`，状态 `预测刷新完成：9/9 个可见块（版本 v0012）`；界面保留在预览模式。

## 2026-12-24 09:10：slot8 纯负 ROI 仍误报与 BatchNorm 推理修复
- 现场：active v0014；slot8 `z0021_y0013_x0002` 只有 label2（105,085 体素）、无 label1，但只激活 9/32 层（active 0,1,8,12,18,21,25,26,31），23 层仍 inactive。v14 的 slot8 整体前景 3.42%，其 label2 体素仍 35.1% 被判阳。
- 先按用户意图在临时副本把该 ROI 的 23 个缺失层各加一笔 label2 → active 32/32 后训练：由于发现训练循环仍 `if not np.any(y_np>0): continue`，随机 crop 中没有笔触的 patch 被整个跳过（违背指南“已激活层未涂 0 仍作背景”）；去掉该跳过逻辑并重训后，eval 模式仍不拟合背景（label2 阳性率 44–49%，80/160 epoch 均如此）。说明不只是层覆盖。
- 根因验证（同一 v0014 权重，slot8）：eval 模式前景 0.0342、label2 特异度仅 0.649；BN 用 batch stats（`model.train()`, momentum=0, inference_mode）前景 **0.0018**、label2 特异度 **1.0**。全 9 可见 ROI 对比（batch vs eval）：`z0012_y0006_x0002` pos recall 0.636→0.951、`z0030_y0001_x0002` 0.721→0.858、`z0039_y0001_x0002` 0.886→0.935，其余前景相近/更低；是 BN running stats 与训练 batch=1 的 patch BN 不匹配，不是模型没学会。
- 实现：`DEFAULT_MODEL_CONFIG` 增 `inference_bn_mode="batch"`；`_inference_settings` 写入 `bn_inference_mode`（可选 `running`）；`predict_roi` 在 batch 模式用 `model.train()` + 每个 `_BatchNorm` 的 `momentum=0.0` 并在 `torch.inference_mode()` 下推理，避免 running stats 漂移；缓存 sidecar digest 含该字段，旧缓存自动刷新。另移除 train loop 的空标注 crop 跳过逻辑。真实工作台已关旧进程→新进程重启，v0014 的 9/9 预测自动重算；核验 slot8 前景 .0342→.0018、label2 特异度 1.0，全 canvas 9 块缓存均存在。测试新增 `test_label_free_crops_on_active_layer_still_participate_in_background_loss` 并扩展 sidecar 设置断言；完整套件 **77 passed in 182.50s**。

## 2026-12-24 09:20：参考 Mask 保存支持预览模式 + 当前/一批按钮
- 现场需求：原 `确认此块并保存参考 Mask` 只在「标注当前 ROI」模式可用（预览模式 `_render_preview_montage` 固定把 `_current_prediction_ready` 置 False、按钮禁用）；没有批量保存入口。
- 实现：`ui.py` 按钮改为独立一行 **`保存当前参考 Mask`** + **`保存一批参考 Mask`**，两种模式都可点。`_refresh_reference_buttons()` 统一按 active version/预测是否就绪/后台是否忙启停。预览 `_render_preview_montage` 现在按当前槽是否拿到完整预测设置 `_current_prediction_ready` 并启用按钮（之前硬清零）。`_confirm_clicked` 校验 `prediction_cache_current` 后在预览也可保存；已有参考仍弹问是否新增修订，旧版保留。
- 批量：`_confirm_batch_clicked` 仅针对画布内可见 ROI，先逐个校验当前版本完整预测（缺任一则提示先点推理，不保存半批）；若其中已有参考，只弹一次汇总询问；随后逐块 `confirm_reference(update=exists)`，已有块新增修订、其余新建参考，汇总成功/失败数到状态栏。批量在标注模式也会刷新当前差异层，预览模式保持预览不重载。
- 测试：新增 `test_v2_ui_save_current_and_batch_reference_from_preview`（toy 两槽，已有预测→预览模式单块保存→批量保存时一次询问、已有块 r0001→r0002、另一块 r0001、预览层仍在）；既有确认 guard 测试仍过。完整套件 **78 passed in 183.23s**。

## 2026-12-24 10:10：展示当前版本对已保存参考的 Dice/IoU 重叠指标
- 现场：真实工作区 9 个可见 ROI 已各保存参考 `r0001`（state 10:09）；原界面只有 `DL 参考差异` 颜色层，没有数值 Dice/IoU 显示。`compare_to_reference` 只返回 added/removed/diff。
- 核心：新增 `DeepWorkbench.reference_overlap_metrics(version=None, roi_ids=None)`：对每个有 current reference 的 ROI 计算 `intersection/predicted/reference/union`、体素 `dice=2|P∩R|/(|P|+|R|)`、`iou=|P∩R|/|P∪R|`（空集时1），返回逐块 rows、宏平均 `dice_mean/iou_mean`、合并体素 `dice_micro/iou_micro`、缺失预测 `missing`。无 active version 抛 `no_active_version`；无参考返回空 rows。
- UI：右侧新增 `overlap_label`：显示 `参考重叠 · v0014 · n/N 块：平均 Dice … · IoU …` + 逐块 Dice（≤12块时）；tooltip 给出每 ROI 的 revision、Dice/IoU、体素数、交集、合并微平均，并注明“参考来自已保存预测，不等于人工金标准”。`_refresh_reference_buttons()` 会顺带刷新该标签；`_refresh_visible_predictions` 开始预测时清缓存并显示“后台训练/预测中…”，预测完成/保存参考/切换版本或模式后自动重算；无参考/无版本/无预测均给出对应提示。
- 测试：新增核心 `test_reference_overlap_metrics_match_voxel_dice_and_iou`（identical→1；改一个前景体素后与显式公式比对逐块 Dice/IoU）；扩展 preview save test 断言保存后显示“平均 Dice 1.000 · IoU 1.000”。完整套件 **79 passed in 184.08s**。

## 2026-12-24 10:20：简化侧栏排布 + Dice 进度条分色
- 界面：右侧默认只保留模式/选择槽位、当前块信息、Dice 进度条及摘要、训练/预测进度、三排主操作：`训练｜停止｜推理`、`保存当前参考｜保存一批参考`、`换一个｜换一批`。初始化方式、权重路径、版本下拉/回滚/导出/恢复草稿与手动块定位收进默认折叠的 **`▸ 高级`** 按钮；SAM 框选组与层激活提示只在「标注当前 ROI」显示（`_set_display_mode` 控制 visible，预览不占空间）。`roi_label` 预览/标注文字也缩短，测试依赖的 endswith(rid)/“橙色叠加=当前版本 vNNNN 预测”保留。
- Dice：`overlap_label` 变成一行摘要 `参考 Dice 0.842 · IoU 0.728 · 9/9 块（v0014）`；下方新增 `QProgressBar` 0–1000（值=round(Dice×1000)，0–1 满格，无文字覆盖）。阈值 `_dice_color_for`：`≤0.60` 红、`0.60<Dice<0.85` 黄、`≥0.85` 绿；无参考/无版本/后台训练预测中为灰。逐块 Dice、IoU、体素计数与合并微平均保留在 tooltip。`_refresh_reference_metrics` 在每轮训练完成后的版本预测刷新、保存参考/切换模式后重新求值，因此下次训练后进度条值/颜色会随参考变化。
- 测试：扩展 preview save test 验证高级/SAM 默认折叠、`_dice_color_for(0.85/0.84/0.60)`、保存参考后 bar值1000/绿色及新摘要文字；既有关闭保存/训练/预览等断言同步。完整套件 **79 passed in 195.50s**。

## 2026-12-24 10:35：修复「换一批」总在两批之间来回切换
- 根因（只读实测真实工作区）：`select_dispersed_rois` 确定性排序，512 个采样候选里 **tissue_fraction≥0.50 的只有18个**（当前画布正占9个、其余9个就是唯一另一批）；旧 `_new_batch_clicked` 每次只排除当前9块再取前9，且再过滤组织≥0.50，于是只能 A→B→A。排除当前9块后再排除那9个，就没有≥0.50的新候选（不能产生第3批）。
- 修复：`selection.select_dispersed_rois(..., exclude=...)` 支持排除已见块；UI 维护持久 `roi_selection_history`（`state.json`），`换一批` 不再只排除当前，而是先排除历史中已换过的块。高组织档≥0.50不足9块时做第二档 `tissue_fraction_min=0.10` 补齐；候选池真的耗尽时才重置历史并明确状态“候选池已轮完，重新循环”。`换一个` 也使用同一历史，避免同一槽在同一个新块和原块之间互切。状态栏给出本批组织占比范围与 <0.50 的块数。真实只读模拟（当前画布排除、逐批）：新增4个互不重叠的新批次（1批9块均≥0.50；随后各9/9/7块，含 0.11–0.49 的低组织补充），之后才回到循环。测试新增 selection exclude 轮转与 UI 三批互不重叠/历史累计；完整套件 **81 passed in 183.71s**。

## 2026-12-24 13:23：确认 normalize 方法，仅调暗显示层
- 代码核对：`workbench._normalize_volume` 是整个 ROI 全部有限体素 `np.percentile(finite,(1,99))` 后 `np.clip((x-lo)/(hi-lo),0,1)` float32，**每 ROI 一组 lo/hi、1–99 percentile**；训练 patch 与 `predict_roi` 共用；manifest 的 preprocess=`percentile_1_99_per_volume_clip_0_1`。它**不是**按 Z 层 1–99.5%，也没有 z-score。模型输入归一化本轮未改。
- 显示层：`ui.py` 新增 `DISPLAY_BRIGHTNESS=0.75`，仅对 `_volume_u8`（9槽预览采样 1–99→uint8）、`_load_current` 标注原图（full 1–99→float）和低分辨率3D概览粗图乘0.75；overlay/标注层色与模型输入不变。这样整体暗25%，旧预测/权重不用重算。若仍需更暗/亮只改该常量。测试扩展断言标注原图 max≤0.75、预览缓存 uint8 max≤191；完整套件 **81 passed in 187.60s**。未改变数据/参考。

## 2026-12-24 14:03：每次模型更新都刷新所有参考 Dice（后台异步、逐步更新）
- 现场核对：active v0015，references 13 个；v0015 只对当前可见4块及部分参考有预测，**9/13 参考 ROI 缺 v0015 预测**。旧 `_refresh_visible_predictions` / `_maybe_refresh_stale_predictions` 只包含画布可见的 reference，导致训练新版本后 Dice 只能覆盖部分参考（旧 Dice 不更新/显示缺预测），这就是用户看到“更新模型后 Dice 没刷新”的原因。
- 修复：两条预测刷新路径（训练后/手动推理/启动缺缓存）现在都把**所有 `references[*].current` 的 ROI** 纳入后台队列（去重，当前槽优先、参考其次、其余可见块）。`worker` 每 `predict_roi` 完一个参考 ROI，立即在后台调 `reference_overlap_metrics(version,[rid])` 得到该块 overlap 行并追加；`_poll_predictions` 在仍有后台任务时按新增块数刷新 Dice 标签（`… 后台计算中 n/N 块（vNNNN）`）与进度条，不阻塞 UI；全部完成后走最终 `reference_overlap_metrics` 汇总定稿。每轮刷新开始清空 `_reference_metrics_cache_key` 并重置 live rows；训练完成后的 `_refresh_versions` 即使在预测未齐时也先显示“未就绪/后台计算中”，随后随每块完成变绿/黄/红。
- 测试：新增 `test_v2_ui_model_update_refreshes_dice_for_all_saved_references`（v1 保存2个参考后将其移出画布→切到第三块→训练v2→Dock 启动后台刷新，等待所有参考的新版本预测生成，验证显示 `2/2 块`、无“后台计算中”、dice_bar 值等于 `reference_overlap_metrics(v2,...).dice_mean*1000`）。真实工作区：重启后 v0015 缺的9个参考预测自动补齐，界面 Dice 从旧值更新为 **0.759（IoU0.691，13/13块，黄）**；之后用户切回 v0014 → 0.882 green（13/13）。`_poll_predictions` 完成时把 progress_label 从残留“刷新预测 n/N”改为“预测就绪 n/N块·版本”。完整套件 **82 passed in 190.35s**。

## 预览 9 槽预测叠加（2026-12-22 15:10）
- 症状：训练/预测完成后预览模式仍只显示灰度原图，看不到任何预测。修复：`_render_preview_montage` 为 active version 读取 9 槽预测，叠加只读橙色 Labels 层 `DL 9槽预测叠加 · vNNNN（只读，橙色）`，保留白框当前槽，状态行写明“橙色叠加=当前版本 vNNNN 预测”；标注模式移除、预览返回重建。缓存过旧时由上述启动刷新更新 9/9。
- 实际桌面验证：通过窗口自动化关闭旧代码窗口并启动修复后的正式入口；等待自动刷新后 accessibility tree 实际显示层 `DL 9槽预测叠加 · v0003（只读，橙色）`、状态“预览模式…橙色叠加=当前版本 v0003 预测”和“预测刷新完成：9/9 个可见块（版本 v0003）”；新窗口保留供用户查看。
- 回归：新增 `test_v2_ui_preview_overlays_active_version_prediction_readonly`（模拟旧缓存无 sidecar，确认自动后台刷新、橙色 overlay 像素与 active 预测一致、白框留空、标注模式移除/返回预览重建）和 `test_prediction_cache_sidecar_tracks_context_padding_settings`。完整旧 LSA + v2/SAM 套件 **72 passed in 171.94s**。

## 尚未实测 / 未完成
- 真实三块**人工标注**的 40+ epoch 训练质量、收敛、长期耗时与显存；预训练初始化后的真实微调质量也未测。以上真实块训练均为合成方框标注的 1 epoch 工程烟测。
- 3D 选区/地图定位、正交十字线/ROI 框；斜切厚层、可调厚度 MIP/Mean；当前只有原始 2D 标注和 napari 原生 3D 只读查看开关。
- 完整 9 槽真实缩略图刷新性能、真实块人眼视觉/鼠标操作验收、相机不重置；当前缩略图在刷新时由主线程读取 core。
- 真实大块后台预测刷新的长时抢占/过期回调测试；当前仅 toy UI 回归已覆盖基本版本与 timer 流程。
- 正式全量批处理执行与统计；目前仅 `export_version` 可交付权重/manifest 给已有流程，未调用或实现全量推理/导出统计。
- 第二台机器、不同 GPU 的实测。

## 状态
v2 目标 **未完成**，继续 active。计划明确先跑通三块核心再扩九块并接自动选区/长时 UI 验收；当前核心、九槽自动选区与首版 UI 已有，真实人工验收和剩余查看/批量能力未闭环。

## 2026-12-24 14:45：加大模式按钮 + Q 切换 + 低分辨率3D位置小面板 + 去除说明文字
- `ui.py`：`预览 9 槽`/`标注当前 ROI` 独立一行，setMinimumHeight(46)、Expanding 水平策略、样式字体14px加粗（真实窗口 UIA bounds 各 148×46）；槽位下移到独立行。新增 `QShortcut(QKeySequence("Q"))`（WindowShortcut），用 `_toggle_mode_shortcut` 在预览/标注间切换；`QApplication.focusChanged` 在 QLineEdit/QSpinBox/QComboBox 输入时禁用以避免抢字符。
- 位置小面板：`_ensure_position_bases` 从 `preview_root/channel.zarr/0` 的 overview `[::zstride,::ystride,::xstride]` 取 MIP，`top=XY`（转置为宽=Y，高=X），`side=ZY`（宽=Y，高=Z），各自1–99.5%归一化→PIL LANCZOS→QPixmap（宽300，真实 UI Image bounds 302×174 与302×66）；`_refresh_position_overview` 在预览/标注加载时按 canvas9个ROI的 `core_bbox_zyx` 用 QPainter 画橙色框、当前槽白色2px粗框。无 preview_root 时隐藏面板。未加马赛克或说明文字。
- 去除说明：`slice_status_label` 保留计算供旧测试但永久隐藏、不再显示“已激活/未激活…”；`roi_label` 预览仅 `槽位 · ROI`、标注仅 ROI ID，不再含“橙色叠加=当前版本…”；“预览/标注模式”切换时 `_status("")` 不再输出解释。测试 `test_v2_ui_preview_overlays...` 改为断言 `1/1 · rid` 和 label hidden。
- 自动化：新增 `test_v2_ui_enlarged_mode_buttons_q_shortcut_and_position_panel`（最小高度、Expanding、QKeySequence Q、`_ensure_position_bases` 生成非空两图、emit Q 在 annotate/preview 间切换、隐藏 slice 提示、无橙色叠加文字）。完整套件 **83 passed in 198.43s**。
- 真实 UI 重启验证：UIA 显示两个模式按钮 148×46、两张位置 Image 302×174 /302×66、Dice 条；未出现“激活/橙色叠加”文本。

## 2026-12-24 15:02：v0016/ch1 全样本推理已启动
- 用户确认“ch2 的模型”即当前 YF2026072101 active v0016 / channel ch1（工作区没有 ch2.zarr）。
- 新模块 `lsa_dl/full_inference.py`：blockwise 全网格（70×21×12=17640 blocks），读取同一 `DeepWorkbench._normalize_volume`（每块1–99%/clip）、context pad0、32×64×64 滑窗 overlap0.25 gaussian、BN batch-stat (momentum0) 推理、threshold0.5；输出 uint8 zarr full shape `(2240,10368,5760)` chunks `(32,512,512)` Blosc zstd3 到 `<workspace>/lsa_dl/full_predictions/v0016/ch1_foreground_mask.zarr`；`status.json` 记录模型 sha、settings、筛选阈值、completed blocks，可断点续跑。
- 干跑计划（默认 screening p99.0 overview 采样阈值 329.27）：选中 **2191/17640** 个有组织信号块，其余块保持 0。后台 job `pwsh-7425b18983544e4b` 已于 **2026-12-24 15:41:12** 完成，exit0；status `done`，`completed_count=2191/2191`，elapsed **2350.7 s**；验证 zarr shape `(2240,10368,5760)` uint8 chunks `(32,512,512)`，非零前景 **106,156,980** 体素（约0.0794%）。输出/状态/日志在 `lsa_dl/full_predictions/v0016/`；临时 bench/stats 脚本已清除。

## 2026-12-25 09:07：ch0 标注界面操作流畅度与切片位置保持
- 现象：ch0 无版本无标注时点 `换一批`/`换一个` 也等很久（每次 `select_dispersed_rois` 重算 512 overview 候选≈4–6s）；点击 cube 会走 `_on_viewer_click → _select_slot → _load_current → _render_preview_montage`，重新 remove/add 75MB montage+overlay 层并清掉当前 Z 到中间；预览白框原烘焙在 montage 数据中，不得不重建。
- 修复：
  1. `selection._scored_candidate_pool` 线程安全内存缓存并按 key `(preview_root,channel,candidate_limit,grid)` 复用；`select_dispersed_rois(exclude=...)` 仅在已评分池上过滤和贪心选。生产 `WorkbenchDock(enable_runtime_log=True)` 初始化时后台线程 `_warm_selection_cache` 预热。真实 ch0 测量：首次4.12s→第二次0.003s（count9）；count1=0.001s，输出一致。`换一个` count=1、`换一批` count=slot_count，不再请求36项。
  2. `_select_preview_slot` 快路径用于预览 cube 点击/spinner：只更新 `_slot`、白框 Shapes 层坐标（32个z×4顶点）、roi_label、Dice 与位置面板、state保存；不 remove/add layer、不重建 montage、不重读 raw/pred zarr、不重设 dims。`_render_preview_montage` 开始保存 current_step 并在最终恢复（clamp），切换模式/换一批/换一个也保持当前 Z。
  3. 白框改成独立只读 napari Shapes 层 `DL 当前槽白框（只读）`（每Z一层 polygon），不再烘焙进75MB图/overlay；overlay 不再挖白框；`_preview_pred_ready_slots` 记录当前版本已就绪槽，供快路径直接判断。
- 测试：新增 `test_v2_ui_preview_cube_click_is_lightweight_and_preserves_current_slice`（用 `_on_viewer_click` 实际回调点槽2：`_slot==1`、Z=5保持、preview/overlay/border layer对象不变、border坐标改变、roi_label=2/3·rid）；更新 overlay 测试预期；selection 缓存/轮转/推理按钮等其他回归通过。完整套件 **84 passed in 210.77s**。已重启两个真实工作台：ch0 PID112396（window 2832338，已最大化/置前）、ch1 PID85748（window 1849944）；两者已完成 selection cache 预热。

## 2026-12-25 10:56：两个2D缩略图合并为一个全样本低分辨率3D图
- `ui.py` 删除 `position_top_label` / `position_side_label` 和 `_ensure_position_bases`、2D QPainter 框绘制；改成单个 `position_3d_label`（300×220 QLabel）。
- `_ensure_position_3d`：从 `preview_root/<channel>.zarr/0` 粗采样 overview（stride≈py/300、zstride≈pz/160，ch0:64×299×171）→ `log1p` →1–99.5%归一化；构造 PyVista `ImageData(dimensions=(cx,cy,cz), spacing=full/(c-1))`，`add_volume(cmap gray, opacity 多级, shade=True)`，`view_isometric`, zoom1.15, 深色背景；`pv.OFF_SCREEN=True`（不弹窗、不干扰 napari）。
- `_refresh_position_overview`：维护 `_position_3d_canvas/_slot/_box_actors`。画布变化时增删9个 `pv.Box` wireframe actor（橙=其它，白=当前槽）；只换槽位时改 actor color/line_width → `pl.render()` → `screenshot()` → QImage/QPixmap（实测初始建场景约1.9s、之后换槽渲染约0.003s）。无 preview_root/PyVista 异常只隐藏该标签；`closeEvent` 关闭 plotter。真实 ch0 用相同粗采样渲染：截图 mean22.3/std32.0，非背景覆盖率约7.4%，可见组织+9个立体框。
- 测试：更新 `test_v2_ui_enlarged_buttons...` 断言 `_ensure_position_3d()` 与 `position_3d_label.pixmap` 非空（PyVista offscreen 在 Qt 测试中通过）；完整回归 **84 passed in 210.54s**。已重启两工作台加载新3D面板。

## 2026-12-25 11:08：3D 概览改为可交互（旋转/缩放/复位）
- 之前 3D 图仅是 QLabel 静态截图，用户不能转视角。现在 `position_3d_label.installEventFilter(self)`，`WorkbenchDock.eventFilter`：左键按下/移动/松开 => `_orbit_position_3d(dx,dy)`（VTK `camera.Azimuth(-dx*0.6)`、`camera.Elevation(dy*0.6)`），滚轮 `angleDelta.y()/120` => `_zoom_position_3d(steps)`（`camera.zoom(1.12**steps)`），左键双击 => `_reset_position_3d()`（`view_isometric + camera.zoom(1.15)`）。每次调用 `_snapshot_position_3d()` 只重新 render/screenshot 当前 300×220 offscreen plotter 并更新 QPixmap；光标随按下变 closed-hand，tooltip 写明操作。
- 不修改 napari Viewer 的鼠标回调/焦点；3D 交互在 QLabel 事件过滤器内消费，主预览 cube 点击仍走 `_on_viewer_click` 快路径。测试 `test_v2_ui_enlarged...` 增加相机方位/缩放后 pixmap 非空与 tooltip 断言。完整套件 **84 passed in 212.29s**；将重启 ch0/ch1 两个窗口加载交互版。

## 2026-12-25 11:29：3D选区框被体积遮挡 → 改为屏幕空间可见叠加
- 用户反馈“我的选区呢”：复现当前 3D 渲染（ch0 9 ROI）发现 `pv.Box` wireframe 被半透明体积的深度遮挡，只数到约 **12个橙色像素/6个白色像素**；仅画框（无体积）时有1154橙色，line_width/tubes 也大多埋在体积下。
- 修复：`_ensure_position_3d` 仍只渲染体积底图，**不再把选区框加进 PyVista actors**。`_snapshot_position_3d(force_render)` 缓存体积截图 `_position_3d_base_img`；用 VTK `vtkCoordinate.SetCoordinateSystemToWorld/GetComputedDisplayValue(pl.renderer)` 把每个 ROI `core_bbox_zyx` 的8角投影到300×220截图坐标，QPainter 画：顶面半透明橙/白填充（alpha62/110）+ 12条亮边（橙1.8px、当前白3px）+ 中心带编号圆点（1..9，确保选区一眼可见）；当前槽最后画。旋转/缩放后重拍底图并更新投影，换槽/换画布仅重画 overlay。
- 验证：真实 ch0 渲染截图的彩色（非灰度）像素从 ~12 增至 **706**；toy UI 测试中加第二个非当前槽后彩色像素>100 断言通过。完整套件 **84 passed in 212.89s**；待重启两窗口，ch0 置前。

## 2026-12-25 13:22：3D 旋转拖动到边界抽搐修复
- 原因：之前 eventFilter 用**局部坐标**且没有抓取鼠标，指针移出 300×220 缩略图后就收不到 move；重新进入时 `dx/dy` 突然很大；并且每步用 VTK `camera.Azimuth/Elevation` 相对累积，俯仰接近区间边界会云台翻转/roll 抖动。
- 修复：按下左键在 label 上 `grabMouse()`，移动改取 `event.globalPos()/globalPosition()`，松开/双击 `releaseMouse()`；每步 `dx/dy` 限幅±80px。相机不再用相对 Elevation 累积，改为 `_init_position_3d_orbit` 记录 focal/target、radius、home(yaw,pitch,view_angle)，`_orbit_position_3d` 显式更新 yaw/pitch，并把 pitch 夹在 `[-85°,85°]`，`_apply_position_3d_camera` 用球坐标重算 position、固定 `SetViewUp(0,0,1)`；`_zoom_position_3d` 调 view_angle 并 clip[5°,120°]；reset 回 home 三元组。这样边界不动/不翻，回到内部连续。
- 测试：已有 3D UI 测试增加连续大 dy 到正/负边界后 `abs(pitch)<=85.0001`、相机 up.z>0.99、reset 回 home pitch、pixmap 非空。完整套件 **84 passed in 212.89s**；重启 ch0/ch1 加载（待）。

## 2026-12-28 15:02：ch0 训练收敛诊断 + 每轮步数/参数控制
- 现场：ch0 active v0004（80 epoch, 8 patch/ROI, lr3e-4, z_smooth.3, warm-start v3）；只有5个ROI有标注，每ROI仅4–6/32激活层；v4 fit recall .749–.896，negSpec1.0。`ui_runtime.log` 15:01:04 启动的新训练已完成 v4。
- 临时副本原配置复跑（未写真实工作区）：epoch1/10/…/80 loss 0.121→0.095，最后10轮均值0.095，波动0.07–0.12；200epoch×8：185s，末10均值.068，recall .83–.92；120epoch×16：234s，末10均值.083，recall .857–.946；100epoch×8 lr1e-3：100s，loss均值.145，recall .768–.966但前景高3–4倍、更抖。综合选 **120 epochs ×16 patch/ROI × lr3e-4**（原80×8×3e-4 的3倍更新步数），不改网络结构/数据。
- 代码：`DEFAULT_MODEL_CONFIG` patches 8→16、epochs80→120；`DeepWorkbench.train_version/start_training` 与 `TrainingTask` 新增可选 `patches_per_roi`（默认取 model_config），meta 新增 `patches_per_roi` 并把运行时 epochs/patches/lr 写回 meta.model_config；UI `高级` 新增 `epochs_spin(1..2000)`、`patches_spin(1..256)`、`learning_rate_edit`，`_train_clicked` 校验 lr>0 后传 epochs/lr/patches，trace记录；默认值来自启动时 model_config。注意：ch0 5/9 ROI ×4–6激活层的覆盖不足仍在，更长训练不能代替补标；loss含focal+dice+z_smooth，少量波动正常。测试更新：UI 训练safety测试设置1epoch/1patch/lr.001并验证meta；positive-only API测试验证 patches/lr透传。完整套件 **84 passed in 206.61s**。
