# LSA-DL · v2 深度学习标注工作台（开发中）

本目录按 `S:\napari-unet-workflow.md` v2.0 **独立新建**，不覆盖旧 `lsa` / RF 入口（旧入口可回退）。目前已有首版骨架 UI（尚非最终九槽完整工作台）。

## 启动 / 权重示例 / 回退

在 CMD 中用一行启动 v2（新旧工作流不要同时写同一个 v2 工作区）：

```bat
cd /d S:\Yifu && "C:\Users\admin\micromamba\envs\yifu\python.exe" -m pipeline_modules.visualization.lsa_dl --full-root "S:\Arivis_Analysis\_active\YF2026072101" --workspace "S:\Arivis_Analysis\_active\YF2026072101\annotation_workspace" --preview-root "S:\Arivis_Analysis\_active\YF2026072101\annotation_workspace\preview_L2" --channel ch1 --spacing 2.0 1.8 1.8 --shared-grid
```

上面不需要 `--encoder-ckpt`；**默认初始化方式为 `pretrained`，默认权重路径 `S:\Yifu_data\models\foundation\unet_image_text_best.ckpt`**（可改 `--init-mode scratch` 或 `--pretrained-ckpt ...`；权重缺失时训练按钮禁用）。`--count 3` 可先跑三块，默认 `--count 9`。**v2 是首版骨架，真实块长时训练/人工交互未验收，旧 `lsa` 启动命令仍打开旧 RF 流程，不会自动进入 v2；回退为不使用 `lsa_dl` 工作区即可。**

### 首版最小试用流程
1. 启动后默认是 **预览模式**：napari canvas 直接显示 **3×3 九槽 × 完整 Z 层（真实块 32 层）** 只读灰度蒙太奇（白框=当前槽；napari 的 Z 滑杆可看同一层九块），侧栏没有槽位按钮；点击 canvas 格子或改「选择槽位」选槽。点 `标注当前 ROI` 后 canvas 只显示该 ROI 的原始可编辑切片与预测/参考差异层；点 `预览 9 槽` 返回九槽只读。
2. 在 `DL 训练标注` 层用 `1` 画阳性（红）、`2` 画需排除的难负样本（蓝）。**2026-12-23 起按 CLDN1 V2 的层激活规则**：某个 Z 层只要有任意 `1/2` 笔触，该层即“已激活”，该层所有未涂的 `0` 都作为背景参与训练；完全没画过 `1/2` 的 Z 层整层 ignore。标注区实时显示 `z=… 已激活/未激活 · 已激活 n/32 层 · 未激活层: …`；建议每个 ROI 每隔约 3–6 层至少激活一层，并不需要把整层涂满。
3. 顶部默认 `pretrained`（foundation checkpoint 已预填）；可直接点 `训练`；要训练从零可切 `scratch`；预训练路径无效时训练按钮禁用。
4. 等待后台 epoch/刷新进度；完整预测刷新完成后，可点 **`保存当前参考`**（当前槽）或 **`保存一批参考`**（画布内所有有完整预测的可见块）。两个按钮在**预览模式和标注模式都可用**；已有参考会先询问，确认后新增修订并保留旧版。批量保存前若还有可见块没有当前版本预测，会提示先点 `推理`，不会偷偷保存半批。保存后侧栏显示 **`参考 Dice … · IoU … · n/N 块（vNNNN）`** 和一条 **Dice 进度条**：≥0.85 绿、0.60<Dice<0.85 黄、≤0.60 红（tooltip 有每个 ROI 的 Dice/IoU/体素计数/交集和合并体素指标）。**每次训练生成新版本后，后台队列会同时补算当前画布 + 所有已保存参考 ROI 的新版本预测**（即使参考不在当前画布）：每完成一个参考 ROI，后台线程就算该块 Dice 并追加，Dice 条在跑任务期间显示 `后台计算中 n/N 块` 并逐步更新；全部预测结束后定稿。新训练完成/预测刷新/参考变化自动改变进度条；参考是已保存预测、不是人工金标准。
5. **简洁布局（2026-12-24）**：右侧默认只显示模式/槽位、当前块信息、Dice 进度条、状态、三排主操作（`训练｜停止｜推理`、`保存当前参考｜保存一批参考`、`换一个｜换一批`）。初始化方式/权重路径/版本回滚/导出/恢复草稿/手动块定位收进 **`▸ 高级`**（默认折叠）；SAM 工具和层激活提示只在「标注当前 ROI」显示。

### 输入 preprocess 与显示亮度（2026-12-24）
- **模型输入归一化（训练+推理共用）**：每个 ROI 的整块原始体积取全部有限体素的 **1% 和 99% 分位数** `lo,hi`，`clip((raw-lo)/(hi-lo),0,1)`，输出 float32；每块只有一组 lo/hi，**不是**按 Z 层 1–99.5%，没有 z-score/均值方差标准化。训练 patch 与完整 3D 推理都读同一 `_normalize_volume`；manifest 记录 `percentile_1_99_per_volume_clip_0_1`。改它会让现有权重/预测语义不一致，所以**没有改**。
- **界面显示（不影响模型）**：9槽预览用跨步采样的 1–99% 拉伸成 uint8 后乘 **`DISPLAY_BRIGHTNESS=0.75`**（整体暗 25%）；单块标注原图/3D概览同样是 1–99% 后乘 0.75。此常量只在 `ui.py` 的显示层；参考/预测 overlay、标注色和模型输入不变，旧权重/缓存无需重算。想再暗/亮改这个值即可。
5. 继续标注并再次训练，查看 `DL 参考差异`（蓝=新增、红=丢失）；顶部版本下拉 + `回滚` 恢复旧版本并自动保存当前编辑为草稿，`恢复最后草稿` 可找回。
6. `导出版本给现有批处理` 只写版本 manifest，不执行全量推理。
7. 「换一个」使用 overview/空间候选替换当前槽；工具栏「换一批」一次更新 9 个不在当前画布中的新 ROI（**优先组织占比≥0.50；该档不足时自动用下一档≥0.10补齐**，状态栏显示本批组织占比范围/含低组织块数）。穷尽时按组织占比从高到低继续换新块，**记住已换过的块，不再在两批之间来回切换**；候选池用完后才明确提示“候选池已轮完，重新循环”。旧 ROI 标注/参考保留；真实副本烟测 **6.59 s**, 9 新块用于 `ch1`；界面上没有移出/找回按钮，默认始终保留 9 槽；`原始切片 2D`、`3D 查看`、`3D选区概览` 按钮已移除，2D/3D 用 napari 自带控件；手动块 ID 输入在折叠的 `高级` 中。**换批次后点「推理」**：用当前 active 版本给画布内所有可见块补齐/重算完整 3D 预测（后台线程，复用已有缓存；不训练、不改标注/参考、不新建版本）；无模型版本时按钮禁用。
8. **右侧面板收窄（2026-12-22）**：顶部初始化/权重路径与版本/回滚/导出分两行，长权重输入框限宽 220，导出/草稿按钮缩短为「导出版本」「恢复草稿」，dock 最大宽度 430；功能不变。
8. **2026-12-22 修复**：预览 montage 的 2D 像素坐标（例如 783,783）不再被保存/恢复到 3D 标注层的 slice 位置，避免从预览切到「标注当前 ROI」时报错；仅当保存的 3D slice 对当前 ROI 形状合法时才恢复。真实保存的旧工作区复制后已复现并修复，v2 UI 回归通过（22.55 s）。

### SAM 框选分割预览（2026-12-22）

在「标注当前 ROI」模式，用 `SAM 框选` 作为笔刷的辅助：当前 Z 层画一个矩形框，松开后自动出现 `SAM 自动分割预览（只读）` 层。真正的分割由本地 micro-SAM 的 `vit_b_lm`（轻显微通用模型）计算，不训练 U-Net，也不会改任何模型版本、预测或参考 Mask。

1. 点 `SAM 框选` → 在当前层拖矩形。最高分的非空候选会以青色只读预览显示。
2. `换个候选` 轮换 SAM 对同一个框返回的其他候选；`清除 SAM` 丢弃框和预览，不动训练标注。
3. 框画完后会自动切到选择模式；拖动或缩放框，松手会自动重算。同一 Z 层重算复用图像 embedding（当前机器：首次含加载约 6.4 s，换框约 0.2 s 更新到界面）；换 Z 层或换 ROI 会重新编码。
4. 只有确认要采用时才点 `采用为阳性`（训练标注 1）或 `采用为阴性`（训练标注 2），只写当前 Z 层被预览覆盖的像素到 `DL 训练标注`，不会自动点训练。之后照常复查/补标/点 `训练`。
5. 只做**当前 2D 层**的框选预览，不跨 Z 传播、不做 3D 框。采用按钮只对框选所在且当前显示的 Z 层启用；切层后按钮禁用，回到该层恢复。预览/采用都不影响预测和参考。
6. 默认 `vit_b_lm` 从 micro-SAM 缓存加载（当前机器已缓存）；首次使用时若缺失会由 micro-SAM 按需下载。可用 `--sam-model vit_t_lm` 换更快的 tiny 模型，`--sam-device cpu|cuda`（默认 auto）；`--sam-checkpoint` 可指定本地权重。

本轮测试仅用 fake SAM 验证 UI 交互、空候选过滤、过期结果丢弃、候选切换、采用为 1/2、切回预览清除；真实 vit_b_lm 只做了一张真实切片（`z0039_y0001_x0002`，z=16，框 `[96,96,416,416]`）的只读预览冒烟（返回 3 个非空候选；主线程未阻塞期间状态栏可更新；未采用、未训练），**不代表分割质量或大块全量 3D 验收**。

### 训练前预检与运行日志（2026-12-22）
- 点击 `训练` 前会检查冻结快照：全为未标注（0）或只有阴性=2、没有阳性=1 时，**不再启动后台 TrainingTask**，立即在状态栏和进度标签提示。**只需要至少一笔阳性=1 即可训练**：已激活 Z 层里其余未涂 0（以及 2）自动作背景，不再强制手画 label2；2 是可选难负样本。`start_training()` 直接调用也同样检查。
- 正式入口（`python -m ...lsa_dl`）会在 `<workspace>/lsa_dl/ui_runtime.log` 追加界面启动、训练点击/接受/拒绝、训练任务终态、事件循环与关闭事件，并启用 `faulthandler` 写原生致命错误栈。`ui_error.log` 仍只记录未捕获/捕获的界面异常；正常无错误时可能不存在。若再次出现窗口直接消失，请同时发 `ui_error.log` 和 `ui_runtime.log`。

### 稀疏标注训练优化（2026-12-22）
- **上采样**：默认 `upsample_mode=interpolate_conv`，把 MONAI 3D U-Net 解码器的 stride-2 `ConvTranspose3d` 换成 **三线性插值 + 普通 3×3×3 Conv3d**，消掉恒定输入也能出现的奇偶 Z 棋盘格。上采样卷积权重从 Kaiming 重新初始化，不把转置卷积核硬解释成普通卷积核；foundation 仍保留 134 项、重初始化 14 项（`reinitialized_upsample` 8 项）。旧 v0001/v0002 元数据没有该字段，加载时按原 transposed 解码器重建，旧缓存预测不变；新架构首次训练记录 `init.architecture_reset_from=旧版本`，parent 仍指向旧版本用于回滚，但不复用旧权重。此后同架构训练 **严格 warm-start 当前版本权重**（`init.resumed_from`）。
- **稀疏采样（2026-12-23 对齐指南；2026-12-28 调整默认步数）**：每 epoch 对每个 ROI 默认抽 **16 个 patch**；**70%** 概率围绕随机 label-1 体素，否则完全随机 crop；patch 中心可抖动、尺寸保持网络 stride 可整除，并做 XY 翻转、90° 旋转和轻微亮度抖动。默认 `epochs` **120**、lr 仍 3e-4；`--epochs`、`--patches-per-roi` 可覆盖，界面 `高级` 中也有 `轮数 / 每ROI patch / 学习率` 三个本次训练参数。
- **稀疏监督（2026-12-23 对齐指南，取代旧版体素 mask）**：训练 loss 名称 `slice_active_focal_dice_v2`。`w=1` 广播到该 ROI 每个“已激活 Z 层”的整层（含未涂 `0` 和 label2 背景），`w=0` 用于整层没画过的 Z 层；`target=(mask==1)`。加权 focal BCE(gamma=2)+soft Dice 按 `w` 归一。旧版本 v0001–v0009 的 `.pt` 仍按各自 `meta.json` 模型配置加载；新训练生成后续版本后才会使用新 loss 语义。
- 旧版本（v0001–v0009）是纯体素 `mask=y>0` ignore 模式；该模式与指南 V3（被拒绝）一致，是 v8/v9 误报带在未标注 Z 层/区域之间搬家的主因。旧版本保留用于比较，不回写权重或历史快照。
- **补强 Z 连续性（2026-12-23，指南外的新增项）**：v0011（仅 2 个 ROI、各激活 3/5 层）在未激活的 z19–21 出现整层误报带，均值 0.333/0.367/0.119。临时副本里即使把两个 ROI 补成 9/10 个间隔≤3–4 的激活层，训练后仍在另一个未激活空隙 z26 出现 0.528 的整层误报带——所以仅靠稀疏空隙+当前架构并不可靠。现在训练默认加 `z_smooth_weight=0.3`：对概率图相邻 Z 层的平方差 `mean((p[:,:,1:]-p[:,:,:-1])**2)` 加罚，无需标注即可约束未激活层。用真实 v0011 标注/权重在临时副本训练 v0012（80 epoch，约32s）：全9 ROI 平均前景 0.042→0.023，z19–21 均值 **0.333/0.367/0.119→0.027/0.027/0.021**，已标层阳性 recall≈0.80–0.95、未涂区域特异度≈0.998–1.0。**此正则不在 CLDN1 指南中，可能平滑真实单层细结构，需人眼验收；旧 v0001–v0011 权重不变，新训练默认启用。**
- **2026-12-24 修复 BatchNorm 推理 + 空标注 crop 背景监督**：
  1) 旧 `predict_roi` 用 `model.eval()` 的 BN running stats，与训练时 `batch=1` 的 patch BN 不一致。v0014 在纯负 ROI `z0021_y0013_x0002`（只激活9/32层）上 eval 前景 **3.42%**、label2 点被预测阳性 **35.1%**；改用 per-window batch stats（`model.train()` + BN momentum=0，`torch.inference_mode`，不更新 running stats）前景 **0.18%**、label2 点 **0%** 阳性；其他阳性 ROI recall 也提高（如 `z0012_y0006_x0002` 0.636→0.951、`z0030_y0001_x0002` 0.721→0.858、`z0039_y0001_x0002` 0.886→0.935）。默认 `inference_bn_mode="batch"`（可设 `running` 回退），缓存 sidecar 记录该字段；重启后旧预测缓存自动用新推理设置刷新。真实 v0014 已重算 9/9：slot8 误报约 .0342→.0018、whole ROI 只看 `fg`、label2 特异度 1.0；**不等于输出质量验收**，仍要人眼。
  2) 训练循环此前 `if not np.any(y_np > 0): continue` 会丢弃随机 crop 内没有已涂笔触的 patch，违背指南“已激活层的未涂 0 仍参与背景监督”；已移除。现在只要 `layer_weight.sum()>0`，即使 crop 内没有画过任何 1/2，也按整层背景训练；纯负 ROI 的随机 crop 才能真正全背景。
- **真实副本试验（不是生产结果）**：复制当前真实工作区（3 个 ROI 有工作标注，仍主要落在偶数 Z 层），在临时副本训练 80 epoch/8 patch/ROI：v0003 耗时约 **51 s**，epoch1/末轮 loss **0.272→0.0032**；相邻 Z 层 IoU 从 v0002 的 **0.31–0.38** 升到 **0.87–0.91**，奇/偶层阳性面积比从 **1.85–3.18** 降到 **1.03–1.10**。新标注的 z0039/z0047 阴性特异度 1.0；但 z0012 的 z=6 阴性特异度仅 **0.505**，三块预测仍有 **53–60%** 体素为前景，**仍明显过度预测，不能当最终分割**。真实工作区没有写入这个试验版本。
- 自动化：新增 upsample 结构/旧版本兼容、稀疏采样多 patch、严格 warm-start、旧版本新架构重置等测试；完整旧 LSA + v2/SAM 套件 **69 passed in 153.50s**（2026-12-22）。

### 标注闪退修复：pandas 延迟导入栈溢出（2026-12-22）
- 现场 `ui_runtime.log` 的 `faulthandler` 栈：`viewer.add_labels` → `napari.layers.labels.__init__` → `layer_utils._validate_features` → `_LazyPandas.__getattr__` → `import pandas` → **Windows fatal exception: stack overflow**。同一动作在 headless 直接 `button.click()` 不崩；在真实 `napari.run()` 的 Qt 回调里点击会退出。
- 根因是 pandas 第一次导入发生在 Qt 的 `add_labels` 回调中，该 Windows/Python 组合下 C 栈溢出；自动化套件因顶层 `sklearn` 已提前导入 pandas 而掩盖了问题。修复：`ui.py` 在建立 Qt 事件循环前预加载 pandas（不影响标注/训练数据）。旧日志保留。
- 验证：用真实 `napari.run` 新建一个初始不导入 pandas 的子进程，点「标注当前 ROI」成功；在真实工作区窗口上实际通过 UI Automation 点击「标注当前 ROI」→「预览 9 槽」→「标注当前 ROI」，窗口保持响应并显示原图/训练标注/当前预测/参考差异四层。新增子进程回归 `test_v2_ui_annotate_in_fresh_process_real_runloop_does_not_crash`；完整套件 **70 passed in 167.61s**。

### 边界切片上下文推理与预览预测叠加（2026-12-22）
- **不是 stride padding 的错**：`predict_roi` 原有 `np.pad(..., mode="edge")` 只在尺寸不能被网络总 stride 整除时补齐；真实 `32×512×512` 对默认 stride factor 8 全部整除，实际 pads 全为 0，没有走这个 padding。实际 `v0003` 的边缘异常：9 个 ROI 前 4/后 4 层平均前景 **0.928**、中间层 **0.363**（前 3 层接近 99% 阳性）；五个有标注 ROI 的标注只在 z=6/14/16/22/24，边界 z=0–2/29–31 完全没有 loss。根因是 3D 卷积在 Z 边界的零填充上下文缺失 + 边界没有监督，且此前 `SlidingWindowInferer` 的 Z 窗=32=整块深度，Z 方向没有额外上下文。
- **2026-12-23 修正（当前默认 protocol_version=2）**：曾试过 `reflect16 + full-Z=64` 上下文（protocol 1）；用户标到 v0007 后复测发现，它把本来正确的靠前 z2–z4 层污染成误分割，而最后几层正常。对照同一 v0007 权重：无上下文 pad 时 z2–z4 的阴性特异度=1.0、预测前景≈0；protocol-1 时为 0.14–0.71、前景 0.14–0.26。因此默认已改回**无上下文 pad、32 层 Z 窗、与训练几何一致**；旧 v0004–v0007 元数据里遗留的 `pad16/fullz` 会被协议迁移自动忽略。每块预测旁仍写 `*.inference.json` 记录设置摘要；设置不符时启动后自动后台重算，固定参考/标注不改；导出 manifest 仍记录 `inference`。
- 迁移后的真实 v0007（9 ROI）：z0 平均前景 **0.999**、z1 **0.884**（这两层当前完全没有标注），z2/z3/z4 平均前景 **0.000 / 0.000 / 0.002**，最后 5 层均值 **0.025**，中间 22 层均值 **0.082**；已标注的边界层 z2–z4 阴性特异度 1.0。即：**前 1–5 层误分割主要来自刚才那个错误的上下文 padding，撤回后只剩最前两层未标注边界仍误报；不是标注不够，也不是需要更多网络层数。** 迁移后完整套件 **72 passed in 173.33s**；若要消除 z0/z1，仍需给这两层补 `1/2` 标注（标完再点一次训练生成 v0008，会从 v0007 warm-start）。
- 预览模式现在在原 3×3 灰度蒙太奇上叠加 `DL 9槽预测叠加 · vNNNN（只读，橙色）` Labels 层：橙色=当前 active 版本对 9 槽的完整预测同层切片；白框仍是当前槽；切换标注模式会移除叠加，回来重新生成。预览状态行显示「橙色叠加=当前版本 vNNNN 预测」。启动时旧预测缓存会自动用新推理设置刷新（真实工作区 9/9 完成）。回归：完整旧 LSA + v2/SAM 套件 **72 passed in 171.94s**。

## 已完成（已自动化验证）
- 独立工作区 `<workspace>/lsa_dl/`，沿用项目 GridConfig/块 ID/核心区坐标；**旧 `lsa` 与旧标注不改**。
- 三类数据分目录：`working/annotations`（训练标注 uint8：0未标注、1阳性、2阴性）· `versions/<v>/predictions`（完整 3D 预测）· `references/<roi>/rNNNN`（确认参考修订，旧修订保留）。
- 3 块闭环（`tests/test_lsa_dl_workbench.py`，toy 影像+缩小 U-Net 架构参数、CPU）：
  - 稀疏标注 → 冻结标注快照 → 从零训练 `v0001` → A/B/C 完整 3D 预测；
  - 确认 B 参考 `r0001`；再次确认需显式更新，生成 `r0002`，`r0001` 内容不变；
  - C 加笔画后训练 `v0002`（快照/父版本/旧 v1 快照不变），B 固定参考不变；同原始三维网格比较得 added/removed；
  - A 修改后回滚到 `v0001`：先保存修改为可恢复草稿，训练标注恢复至 v1 快照，参考/版本保留；重载后状态仍在；从 v1 分叉训练 `v0003` 不覆盖 `v0002`；草稿可显式恢复。
- 暂停/取消：取消抛 `TrainingCancelled`，不产生半成品版本。
- 后台单任务 `start_training()`/`TrainingTask`：启动前**同步冻结**全部工作标注快照；训练中新增笔画留在 working，不进入本轮；`progress()` 提供 phase/epoch/epochs/steps/loss；`stop()` 请求取消；`wait()`/`raise_if_failed()` 收结果；同一工作台禁止并行启动第二个训练。toy 测试验证了迟到笔画不进 v1、训练中重复启动被拒、30 epoch 长任务取消不产生半成品且 active v1 保持。
- 预训练兼容检查：缺权重返回 `pretrained_missing`，不静默跳过不匹配层；不匹配或非 LSM-FM `student_encoder` 权重拒绝并清理临时目录。旧版（转置卷积解码器）真实 LSM-FM 初始化记录：`kept=140`、`dropped=8`、`missing=8`、`newly_initialized=8`，模型参数 18,368,016；2026-12-22 稀疏优化后的新上采样计数与实测见上节。**从零/预训练的精度、真实块训练与显存仍未验证。**
  - 切换初始化方式时，core 将新版本记为 `branch_of=旧版本,parent=None`（新分支根，旧版本/标注/参考保留；旧分支 rollback 仍可指定）；UI 在下拉切换时弹窗确认，默认 No，拒绝则恢复原选项。新增测试 `test_switching_init_mode_creates_new_branch_and_keeps_old_versions` 验证 v1→切换初始化→v2 分支根、v3 沿 v2 继续且 v1 保留：**1 passed in 14.26s**。
  - 真实块默认架构烟测（仅临时工作区、**合成块内方框标注，不是人工真实标注/质量验收**）：选 `ch1` 的 `z0026_y0007_x0001`（32×512×512），默认 MONAI 3D U-Net 从零，1 epoch、1 个 ROI，GPU 训练 **10.64 s**、峰值显存 **0.35 GB**；完整 3D 滑窗预测 **1.12 s**、峰值显存 0.21 GB，输出 shape `(32,512,512)`（阳性体素 7,625,208）。证明默认架构能处理真实核心区尺寸并跑通训练/预测；**不能当成分割质量、长期训练耗时或预训练微调效果。**
  - 三块真实 ROI 烟测（`ch1` 自动选出的 3 个 32×512×512 块，仍是合成方框标注）：默认从零 U-Net 1 epoch **11.09 s**，三块完整 3D 滑窗预测合计 **3.14 s**，训练/预测 GPU 峰值显存 0.35/0.27 GB；三块输出形状均 `(32,512,512)`。仅证明三块真实形状可跑、记录耗时；**不是三块人工标注质量、40+ epoch 收敛或全样本吞吐验收。**
  - 真实块**预训练初始化训练**烟测（`ch1 z0026_y0007_x0001`，合成方框标注，1 epoch）：从 foundation checkpoint 加载 `kept=140 / dropped=8` 后实际完成前向+反向+权重保存，**11.41 s**，GPU 峰值显存 **0.35 GB**，生成 `v0001`（`PRETRAIN_REAL_OK`）。这验证预训练分支能真实训练；**不是预训练微调质量或收敛验证。**
- 已实现模块：`workbench.py`（DeepWorkbench：annotations、train_version、predict_roi、confirm_reference、compare_to_reference、rollback、restore_draft）。GPU 默认自动选择，测试可指定 CPU；默认仍为 MONAI 3D U-Net `channels 32..512 / strides 2,2,2,1 / num_res_units 2 / BATCH`，2026-12-22 起解码器上采样和稀疏 loss/采样见上节。**不能当成分割质量的自动验收。**
- `selection.py` 自动选区（无模型、不扫全图）：有低分辨率 overview 时只用小块窗口估计组织占比（全局阈值仅由粗采样估计），按组织占比优先；再在 µm 空间做贪心最远点分散（同距取组织占比高），默认返回 3 个稳定 ROI ID；无 overview 时回退 4×4×4 分层候选并标注 `tissue_confirmed=False`，不重复填满。当前测试验证候选 ≤36、去重、分散/组织分数与回退；**与真实项目组织前景检测/3D 选区的对接尚未实现**。
  - **2026-12-22 选区改进（二次修正）**：原实现只取每 4×4×4 空间格中心附近的小窗口且阈值用 overview 70 百分位（实测 ch1 的 p70 只有 2，背景也被当组织），导致选到器官外；第一次修正把阈值改为 p95（19）+ 完整块范围 + 512 候选后，farthest-point 仍会在≥0.10 的低质量候选中选远处块。二次修正把优先组织占比下限提高到 **0.50**：真实 `ch1` 9 槽组织占比 **0.55–0.96**、均值 131–378，`ch0` 9 槽占比 **0.54–0.95**、均值 236–656（各约 4 s）；9 个不再包含 0 组织块。**旧 v2 工作区已保存的旧 canvas 不会自动改变，需再次带 `--reselect-canvas` 重选一次**（旧 ROI 标注/参考仍保留）。
  - 预览蒙太奇已从单张中心切片改为 **Z 全层三维灰度图**：真实 9 槽 `(32, 1568, 1568)` 隐藏窗口加载 **1.35 s**，napari 滚动 Z 可同时看九块同一层；真实从预览切标注 `ANNOTATE_OK`（4 层）；toy UI 回归断言预览形状 `(8,80,80)` 通过。仍无每格独立切片/斜切厚层 MIP。
- 画布槽位基础（无 UI）：`initialize_canvas`、`move_out_slot`、`restore_saved_roi`、`replace_slot`、`initialize_from_overview`；移出/替换不删除标注、参考或版本；重复 ROI 拒绝，部分重叠返回 warning。测试覆盖移出后标注保留、恢复原槽位、重复恢复被拒（真实替换新块与重叠提示仍待 UI 接入后补测）。
- 版本交付入口 `export_version(version, out_dir)`：复制不可变权重 `model.pt` 并写 `meta.json`/`manifest.json`（版本/父版本/初始化来源、阈值、模型配置、预处理 1/99 percentile ZYX float32、单通道 B,C,Z,Y,X、标注快照摘要、参考修订哈希仅记录不覆盖、权重 SHA-256）。面向已有批处理/全样本流程，不新造统计/评测平台；未做正式全量推理与导出统计验收。
- UI 顶部新增「导出版本给现有批处理」：导出当前选中版本到 `<workspace>/lsa_dl/exports/<version>/`，提示权重哈希前 12 位；不启动全量推理、不改参考。仅编译检查，尚未新增 UI 冒烟。
- **以下旧 UI 条目部分已被 2026-12-22 最新画布交互取代（槽位侧栏/缩略图按钮/移出/找回/查看按钮已移除）**。
- ~~UI 新增「原始切片 2D」「3D 查看（napari）」按钮~~（已移除，改由 napari 自带 2D/3D 控件）。
- 新增持久 UI 回归测试 `tests/test_lsa_ui.py::test_v2_deep_workbench_ui_confirm_guard_and_background_train_smoke`（toy 8×16×16/缩小 U-Net）：确认按钮初始禁用 → UI 启动后台训练 → 预测刷新结束 → 确认可用并生成 `r0001` → 点击槽位切换成功；**`1 passed in 23.65s`**。真实大块/完整九槽人工操作仍未验收。
- 新增持久 UI 停止回归测试 `tests/test_lsa_ui.py::test_v2_deep_workbench_ui_stop_button_cancels_without_version`：UI 启动 30 epoch toy 训练后立即点「停止」→ 任务取消、`versions` 为空、active 仍 None、训练按钮重新启用、状态提示停止；**`1 passed in 19.56s`**。
- v2 参考差异层改用明确的蓝/红 `DirectLabelColormap`：同原始 3D 网格 `1=相对参考新增` 蓝色、`2=相对参考丢失` 红色（不显示 MIP 差值）。仅编译检查，颜色与三维位置需真实人工查看；当前 v2 的 `_refresh_prediction_layers` 仍在 UI 线程设置 label data。
- UI 增加「手动定位块 ID」输入框与「把此块换入当前槽」：输入合法 block ID 即可替换当前槽（可由操作者选择自动算法排除的区域），替换前同步标注、旧 ROI 保留；无效 ID 提示且不改当前画面。仅编译检查，尚未测试真实块 ID 输入/3D 选区联动；仍没有计划中的 3D ROI 框/正交切片十字线选区视图。
- v2 的原图、训练标注、当前预测、参考差异图层均使用 `grid.spacing_zyx_um` 作为 napari 物理 `scale`（不再只按体素索引展示）；toy UI 回归 `1 passed in 25.46s`。真实斜切/3D 联动与物理坐标选区仍待验收。
- UI 退出/切槽时把当前槽位与 napari 当前切片位置（`viewer.dims.current_step` 前三维）保存到 v2 state 的 `ui` 字段；重开 dock 恢复最后槽位和切片，active 版本/参考 Mask 已由工作区持久化恢复。仅编译检查，尚未增加重启专项 UI 测试。
- UI 顶部新增「恢复最后草稿」：回滚前自动保存的最近一份草稿可显式恢复到 working 标注；弹窗确认（默认 No），恢复只覆盖 working 标注，active 模型、版本、参考 Mask 与画布不变。配套核心 `restore_draft` 已有测试；新按钮仅编译检查，尚未做 UI 草稿恢复冒烟。
- UI 新增「3D选区概览」开关：有 `preview_L2` 时粗采样为最多 32 层、XY 约 96×96 的低分辨率体数据，在 napari 3D 中显示；同时按当前画布 ROI 的核心区投影画黄色矩形框。真实 `preview_L2` 隐藏窗口冒烟：3 个 ROI 概览加载 **1.13 s**，生成 2 个图层（概览图+ROI 框，`3D_OVERVIEW_SMOKE_OK`）。**这是只读概览/定位辅助，不是完整计划要求的可点选、正交十字线联动 3D 选区**；未纳入主流程自动测试。
- 训练进行中点击「回滚」会先询问是否停止当前任务（默认 No）；即使选 Yes 也只请求停止并保持当前版本，必须等停止完成后再点回滚，避免后台训练完成后把 active 版本覆盖回未完成状态。持久 UI 回归 `test_v2_ui_rollback_during_training_stops_first_and_does_not_switch` 已验证：**`1 passed in 20.49s`**（自动 monkeypatch 选 Yes → 仅请求停止 → 无版本被切换）。
- UI 预训练初始化门禁：选择 `pretrained` 且权重路径不是本地有效文件时，「训练」按钮禁用并提示填写路径或改回从零训练；路径变化/初始化切换会实时更新可用状态，从零训练不受影响。持久 UI 回归已加入切换验证：`1 passed in 25.75s`。
- `ui.py` 首版无样式 UI 骨架：`WorkbenchDock` 提供槽位按钮网格（默认 3 槽）、当前只读原图＋可编辑训练标注＋预测叠加＋参考差异层、初始化方式/预训练路径、版本下拉+回滚、训练/停止/确认参考按钮与进度标签；切槽位前自动同步标注。toy 隐藏窗口冒烟：构造 3 槽 dock、写入标注、切槽位后工作标注保留（`UI_SMOKE_OK`）。**此 UI 只是首版骨架，不是计划中的最终 3×3 九宫格工作界面**：尚未做真实缩略图/9槽替换找回全流程、3D选区/地图定位、斜切/可调厚层/3D 查看、完整后台预测刷新队列、真实块训练按钮实测、错误/取消对话框、持久化版本分支等；后续需继续打磨。
  - 再次确认已有参考 Mask 时会弹出询问框，默认 No；只有明确选 Yes 才新增修订（旧修订保留）；取消则旧参考不变。9 槽按钮按 3×3 网格排列（`--count 9`）。
  - 槽位按钮已加只读中间切片缩略图（仅为缩略图，不用于编辑；toy 冒烟 `icon_null False ... THUMB_SMOKE_OK`）。刷新槽位现在复用内存 `QIcon` 缩略图缓存，避免每次刷新都重读原图 core；缓存未做磁盘/后台加载，首次加载仍由主线程读取。
  - 预测刷新改为后台线程：训练完成后 QTimer 轮询进度，逐块 `predict_roi`，完成才回主线程更新图层/版本标记；回滚/新一代刷新会使旧刷新失效。toy 隐藏窗口冒烟：v1 训练后后台刷新 3 槽预测全部完成（`PRED_POLL done 3 err None confirm_enabled True pred (8,16,16) ...`，`UI_BACKGROUND_OK`）。仅 toy 通过，真实大块吞吐仍待测。
    - 刷新顺序按计划：当前编辑块 → 已确认参考块 → 其余可见块（去重）；仅编译检查，顺序未做专项计时测试。
  - toy 隐藏窗口 UI 全闭环冒烟：`_train_clicked` → v0001 → 后台刷新 3/3 槽预测 → `_confirm_clicked` 生成 `r0001` → C 槽加一笔再训 v0002 → 选 v0001 回滚成功且草稿=1、`r0001` 参考保留（`UI_LOOP_SMOKE_OK`）。仅为缩小网络自动点击冒烟；真人鼠标/真实大块/斜切 3D 未验收。
  - UI 新增「换一个（替换当前槽）」「移出当前槽（不删数据）」「找回已保存 ROI」：替换从 overview/空间候选选不在画布中的新块；移出后标注/参考保留并可从已保存 ROI 找回。toy 隐藏窗口冒烟：移出后画布槽为 None、找回后回到原槽位（`SLOT_UI_SMOKE_OK`）；真实 9 块替换未测。
  - 真实 overview 的 v2 UI 首版隐藏窗口加载冒烟（临时工作区，**未训练/未写真实工作区**）：`ch1` 自动 9 槽、9 个槽位按钮、4 层（原图/训练标注/预测/参考差异）；截图 `v2_workbench_real_overview.png`（1500×1050，V2_UI_REAL_SMOKE_OK）。证明真实槽位与原图层可加载；不是训练/确认/回滚的真人验收。
- `app.py` / `__main__.py`：独立启动入口 `python -m pipeline_modules.visualization.lsa_dl --full-root ... --workspace ... --preview-root ... --channel ch1 --spacing 2.0 1.8 1.8 --shared-grid --count 3`（首版单输入通道，不静默合并 ch0/ch1；需要显式间距）。`--help` 已验证可解析；**尚未在真实 512×512×32 块上运行该 v2 UI 或真实 U-Net 训练/预测，启动命令不代表已实测可用。** 旧 `lsa` 入口不替换、不回写其状态。
- 测试：`... -m pytest tests/test_lsa_dl_selection.py tests/test_lsa_dl_workbench.py tests/test_lsa_ui.py::test_v2_deep_workbench_ui_confirm_guard_and_background_train_smoke tests/test_lsa_ui.py::test_v2_deep_workbench_ui_stop_button_cancels_without_version --noconftest -q` → **11 passed in 30.20s**（v2 核心 9 项 + UI 2 项；核心含三块闭环、后台训练、选区、槽位、真实 foundation 初始化、版本导出、初始化切换分支）。当前只验证 toy 缩小网络闭环、toy overview 选区、真实权重初始化与合成方框真实块烟测；**尚无 v2 的真实人工标注训练质量/长期耗时、3D选区/斜切厚层 UI、最终3×3 人工交互、真实块停止/参考确认实测或全量批处理**。

- UI 的「确认此块并保存参考 Mask」在 active 版本、该 ROI 的完整 3D 预测尚未就绪时禁用；加载另一块/预测刷新期间也不可确认。toy 隐藏窗口冒烟：无版本 `False`、有版本但无预测 `False`、有完整预测 `True`（`CONFIRM_GUARD_SMOKE_OK`）；真实块待验收。
- 训练/后台预测刷新期间继续在标注层画的笔画，刷新结束重新加载前会先同步到 working（避免覆盖新笔画）；关闭 dock 前也先保存当前标注，保存失败则阻止关闭并提示。已编译检查，尚未针对这两个保存路径新增专项冒烟。
- 新增持久 UI 关闭保存测试 `test_v2_ui_close_saves_current_training_annotations`：修改当前训练标注层后 `dock.close()`，working 标注保存新值（`1 passed in 9.15s`）；后台刷新结束前的同步仍未专项测试。
- 训练运行中若当前标注与快照时不同（继续标注），进度标签追加「（待下轮训练）」，训练完成后状态提示训练期间新增标注待下轮训练；下一轮 `训练` 启动时重新同步并清零。仅编译检查，尚未新增专项冒烟。

## 尚未做（按 v2 计划后续轮次）
- 3×3/每画布槽位 UI、单编辑区、自动选组织分散块/3D 选区/换一块移出找回、参考确认按钮/修订询问、预测/参考差异颜色、训练停止/进度/后台线程、过期回调丢弃、版本下拉/回滚按钮/草稿提示、受控全量运行与版本导出。
- 真实样本与完整权重实测、稀疏 loss 质量/训练耗时/显存、第二设备验证、文档/启动入口与回退验收。

## 回退
不使用新 `lsa_dl` 工作区即可继续旧 `lsa`/RF；旧插件入口、旧状态和旧权重不变。

### 2026-12-24 14:45：面板交互改版 + 整样本推理入口
- **预览/标注模式按钮**：从原来挤在一行的小按钮改为独占一行、等宽扩展、最小高度 46 px（实际窗口 148×46 each），点击目标更大；新增快捷键 **Q** 在 `预览 9 槽` / `标注当前 ROI` 间切换（正在路径/块ID输入框里打字时禁用快捷键，不会抢字符）。
- **小样本位置面板（2026-12-25 改为单个 3D 图，可交互）**：模式按钮和槽位选择下方只有一张 300×220 的 **全样本低分辨率 3D 体积图**（PyVista offscreen，log1p + 1–99.5% 归一化，灰色体积渲染）。取 overview 粗网格（ch0 实测 64×299×171），按真实物理/像素比例显示。**在 3D 图上鼠标左键拖动=旋转、滚轮=缩放、双击=复位**（Qt eventFilter，不占用/不干扰 napari 主画布；按下 `grabMouse`，移动用**全局光标坐标**，拖出面板/窗口持续旋转不丢事件）。相机状态改为显式球坐标 `(yaw, pitch, view_angle)`：每步 yaw/pitch 增量限幅，pitch 锁在 `[-85°,85°]`、view_up 始终世界 Z，避免到边界时 Elevation 云台翻转抽搐；默认/复位目标与半径只初始化一次。**选区叠加**：体积只当底图（PyVista wireframe 会被半透明体积遮挡）；用 VTK `vtkCoordinate` 把当前9个 ROI 框投影到截图，QPainter 叠加**半透明橙/白顶面+12条亮边+编号圆点**（当前槽白粗），底图按相机状态缓存，换槽/换画布只重画 overlay，只有旋转/缩放/复位才重拍体积。无 preview_root 或渲染库失败时隐藏。
- **去除说明文字**：删除了界面上的“已激活/未激活层…”层激活提示和 `roi_label` 中的“橙色叠加=当前版本…/预览/标注”说明；`roi_label` 现在只显示 `槽位/总槽数 · ROI` 或单块 ROI ID。底部状态栏在纯模式切换时清空（操作反馈保留）。
- **全样本推理**：新增 `python -m pipeline_modules.visualization.lsa_dl.full_inference`（blockwise、可断点续跑）；输出到 `<workspace>/lsa_dl/full_predictions/<version>/<channel>_foreground_mask.zarr` + `.status.json`。默认用 `preview_L2` overview 采样阈值（可由 `--screen-percentile` 控制；0=全块）筛选有组织的 block，跳过的 block 保持 fill_value=0；采用与 `predict_roi` 相同的块内 1–99 归一化、32×64×64 滑窗、gaussian overlap .25、BatchNorm batch-stat 推理、阈值 0.5。运行中状态/续跑记录在 status JSON，已完成的 block 不会重算。
- **真实全样本任务已完成**（2026-12-24 15:41）：`v0016/ch1`，`--screen-percentile 99.0` 选中 **2191/17640** 个组织块，`status=done`，耗时 **2350.7 s（约39.2 min）**；输出 `ch1_foreground_mask.zarr` shape `(2240,10368,5760)` uint8、chunks `(32,512,512)`，实测非零前景体素 **106,156,980**（占全体积约 **0.0794%**）；日志/状态分别 `full_inference.log`、`ch1_foreground_mask.status.json`（均在 `full_predictions/v0016/` 下）。

### 2026-12-25 09:07：预览换槽性能与小面板操作流畅度
- **候选评分缓存**：`selection._scored_candidate_pool` 把 512 候选的 overview 评分按 `(preview_root,channel,candidate_limit,grid)` 缓存在进程内存（线程安全）；`select_dispersed_rois` 只在缓存池上按 `exclude` 做排除/选择。真实 ch0 overview 实测：首次 4.12 s，第二次相同 9 块选择 **0.003 s**（count=1 为 0.001 s），结果完全一致。生产启动（`enable_runtime_log=True` 且带 preview_root）后台线程立即 warm 该池；`换一个`只请求 count=1，`换一批`只请求 slot_count。
- **预览点击快路径**：`_on_viewer_click` 和预览模式 slot spinner 改走 `_select_preview_slot`：只改 `_slot`、槽位显示、白框、Dice 条/参考按钮和位置小面板，并 `_save_ui_position`；不 `remove/add` 图像或 overlay 层、不重建 montage、不重读 raw/zarr、不重置 `dims.current_step`。**点击 cube 保持原 Z 切片**；切换 mode/换一批/换一个等重绘仍保存并恢复 current_step（clamp）。
- **白框轻量化**：预览 montage 不再烘焙白边；改为顶层只读 Shapes 层 `DL 当前槽白框（只读）`（每个 Z 层一个白色 polygon），真实切换时只替换 32×4 个坐标，不改 75 MB 图像/预测 data。overlay 不再为 slot border 挖空；`_preview_pred_ready_slots` 供快路径判断当前预测就绪，不读磁盘。
- 测试：新增 `test_v2_ui_preview_cube_click_is_lightweight_and_preserves_current_slice`（真实 `_on_viewer_click` 点击第2槽：slot 更新、Z=5 不变、图像/overlay/白框 layer 身份不变、白框 coordinates 更新）；调整 overlay 测试（预测不再被 border 挖孔）。完整套件 **84 passed in 210.77s**。

### 2026-12-28 15:02：ch0 训练未收敛 → 增加每轮步数并开放参数
- 现场：ch0 v0004（80 epoch、8 patch/ROI、lr3e-4）仍只在 5/9 个 ROI、每个 ROI 4–6/32 个 Z 层有标注；逐 epoch loss 在 0.07–0.12 振荡，不能稳定收敛。临时副本复现 80×8：epoch1/80 loss 0.121/0.095，最后10轮均值≈0.095，已标阳性 recall .75–.86、negSpec 1.0。
- 参数对照（同一 ch0 标注、从 v0004 warm-start，临时副本）：`200 epochs ×8` 用时185s，末10轮均值≈.068，recall .83–.92；`120 epochs ×16` 用时234s，末10轮均值≈.083，recall .857–.946（最佳）；`lr1e-3, 100×8` loss均值≈.145、recall .768–.966、前景比3e-4高3–4倍且更抖，说明不是学习率太小。
- 选择：默认改为 **epochs=120、patches_per_roi=16、lr=3e-4**（总更新步数 9600=5ROI×16×120，是原80×8=3200的3倍）。`高级` 中新增 `轮数 / 每ROI patch / 学习率` 输入（随本次训练生效并写入 meta）；`start_training`/`TrainingTask`/`train_version` 新增 `patches_per_roi` 透传参数，旧调用兼容。注意：loss 仍含 focal+Dice+Z平滑项，±0.02 的 epoch 波动正常；**5/9 ROI、每ROI仅4–6个激活层仍是数据覆盖不足**，参数只能改善收敛，不是替代补标。
