# LSA — Lightseekr Annotator

在现有 napari 环境内增量新增的块审核工作流：**点地图选块 → 自动读块/预读 → 原位标注和预测 → 斜切厚层核对 → 保存并下一块 → 版本锁定与受保护导出**。旧工具与旧工作区文件不被改写；LSA 只读取旧 ROI 标注作为训练数据。

- 插件入口：`Plugins → LSA - Lightseekr Annotator → Lightseekr Annotator (LSA)`（可执行 `pip install -e` 后可见）
- 命令行入口：`python -m pipeline_modules.visualization.lsa`
- 代码：`pipeline_modules/visualization/lsa/`
- 独立状态目录：`<workspace>/lsa/`（旧 `rois/`、`models_v1/` 等保持原样）

## 1. 安装/启动

已在 yifu 环境（`napari 0.7.1`, `PyQt5`, `scikit-learn 1.9.0`, `zarr 3.1.6`）验证。仓库根目录执行：

```powershell
# 一次性可发现插件安装（回退：不用插件菜单，直接走下一行 CLI）
C:\Users\admin\micromamba\envs\yifu\python.exe -m pip install --no-deps -e pipeline_modules\visualization\lsa

# 启动（单行直接粘贴；PowerShell 会把反引号续行当新命令，不要折行）
C:\Users\admin\micromamba\envs\yifu\python.exe -m pipeline_modules.visualization.lsa --full-root S:\Arivis_Analysis\_active\YF2026072101 --preview-root S:\Arivis_Analysis\_active\YF2026072101\annotation_workspace\preview_L2 --workspace S:\Arivis_Analysis\_active\YF2026072101\annotation_workspace --spacing 2.0 1.8 1.8 --shared-grid --block-zyx 32 512 512
```

只看块清单不启动 GUI：

```powershell
python -m pipeline_modules.visualization.lsa --full-root ... --workspace ... --spacing 2.0 1.8 1.8 --shared-grid --block-zyx 32 512 512 --list-blocks
```

### 可信间距与通道变换

新 LSA 工作区**不会默认填间距或假设通道对齐**。

- 方式 A：`--spacing Z Y X` + `--shared-grid`，明确声明所有通道共享同一轴对齐物理网格（`transform = diag(spacing)`）。
- 方式 B：`--config config.json`，至少包含：

```json
{
  "sample_id": "YF2026072101",
  "block_shape_zyx": [32, 512, 512],
  "spacing_zyx_um": [2.0, 1.8, 1.8],
  "channel_transforms": {
    "ch0": [[2,0,0,0], [0,1.8,0,0], [0,0,1.8,0], [0,0,0,1]],
    "ch1": [[2,0,0,0], [0,1.8,0,0], [0,0,1.8,0], [0,0,0,1]]
  }
}
```

已有 `<workspace>/lsa/state.json` 时，可只给 `--full-root`、`--workspace`（可选 `--preview-root`）续做，不需要重复传间距；原图形状/通道与旧状态不一致会报错，不会硬套。

P0 只接受每通道同一轴对齐物理网格（含 spacing 的完整 4×4 矩阵）；旋转或错位通道会被 `unsupported_channel_transform` 拒绝，需要先配准到统一网格，LSA 不猜。

## 2. 操作（正常做一段现有工作）

1. **地图**：图表是当前 Z 块层的 XY 网格，用现成 overview 作底图（若提供 `--preview-root`）；每格颜色 = 待审/已审/待复核/过期/失败，白+红双边是当前块，黄边是多选。切换 `地图 Z 块层` 改 Z 块层。
2. **选块**：普通单击地图块直接载入（后台读原图 + 邻域）；`Ctrl+单击` 多选，不跳转。载入后后台最多预读下一块；跳转会取消旧请求，旧结果不会覆盖当前块。地图禁用亮度跳块。
3. **通道与标注**：`当前通道` 每次只编辑一个通道，各通道保存各自标注、自动 Mask、人工修正和模型版本。在**原始切片**下：
   - 训练笔刷（黄前景/青背景）只写训练标注；
   - 人工修正笔刷（强制阳性 `+1` / 强制阴性 `-1`）只写修正层，不触发训练；
   - 橡皮擦在训练模式清除训练标注、在修正模式恢复 0；撤销/重做对应当前笔刷的图层；last stroke wins。
   - 模式标签实时显示当前笔刷/类别/橡皮擦；训练和修正笔刷互斥。
4. **预测**：按按钮或 `P` 做“用该样本全部已有标注训练当前通道新模型版本 + 只预测当前块”（训练在 QThread，模型版本按样本×通道递增）。没有模型时，若工作区已有旧 ROI 标注，首次打开块会自动 bootstrap 训练；没有标注不会自动训练。`加笔后自动刷新当前块` 可勾选（约 1.2s 防抖，只训练当前块；修正笔刷不会重训）。
   - 自动 Mask 与上次自动 Mask（同块、同通道、同网格）自动生成差异层：**蓝=新增，红=删除**；首次自动预测没有差异层。
   - 修正层先存看显示值 `1=强制阳性, 2=强制阴性, 0=沿用`，写盘/计算最终 Mask 时映射为 `+1/-1/0`；重训后重新套用。`统计/导出只用最终 Mask`。
5. **斜切厚层 / 3D**：`视图` 切 `原始切片 / 斜切厚层 / 3D 体`。
   - 斜切只读；原图线性插值、Mask 最近邻，厚层 Mask 显示占用轮廓；原图/双通道/Mask 共用同一物理中心、法向和像素网格，按真实 spacing 处理。当前 ROI 局部重采样结果用 napari `Image/Labels` 展示（布局见 `oblique.py`），不把投影写回三维标签。
   - 旋转：`方位角/倾角/滚转` 数值框或滑块；斜切模式下 `Alt+左键拖动` 自由旋转；`对齐当前相机法向` 用 3D 相机观察方向（先在 `3D 体` 调整相机）。
   - `厚度 (µm)`：0=单层；正值=以切面为中心的**总厚度**；可选 `单层/MIP/Mean`。超出已加载 ROI 可用厚度时自动裁剪并在状态栏/信息区提示；Mean 只对有效采样求均值，不补零。`Shift+滚轮` 每格 ±2µm，普通滚轮沿法向每格移动一个 Z spacing；滚轮在斜切下被截获，不影响缩放。
   - `点击` 斜切面（非拖动、非 Alt）会回到该投影射线**中心平面**对应的原始切片，而非“最亮位置”；状态栏显示法向深度范围，再用滚轮确认深度后再编辑。原始切片编辑层在斜切/3D 被隐藏且不可编辑。
   - `按住 F12` 暂时隐藏自动 Mask/差异/修正/训练标注/厚层 Mask 轮廓，松开恢复；该键不占用 napari 已有快捷键。
6. **保存并下一块**：只有当前块全部通道都有自动 Mask、最终 Mask 和有效模型版本时才写入；写入 `annotations/auto/prev_auto/correction/final`（按通道分开）、原坐标、模型版本、审核状态。保存成功才前进到下一个待审块；失败保留内存修改与当前块，可直接重试。
   - 有未保存修改时跳块/退出会弹「保存并确认 / 放弃修改 / 取消」；取消保持原块和修改，保存失败不前进。
   - 当前块自动 Mask 的初始预测不算用户修改；一旦涂训练/修正或手动重训，就出现未保存标记，离开前会提示。
7. **模型版本与显式重算**：
   - 默认规则：同一样本同一通道使用统一模型版本；不同通道各自版本。
   - 每次成功训练生成新版本；块保存时锁定它确认的版本；之后其它块重训不会改写已审块。
   - `应用模型到所选块…`：只作用于选择范围（未多选时当前块）内已保存的块，先弹确认显示范围和目标版本；旧结果备份到 `blocks/<id>/<ch>/previous/`，自动 Mask 用当前模型重算并重新套用全部人工修正。相对最近一次人工确认，最终 Mask 改变→待复核（列出阻塞）；不变→保持/恢复已审并锁定新版本。待审/无当前通道结果/已是当前版本且已审的块跳过并显示。
   - 项目明确允许独立分块训练：启动加 `--allow-independent-block-training` 或配置文件设 `allow_independent_block_training: true`，才允许同通道混版导出。
8. **正式导出所选块…**：只导出已审块的 `final.zarr` 核心区（不导出自动 Mask 当最终结果），附 `manifest.json`、`block_versions.csv`、`stats`（仅核心区体素阳性率/共标体素率、体素数）。范围 = 多选块，否则当前块。任何待审/未确认/待复核/过期/失败/缺少最终 Mask/版本未复核/混版（默认）都会**阻止导出并列出阻塞块**，不创建半成品目录；会重新读取原图核对块数据版本，原图变化则将块标为过期并阻塞。命令行导出（无 GUI）：

```powershell
python -m pipeline_modules.visualization.lsa --full-root ... --workspace ... --export-reviewed --export-blocks z0000_y0000_x0000 z0000_y0000_x0001 --export-out S:\path\export_dir
```

9. **审核排序（P1 第一项，已实现）**：单 dock 的「审核排序」区域用**同一个列表**切换 `原块序 / Uncertainty / Disagreement / High Impact`，不是三个工具。候选列表含所有已产生状态/当前/已选的块（未触及、未载入的网格块仍在地图上待点；进入列表后不会因缺少指标被排除）；未评估置后，同分按原块序；单击选中，双击或「打开所选块」载入。
   - `Uncertainty`：核心区有效体素（当前实现 = 全部核心体素；尚未接入独立 tissue-valid 掩码）中 `|p−0.5|≤0.1` 的占比；`p` 是新预测随森林 `predict_proba(class1)` 保存的 [0,1] 评分（float16 存储，约 1e-4 量化误差计入 0.1 边界容差）。缺评分/阈值/量纲不符显示未评估，**不触发额外推理**；旧块没有 score 仍可审核。
   - `Disagreement`：同块同当前通道同网格新旧自动 Mask 的 XOR/有效体素占比，显示 `+新增/-删除` 两种数量；无旧版自动 Mask 显示未评估，不记为零。
   - `High Impact`：同一列表内切换 `阳性密度 / 共标密度`；对比「当前工作最终 Mask」与「上次人工已审最终结果基线」，只有当前通道变化，其他通道固定在当前已保存最终 Mask。若 `<workspace>/lsa/state.json` 没有配置 `density_denominator_voxels`（可正数或 `{"positive": N, "colocalized": M}`），按变化体素数排序并明确显示「变化体积、缺全样本分母、非密度」；显式 0 分母显示未评估。无可比基线/缺共标汇总显示未评估，不记为零。
   - 排序只读 `state.json` 中提交/应用模型时算好的紧凑汇总（`uncertainty`、`disagreement`、`baseline_summary`、`current_summary`）与当前块内存草稿；不为排序扫描全库 Mask；汇总更新只发生在预测/保存/显式应用模型时。
10. **Frozen Encoder（P1 第二项，已接入本地 LSM-FM UNet；默认关闭）**：模型区可勾选 `可选 Frozen Encoder`。权重是 `S:\Yifu_data\models\foundation\unet_image_text_best.ckpt`（747,887,210 字节，检查点 epoch 494/global_step 28710；`student_encoder.*` 共 148 个张量）。按论文/公开代码的 MONAI 3D UNet 配置（channels `32,64,128,256,512`、strides `2,2,2,1`、`num_res_units=2`、`norm=BATCH`、in_channels=1、out_channels=128）把 148 个 student 权重 `strict=True` 全部加载（无缺键/多余键，19.03M 参数），冻结 `eval()`/`inference_mode()`，不微调、不下载、不改权重。实测该 `student_encoder` 输出**与输入同尺寸的 128 通道稠密特征**（64³→(1,128,64,64,64)；真实扩展块 32×576×576→(1,128,32,576,576)），因此可直接与五特征按同一体素网格拼接为 133 维送现有随机森林，不需要新解码器/新模型。
   - 预处理沿用论文公开代码的 1/99 百分位强度缩放并裁剪到 [0,1]（float32，每个输入扩展块/源块计算；不是原五特征的 log1p 归一化）。尺寸不是 8 的倍数时用 `edge` 填充到 8 的倍数并裁回核心区，不补零；真实 32×512×512（扩展块 32×576×576）本身是 8 的倍数。
   - 缓存键包含权重 SHA-256/路径、代码/预处理/空间映射签名、通道、读取范围/邻域、原始数据 SHA-256、输出层；当前块稠密特征图驻留 GPU（最多 2 个通道的 LRU，约 4 GiB/通道/真实块），非当前训练源只保留标注位置的特征行（稀疏、按源/原始数据摘要/签名缓存），不落盘全体积特征。当前块加笔重训/再次预测复用同一稠密缓存；真实块冒烟中 5 个历史带标注源 + 当前块共 6 次冻结前向。
   - 关闭时不会 `import torch/monai`、不加载权重/不占 Encoder 显存，`GridConfig.feature_signature` 与旧 P0 五特征逐字节一致，旧分类器继续使用；显式开启后生成新的 feature definition（`feature_signature` 改变，几何 `grid_hash` 不变），旧分类器因签名不匹配被禁用但标注/已审结果保留；关闭后释放模型/缓存并恢复原特征定义。显存 OOM/推理失败返回结构化错误并保留已保存结果/原模型，不静默丢弃特征。
   - CLI 用 `--encoder-ckpt <本地权重>` 指定（也可设 `LSA_ENCODER_CKPT`；未显式提供时若上面默认本地权重存在会自动作为候选；插件 launcher 也有该字段）。启用需要 PyTorch+CUDA 且空闲显存 ≥22 GB（`LSA_ENCODER_MIN_FREE_GB` 可调）；不满足时拒绝启用并给出原因，不隐式退回 CPU。

状态持久化在 `<workspace>/lsa/`：`state.json`、`models/<ch>/vNNNN.joblib|json`、`blocks/<id>/<ch>/{annotations,auto,prev_auto,correction,final,score,reviewed_final}.zarr`、`training_cache/`、`exports/`。重启自动回到上次 `block_id / 通道 / 局部 Z / 地图 Z 块层 / 视图参数`（内部测试覆盖；真实样本人工验收见下）。

## 3. 实现结构与复用

| 文件 | 职责 |
|---|---|
| `core.py` | 网格/坐标契约、五特征（log1p→0.5/99.5 百分位→高斯 1.5/4→DoG/Sobel）、64 树 RF 参数、精确 Numba 树遍历、修正/差异/掩码、核心区统计 |
| `engine.py` | 原图扩展块读取、后台块 bundle、累计训练数据、特征缓存、当前块训练/预测 worker |
| `store.py` | 原子状态、块存储、模型版本注册/锁定、显式应用回写、导出阻断与导出 |
| `ranking.py` | P1 审核排序的纯函数：Uncertainty/Disagreement/High Impact、汇总和稳定排序，缺指标显式未评估 |
| `encoder.py` / `encoder_lsm_fm.py` | Frozen Encoder 可用性门禁、权重 SHA/签名、MONAI 3D UNet 冻结推理、当前块稠密缓存/训练源稀疏特征行、显存守卫与释放 |
| `oblique.py` | 物理平面基与朝向、厚度裁剪、线性/最近邻局部重采样、占用轮廓、中心平面回映 |
| `widgets.py` / `dock.py` | 地图控件、单 dock、请求号/取消/预读、图层同步、worker 生命周期 |
| `app.py` / `__main__.py` / `plugin.py` / `napari.yaml` | CLI、配置校验、npe2 插件 launcher |

复用/移植了现有玩具（`S:/Arivis_Analysis/_active/YF2026072101/Temp`）的五个特征、随机森林参数和 Numba 精确树遍历；训练器改为串行 `n_jobs=1` 只为兼容 Windows/沙箱下无命名管道环境，**树的定义/超参数不变**（64 树、max_depth=18、min_samples_leaf=2、class_weight=balanced、random_state=0）。训练还读取旧工作区的 `rois/*_annotations.zarr` 作为训练源（按灰度/尺度过滤）；旧模型 `models_v1` 因使用的全片归一化特征与按块局部特征不同，不直接当成本块模型，而是用旧标注自动 bootstrap 出新版本。

特征缓存：当前块特征只驻留内存（每通道、每块；切块/原图版本变化即重建），训练只缓存已标注切片的稀疏行（按特征签名/源块/邻域/原始切片哈希失效，标签变化不失效）；数值测试 `test_prediction_feature_cache_reuses_current_block_features` 证明第二轮标签/预测无新增特征提取调用。

## 4. 已实测（本会话，开发环境）

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
C:\Users\admin\micromamba\envs\yifu\python.exe -m pytest tests\test_lsa_core.py tests\test_lsa_ui.py --noconftest -q --disable-warnings -p no:cacheprovider -p no:tmpdir
# 47 passed in 123.99s
```

覆盖：网格/物理变换拒绝与配置、五特征数值对照、Numba/NumPy RF 阈值与概率同 sklearn 一致性（含通用特征宽度 12 的泛化树遍历）、核心区形状、训练与特征复用、结构化错误、提交/版本锁定/混版阻断、原图哈希过期、显式应用重套修正→待复核/不变保持已审、厚层裁剪/Mean 不补零/轴对齐物理坐标、自由法向、占用轮廓、状态保存失败时目录与状态回滚；UI 单 dock 全流程：后台载入+预读、两通道训练/预测、修正不重训、差异层、保存并下一块、导出阻断、斜切/3D、F12 真键事件、滚轮法向/调厚、中心平面回映、未保存提示（保存/放弃/取消）、窗口关闭提示与保存持久化异常保留修改、显式应用模型与重启续做；P1 同列表三排序、未评估置后/同分同原块序、+新增/-删除保留、高影响指标切换、缺/空/有效全样本分母分支、当前块内存草稿实时参与 High Impact、score 与紧凑汇总落盘/回读；Encoder 默认关闭/缺权重与缺显存禁用原因/旧特征签名逐字节不变/encoder 特征定义变更拒绝旧分类器且保留标注；真实本地权重严格加载、冻结前向、133 维训练与预测、当前块加笔不新增 Encoder 前向、UI 启用/训练/保存/导出/关闭释放。

**真实 YF2026072101 数据冒烟（2026-12-18，临时工作区副本，含旧 12 个 ROI 标注；真实 `annotation_workspace` 未被写入）**：

- 网格 `(2240, 10368, 5760)`，块 `(32,512,512)`，共 `17,640` 块；首次打开真实块并自动从旧标注 bootstrap `ch0` 模型+预测当前块 `13.28 s`（4324 个训练样本、9 张标注切片），切换到 `ch1` bootstrap `7.95 s`（3912 样本、6 张切片）。
- 真实 32×512×512 块 `8 µm MIP` 全质量斜切重采样 `1.46 s`（输出 512×512，步长 1.80 µm）；`保存并下一块`（两通道数组落盘）`4.19 s`；单块正式导出（含原图哈希复核）`6.06 s`；关闭 `0.88 s`。
- 该冒烟验证了真实 zarr 尺寸/分块、旧 ROI 标签作为训练源、模型保存、斜切、保存下一块与导出链路可跑通；**不是**人工视觉验收，不能当作耗时优势或比 ilastik 更快的证据。
- 上面 P0 计时在概率评分落盘前测得；P1 集成后同块重新冒烟（2026-12-20，临时工作区副本）：`ch0` bootstrap+预测 `19.94 s`（含概率评分，`float16` 范围 0.0–1.0）、`ch1` `12.71 s`、保存并下一块 `4.78 s`、单块导出 `0.74 s`；排序列表显示 `Uncertainty U=0.002 (20104/8388608)`，首次预测 Disagreement 未评估、未审块 High Impact 未评估，保存后 `score_sha256`/`uncertainty` 已落盘。该次未重测斜切耗时。
- **Frozen Encoder 真实权重冒烟（2026-12-21，临时工作区副本，真实 `annotation_workspace` 未改）**：启用后不加载权重（仅门禁/签名）；同一真实块 `z0015_y0011_x0002` 打开并自动 bootstrap `ch0` 新特征模型+预测 `28.73 s`（原五特征同块 `19.94 s`；6 次冻结前向：5 个历史带标注源 + 当前块），133 个特征、4324 个样本，自动 Mask 阳性 `38,804` 体素（原特征模型 `42,666`；**未评估谁更准**）。切 `ch1` bootstrap `15.37 s`（4 次新前向，共 10 次），3912 样本、Mask 阳性 `91,580`。`保存并下一块` `6.68 s` 成功并锁定两通道 encoder 模型版本、保存 score/uncertainty；该块正式导出 `0.97 s` 成功（无阻塞）；下一块两通道用 active encoder 模型自动预测（从导出开始到下一块就绪 `12.36 s`，累计 12 次前向），关闭 Encoder 释放缓存并恢复 `encoder_signature=None`。GPU 峰值显存 `15.62 GB`、ch0 完成后常驻 `4.07 GB`；64³ 随机输入冻结前向首测 `0.42 s`、后续均值 `0.11 s`；真实 32×576×576 扩展块单次前向 `0.73 s`。**仍未做与不开 Encoder 的人工分割质量对照。**
- 同一真实块隐藏窗口渲染截图（`1560×980`，供操作者核对布局/图层；模型不能替代人眼判读，所以仍列未做人工验收）：
  [原始切片窗口](docs/real_sample_raw.png) · [8 µm MIP 斜切窗口](docs/real_sample_oblique_8um_mip.png) · [单 dock 原始切片](docs/real_sample_dock_raw.png)

**未做/未证（P0 验收诚实项）**：

- 未在真实 YF2026072101 样本上完成人工视觉验收：3 个相邻块连续跑、弱纤维斜切旋转找同一结构、双通道/Mask 不漂移、实际用时对照。需要操作者按任务书用当前样本手点确认；未实测前不宣称比 ilastik 更快，也不写提速比例。
- 旧玩具只有标注/训练/预测，没有找到可沿用的按块“密度/共标”计算与正式 Mask 导出入口；当前 LSA 的导出统计是核心区最终 Mask 的体素阳性率/共标体素率与体积，**不冒充旧口径**。若项目有正式密度/共标/Mask 导出函数，需要接入后再做新旧坐标/统计一致性验收（当前未测）。
- P1 **第一项三种排序已实现**（Uncertainty/Disagreement/High Impact，见上）；P1 **第二项 Frozen Encoder 已按本地权重接入并通过真实块冻结前向冒烟**，但 **未做与不开 Encoder 的标注质量对照/提速收益验证**；真实样本上 encoder 训练更长（上述 `28.84 s` vs `19.94 s`，仅该块 bootstrap 口径），是否值得开启需人工按实际分割质量决定。
- 可视化 canvas 的 `Alt+左键拖动` 旋转/点击回映只在辅助函数与真实键/滚轮事件下测过，未做真人鼠标手感验收；如遇 napari 鼠标事件签名差异需要以真实窗口复核。

## 4b. 推理提速与 Smart Next（按 `S:\napari-inference-plan.md`）

已交付（本轮以该计划为准）：

- **五特征与通用并行核**：`core.predict_foreground/predict_scores` 默认改走通用并行 Numba 核；旧五特征串行核保留为验证/回退入口（`use_legacy_serial=True`）。同模型旧/新路径二值 Mask 逐体素一致、评分逐位一致；单层 262k 行微基准旧串行 0.483 s → 通用并行 0.011 s（42.7×，仅微基准，非整块承诺）。
- **一次森林遍历**：同一森林的自动概率与二值 Mask 共用一次树遍历（`predict_masks_and_scores`），保留逐树累加顺序与 `total >= 0.5 * n_trees` 原平票/阈值规则。
- **双通道线程预算**：真实双通道并发测试（同一稳态输入，已预热特征缓存）默认全线程 1.976 s、每任务 64 线程 **1.916 s**、32 线程 2.156 s、16 线程 2.751 s、8 线程 3.823 s；界面双通道同时预测各给逻辑 CPU 一半（本机 128→64）。这是本机单次测量，不外推到其他机器。
- **数据通路**：模型元数据显式记录 `feature_layout`（传统列 0–4、Encoder 列 5–132；旧 Artifact 按已记录 `feature_dim/encoder.feature_dim` 验证连续布局，未知布局回退旧全矩阵路径）。`predict_with_model_arrays` 默认把 Encoder 稠密图保留在 GPU，仅按 Z 每片 4 层 `FP32` 打包搬运，CPU 分片以分离的传统特征/Encoder特征送入双输入融合核，不创建整块 `[N,133]`、不先把整块裁剪结果连续化；不降 FP16、不插值、不裁小网络输入。真实块 `z0021_y0008_x0001`（权重 `ch0 v0003` / `ch1 v0008`）：
  - 分片路径与旧 `legacy_full_concat` 路径结果：**Mask 逐体素一致、score 逐位一致**；
  - 旧路径单通道循环 **8.554 s** → 新分片路径热缓存双通道并发 **1.892 s**（单通道 1.84–1.89 s，5 块时实际墙钟含整块前向/读块）；
  - 新路径单通道内部：传统特征约 0.85 s、Encoder 分片打包+D2H+host整理约 0.42–0.50 s（完整 128 通道 FP32，每通道 4,294,967,296 字节）、融合 RF Mask+score 约 0.43–0.44 s；完整 Encoder 输出仍驻留 GPU，未降低前向峰值。
  - **连续 5 个双通道真实块**（`z0021_y0008_x0001..x0005`，先预热 `x0000` 不计；模型/真实工作区只读、不保存审核结果）：**总墙钟 18.233 s，平均 3.647 s/块，最慢 4.135 s/块**（各块 3.623/4.135/3.562/3.497/3.416 s，均含读块、Encoder 完整前向、两通道预测/评分）；进程 GPU `max_memory_allocated` 24.12 GB、`max_memory_reserved` 30.53 GB，psutil RSS 约 2.34 GB（轻度采样）。预热块 `x0000` 为 11.42 s，含进程内首次前向/初始化，不计入 5 块稳态值；这是**本机实测**，未做第二台机器测试，不承诺长期/全样本耗时。
- **空间 Smart Next（默认路径，已接入 UI）**：模型区上方新增「Smart Next（空间覆盖优先）」与「保存并 Smart 下一块」按钮。按物理 XYZ 各 4 段（4×4×4 空间格），有 `tissue_block_ids`（state 或 `tissue_blocks.json`）时只用组织块清单，无清单回退全部有效块且不扫图；排除已保存/当前/本次访问块，未覆盖空间格优先，再轮转补充，候选池 ≤32、每页最多显示 16 个 ID、不驻留 32 份原图/特征、不调用模型或 Preview。每载入一块从池中移出并补新，池空给出「已遍历完毕」提示；仍可地图主动重访或顺序「下一块」。未保存修改沿用原保存/放弃/取消规则，保存继续走原提交与版本锁定；预读目标优先取 Smart 池首块。实现见 `smart_next.py` 与 `dock.py`，UI 测试覆盖无模型遍历全部 8 块、页上限 16 与池空回退。
- **Preview 抽样评分与后台调度（已接入 Smart Next UI，推荐专用不写正式结果）**：`smart_next.py` 提供稳定分层抽样坐标（默认 1%，种子由样本/块/抽样配置决定，约 8.4 万点）、抽样 Uncertainty（`|p−0.5|≤0.1` 且仅接受 [0,1] 有限概率）、抽样 Disagreement（同坐标 XOR，缺历史返回未评估不当作 0）与排序。`engine.preview_channel_block` 先复用已保存完整 score/auto/prev_auto（不加载模型），否则对候选块执行**完整网络前向**，GPU 上只对 `core_shape` 的抽样坐标 gather Encoder 特征，传统特征保留原邻域后取同坐标，送入现有 RF；不写正式 Mask/state，返回 `mode="preview"`、`formal_mask_written=False`、`notice="抽样推荐，非完整分割"`。真实块验证（`z0021_y0008_x0002` 已保存结果）：复用 0.19 s/通道、83,886 点；`z0021_y0008_x0001`（`reuse_saved_full=False`）抽样概率与完整预测同坐标结果完全一致（Uncertainty 计数/值一致）；Preview ch0 1.61 s、ch1 1.08 s（含完整前向）。UI 的「智能排序」可切换 `空间覆盖（不跑模型）`、`Uncertainty（抽样）`、`Disagreement（抽样）`：只有非空间模式才在空闲时由单 worker 计算**排序后当前页可见前 4 个**候选；前台预测/训练/保存/载入或未保存编辑时暂停并取消旧 Preview，重活由 `_start_worker` 先抢占；结果按 `block_id+channel+model_version+feature_signature+grid_hash` 校验，旧版本分数不展示；没有有效分数的候选立即按空间顺序回退，永不等待整池；界面逐项显示 `U/D %（抽样）` 或 `未评估`。UI 测试覆盖无模型空间遍历全部 8 块、16 条分页上限、池空提示、假 Preview 分数排序/新模型版本失效回退、实际后台 Preview worker 仅写排名内存不写 blocks/正式 Mask、编辑排队触发 Preview 取消且迟到结果不落缓存；真实块 Preview 核已独立验证，但真实 UI 后台四候选用例未做长时间运行/双机计时。**仍未接入**：Gallery 缩略图与真实大样本多块同时后台评分的长时间抢占/显存峰值验收。

计划验收状态：P0-A（并行 RF、去重遍历、线程预算）与 P0-B（复制/搬运优化及 Full 一致）已实测满足并低于 5 s/块目标；Smart Next 空间入口、Preview 抽样评分与后台单 worker 调度已接入 UI；Gallery 缩略图与两机长期稳定性尚未验收。以上为真实权重、真实相邻块的本机单次/5块读取测试与 toy UI 调度测试，不是第二台机器或人工质量验收。

### 4c. 按工作阶段排布的工作台（当前主流程）

- 默认只露出日常主线：地图选块、固定在滚动区外的 `训练并刷新当前块 P` 和 `保存并下一块（顺序）`、训练标注区的 `1 前景 / 2 背景`、`橡皮擦`、`撤销/重做`。主按钮当前**固定顺序相邻**：按网格顺序向后找第一个未审块，到末尾回绕；不受页签里的 Smart/Preview 排序影响，按钮文字明确标注「顺序」。
- 其余功能不再塞进“高级”开关，而是按工作阶段分到固定页签：`标注`（训练笔刷）、`模型`（模型版本、启用版本、自动刷新、Encoder 开关/状态）、`队列与交付`（Smart Next 候选池、抽样 Preview 排序、审核排序、多选清空、应用模型到所选块、正式导出）、`查看`（原始/斜切/3D、角度厚度投影、双通道、差异层显示）。主 P / 保存按钮在页签外固定可见，切页签或滚动不会使训练不可点。
- 顶部固定状态行显示：`下一块：顺序相邻（固定） · 当前块 · 通道 · 模型版本 · Encoder 开关`。不再有“显示高级选项”大开关；Smart 空间覆盖与 Preview Uncertainty/Disagreement 仅作为「队列与交付」里的实验候选/排序，未把隐藏策略接到主按钮。
- 界面不再提供 `强制阳性/强制阴性`、训练笔刷/修正笔刷互斥、人工改 Mask 的入口；`correction` 数组仍兼容读取旧数据（仅历史已有非零修正时显示对应层），日常用 `前景/背景` 训练标注引导模型。旧核心修正函数/测试仍保留以兼容旧状态。
- 训练标注页新增“标注已可用 / 后台任务中 / 斜切 3D 只读”的就绪提示；若当前在斜切/3D 只读视图，会显示「切回原始切片并启用标注」按钮。前景/背景按钮点击后会立刻刷新互斥的选中状态（避免旧实现在切换后视觉上仍像没有选中）；全套实测 47 passed，UI 测试实际点击前景/背景并断言类别切换与选中态。

## 5. 回退

不启动 LSA 即可沿用旧流程；旧 `napari_roi_annotator.py`、`cumulative_rf.py`、旧工作区文件未改。LSA 的新状态全部在 `<workspace>/lsa/`，删除该目录（仅在确认不需要新审核结果时）即可回到旧状态。
