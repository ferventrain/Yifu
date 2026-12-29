---
name: cfos-standard-delivery
description: c-Fos 全脑项目的标准交付图三件套（全脑3D渲染三联图 no title、10个bregma位置热图、2×11区域3D热图组合）的可执行生成与验收。用户要求 cFos 标准交付、按标准出/重出色图、整理 cfos 结果包、或复现 cfos 标准图时触发。必须使用本 skill 的 scripts/run_standard_delivery.py，不要用 repo 的通用 heatmap/volume_heatmap_3d 程序替代。
---

# cfos-standard-delivery：全脑 c-Fos 标准交付三件套（可执行版）

自 2026-12-28 起，全脑 c-Fos 标准交付必须同时有：

1. **全脑 3D 渲染三联图**：每样本一张，`no title`，只有三张视图 + legend。
2. **10 个 bregma 位置热图**：三列 `xiong | ci | ci−xiong 差异`，10 行，另附**独立标尺图**。
3. **2×11 区域 3D 渲染热图组合图**：上排 xiong、下排 ci；11 个脑区列；只有区域/样本标签 + 一支两行共用色条。

三项都必须放进最终结果目录（代表项目是 `06_cfos_standard_figures/`），并更新顶层 README、`00_结果总览.xlsx` 文件清单/总 ZIP。

## 0. 2026-12-29 修复的“换电脑复现失败”根因

之前只有这份文字说明进了 repo，真正的脚本留在 `S:\Arivis_Analysis\_active\SQ_25_2611_0575\_archive\scripts`（另一台电脑没有）→ 别人只能用 repo 里的通用画图程序，得到完全不同风格。另外还有这些没写清：

- “Tol muted”只写名字**没给 11 个 hex**；直接用 Tol muted 默认值/别的库会偏色。
- 中间文件 `region_groups_cfos_3d.json`、`point_sampling_summary.json`、`all_11_v1/*_localdensity_raw.png` 没说明谁生成、叫什么、矩阵用 raw 还是带 colorbar preview。
- 没写清输入必须是哪些 TIFF/工作簿、路径、环境版本和准确命令。
- triptych 的 CNU 是大脑区（含纹状体+苍白球）；2×11 热图则把 Striatum 与 Pallidum 当成两个独立 BrainGlobe 结构，**两套分组不能混用**。
- 3D 区域的 `raw` 是 **1800×1350 全黑底、无文字无 colorbar**；矩阵必须拼 raw，不能拼 `..._preview.png`（那一张带色条/标注）。

**现在已经把实际可用脚本打进本 skill：**

```
.zcode/skills/cfos-standard-delivery/
  SKILL.md
  requirements.txt
  assets/standard_spec.json                 # 全部锁定参数（机器可读）
  assets/region_groups_cfos_3d.json         # brainrender 的 11 组配色/层级
  scripts/run_standard_delivery.py          # 唯一标准入口
  scripts/run_standard_delivery.py 调用的实现:
    prepare_cfos_3d_points.py
    render_cfos_3d_brainrender.py
    compose_cfos_standard_triptych.py
    render_cfos_bregma_slices.py
    render_cfos_region_density_3d.py
    summarize_region_heatmaps_preview.py
    compose_cfos_region_heatmap_matrix.py
    verify_standard_figures.py
    delivery_paths.py
```

脚本已经不含任何 `S:\...` 硬编码，项目目录、样本目录、输出目录全部由参数/环境变量传入。项目归档里的同名脚本是历史副本，**复现只用本 skill 的脚本**。

## 1. 环境与前置输入

### 环境（已在 Windows 10 + yifu micromamba 环境验证）

Python 3.11.15；`numpy 2.4.6, scipy 1.15.3, tifffile 2026.3.3, matplotlib 3.11.0, Pillow 12.2.0, openpyxl 3.1.5, brainglobe-atlasapi 2.3.1, brainrender 2.1.20, vedo 2026.6.1, vtk 9.6.2, pydantic 2.13.4`。完整清单见 `requirements.txt`。另需 PyMuPDF（`pip install pymupdf` 或装进环境）才能运行 PDF 文字验收；缺它时 verify 会跳过 PDF 文字检查但仍做像素检查。

```powershell
python -m pip install -r .zcode/skills/cfos-standard-delivery/requirements.txt
python -c "from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas; a=BrainGlobeAtlas('allen_mouse_25um'); print(a.atlas_name, a.annotation.shape)"
```

Atlas 用 `allen_mouse_25um`，必须是 BrainGlobe 本地 atlas 缓存（无网络时把已下载的 `~/.brainglobe/allen_mouse_25um*` 一起拷过去）。VTK/brainrender/vedo 是离屏 OpenGL 渲染，服务器无显示器时需可用 EGL/OSMesa/xvfb；本 skill 只在带图形栈的 Windows/yifu 完整验证过。

### 每个样本目录必须具备（缺一不可，脚本会报明确 FileNotFound）

```
<sample_dir>/
  results/*_brain_distribution_stats.xlsx      标准 cFos 结果工作簿（仅用于 triptych）
  visualization/cfos_atlas_count.tiff          atlas-space c-Fos 阳性原生体素计数
  visualization/tissue_atlas_count_4x.tiff     atlas-space 4×下采样组织掩膜计数（bregma+区域热图）
```

- `cfos_atlas_count.tiff`：由 `ch1_mask.zarr`（cFos 阳性分割）用既有 `warp_mask_zarr_to_atlas_points` 反配准到 25µm atlas 的计数体积。每个 atlas voxel 的值 = 落入该 bin 的 **cfos 阳性原生长方体体素个数**。shape `(320, 528, 456)` 是 (SI, AP, LR)；脚本读后 `transpose(1,0,2)` 成 (AP, SI, LR)，再交给 BrainGlobe。原生 voxel `1.8×1.8×2.0µm = 6.48µm³`；atlas bin `25³=15625µm³`。**不加** `density_tissue` 之类别的归一化；与标准表 Voxel Density 对照用这个体积换算。
- `tissue_atlas_count_4x.tiff`：由 `ch0_brain_mask_dl.zarr`（**4×下采样的脑组织 mask**，网格 7.2×7.2×8.0µm，coarse voxel 414.72µm³）用与上面**同一套 inverse transform / 同一 affine** 反配准成 25µm atlas 计数体积；同 `(320,528,456)`。值 = coarse mask 体素计数。它只是组织分母，**不是** cFos mask 密度。
  - 代表项目生成代码在 `_archive/scripts/` 或 `pipeline_modules/visualization/warp_mask_zarr_to_atlas_points.py` 的调用记录； xiong 与 ci 都要有。**不要用全分辨率 `upsampled_atlas_label.zarr` 做主任意 tissue warp（太慢，曾取消）**。
- 工作簿：`<sample_dir>/results/` 下必须只有一张 `*_brain_distribution_stats.xlsx`。读 `Level_0` sheet 的 root 行 `Signal Count`、`Signal Voxels`、`Total Voxels`（prepare 主要用 `Signal Count` 算点数）。
- 不需要原始 TIFF/zarr 才能重出这三张图；有上面两个 atlas-space TIFF + workbook 就够。`cfos_atlas_count.tiff` 绝不能换成普通 raw signal 强度图。

## 2. 唯一运行入口（照着粘贴；单行）

在 Yifu 仓库根目录、用 yifu 环境 Python：

```powershell
python .zcode/skills/cfos-standard-delivery/scripts/run_standard_delivery.py --project-dir S:/Arivis_Analysis/_active/SQ_25_2611_0575 --sample "xiong=S:/Arivis_Analysis/_active/SQ_25_2611_0575/SQ_25_2611_0575_SD_nao_xiong" --sample "ci=S:/Arivis_Analysis/_active/SQ_25_2611_0575/SQ_25_2611_0575_SD_nao_ci" --work-dir S:/Arivis_Analysis/_active/SQ_25_2611_0575/_archive/skill_repro_qa_20261229/work --out-dir S:/Arivis_Analysis/_active/SQ_25_2611_0575/_archive/skill_repro_qa_20261229/out
```

（把 `--work-dir/--out-dir` 换成自己的 QA/临时目录；不加时默认 `<project>/_archive/cfos_delivery_work` 和 `<project>/_archive/cfos_standard_figures_delivery`。项目 ID 默认取 project-dir 的文件夹名，也是输出文件前缀；可用 `--project-id` 指定。）

- 恰好两个 `--sample NAME=DIR`：**第一个是左列/上排（xiong），第二个是右列/下排（ci）**；差异列始终是 **second − first**。要复现代表项目必须 `--sample xiong=... --sample ci=...`。脚本通用支持别的名字，但所有“xiong/ci”标签会变成你传入的两个名字。
- `--stages` 默认 `triptych,bregma,matrix,verify`（或 `all`）。只重做出问题的阶段可传 `--stages bregma`/`matrix`/`triptych`；最后可单独 `verify`。完整重跑会实际重建 22 个 vedo 3D 体积并重渲染 brainrender 点云，比只合成图片慢；全程 stdout 有 RUN/进度行。
- 输出全部写到 `--out-dir`，不会改你的正式交付目录；验收通过后由操作者复制到最终 `06_cfos_standard_figures/`。
- **不要**直接使用 `pipeline_modules.visualization.heatmap`、`pipeline_modules.visualization.volume_heatmap_3d.render_heatmap`、`pipeline_modules.visualization.bregma_mip`、`region_mip_export` 之类通用入口来生成这三件套，它们不是本标准的渲染器，会得到别的配色/几何/版式。标准脚本只复用 `render_points_brainrender.py`（triptych 的点图 helper）、`atlas_slice.py` + `slice_heatmap_render.py`（bregma 的 2D 像素渲染 helper）和 BrainGlobe/vedo 底层；其余全部在本 skill 脚本里。

## 3. 输出目录与标准规格（必须逐项对上）

```
<out-dir>/
  01_wholebrain_3D_triptych/
    <PROJECT>_<sample>_wholebrain_3D_triptych.png   # 4800×2000 RGB
    ...pdf
  02_bregma_heatmaps_10positions/
    <PROJECT>_cfos_local_density_bregma_slices_with_difference_3columns_noscale.png # 2550×5450
    ...pdf
    <PROJECT>_bregma_color_scales.png               # 2100×600，单独标尺图
    ...pdf
    slices/<first>/<PROJECT>_<first>_bregma_p2.57mm.png ...   # 10张；1720×1236，无文字/无标尺
    slices/<second>/<PROJECT>_<second>_bregma_m6.47mm.png ... # 10张
    slices/difference_<second>_minus_<first>/<PROJECT>_<second>_minus_<first>_bregma_p2.57mm.png ... # 10张
    bregma_slice_index.csv, figure_metadata.json
    source_data/<sample>_density_stats.json
    source_data/difference_<second>_minus_<first>_stats.json
  03_region_3D_heatmap_matrix/
    <PROJECT>_3D_region_heatmap_matrix_2x11.png     # 5550×780 RGB
    ...pdf
    region_heatmap_density_summary.xlsx             # 22行密度分位/加权均值/口径
```

`<work-dir>` 里保留全部中间物：`brainrender_work/`（点云/重渲染视图/元数据）、`region_heatmaps/all_11_v1/`（22张 raw + 22 preview + JSON + overview/summary）、`bregma_slices_work/`。不要把中间物混进最终结果目录。

### 3.1 全脑 3D 三联图（01）

- 每样本一张，**图内完全无 title/副标题/样本名/点数比例/footer**，只有三张 view + 底部 legend。样本只由文件名区分。
- 输出 4800×2000、DPI200；源视图 3200×2400 由 `render_cfos_3d_brainrender.py` 重渲染，再由 `compose_cfos_standard_triptych.py` 拼。
- 从左到右 view：`top`（俯视/背侧观）、`left`（左侧观）、`bottom`（仰视/腹侧观）。布局：`figsize=(24,10)`, `x=[0.02,0.345,0.67]`, `width=0.31`, `bottom=0.365`, `panel_h=width*24*(2400/3200)/10=0.558`。legend：`loc=lower center`, bbox `(0.5,0.095)`, `ncol=6`, fontsize14, frame off，文字色 `#F1F4F7`，marker size12.5。legend 两行布局顺序 index `[0,6,1,7,2,8,3,9,4,10,5]`。
- **精确 11 组色（不要换 Tol muted 默认，也不要 NPG/Tableau）**：

| group (legend label) | 精确 hex | 含义 |
|---|---|---|
| Isocortex (ISO) | `#A6D9F2` | 大脑皮层 |
| OLF | `#E6D999` | 嗅觉区 |
| HPF | `#73BFB2` | 海马 |
| CTXsp | `#6659A6` | 皮层下板 |
| CNU | `#B2B266` | 大脑核团(纹状体+苍白球；triptych用) |
| TH | `#D98C99` | 丘脑 |
| HY | `#A65980` | 下丘脑 |
| MB | `#4C9966` | 中脑 |
| HB | `#BF73B2` | 后脑 |
| CB | `#E6E6E6` | 小脑 |
| Other (fiber tracts + VS) | `#7F8794` | fiber tracts + VS |

  这些是“Tol muted 基础色向白混合25%”后的已验收值（注释里的说法），**锁定 hex 以 `assets/region_groups_cfos_3d.json` 和 `assets/standard_spec.json` 为准**。圆点与所属半透明大区网格同色。
- 渲染（`render_cfos_3d_brainrender.py`）：`brainrender 2.1.20` + vedo offscreen；背景 `#000000`、无 axes、无 root mesh；`point_radius_um=30`, `point_alpha=0.98`, `point_resolution=10`, `region_alpha=0.14`, shader `glossy`, `light_intensity=1.05`, `ambient=0.24`, `screenshot_scale=2`, FOV30°。
- 相机：三视角由 atlas root mesh 范围自动算（top: 从背侧上方、viewup 前向；left: 从解剖左侧、viewup dorsal；bottom: 从腹侧、viewup 前向；margin top1.16/left1.22/bottom1.20）。`render_cfos_3d_brainrender.py` 内 `build_cameras()` 是唯一权威；它已处理 brainrender 把 atlas z 轴 sign-flip 的坐标系（raw ML→world z 取反）。当前产物元数据记录在 `work/brainrender_work/final_views/render_metadata.json`。
- **点云不是随便撒点**：`prepare_cfos_3d_points.py` 从每样本工作簿 `Level_0` root `Signal Count` 取总数，按共同比例 **1/50 (2%)**：`n_points=round(root Signal Count/50)`。代表项目 xiong **35,479**、ci **33,371**（比例一致，不是各取固定数量）。抽样：以 `cfos_atlas_count.tiff` 的计数为权重，在正 atlas bins 上做**系统 PPS 抽样（不放回）**，每个点落在 25µm bin 中心 → 各自加 ±8.75µm 的 sub-bin jitter；xiong seed `20261222`、ci `20261223`（同输入/同版本才字节级一致）；**两样本不是配对点**。分组：BrainGlobe `allen_mouse_25um` annotation 的顶层 division 映射到上表 10 个主要区（`MAJOR_ACRONYMS`: Isocortex315, OLF698, HPF1089, CTXsp703, CNU623, TH549, HY1097, MB313, HB1065, CB512），其他归 `Other`（`fiber tracts`、`VS`）。注意 triptych 的 CNU 是一个 group；不要拿 11-region 热图的 STR/PAL 两个结构来改这个 palette/group。

### 3.2 十个 bregma 位置热图 + 第三列差异 + 独立标尺（02）

- 主图 **2550×5450 px**，PDF 1224×2616 pt，**主图内绝不能有任何 colorbar/标尺**。顶部列名：第一样本（xiong）/第二样本（ci）/`ci − xiong difference`；左侧小标 `Bregma` +10个带符号 mm 行；不加总标题。
- 行序（top→bottom），两行输入拼成一列：`+2.57, +1.93, +0.97, −0.47, −2.03, −2.27, −3.07, −4.23, −5.63, −6.47 mm`。前5项是用户第一行，后5项是第二行。
- bregma→atlas：`DEFAULT_BREGMA_INDEX=(DV18, AP216, ML228)`，25µm；`AP_index=round(216 − mm*40)`（负值向后）；得到 `113,139,177,235,297,307,339,385,441,475`。实际层面 realized mm 与给出值最多差0.005mm，写 `bregma_slice_index.csv` / metadata。
- **指标**：全脑 **local c-Fos density** = `Gaussian_σ(局部 cFos 阳性组织体积)/Gaussian_σ(局部组织体积) ×100%`，σ=100µm（4 atlas voxels），分母/分子只用同脑同 atlas 的上述两份 TIFF。仅当 voxel 在 atlas annotation>0 且 smoothed local tissue support `den≥0.05` 才计算；这是为消除近零边界除法的伪热点。输出单位 `% of local tissue volume`。它**不是**标准表 weighted regional Voxel Density（后者是全 ROI 配环比，不是逐 voxel 平滑），不要拿后者直接绘制这个场。
- 密度列配色：**黑底 `#000000` + matplotlib 标准、未修改的 `magma` RGB，正值体素完全不透明**（`alpha stops=[(0,0),(1e-5,1.0),(1,1)]`），不要改透明底图或白底。两样本密度列共用 **0–1.5%** 绝对刻度，vmin=0、gamma=1、超过1.5%截断；它只在独立标尺图里画，主图不画。
- 轮廓：2D atlas region boundaries **`#EAF0F6`, linewidth 1.15pt**；脑外轮廓 **`#FFFFFF`, linewidth 1.80pt**（native slice pixel scale 4×）。早期0.28/0.62pt在成品尺度几乎看不见，用户会觉得糊；不要退回细线。
- **差异（第三列，在每个bregma行最右）**：逐同一 atlas voxel `second − first`（这里是 ci − xiong）的 local density，单位 **percentage points**，不是 log2FC，也不是相对变化，更不能拿 RGB 相减。必须两均有效才考虑（xiong/ci分别~3229万/3213万，both-valid 32,106,206；其余黑）。**显示阈值：只对 |Δ| > 0.20 pp 着色（严格大于；≤0.20 或无效为黑）**；全atlas有效体素中 16.81% 着色，83.19% 黑，各层 3.9–23.9%。差值统计仍对全部有效体素计算，不因显示阈值删数据；全atlas mean +0.00012pp、SD0.1583pp、正50.39%/负49.54%。
- 差异配色 `cfos_diff_cyan_red_threshold020`：**负（second<first）青蓝/青；正（second>first）红色**；**不要橙/琥珀/黄**。norm线性 −0.4..+0.4pp（范围外截断；全atlas 3.12%、各层0.52–5.83%）。色标停靠点（norm0→1）：

  `0.0 #7DE3F4; 0.035 #31C7E8; 0.09 #13A8CF; 0.15 #0C70A8; 0.20 #0A4E7D; 0.249 #07365B; 0.25 #000000; 0.75 #000000; 0.7501 #5A0B0B; 0.81 #981014; 0.87 #CE1B1E; 0.92 #F32B2F; 0.97 #FF4545; 1.0 #FF6666`

  即中央 **norm0.25–0.75 纯黑阈值带**（±0.20pp），两端才青蓝/红。
- **独立标尺图** `SQ_…_bregma_color_scales.png/.pdf`：2100×600 px（PDF1008×288pt），黑底，两条短**横向**色条并排。左条=magma density0–1.5，标题 `Local c-Fos density` / `(% of local tissue volume)`；右条=ci−xiong difference，标题 `ci − xiong difference (percentage points)`，下一行 `colour shown only for |Δ| > 0.20 pp; black = |Δ| ≤ 0.20 pp or invalid`；右条刻度 `−0.4,−0.2,0.0,+0.2,+0.4`，下方青字 `ci < xiong`、红字 `ci > xiong`。右条中段黑带对应 norm0.25–0.75。方向标签中心 y=352px（不能放在310px，会和刻度重叠）。主图里没有色条，只有此独立图有。

### 3.3 2×11 区域 3D 热图组合（03）

- 一张 **2行×11列** 的 `5550×780 px`（PDF2664×374.4pt）RGB。**上排 xiong、下排 ci**；每行从左到右：

  `Isocortex → Olfactory areas → Hippocampal formation → Cortical subplate → Striatum → Pallidum → Thalamus → Hypothalamus → Midbrain → Hindbrain → Cerebellum`

- **图内文字只允许**：11 个脑区列名（顶部）+ 左侧两个样本行名（xiong/ci）+ 右侧**一支**两行共用的 magma 色条（刻度0.0,0.3,0.6,0.9,1.2,1.5 与标签 `Local c-Fos density (% of local tissue volume)`）。无 title、无副标题、无其他 annotation、无每格 colorbar。色条只画一次 `cax`；两行同一绝对刻度0–1.5%。
- 每格 raw 渲染 1800×1350，黑底、标准 magma、不透明正向体积（alpha stops同 3.2）、**只显示该脑区自身 BrainGlobe mesh 的浅冷灰轮廓 (#C3CBD6, alpha0.18)，绝不加整脑/root轮廓**。直前视 `az=180°, el=0°`（沿前后轴向前看，背侧朝上），FOV30°，每区 bounding-sphere margin1.20；vedo坐标 viewup `(0,-1,0)`。vedo `Volume` spacing `(25,25,25)`，`mode=1`（MIP），`clip(density_percent/1.5,0,1)**1.0`，9点标准 magma anchors。
- 每格密度与 3.2 **同公式同输入**但**只在所选 ROI mask 内**做归一化高斯：分子 `Gσ(signal_frac*m)`、分母 `Gσ(tissue_frac*m)`；`σ=100µm(4 vox)`，仅 ROI 内 `den≥0.05` 计算。**必须把 cropped ratio 回填到整 `(AP,SI,LR)` 网格**再喂 vedo；否则热图与轮廓错位。
- **11 个脑区不是随便按名字 substring 选 mask**：用 BrainGlobe `allen_mouse_25um` structure id 的自身+全部 descendants。当前 atlas：Isocortex `315`, OLF `698`, HPF `1089`, CTXsp `703`, Striatum `STR 477`, Pallidum `PAL 803`, TH `549`, HY `1097`, MB `313`, HB `1065`, CB `512`。`STR`含22个后代（纹状体+杏仁核等全部），`PAL`含14个；两者互斥完全覆盖 `CNU(623)` 的 3,476,934 voxels（用于 triptych 的 CNU 组）；11区合计 28,774,455 voxels。不要用 repo `volume_heatmap_3d.region_mask_from_acronyms`（旧CSV ids：Isocortex=305 与当前 annotation 315 不一致，会把脑区选错），也不要用 hot 区 mask 去重算。
- 色标全22格共用 `vmax=1.5%` 绝对刻度，不按行/格 autoscale。整体加权密度两样本几乎相同（全脑0.3425% vs0.3436%），所以两行整体亮度接近是真实；但局部有差（ci vs xiong: Striatum +13.5%、Pallidum +11.4%、HPF −14.0%、CTXsp −8.8%）。如果用户嫌看不出差异，不要悄悄逐行拉满；可另做差值说明。
- 数值附表 `region_heatmap_density_summary.xlsx` 是放在同目录的独立表，不是图像内容；列包括每区 weighted global density、local density quantiles、σ、有效voxel等。
- 组合布局锁定：`W5550,H780`，`left0=220,panel_w=430,gap=14,top0=62,row_gap=12,panel_h=322.5`，`colorbar x=5220,w=22,bottom=61,h=657`，row font17.5/col font13.0，DPI150。

## 4. 验收与真实复现证据（2026-12-29）

`run_standard_delivery.py` 最后会调 `verify_standard_figures.py`，必须看到 `ALL CHECKS PASSED`：

```powershell
python .zcode/skills/cfos-standard-delivery/scripts/verify_standard_figures.py --out-dir <out-dir> --project-id SQ_25_2611_0575 --samples xiong,ci
```

它会检查：3 个成品大小/非空；triptych 顶部20行纯黑且 PDF 文本恰好11个legend标签；bregma 主图右侧x≥2450全黑/无色条文字、独立色标2100×600且有红和青像素、30张单切片、metadata阈值0.2/limits±0.4、差值统计存在；矩阵5550×780、22格非空、PDF文本严格标签集；汇总xlsx存在。安装 PyMuPDF 时还会校验 PDF 文字（无它会提示 SKIP）。

**已实跑完整复现**：把本 skill 的脚本对代表项目原始 atlas-space TIFF 重跑（brainrender 也重渲染、30张bregma单切片、22张raw 3D区域热图全部重算），exit=0，`verify` 在带 PyMuPDF 时 `ALL CHECKS PASSED`。重跑目录 `_archive/skill_repro_qa_20261229/out` 与正式 `SQ_25_2611_0575_cfos_results/06_cfos_standard_figures` 比对：

- triptych xiong/ci 4800×2000、bregma主图2550×5450、独立色标2100×600、2×11矩阵5550×780：**PNG SHA256 全部相同、逐像素最大差=0**；30张 bregma 单切片、22张区域 raw 也全部字节相同。
- 对比记录：`S:\Arivis_Analysis\_active\SQ_25_2611_0575\_archive\qa\skill_repro_vs_final_compare.txt`；运行日志 `S:\Yifu\_tmp\skill_repro_qa_run.log`、带PDF文本验收 `S:\Yifu\_tmp\skill_repro_verify_text.log`。
- 同输入+同依赖版本下可字节级重出；跨平台/版本导致微小渲染差异时至少用 verify 规格验收，不要改配色/布局来“凑”。

关键 QA 数值（仅样式验收参考）：triptych PDF 11行文字；bregma PDF 1页、非黑约28.4%、pureblack约67%；色标图 2100×600（PDF1008×288pt），左条magma x110≈(1,0,5)暗→x860≈(252,251,189)亮，右条x1140≈(116,224,243)青蓝、x1400/x1600纯黑阈值带、x1880≈(255,85,85)红；矩阵PDF文本20 spans（11区名+xiong/ci+6刻度+1标签），无title/annotation。

## 5. 已知坑（复用时先查）

- **混用通用 heatmap 程序/旧脚本副本**：另一电脑没有 `S:\...\_archive\scripts`，只靠本skill文字会被迫用错程序。现在用 skill 自带 `scripts/`；不要从代表项目 `_archive` 拷旧版（那些有 `S:\` 硬编码，且旧版可能还是 11×2/两列bregma/带色条主图等历史风格）。
- **旧历史风格已全部弃用**：11×2 矩阵是错的（用户纠正说错了，要 **2×11** 上xiong下ci）；bregma 旧两列无差异/橙黄差异/0.10阈值/主图带色条/黑底白底混搭都已弃用；当前唯一最终规格是本文+`assets/standard_spec.json`。
- **颜色**：不要用 Tol muted 默认原色、NPG、Tableau；triptych 用第3.1精确hex。任何 `magma` 必须是 matplotlib 标准未改；密度正值体素完全不透明；不给少量正体素加透明；不用白底。bregma轮廓太细会糊，用 1.15/1.80pt 亮线。
- **2D density 口径**：必须 normalized local convolution，只在该区 mask 内做；不能直接对 `cfos_atlas_count/REF*` 做普通 Gaussian后除以全脑 tissue（会把 ROI 外信号混进来或边缘发散）。必须回填全网格后展示。CB 全脑绝对密度极低（xiong0.0267%/ci0.0178%，均值权重），在0–1.5%下暗紫近黑是真实，不是漏渲染；若要另给0–0.3%调阅版必须标不同刻度，不要冒充主图。
- **3D区域mask**：用 `BrainGlobeAtlas.structures` 的 name/acronym→id + `get_structure_descendants(rid)`（此版本返回 acronym 列表，再 `atlas.structures[acr]['id']`）；不要用旧 repo CSV mask ids。`Striatum` 是本项目用户口语里对应 BrainGlobe `STR` 全 descendants（包含杏仁核等下结构），`Pallidum`=PAL descendants；跟 triptych 的 CNU 组不同粒度。
- **brainrender 点云**：1/50 是共同比例，不是每脑固定数；原始点云种子/抽样必须先跑 `prepare_cfos_3d_points.py`；不要直接把 `points.csv` 自行视为均匀分布。brainrender 对 actor 的 z sign flip 已被 `build_cameras` 处理，不要自己另设相机坐标导致左右镜像/上下颠倒。检查左右：`left` 是从解剖左侧看，不是从放疗惯例右侧。
- **fitz 审计**：PDF点=像素×72/DPI；文字提取可能因两端字体/减号/裁剪缺正负号（bregma曾因边距/色条轴坐标裁掉文字）。当前 verify 用 PyMuPDF；没装就跳过文本。
- **brain mask 默认（2026-12-29）**：registration 的 halo mask 设置已删除；`registration.brain_mask_source` 默认 `none`，只有明确 `"dl_fusion3"` 才启用 DL brain mask；旧 `halo_mask`/`"halo"` 无效。当前项目两个样本显式 opt-in 并保有 `ch0_brain_mask_dl.zarr`，做 tissue volume 时用得到。新项目若未 opt-in，需自行决定是否开启 brain mask 后重算 tissue 分母；standard delivery 不会偷偷推 mask。
- **不要拿别的程序/另一个项目的数据**：检查路径/文件名前缀（project ID）、样本顺序（first/second），以及结果是不是来自当前项目根下对应样本。另一个电脑复现时先输出到自己的 QA/临时目录，用 `verify_standard_figures.py` 验收后再与已有正式最终产物对照；不要直接覆盖正式结果。

## 6. 代表项目最终交付 & 数值校验点

正式：`S:\Arivis_Analysis\_active\SQ_25_2611_0575\SQ_25_2611_0575_cfos_results\06_cfos_standard_figures/`（49文件，总ZIP 102文件；2026-12-28晚版含独立色标、无标尺bregma主图_noscale、2×11矩阵）。顶层 `README.txt/pdf`、`00_结果总览.xlsx`文件清单已同步；最终ZIP `SQ_25_2611_0575_cfos_results.zip` 102 files。

- xiong/ci 11区 weighted Voxel Density%（用于和表核对）：Isocortex .4129/.4078；OLF .5021/.5233；HPF .3962/.3409；CTXsp .7837/.7149；Striatum .3189/.3618；Pallidum .3775/.4204；TH .2672/.2837；HY .6291/.6235；MB .4377/.4255；HB .2211/.2270；CB .0267/.0178。
- 2×11矩阵来自 `_archive/region_heatmap_previews/all_11_v1/{sample}_{region}_localdensity_raw.png`（各1800×1350）；原始JSON存各区分位。
- 项目历史文件（只读参考，不要改）：`PROJECT.md`、`_archive/qa/standard_figures_qa.txt`、`standard_matrix_qa.txt`、`bregma_slices_with_difference_qa.txt`、`bregma_scales_qa.txt`、`standard_bundle_final_verify.txt`、`standard_bundle_separate_scales_verify.txt`。当前 skill 复现证据见第4节。

本 skill 是标准图的可执行唯一来源。新项目改路径只需通过 CLI 传 `--project-dir/--sample/--out-dir`，不要改脚本里的常量或改回旧程序；项目输出、README、总ZIP的收尾按 `yifu-work/SKILL.md` 与 `AGENTS.md`。
