---
name: cfos-standard-delivery
description: c-Fos 全脑项目的标准交付图三件套与验收规则。用户要求 cFos 标准交付、补全交付图、整理 cfos 结果包，或声称“按标准出 cfos 图”时触发。自 2026-12-28 起，全脑 c-Fos 的标准交付必须同时包含：①全脑 3D 渲染三联图（no title，只有三张图和 legend）；②10 个 bregma 位置热图；③2×11 的 3D 渲染热图组合图（上排xiong、下排ci，11个脑区横向排开）。
---

# cfos-standard-delivery：全脑 c-Fos 标准交付三件套

用户 2026-12-28 定稿：以后 c-Fos 的标准交付物必须同时有下面三项，缺一不算完整交付。三项与原有标准统计表（每样本 *_brain_distribution_stats.xlsx）、QC、README 放在同一个最终结果文件夹；推荐放 `<结果文件夹>/06_cfos_standard_figures/`（若项目已有编号目录，沿用项目编号，不另起散目录）。

## 三项标准交付

### 01 全脑 3D 渲染三联图（no title，只有三张图和 legend）

- 每个样本一张（如 `SQ_25_2611_0575_xiong_wholebrain_3D_triptych.png/.pdf`）；文件名必须含样本名，因为**图内不写样本名**。
- 图内只允许：从左到右三张 view = **俯视（背侧观）/ 左视（左侧观）/ 仰视（腹侧观）** + 底部区域配色 **legend**。**不要 title、不要副标题、不要样本标题、不要点数/统计/比例说明、不要 footer**。
- 已验收风格：纯黑背景，半透明大区网格与 c-Fos 圆点同色；区域共 11 组 = Isocortex (ISO)、OLF、HPF、CTXsp、CNU、TH、HY、MB、HB、CB、Other (fiber tracts+VS)。采用 **Tol muted** 低彩度同调配色系列（代表项目最终版由 `point_sampling_summary.json` 的 group_colors 提供，不在代码里另行造色）。
- 圆点数量按统一比例等比例降采样，不是每脑取固定数量：代表项目 xiong 35,479 / ci 33,371，各自 root Signal Count 的 1/50；点位置来自反配准 atlas 的 c-Fos 阳性体素计数加权抽样；同区域同色。
- 三联图只是三张全脑点图 + legend；与 05 目录里的六张独立无标题原图并存，不替换它们。

### 02 10 个 bregma 位置热图（含 ci−xiong 差异热图第三列）

- 主图：一张**三列×十行**的纵向总图：左列 xiong、中列 ci、右列 **ci − xiong difference**（2026-12-28用户要求“再帮我加一行差异热图，用不一样的颜色”后的定稿；差异图加在每个bregma行最右作为第三列，与左两列同层直接对照）。代表项目 `SQ_25_2611_0575_cfos_local_density_bregma_slices_with_difference_3columns_noscale.png/.pdf`，**2550×5450 px（PDF1224×2616pt）**；**主图内不放任何colorbar/标尺**（用户：“标尺你可以单独给我放一个图片，现在放在右边太长一个了”）。色标另图：同目录 `SQ_25_2611_0575_bregma_color_scales.png/.pdf`，**2100×600 px（PDF1008×288pt）**，黑底、两条短横向色条并排（左magma密度0–1.5%、右差异青蓝-黑-红±0.4pp/中段±0.20pp黑阈值带，右条上方注明阈值/无效黑，下方青字ci<xiong、红字ci>xiong）。旧两列图归档 `_archive/superseded_bregma_2columns_20261228/`；带内嵌色条的旧主图归档 `_archive/superseded_bregma_red020_colorbars_embedded_20261228/`。
- 列顺序：左xiong，中ci，右ci−xiong difference；每个样本内自上而下10行。已验收位置、顺序：
  `+2.57, +1.93, +0.97, −0.47, −2.03, −2.27, −3.07, −4.23, −5.63, −6.47 mm`（前5行是用户第一行，后5行是第二行）。
- 密度列显示：**纯黑背景 + 标准、未修改的 magma**（无透明 alpha 改造）；全部行两脑共用 **0–1.5%** 的绝对色标（vmin=0，gamma=1.0，超过按上限截断）；此标尺只在独立color_scales小图，主图不放。顶部列名xiong/ci/`ci − xiong difference` +左侧`Bregma`/10个带正负号的mm行标，不加总标题。
- **差异热图（用户最终要求：红色系，且仅超过阈值才着色）**：逐同一atlas体素 `ci local density − xiong local density`，单位 **percentage points**（%局部组织体积的百分点）；必须两样本同体素都有效才可能显示（xiong/ci各有效~3229万/3213万，交集32,106,206）。**只有 |ci−xiong| > 0.20 pp 的体素才显示颜色；|差值|≤0.20pp或任一样本无效一律黑**（阈值由0.10提高至0.20，用户嫌亮区仍多；全atlas有效体素16.81%着色、83.19%置黑；各层着色3.9–23.9%）。用户嫌上一版橙/黄丑，2026-12-28改为：负值ci<xiong = 青蓝/青色（#7DE3F4→#31C7E8→#13A8CF→#0C70A8→#0A4E7D→#07365B），正值ci>xiong = **红色**（#5A0B0B→#981014→#CE1B1E→#F32B2F→#FF4545→#FF6666），不要再出现橙色/琥珀/黄色。配色名 `cfos_diff_cyan_red_threshold020`；norm仍线性覆盖−0.4..+0.4pp（超出±0.4截断，全atlas3.12%、各层0.52–5.83%），但独立标尺图右条中段 **norm0.25–0.75为纯黑阈值带（对应±0.20pp）**，只在两端显青蓝/红；右条标题 `ci − xiong difference (percentage points)`，下一行注明 `colour shown only for |Δ| > 0.20 pp; black = |Δ| ≤ 0.20 pp or invalid`，刻度 `−0.4,−0.2,0.0,+0.2,+0.4`；下方青字 `ci < xiong`、红字 `ci > xiong`。顶亮红=ci更高、中段黑、底亮青=ci更低。全atlas差值均值+0.00012pp、SD0.1583pp、正50.39%/负49.54%（统计仍对全部有效体素，不因显示阈值删数据）；数字来自 `source_data/difference_ci_minus_xiong_stats.json`。
- 必须让**脑区轮廓清楚可见**：Atlas region boundaries 浅灰白 `#EAF0F6`、线宽约1.15；脑外轮廓 `#FFFFFF`、线宽约1.80（在 25µm→4× native 切片渲染尺度）。太细（早期 0.28/0.62）在成品尺度几乎看不见，用户会认为是模糊热图。
- 指标：**全脑 local c-Fos density**（不是局限于某单区）= `Gaussian_sigma(cFos信号体素体积) / Gaussian_sigma(局部组织体积) ×100%`；σ=100µm。信号体积用既有 atlas-space c-Fos 阳性原生 voxel 计数×6.48µm³（1.8×1.8×2.0µm）；组织体积用 `ch0_brain_mask_dl.zarr`（4×下采样、7.2×7.2×8.0µm、voxel vol 414.72µm³）用**同一 inverse transforms** warp到 atlas 的计数×414.72µm³。仅 annotation>0 且局部组织支持度 den≥0.05 的体素计算 density（过滤极薄边界除近零导致的伪高热点）。
- bregma→atlas AP 索引：用仓库默认 `DEFAULT_BREGMA_INDEX=(DV18, AP216, ML228)`、25µm；`AP_index = round(216 − bregma_mm×40)`，会取最近25µm层面（realized mm 与用户四位值最多差0.005mm，写入 `bregma_slice_index.csv`）。按此得索引 113,139,177,235,297,307,339,385,441,475。
- 单切片 PNG（无文字/色条，1720×1236）：每样本10张放 `slices/<sample>/`，文件名 `..._bregma_p<abs>mm` / `..._bregma_m<abs>mm`（p=+，m=−）；另 `slices/difference_ci_minus_xiong/` 10张 `..._ci_minus_xiong_bregma_<p/m>mm.png`。另附独立标尺图 `SQ_25_2611_0575_bregma_color_scales.png/.pdf`、`bregma_slice_index.csv`、`figure_metadata.json`（含difference_column定义/cmap_stops/limits、独立色标文件名）、`source_data/<sample>_density_stats.json`、`source_data/difference_ci_minus_xiong_stats.json` 和 `README.txt`。02目录40文件（总图PNG/PDF2+独立色标PNG/PDF2+30单切片+README+CSV+meta+3统计）。

### 03 2×11 区域 3D 渲染热图组合图（上排 xiong、下排 ci）

- 一张 **2 行 × 11 列** 的组合图（代表项目 `..._3D_region_heatmap_matrix_2x11.png/.pdf`，5550×780 px）。用户更正：“说错了，2*11”；“两组横过来”=两个样本各自横成一行：**上排 xiong，下排 ci；11 个脑区在每行从左到右横排**。不要把版式再做回11行竖图（旧11×2已归档）。
- 列顺序（从左到右）：**Isocortex、Olfactory areas、Hippocampal formation、Cortical subplate、Striatum、Pallidum、Thalamus、Hypothalamus、Midbrain、Hindbrain、Cerebellum**。
- **图内文字只允许：11 个脑区列名（顶部）+ 左侧两个样本行名（xiong / ci）+ 右侧一支两行共用的 magma 色条（刻度0.0–1.5% 与一条指标标签）**。两行必须 share 同一把标尺（同一个绝对0–1.5% vmin/vmax、gamma1，不用每行独立normalize、也不用每格colorbar）；这是用户2026-12-28明确要求的，不要删掉。其余 title、副标题、其他 annotation/说明文字仍不要；每格只是该脑区的纯3D渲染。详细数值仍放同目录独立 xlsx/README。
- 每格渲染（用户已验收）：纯黑背景、**标准 magma**（不改 RGB/不透明消失）、只显示该脑区自身的半透明轮廓壳（BrainGlobe 自己的 mesh；浅冷灰 #C3CBD6 alpha≈0.18），**不显示整脑/root轮廓**；直前视（正前方向、背侧朝上、无斜角）。热图局部密度与 02 同一指标和 σ=100µm；显示色标仍为 absolute 0–1.5%（超出按上限显示）。代表项目的 `<格>` 来自 `..._localdensity_raw.png`（无 per-cell colorbar）。
- 可把 `region_heatmap_density_summary.xlsx` 放在03子目录作为数值附表，但它不是组合图图面的一部分。

## 目录与命名（代表项目已验收结构）

```
<结果文件夹>/06_cfos_standard_figures/
  README.txt + README.pdf
  01_wholebrain_3D_triptych/
    <project>_<sample>_wholebrain_3D_triptych.png / .pdf   # 每样本
  02_bregma_heatmaps_10positions/
    <project>_cfos_local_density_bregma_slices_with_difference_3columns_noscale.png / .pdf
    <project>_bregma_color_scales.png / .pdf  # 独立双横向色标，主图不带色条
    slices/<sample>/..._bregma_p2.57mm.png ... (每样本10张)
    slices/difference_ci_minus_xiong/..._ci_minus_xiong_bregma_p2.57mm.png ... (10张)
    bregma_slice_index.csv, figure_metadata.json, source_data/*_density_stats.json,
    source_data/difference_ci_minus_xiong_stats.json, README.txt
  03_region_3D_heatmap_matrix/
    <project>_3D_region_heatmap_matrix_2x11.png / .pdf
    region_heatmap_density_summary.xlsx
```

README 必须列清三件套各是什么、顺序/样本列、色标和坐标口径；更新该项目的顶层 `README.txt/pdf`、`00_结果总览.xlsx` 文件清单与总 ZIP，不能留旧文件计数。历史试错版本放 `_archive/superseded_*`，交付文件夹只留最终件；用户手动加进去的选送副本/zip 不删不改。

## 验收（自动化，别只看“声称画了线”）

1. **Triptych**：PDF 文本只含 legend 的区域名（代表项目为11项，无 title/样本名/点数/footer）；PNG 4800×2000 RGB、四边留黑、非黑约20%、图例在最下方。文件名区分样本。
2. **bregma + difference（红/青蓝+阈值版，主图无标尺）**：正式主图 **2550×5450 RGBA/PDF1页**，10行×3列：xiong/ci/diff各10张，30张单切片（xiong10、ci10、difference10）都在。**主图 fitz 文本仅14 spans且全部在页内**：`Bregma`+3列名xiong/ci/`ci − xiong difference`+10个带正负号mm；**主图不得出现 Local c-Fos density / percentage points / |Δ| 等色标文字或任何色条像素**，右侧只留黑边（bbox≈64,25,2373,5211; right margin≈176）。独立标尺图 `bregma_color_scales.png/.pdf`：**2100×600 RGBA（PDF1008×288pt）**，PDF17 spans全在页内，包括左标题`Local c-Fos density`/单位、右标题`ci − xiong difference (percentage points)`/说明`colour shown only for |Δ| > 0.20 pp; black = |Δ| ≤ 0.20 pp or invalid`、11个数值刻度、下方`ci < xiong`青字与`ci > xiong`红字；方向标签bbox top≈157pt必须>刻度bbox bottom≈147pt（曾中心310px重叠，已改中心352px）。横条像素y230：左magma x110≈(1,0,5)低→x860≈(252,251,189)高；右diff x1140≈(116,224,243)青蓝、x1400/x1600全黑阈值带、x1880≈(255,85,85)红。主图 nonblack≈28.41%、pureblack≈67.02%；颜色与阈值0.20pp数据同上（2.重阈值版）：32,106,206个both-valid中着色5,396,813=16.81%，其余黑；各层着色3.9–23.9%；red/cyan像素每层均存在，10张diff单切片orange-like=0。轮廓可见性：增强后单切片亮灰低饱和像素≈5%（旧0.44%）、Canny≈2.9%。黑底无白底。
3. **2×11 matrix**：`fitz`拼文本必须包含 xiong/ci + 11个脑区名 + 一支共用色条的刻度 `0.0,0.3,0.6,0.9,1.2,1.5` + 标签 `Local c-Fos density (% of local tissue volume)`，共20个 text span；不能出现 figure title/其他annotation词。xiong 的 y 在上、ci 在下，11个区名 x 从左到右按顺序；PDF各 span 边界不能越界（顶部name曾 y=1.7pt 几乎触页顶，最终 ycenter=34px；left0=220,panel_w=430,gap14,top0=62,row_gap12；row font17.5/col font13；colorbar x5220,w22,bottom61,h657, font tick12/label12.5）。22个 cell window 都非空、每格轮廓/热图可见（CB密度低颜色暗但非缺失）。尺寸 **5550×780 RGB，PDF 2664×374.4pt**。色条内部验证：y66≈(252,251,189)亮端，y390≈(183,55,121)中段，y710≈(1,1,8)暗端，658/658行非黑；同一cax只画一次 = 两行共用。
4. 三项指标必须同一：σ=100µm local cFos density，color scale0–1.5%；不能把之前透明 magma/白底试验混回最终图。

## 已踩过的坑（复用时优先看）

- **repo `volume_heatmap_3d.region_mask_from_acronyms` 的旧CSV ids（如 Isocortex 305）与当前 BrainGlobe allen_mouse_25um annotation ids（315）不一致，会把脑区选错**。用 `BrainGlobeAtlas.structures` 的 name/acronym→id，再 `get_structure_descendants`（此版本返回 acronym 字符串，要再 `structures[acr]['id']`）。`STR` id477 含22后代覆盖全部纹状体/杏仁核；`PAL` id803 含14后代；CNU=STR+PAL 全部无重叠无漏。别用旧 `region_metric_slices` 的区域mask。
- **3D局部密度错位**：在 ROI bbox 内算完 ratio 后必须回填到完整 `(AP,SI,LR)` atlas grid再渲染；把 cropped array 直接喂 `vedo.Volume` 会按原点坐标画，热图和轮廓整体错开。同相机渲染二值mask体积作 silhouette 验证 IoU（修正后0.986）。
- **边界伪热点**：ratio 的分子/分母在极薄边界同时接近0，ci OLF曾出现25112%的荒唐值。要求 smoothed local tissue support den≥0.05 再算 density；之后22区最大值0.78–2.32%合理。CB整体密度很低（区域均值 xiong0.0267%/ci0.0178%），统一0–1.5%刻度下呈暗紫近黑这是真实低密度，可另给0–0.3%调阅版但不要冒充统一刻度。
- **颜色返工史**：用户最终要黑底+标准未修改 magma、正向体积都不透明；不要透明最低色、不要白底、不要自定义alpha或 gamma<1 当最终；用户曾嫌亮黄/糖粉，最终分类配色是 Tol muted（不是NPG）。热图由 magma RGB直接上色；区域轮廓 #C3CBD6 α0.18。
- **2D切片轮廓**：`show_region_contours=True`不足以说明可见；0.16/0.28pt在最终690px显示时不足1px近乎隐形。最终用区域1.15pt #EAF0F6 +外轮廓1.80pt #FFFFFF。外围留白、文字、colorbar cax bottom必须算对。
- **两行亮度接近不是没共享标尺**：xiong/ci的22个原始区域热图本来就是同一绝对0–1.5% vmax+gamma1、同magma，所以组合矩阵两行早已同尺；用户仍要看到共用标尺，必须显式画一支shared colorbar。整体加权密度xiong0.3425% vs ci0.3436%（几乎相同），所以整体亮度本来就应接近；真正的样本差异是局部/分区小幅差异（如Striatum ci +13.5%、Pallidum ci +11.4%、HPF ci −14.0%、CTXsp ci −8.8%），不要为解决“看起来像”而擅自逐行autoscale。若要看差异，另做ci−xiong差值图或用同一绝对刻度说明；现行主图保持shared absolute scale。
- **bregma差异列不要用magma也不要双标尺混用**：差异统一ci−xiong（符号别反）；必须两样本均有效才显示，否则近边界单侧有效会造虚假大差值；青色/蓝色=负=ci低于xiong，**红=正=ci高于xiong**，零/阈值带黑；用户最终不要橙/黄。用独立diverging色图±0.4pp，并**只显示|差值|>0.20pp的体素**（等号及以下黑）；色图自身的中央黑带要跟阈值一致，色条也保留该黑带，不要只mask数据却把色条画成连续渐变。不要擅自改成逐层autoscale或改主密度色标。差异是density的百分点差（pp），不是log2FC、不是百分比相对变化、不是RGB图相减。
- **brainrender/vedo相机**：BrainGlobe atlas z 轴在 brainrender被 sign-flip；3D正前视用动画脚本 `az_deg=180,el_deg=0,dorsal up`。3D热图仅用该ROI的 BrainGlobe mesh；不显示 root whole brain。PIL/fitz审计中注意 PDF点=像素×72/DPI、行/列/质心方向；裁掉“+/−”符号时文本提取会缺正负号。
- **不要把被用户临时移走的文件当缺失自动重造**：先用 Get-ChildItem 看最终包实际状态，只补回本流程可证明是自己生成且被误移的最终件（例如05的ci三张从 `_archive/brainrender_work/final_views`；其余用户文件不要动）。

## 代表项目参考实现（只读模仿；不要硬编SQ项目ID到新项目）

根：`S:\Arivis_Analysis\_active\SQ_25_2611_0575`
- 3D全脑点云：`_archive/scripts/prepare_cfos_3d_points.py`、`render_cfos_3d_brainrender.py`；三联图：`compose_cfos_standard_triptych.py`。
- bregma：`_archive/scripts/render_cfos_bregma_slices.py`；结果在 `_archive/bregma_heatmaps_v1/`；README与参数在其内。
- 3D区域热图：`_archive/scripts/render_cfos_region_density_3d.py`（单区/批量 `--region all`）、`summarize_region_heatmaps_preview.py`；2×11图：`compose_cfos_region_heatmap_matrix.py`；最终矩阵在最终包 `06_cfos_standard_figures/03_region_3D_heatmap_matrix/`（原始无文字各脑渲染在 `_archive/region_heatmap_previews/all_11_v1/<sample>_<region>_localdensity_raw.png`）。旧11×2版归档于 `_archive/superseded_region_matrix_11x2_20261228/`。
- 最终成品示例：`S:\Arivis_Analysis\_active\SQ_25_2611_0575\SQ_25_2611_0575_cfos_results\06_cfos_standard_figures\`。
- 验收证据：项目 `_archive/qa/standard_figures_qa.txt`、`standard_matrix_qa.txt`、`bregma_slices_qa.txt`、`bregma_slices_contours_check.txt` 等。

改新项目时先读项目 `PROJECT.md` 和 `yifu-work/SKILL.md`；本skill只固定“cFos交付三件套”的内容/样式/验收，不替代项目分析口径与README规则。代码写项目 `_archive/scripts` 或作为本skill的工具扩展，不修改 pipeline_modules，除非用户明确授权。
