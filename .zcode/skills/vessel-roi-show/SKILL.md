---
name: vessel-roi-show
description: 血管样本局部区域（ROI）可视化三联图与旋转视频。对已分割+重建的血管样本，给定中心和边长生成同一方块、同一视角的三张图（原始信号角视角 MIP、mask 等值面、直径上色骨架+分支点）以及三段渐变切换的 360° 旋转视频。用户说"局部区域/典型区域出图、ROI 三联图、MIP+mask+骨架对照、旋转视频、方块展示"等时触发。
---

# vessel-roi-show：血管 ROI 三联图 + 旋转视频

## 前置条件（缺一不可，先向用户确认/检查）

1. 原始信号 zarr（dataset `0`，z,y,x 序）——如 `ch1.zarr`
2. 二值血管 mask zarr（dataset `0`）——如 `ch1_signal_thr1500_filtered.zarr`
3. 全脑 SWC 目录（`vessel_swc_export` 的输出，含 `<prefix>.swc`）——骨架从全脑裁剪，勿用局部重建
4. 体素大小（z,y,x µm）——zarr 不存体素大小，从 ims `DataSetInfo/Image` 的 ExtMax÷尺寸读
5. ROI 中心（z,y,x 体素，napari 里看点坐标时按此顺序）与边长（µm）

若 SWC 尚未导出：`python -m pipeline_modules.tubule_reconstruction.vessel_swc_export --run_dir <recon目录> --output_dir <recon目录>/swc --output_prefix <样本名>`。

## 使用（yifu env，仓库根目录为 cwd）

三联图（`roi3d_cube_{raw,mask,vessels}.png` 三个文件到 --out_dir）：

```bash
python .zcode/skills/vessel-roi-show/scripts/roi_trio.py \
  --image_zarr <样本zarr根>/ch1.zarr \
  --mask_zarr <样本zarr根>/ch1_signal_thr1500_filtered.zarr \
  --swc_dir <样本zarr根>/vessel_recon_filtered/swc \
  --center 234,1867,2087 --side_um 1000 \
  --resolution 3.5006,2.0,2.0 \
  --out_dir <结果文件夹>/figures
```

旋转视频（32s 默认：raw MIP→mask→vessels 各 10s 转 360°+2s 渐变）：

```bash
python .zcode/skills/vessel-roi-show/scripts/roi_video.py \
  --image_zarr ... --mask_zarr ... --swc_dir ... \
  --center 234,1867,2087 --side_um 1000 --resolution 3.5006,2.0,2.0 \
  --out <结果文件夹>/roi3d_cube_rotation.mp4
```

常用可调：`--tube_width 9`（骨架管粗，px）、`--branch_sphere_um 7`（分支点球半径；7µm≈12px，约为管宽 1.3 倍）、`--window`（画布边长）、视频的 `--rot_s/--fade_s/--fps`。先出三联图给人眼确认中心与比例，再渲染视频（约 4-6 分钟）。

可选（2026-12 新增，不传时=老行为，脑样本的定稿效果不变）：

- `--contrast auto`：原始信号面板的窗口自适应。默认 `legacy` = p1–p99.5 线性。`auto` 在亮团主导
  （MIP p99.9 > 30×组织本底，如染料团旁的暗血管）时改用 lo = 组织本底（体素 p90）、hi = MIP p99.9，
  加 gamma = clip(2·log10(hi/lo), 1, 4)，暗血管可见、只有亮团饱和；否则等同 legacy。三联图与视频共用
  （视频把 gamma 烘进体数据）。
- `--raw_lo/--raw_hi/--raw_gamma`：手工指定窗口和 gamma，优先级最高。
- `--min_component_um`：按连通分量（= 一个 SWC 文件）的总边长过滤骨架，短于阈值的整条连同其
  分叉点一起丢；0 = 不过滤。和 `--mask_min_voxels` 配套调，保持 mask 面板与骨架面板口径一致。
- `--image_zarr/--mask_zarr` 也接受数组直接放在根上的 zarr（如 `<样本>/xinzang/C3.zarr`）。
- 脚本自己把仓库根加进 sys.path，直接 `python …/roi_trio.py` 即可（旧版要手动设 PYTHONPATH，否则
  `No module named 'pipeline_modules'`）。

## 定稿视觉参数（2026-11 用户验收过，勿随意改）

纯黑背景；mask 亮红 `#ff4646`；骨架 bright 色图按直径上色（clip 2-98 百分位）带 Diameter(µm) 色标；分支点红球；白色线框盒；相机=方块左上角顶点方向 (−1,−1,+1)、平行投影、parallel_scale=0.95×边长；三张同画布同相机；视频侧视图绕竖轴旋转。

## 脚本内已固化的坑（改脚本前必读，均曾被用户肉眼抓到）

- 相机焦点/位置必须是 (x,y,z) 序；center_um 是 (z,y,x) 序，`[::-1]` 转换
- marching_cubes 顶点是 (z,y,x)，喂 pyvista 前 `[:, ::-1]`
- pyvista ImageData 体渲染点数据必须 C 序 `raw.ravel()`（order="F" 会搅成灰团）
- 角视角投影轮廓是**高个六边形**（半宽=边长/√2、半高=2×边长/√6），MIP 采样与贴图都按此包围盒
- MIP 贴图行序必须 `np.flipud`（贴图第 0 行画在屏幕上方，采样 iy=0 在下方）
- 贴图 alpha = 射线-方块求交的六边形内掩码，方形贴图会"顶断"线框盒
- 线框盒每帧沿视线朝相机平移（平行投影下轮廓不变、永不被内容遮挡）
- pyvista `screenshot()` 在改相机后返回**缓存帧**，必须先显式 `p.render()`
- 分支点球 glyph 的 scale 数组会**再乘一次**几何半径，固定 1.0、半径只由 Sphere(radius=) 控制
- 视频原始图用 vtk MIP blend：`actor.mapper.SetBlendModeToMaximumIntensity()`（`mapper="maximum_intensity"` 旗标不存在）
- 视频写 mp4 用 cv2.VideoWriter（mp4v）+ RGB2BGR（imageio 无 ffmpeg 会落 tiff 报错）
- 骨架分支只保留**完全在方块内**的（`.all()`），出界 edge 剔除
- 按路径运行脚本时 sys.path 里是 scripts/ 而不是仓库根 → 脚本开头自己加（见上）
- 小块（约 360µm，如心脏 crop）上固定 7µm 的球会到管粗的 3 倍，`--tube_width`、`--branch_sphere_um` 要按
  方块边长等比调小
- 原始信号、mask、骨架必须同一坐标系。block 本地的 mask/SWC 配全心原始图时，crop 在全图里的 z 起点
  必须已知（README 只记了平面数）；不要用"mask 内 p90 更亮"当对齐判据——亮团会让它给出又宽又偏的峰

## 小块样本的参数起点（心脏 crop 约 360×360×400µm，2026-12 试跑值，未验收）

`--side_um 360 --resolution 2.0,1.8,1.8 --contrast auto --min_component_um 50 --mask_min_voxels 20
--tube_width 6 --branch_sphere_um 3`。短碎段多时先加 `--min_component_um`（20/30/50µm 三档实测：保留骨架
分量 166/117/63 个，保留长度 86%/80%/70%），再动 `--mask_min_voxels`。稀疏的块（远端，总共才二十来个分量）
用 20µm，50µm 会只剩几条。**mask 面板不要跟着加滤**：分割本身没开 size filter，`--mask_min_voxels` 押到 400
会把 73001 三个 block 的 mask 体积藏掉 25–29%（用户：“分割阈值比我之前大了”），回到 20（10 月的规则，
保留 95–99.8%）；滤短段只作用在骨架面板。分割的原始设置在 Arivis 工程的 `C1.metadata`（SQLite）表
`metadata` 的 `Pipeline*` 行里（Intensity Threshold Segmenter 的 Threshold / Lower / Upper / SizeFilterActive）。
首次交付：`血管统计汇总/heart_roi_trio_20261210/`（两个样本共六个 block）。

**原始信号的切法（心脏 crop 块）**：block 的 mask/SWC 是 crop 本地坐标，原始信号从全心
`<样本>/xinzang/C3.zarr` 里按 `z[z0:z0+planes, y:y+h, x:x+w]` 切（不翻转，Rect 就是准确位置）。
**crop 的位置直接读 Arivis 的操作日志**，不用搜：`<工程>/C1.metadata` 是 SQLite，表 `auditTrail` 的
`Description = "Data Transformation: Crop"` 行里 `ChangedValues` 给了 `Bounds`（x, y, w, h）和
`Planes`（1 起始、含两端），z0 = 起始平面 − 1。`.sis` 头部的 XML 只有 Rect 和平面数，没有 z 起点；
旧脚本 `crop_c3_mip_render.py` 把 crop 当成第 0–200 平面来切，切到的是别处（README 里"0901 原始信号很暗"
就是这个原因），且 73001 的路径指到了脑样本的 C3.zarr。工程在 Arivis 里开着时 `.metadata` 可能读不了，
让用户关一下工程。

| 样本 | block | Rect x,y | Arivis 平面 | z0 |
|---|---|---|---|---|
| 0901 | cropped_1 | 1100, 4930 | 1300–1500 | 1299 |
| 0901 | cropped_2 | 2330, 4578 | 800–1000 | 799 |
| 0901 | cropped_3 | 3738, 3722 | 1320–1520 | 1319 |
| 73001 | cropped_1 | 1539, 5532 | 1118–1318 | 1117 |
| 73001 | cropped_2 | 2697, 4089 | 1220–1420 | 1219 |
| 73001 | cropped_3 | 2428, 2584 | 1240–1440 | 1239 |

切完后核对：mask 体素的中位亮度应是周围非 mask 体素的 3–6 倍。**不要靠图像搜索找位置**：亮团会让
搜索给出很强的假峰（73001 cropped_2 曾被搜成 z0=60 + z 翻转 + 偏移 108 px，其实是 1219）。
搜索类脚本还有一个教训：逐次评估里重算窗口中位数会让搜索慢几十倍。

## 验收

渲染结果一律程序化像素检查（角落背景色、nonbg 占比、抽帧差分确认旋转），人眼判断交用户；判断翻转/镜像类问题用不对称探针图案，不要用跨模态相关（无分辨力）。
