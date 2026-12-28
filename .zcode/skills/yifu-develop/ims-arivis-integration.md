# Imaris / arivis 对接指南（草稿，持续由用户维护）

面向需要读写 `.ims` / `.sis` / `.objects` 或与 Imaris、arivis Pro 共存的开发任务。
这里是格式与对接的已知事实，来源：逆向 + 实战验证（2026-09 ~ 2026-10）。

---

## 1. Imaris `.ims` 格式（HDF5）

**层级**（h5py 只读路径，read-only 零依赖 Imaris）：

```
/DataSet/ResolutionLevel {0..N}/TimePoint 0/Channel {0..M}/Data   # 体数据
/DataSetInfo/Image         # ExtMin0..2 / ExtMax0..2（µm, 轴序 X,Y,Z）
/DataSetInfo/Channel {i}   # 通道元数据
```

- **轴序**：Data 的 HDF5 shape 即 (z, y, x)。经 `ims_to_zarr` 落盘的 zarr 保持同序。
- **金字塔**：ResolutionLevel 0 最细；每层 shape 是**独立 padding** 的（凑 tile 倍数，
  L0 真实 7451×10281×4356 → h5 7552×10368×4384，L7 只有 64×128×64）。
  **不能用 h5 shape 推层级/spacing**，要用各层 `ImageSizeX/Y/Z` 属性（真实尺寸）。
- **ExtMin/Max 是逐字符 `|S1` 数组**（"13.0888888888" 存成 13 个字节元素），
  读取要字节拼接再 float（`napari_atlas_overlay._decode_ims_attr` 有现成实现）。
- **spacing 口径**：neurofly `image.info[level]['spacing']` = µm/体素（该层），
  各层各轴**不严格 2 倍**，跨层换算用 `spacing(L0)/spacing(当前层)` 比值。
- L2 常有零填充超出 extent/4 的区域（MegaSpim/SmartSpim 导出习惯）。

## 2. arivis `.sis`（场景文件）与 `.objects`（对象数据库）

- `.sis`：文本头 `#Single Image Stack\nHeader = <字节数>` + XML；`<Scope>` = imageset，
  每 plane 带 `<Rect x y w h>` = crop 在原图的偏移；**显示名看 visibleName**，
  内部 name 保留删除重建的旧编号（解析必须用 visibleName）。
- `.objects`：SQLite（Objects / Geometries / Tags 表）。几何格式：每 z 平面一条
  Geometries.Data：header `[1,X1,X2,Y1,Y2]` + 每 y 行 `[区间数k,(x1,x2)×k]`（x 闭区间）。
  完整解析与统计实战见 repo `docs/arivis_objects_guide.md`。
- arivis 自动化正道：**arivis Pro 自带 Python3 + gRPC（read_imagedata）**，
  `.sis` 逆向仅作只读解析，别再投入。

### 3.1 截图/快照导出 API（arivis Pro 4.4，源码核实）

stub 位置：`C:\Program Files\arivis Deep Learning Trainer\Lib\site-packages\arivis\__init__.py`
（自动生成于 2025-10-01，`arivis_4d` = Camera/ClippingPlane/MovieExportSettings，`arivis_core` = Size2D/Point3DF）。

**连接前提：arivis Pro 主程序必须先运行**。脚本经 WM_COPYDATA + gRPC 找运行中的 arivisPro
实例（`arivis/private/TryGetConnectionProperties.py`），无实例直接报错。解释器必须用 DL Trainer
捆绑 Python（`arivis` 包只在那份 site-packages 里）：

```bash
"C:/Program Files/arivis Deep Learning Trainer/python.exe" 脚本.py
```

**批量截图**（指定视角 + 指定像素尺寸）：

- `Viewer4D.capture_and_save_image(filename, render_resolution=Size2D(w,h),
  data_resolution=-1, ui_scaling=1)` — 渲染当前场景存图，像素尺寸任意（arivis/__init__.py:995）；
  另有 copy 到剪贴板变体。
- 视角 = 相机五参数：`viewer.get_camera()` → `Camera.set_position / set_look_at /
  set_up_vector / set_fov`（arivis_4d/__init__.py:44-104）；可在 arivis 里调好后 get 出来复用。
- 2D 视口：`Viewer.set_plane / set_view_offset / set_zoom`，Viewer2D 也能 capture。
- 渲染风格 setter：`set_render_mode / set_lighting_properties / set_clipping_plane /
  set_z_scaling` 等，可脚本化固定出图风格。
- 入口：`App.get_active_viewer()`；viewer 类型常量 VIEWER_2D/4D/PROJECTION/…（arivis/__init__.py:40-47）。

冒烟测试：arivis Pro 开数据集 → `App.get_active_viewer().capture_and_save_image(
"C:/Temp/test.png", Size2D(800,600))`，人眼看图。批量 = 循环 set_imageset + 摆相机 + capture。

## 3. 对接场景与已知坑
- 写 .objects（对象掩膜回写）：Geometries 行 Type_Id 必须=7（勿抄 Objects 的 30）；Data body
  零初始化（空行 k=0）；坐标全局；run 终点闭区间；写后反填 Bounds、Arivis 关闭、先备份。
  详见 docs/arivis_objects_guide.md「写入陷阱」；核心/边缘/远端区域先查 xinzang/roi_*.zarr。


### 3.1 ims 拷入与转 zarr（整批踩过）

- 共享 ims 用 `cp "//192.168.110.104/Yifu/<批>/<f>.ims" <dst>/`（MSYS 认 `//host/…`，37GB≈6min）；
  **别套 robocopy**——bash→PS 把反斜杠折半成 `H:\host\…`，且 robocopy 退出码 1 会被误判失败。
- `ims_to_zarr --channels 1 --reg_channel 0` 一条跑必 `WinError 32`（同一 ims 双句柄）→ 拆两条：
  `--channels 1 --reg_channel none` 与粗层 `--channels 0 --reg_channel 0 --reg_resolution_level 2`。
- **粗层只能走 `--reg_channel`**：只有那条路径写 `ims_stride_xyz` / `ims_resolution_level`
  （`_write_ims_coarse_attrs`，`ims_to_zarr.py:529`）。用 `--channels 0 --resolution_level 2` 不会写 →
  `resolve_input_resolution_xyz` 按原生 1.8µm 兜底 → 25µm nii 缩 4 倍 → 图谱放大、label 铺满全卷。
  补写属性要用**实测 stride**（如 3.933/3.857），别用 2ⁿ 近似。
- 单通道 `-o` 时 `ch<N>_downsampled.zarr` 落在 `-o` 的**父目录**；多通道 root 输出会写进 `-o` 目录，
  注意归位到样本根。
- zarr 与 `_run_manifest.json` 都**不存体素大小**：从 ims `DataSetInfo/Image` 的 ExtMax0/1/2 ÷
  Image X/Y/Z 算（attrs 是逐字符 `|S1` 数组，先 `b"".join(a).decode()`）。
- **同一样本不同时期转的 zarr 形状可能不同**（2026-12-14 XMQ 批实录）：Imaris 把 HDF5 瓦片补到
  128 体素倍数，`ims_to_zarr` 照 h5 数据集原样落盘 → L0 zarr 是补边形状（nao_A ch1 = 3200×8960×7552），
  真实尺寸只在各层 `ImageSizeX/Y/Z` 属性里（也是逐字符 `|S1` 数组，7437×8854×3183）。配准标签链按
  original_shape.json（= ImageSize 真实尺寸）上采样 → 信号网格与标签网格差几十~115 体素。补边带全零
  （已实测 ch1 与 mask 三条带和=0），几何无平移，零填充对齐即严格正确。完整 main 流程（先转 ch1 后配准）
  不踩坑：`_infer_original_shape` 走 ch1.zarr 元数据，两链同形状；**先配准、后补转 ch1**（预建输入的生产姿势）
  才会分叉。统计模块 `region_signal_analysis_zarr_graph` 已放宽为标签/半球 ≤ 信号网格时自动零填充
  （`tests/test_stats_shape_padding.py`）；新写跨网格工具照此办理，别再假设三输入同形状。

| 场景 | 要点 |
|---|---|
| python 读 ims | h5py 直读（本仓库惯例）；注意懒加载，别 np.asarray 全量 |
| napari 显示 ims | neurofly 的 SimpleViewer/Segs Annotator 就是现成 ims reader |
| Fiji 开 NAS ims | 边车 BasePath 吞 UNC 斜杠（`file:/192...`→`S:\192...`）；改 `file:////host/` 或映射盘符；bdv.img.imaris 经 jhdf5 独立读 ims |
| Imaris 互相锁 | arivis/Imaris 锁定 .sis/.ims 时脚本要用后备路径 |
| 坐标互通 | arivis 对象坐标=原图体素坐标，按 Rect 包围盒归属 crop |

## 4. ims 写回（已跑通）

工具 `pipeline_modules/utils/masked_zarr_to_ims.py`，**总是新建 .ims 文件、绝不原地改原 ims**：

```bash
python -m pipeline_modules.utils.masked_zarr_to_ims -i <mask.zarr> -o <out.ims> \
  [--from_source_ims <原ims> --channel 0 | --append_as_new_channel] \
  [--replacement_dense] [--pyramid 0|1|2] [--overwrite]
```

- 掩膜（uint16 label）不加 `--replacement_dense`，用 `--pyramid` 做 majority-vote 层；
  `--replacement_dense` 是替换**连续图像**时用的（mean 池化、继承源通道色阶）。
- Data chunk 默认 `64,256,256`，会自动缩到 Imaris 的 4MB 预算内；gzip level 默认 4。
- **手写 ims 的 Data chunk XY 不要超过 512**（实测 `1024×1024` 会让 Imaris 10.1 打开即闪退）：
  症状是双击文件后窗口一闪就退，Windows 错误报告记 `Imaris.exe` 异常代码 `c0000374`（堆损坏），
  文件本身没坏（h5py 能逐层读、`ImarisConvert -m` 能解析元数据）。判据：同一生成器换
  `(32,128,128)` 重写即可打开（A/B 已验证）。三层 uint8 的 HE 合成、用 `HE/stack_to_ims` 输出时注意。
- **L0-only 也能被 Imaris 打开**且数值完整，只是缩小导航慢；要深金字塔再加 `--pyramid`。
- ImarisConvert（`-if <fmt> -i in -of Imaris5 -o out.ims`）**读不了本仓库的普通 zarr**：
  Imaris 只认 OME-Zarr 且需要 10.1+。
- 读 Imaris 的 LZ4 压缩通道要 `import hdf5plugin`；金字塔层级只能看各层 `ImageSizeX/Y/Z`，
  别用 h5 shape 推。
- 区域抠取导出独立 IMS 全链路：resolve 区域子树 → 流式扫 `upsampled_atlas_label.zarr` 定 bbox →
  bbox 内信号 × label 掩膜 → 裁剪 uint16 zarr → `masked_zarr_to_ims --replacement_dense --pyramid 1`。
  量级 14–17.5GB/样本、5–15h/样本（label 流扫是瓶颈）；IMS 已存在即 skip、只剩 zarr 则重跑覆盖。
  中文路径脚本走纯 ASCII 启动器（主脚本放项目文件夹，别放 `_active` 根，会被清理）。

## 5. 待补充（用户维护区）

- Imaris 端人工操作惯例（谁、在哪个软件、做什么检查）
- arivis Pro 侧自动化（gRPC `read_imagedata`）的调用姿势细化
