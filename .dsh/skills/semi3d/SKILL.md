---
name: semi3d
description: Semi3D（semi_3d_new.exe）半自动/手动脑配准工作流程。用户提到 Semi3D、semi_3d_new、手动轮廓/contours、marker、warp image、P14/CCF 手工配准，或 Semi3D 的 load/generate、warp 卡住/闪退、error happened、marker not exist 时使用。包含 marker 原件保护红线、CUA 操作、耗时、崩溃诊断与应急重建脚本、结果验收与项目路径。
---

# Semi3D 半自动/手动配准

## 0. 先读、先判断

- 先读根 `AGENTS.md` + 项目 `PROJECT.md` + 对应工作副本的 README：
  - 成人 CCF：`ch2_myelin/semi3d_work/README_semi3d_使用说明.txt`
  - P14：`ch2_myelin/semi3d_p14_work/README_P14_semi3d.txt`
- Semi3D 上手的是**已经大致位于图谱空间的样本图**，做的是手工局部修正；它**不是**从原始未配准图开始的全流程。成人图是 CCF 25 µm，P14 图是 DeMBA P14 20 µm，两者的图、marker、contours 不能混用。
- 不要修改 `S:\BaiduNetdiskDownload\Semi3D_RELEASE`；只在项目工作副本里操作。历史 P14 构建脚本曾清空 `data/save_contours`、`marker`、`result`、`history_result`（其中清 marker 是事故错误，不得再照做）；新建/重建前先读脚本和 0.1 节红线，并用带明确说明的独立副本。
- 用户偏好结论先行、证据直接、不要反复确认。看到本 skill 的正确做法是先检查现状和日志，再动手。

## 0.1 固定规则（简洁版，来自 2026-12-31 事故）
- **原生流程只用原生标签和原生 marker。** `data/marker/tar.marker`、`sub.marker` 原版就随 release 提供，和 `label_coarse.v3draw`、`label_color3.v3draw` 一起属于受保护输入：不删除、不清空、不改类别、不拿新 marker 覆盖。不要为了拖 AOB 等 fine 亚层重新编码 coarse；那不属于原生流程，本机已实测会在 warp 时崩溃。
- **marker 缺失先恢复原件。** 从原始 release 或已确认备份恢复，不要把“新副本 marker 为空”当成正常；也不要把从已修改 contours 重建的 marker 冒充原生 marker。
- **手动编辑只改 contours。** `save` 只写 `data/save_contours`，不写 marker；warp 前 marker 保持初始状态。手动拖动没有连续位移场，不能保证把同一形变“完美”套到旧 marker 上。
- **warp 只点一次，按日志等待。** 若程序闪退，先保留日志/状态，不重复试；已知同偏移崩溃记录见 4.1。

当前工作副本（以 `PROJECT.md` 的最新状态为准）：

- 成人：`S:\Arivis_Analysis\_active\LSK_2026100301_XMQ\ch2_myelin\semi3d_work\nao_{A,B}\Semi3D_RELEASE`
- P14：`S:\Arivis_Analysis\_active\LSK_2026100301_XMQ\ch2_myelin\semi3d_p14_work\nao_{A,B}\Semi3D_RELEASE`
- 启动：对应目录的 `start_*.bat`（要求 cwd 在 `Semi3D_RELEASE`，程序内部使用 `./data/...` 相对路径）；或在该目录下启动 `semi_3d_new.exe`。不要把 exe 拷到别处单独运行。

## 1. 最短流程

1. **只开一个 Semi3D 实例**。成人 A/B 或 P14 A/B 不要同时开；曾出现 A 运行时 B 卡在 `start load image`。
2. 启动后点左侧的 **load image**。程序自动读 `data/sub_data/local_registered_image.v3draw`、`data/sub_data/global.v3draw`、`data/fixed_image` 的图谱模板/label。
3. 等日志出现：
   - `path_register = ...local_registered_image.v3draw`
   - `path_warped = ...global.v3draw`
   - `image's width=... height=... depth=...`
   - `loading image completed!`
4. 点 contours 的 **load** 读 `data/save_contours`（如果已有手调结果）或 **generate** 从图谱生成初始轮廓。在右侧 `Region` 页选择要编辑的活动粗区，再把该轮廓拖到样本边界；不是直接在图上点任意区域就能拖。最后点 **save**。
5. warp 前确认 `data/marker/tar.marker`、`sub.marker` 仍在且没有被本轮操作改动；若缺失先恢复原件，不要连续点 warp。历史成功 warp 参数最终是 `region constraint 1`、`global constraint 1`；不要保留 600 或 6。
6. 点 **warp image**（左侧按钮，或 `Registration → warp image` 菜单）。先确认只开了这一个实例并已备份 contours/marker。正常日志依次出现：
   - `The number of ccf marker is N.` / `The number of fmost marker is N.`
   - 每个 region 的 tar/sub points size
   - `STPS.`
   - `finish adjust markers which used to warp.`
   - `Warped.`
   - `Save image and markers in ./data/result.`
   - `Image registration has been completed!`
   若在若干次 `STPS.` 后进程消失/闪退且无 `Warped.`，立即停止并保留日志，不得重试。
7. 检查 `data/result`，不要只凭界面“跑完了”的观感。P14 A 的结果名是 `semi_result_local_registered_image.v3draw`；同时会更新 `tar.marker`、`sub.marker`。

## 2. 目录与文件约定

| 路径 | 内容 |
|---|---|
| `data/sub_data/local_registered_image.v3draw` | 样本工作图（已在图谱空间；不是原始未配准图） |
| `data/sub_data/global.v3draw` | 结构参考/固定端图像，当前工作副本内容与 local 相同 |
| `data/fixed_image/average_template_25_u8_xpad.v3draw` | 图谱模板（P14 也是这个文件名，但内容是 P14 模板） |
| `data/fixed_image/label_coarse.v3draw` | 10 个粗区标签（uint8） |
| `data/fixed_image/label_fine_v2_semi3d.v3draw` | fine 标签（uint16，成人 Region_Csv id 编码） |
| `data/fixed_image/label_color3.v3draw` | fine 彩色标签，通道优先 |
| `data/save_contours/` | 0–9 的 `Xc.obj`、`Xf.pcd`、`spacer_data*`；手动调整保存到这里 |
| `data/marker/` | warp 用的 `tar.marker`、`sub.marker`；**与 save_contours 不同** |
| `data/result/` | warp 结果图像和最终 marker |
| `data/history_result/<timestamp>/` | 历史结果的 marker 副本（当前 A 只看到 tar/sub.marker） |
| `log/YYYYMMDD_HHMMSS.log` | 程序日志 |

坐标与读取：

- P14 工作副本：`v3draw` 头 dims `w=705,h=400,d=570`（AP,DV,LR），数据顺序 `(d,h,w)=(LR,DV,AP)`，20 µm。成人 CCF 工作副本使用其自己的 25 µm 网格。
- 图像 v3draw 的 header 为 43 字节；`np.fromfile(path, dtype=np.uint8, offset=43).reshape(d,h,w)`。fine label 用 `dtype=np.uint16`。
- `local_registered_image` 是用于配准/显示的 8-bit 图（P14 还是 gamma8：亮度和原始强度不等价），**不能拿它当原始强度做定量**。原始 ch0/ch2 数据在样本级目录或 `ch2_myelin` 其他步骤里另存。
- marker 文件是 10 列文本：

```text
##x,y,z,radius,shape,name,comment, color_r,color_g,color_b
x, y, z, 5, 1, , , 255,255,255
```

`tar` 是图谱目标点，`sub` 是样本源点；每行一一配对。marker 不能跨图谱/脑/分辨率复制。

## 3. GUI 与 CUA

- 先加载 `computer-use` skill，再调用 CUA。启动用：

```js
const app = await cua.getApp("S:\\...\\Semi3D_RELEASE\\semi_3d_new.exe");
```

- 主窗口标题 `semi_3d`；通常还有一个标题为 exe 路径的 console 窗口（含运行时内部输出，例如每区候选点数和 `WARP...`）。计算时可能有 `Please Wait` 窗口。
- 可访问性树能看到右侧面板（`Style/Region/Intensity/Rotate/Location`、`Load/Warp/Assess/Search/DF parameters` 等）和菜单。
- 主窗口左侧的 **load image**、contours **generate/load/save** 等是自绘自定义按钮，**不在 UIA 树里**；这个环境里用 UIA 定位不到它们。需要用户点击，或使用实际屏幕视觉/坐标点击（仅在授权且可观察屏幕时）。
- `Registration → warp image` 菜单项是 UIA 可调用的；实测调用后 warp 真的开始并写入日志。`Load Images` 菜单只有 `load check images`，不是 load image。
- 读取 console 的 `Document / Text Area` 可以拿到每区候选数 `i=0;result number:...`，这是 marker 应急重建的直接输入。
- 若 CUA 报 `APP_ACCESS_TIMED_OUT`，停止盲目重试，说明权限超时让用户处理；不要绕过权限改用 shell 合成鼠标键盘。
- Help 按钮会报 `help.pdf not exist!`，这不是程序故障，也不用于操作帮助。

## 4. 最高优先级：marker 是原始输入，先保护再诊断

**正常流程从原始 release 继承 tar/sub marker；marker 缺失通常是副本制作/清理错误，不是软件设计。** `save_contours` 里的轮廓保存**不会**同时写 marker；点击 warp 前 marker 应保持不变。若确实缺失，程序日志会出现：

```text
For the first time warp.
Still use the first marker.load in ./data/marker/
Read the marker file in ./data/marker/tar.marker.
...
... marker or ... sub.marker not exist.
```

历史实测（2026-12-30 P14 A，当时的副本没有可用初始 marker）：

- 在 marker 缺失时反复点 warp，日志会继续出现 `warp need points number` 等内部计算，进程可能长期占 1 个 CPU 核、内存涨到数 GB，却超过一小时仍未写出 `data/marker`。
- 不要用“先等它自动生成”当作可靠方案；不要连续点 warp。先检查 marker 是否存在。
- A 最终是在把候选 marker 放进 `data/marker`、设置 `Constraint2=1` 后，warp 才读到 `ccf marker 2606` / `fmost marker 2606`，随后正常走到 `Warped.` 和 `Image registration has been completed!`。
- 结果目录里的 `tar.marker`/`sub.marker` 是 warp 后写出的结果 marker，不代表首次运行会自动补齐输入 marker。

### 4.1 已知崩溃（2026-12-31，cFos xiong 自定义标签试验）
- 为了单独拖 AOB fine 层，把 `label_coarse` 改成自定义 1–10 类（同时曾误删原版 marker）。恢复原版 3754 对 marker 或按当前 contours 重建 2607 对 marker 后，warp 都能正确读入，但均在 7 次 `STPS.` 后崩溃：`semi_3d_new.exe`、异常 `0xc0000005`、偏移 `0x2d89e`，无 `Warped.`、无 result。
- 结论：**自定义 coarse 编码不适用于原生 warp；不要再换 marker、重复点 warp 或重建 marker 硬试。** 原生使用从原始 release 复制并保留原生 labels+markers；遇到崩溃保留日志/contours，停止该试验副本。事故副本/备份在 `_archive/semi3d_cfos_work/`，证据在 `_archive/qa/`。

### 4.2 最后手段：从已保存 contours 重建候选 marker

仅在 1) 用户明确同意、2) 原版和所有备份确实都没有可用 marker（**排除自己清理脚本误删**）、3) 已备份 `save_contours` 和现有 marker/result 时使用。**这不是 Semi3D 原生算法，不带 GT，不要把它冒充成原生 marker；需要 QC。**

**它也不是“把原始 marker 按手工拖动完美变形”的工具。** 它只是从最终 contours 随机取点在 f.pcd 中找最近邻，属于事后近似重建；没有连续位移场、没有改前快照，无法保证每对 marker 与用户拖动完全等价。若用户问“能否完美施加同样的形变”，答案必须是不能保证，最多只能近似并明确标注。

脚本（本 skill 内）：

```text
C:\Users\admin\.dsh\skills\semi3d\scripts\reconstruct_markers_from_contours.py
```

步骤：

1. 从当前 Semi3D console 读出各区加载轮廓后的候选点数，例如 P14 A 2026-12-30 为
   `i=0;result number:647`、`142`、`323`、`387`、`104`、`576`、`137`、`46`、`140`、`104`
   （顺序 region 0–9，合计 2606）。点数随当前 contours/状态变化，**不要照抄旧值**。
2. 在一个新的候选目录生成（不要直接写 `data/marker`）：

```powershell
C:\Users\admin\micromamba\envs\yifu\python.exe -X utf8 C:\Users\admin\.dsh\skills\semi3d\scripts\reconstruct_markers_from_contours.py --save-contours <...>\data\save_contours --counts 647,142,323,387,104,576,137,46,140,104 --out <...>\marker_rebuild_candidate_YYYYMMDD_HHMMSS
```

3. 脚本做法：每区从 `c.obj` 随机抽 target 顶点（用传入的 count），在该区 `f.pcd` 中找最近邻作 source；顺序 region 0→9；输出 `tar.marker`、`sub.marker`、`manifest.json`。它不会写入 release，也不会覆盖已有输出。
4. 用清单核对 target 数量与各区最近点距离；应在独立副本试跑，且避免覆盖原 `data/save_contours`。
5. 如用户确认按此抢救：先保存当前 `data/marker`/`result` 备份，再把候选 tar/sub 复制到 `data/marker`；重新触发 warp，核对日志的 marker 数量、STPS、`Warped.`。结果必须查 QC 并标明为**重建 marker 结果**，不要宣称为原生 marker 流程。
6. 该脚本已用 2026-12-30 P14 A 的数据和 seed=20261230 回放，生成的 tar/sub 与当时实际送入 Semi3D 的候选文件 SHA256 一致；这是与当时的候选一致，不代表与原生算法等价。

常见错误：

- 任务 A 的 `save_contours` 被覆盖/删除后才想做 marker → 先停下，不要盖其他文件；从备份恢复（例如 A 在 `nao_A/manual_contours_backup_20261230_123206/`，不同项目先按实际路径查）。
- 将成人 marker 复制到 P14：成人是 CCF 网格（约 528×320×456），P14 是 705×400×570；会得到错误对应。不要跨图谱。
- `save` 按钮日志是 `saving contours...`、`Save fmsot/ccf file...`、`save success`；它只等于 contours 保存成功，**不等于 warp 完成**。

## 5. 耗时预期（本机实测，用于规划，不是 SLO）

| 阶段 | 成人历史 | P14 20 µm 实测 |
|---|---|---|
| load image | 几十秒级 | 约 1–2 分钟 |
| generate contours | 旧日志约 2 分 09 秒 | A 约 12 分 33 秒（16:46:23→16:58:56）；曾重启过 |
| 首次 warp（marker 缺失） | 可卡很久且不产 marker | 反复点后超过 1 小时无 marker |
| 有 marker 的 warp | 成人有约 15 分钟量级 | A 约 38 分钟（13:17:47 marker 读到→13:56:10 Warped） |

- 不要在只等 1 分钟没结果时重启或重复点击；用最新日志时间、进程 CPU/内存、`data/marker`/`data/result` 判断。
- 进程在跑不代表在写结果；两实例会争资源，早期已多次遇到 B 在 load 时挂住。
- 退出程序前先确认是否还在 `Please Wait`/`Warping` 状态；关闭会中断计算，结果不算。

## 6. 结果验收

成功标志（同时满足）：

1. 日志：读 marker 总数、每区 tar/sub size，随后 `Warped.`、`Save image and markers in ./data/result.`、`Image registration has been completed!`。
2. `data/result` 有新的图像和 tar/sub marker；P14 A 图像是 `semi_result_local_registered_image.v3draw`。
3. 对输出图与固定图谱标签/输入图做独立 QC（至少冠状面多层面叠加；关注海马、皮层/CC 等结构是否贴 ch2 亮带）。

注意：

- P14 A 的 `result`/`history_result` 里**没有**独立形变场、warped label 或 `op_warp_label.v3draw`；不要声称有完整空间变换文件。后续若客户要重映射其他通道，需要重新规划，不能直接给变换场。
- 结果文件夹的 tar/sub marker 可能比输入候选少（warp 选中了子集），别拿数量当“丢数据”。
- 本轮 A 结果的 marker 来自上述重建候选；质控时必须注明来源。B P14 在 2026-12-30 检查时仍无 result/save_contours，后续使用前要重新查。
- 所有样本当前都没有可用于独立精度验证的 GT；不要对外宣称算出了独立精度/误差。客户文档也不要出现软件/算法名、参数和 GT 验证承诺（用户要求保密）。

项目内可用参照：

- P14 粗区名称/颜色：`ch2_myelin/asymmetry_p14/P14_semi3d_coarse_regions.csv`、`P14_coarse_color_legend.png`。
- P14 A 的 CC/CTX 冠状叠加 QC 脚本：`ch2_myelin/semi3d_p14_work/make_A_cc_ctx_coronal_qc.py`（只作为读取/叠加方法参考，不要无脑复用 A 的具体输出）。
- 分类标签：coarse 只含 10 大区（40/62/75/80/100/145/159/168/237/249）；CC、前连合、穹窿、内囊等在 coarse 中为 0，属于 fine 标签。海马是 75（右）/80（左），纹状体是 249（右）/168（左）；方向/轴顺序以 manifest 和实际图为准。

## 7. 人工调整建议

- 用户的目标：按**ch2 髓鞘亮带**确定海马、胼胝体、皮层位置；亮髓鞘通常是边界。
- 手动调整发生在 contours 上（不是 `data/marker` 的成对点文件）；拖动时日志会出大量 `Nearest neighbor point number is : 10.`，这只是编辑过程输出，不代表成功/失败。
- **不是每个 region 的轮廓都能直接点中/同时拖。** 界面有右侧 `Region` 页、`coarse/fine` 复选和 `region [n]`/`regionNumber` 控件；通常要先在该页选定当前活动 region（并确认 coarse 选中），只编辑它的轮廓。若发现“只有皮层能拖”，不要判定“其他区域没生成”，也不要改标签去绕；先核对 Region 页与保存后的 obj：把 `0c–9c.obj` 顶点对回 `label_coarse`，即可得到真实 region 编号映射。2026-12-31 cFos 事故中保存的映射为：0 ISO、1 HPF、2 OLF其余、3 CB、4 striatum、5 MB/HB/septum、6 HY、7 right AOBmi、8 right AOBgr、9 right AOBgl（该副本是自定义标签，仅作核对示例，不是原生名称表）。极小结构可能只有 3–4 个候选点，拖选困难；这不代表可以更换 coarse 编码。
- 调整完点 contours 的 `save`，并确认有可恢复备份；`save` 只写 `data/save_contours`（`Xc.obj/Xf.pcd/spacer`），**不写 marker**；不要假设程序关闭后还能回到未保存的编辑状态。`save success` 不等于 warp。
- 如果用户需要 Vaa3D 里手工加 landmark，给未配准的原始 ch0，不要给已经过 ANTs/Semi3D 的 ch2，以免在已配准结果上继续叠加误差。P14 B 的未配准 ch0 资料在 `ch2_myelin/semi3d_p14_work/Vaa3D_B_ch0_unregistered/`（25 µm，8-bit 与 raw uint16 各一份，另有 P14 图谱文件）。

## 8. 故障速查

| 现象 | 先查/处理 |
|---|---|
| `loading image completed!` 没出现 | 是否只有一个实例；console 是否报路径/头错误；文件是否 8-bit 主图；cwd 是否正确 |
| 生成 contours 很慢 | P14 20 µm 体量大，保持单实例、等；不要误判为卡死，看日志 `Finish storing by region` |
| `warp image` 报 error / 日志 `marker not exist` | 查 `data/marker`；不要重复点；见第 4 节 |
| warp 后进程直接闪退/消失（无 `Warped.`） | 立即停线，不重复点；保留日志和状态。若同偏移重复、或使用了自定义 coarse 编码，见4.1，该路线不可用 |
| 只点得到皮层，别的 region 拖不到 | 先在右侧 `Region` 页确认 coarse 与活动区编号，而非直接点其他轮廓；保存后用 obj↔label 映射核对编号。不要用清 marker/换标签来“修” |
| `warp need points number` 后长时间不动 | 看 CPU/内存是否在动；marker 是否存在；历史缺 marker 的可等待尝试不可靠；必要时走经用户同意的重建并做 QC |
| 日志没有点击 `warp`，但界面又说 error | 查最新 log 与 console；菜单触发也会写日志；注意 `help.pdf not exist` 是 Help 错误，与 warp 无关 |
| 结果为空 | 确认日志出现 `Warped.`/`Image registration has been completed!`；进程是否被关闭；是否还在 `Please Wait` |
| 结果里没有标签/变换场 | 当前版本/流程没有保存；不要把缺文件解释为“已保存但在别处”，先查真实目录 |
| A/B 同时运行卡住 | 只保留一个实例；另外的 work copy 等前一个完成 |
| 结果错位 | 先查输入图/标签的图谱、分辨率、轴序；不要跨成人 CCF 与 P14 混用 |

## 9. 不要做

- 不要修改原始下载版；**永远不要删除或自动清空 `data/marker`**（tar/sub 是原始输入，不是缓存）；不要删除用户已有的 contours/result；先备份、用独立副本/候选目录。
- 不要把原生 `label_coarse/label_color3` 改成自定义类别后再期待原生 warp；本机已实测这种副本会确定性崩溃。若执意做非标准标签试验，必须独立副本、明确标注、禁止当正式配准。
- 不要把 marker 文件缺失归咎于 P14 标签“不适配”，也不要因为程序高 CPU 在跑就认为它在正确工作。
- 不要把自己的重建 marker 结果宣称为 Semi3D 原生结果；不要把重建结果当作有 GT 精度验证；不要把重建候选当作“完美复现手动位移”。
- 不要把“save contours 成功”当作 warp 结果；两者要看不同目录。
- 不要同时开启两个 Semi3D 实例；不要在 `Warping/Please Wait` 中关闭窗口。
- 不要在已经发生同偏移 `0xc0000005` 崩溃后继续重复点 warp/更换 marker 试运气；停止并保留日志，见4.1。
- 不要在客户文档中写具体软件、算法、参数、GT/精度验证承诺；用户明确要求保密并不做独立精度声明。
