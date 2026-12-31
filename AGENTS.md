# Agent 运行规则（Yifu 仓库）

## 宗旨

1. **少命令**：运行已有流程只用标准入口，先 preflight、再提交一次；不写 run.py / watchdog 之类的临时脚本，不拼新命令，不改参数名和输出路径。
2. **不猜**：完成与失败只认任务状态和结构化错误（`error.code / step_id / retryable / suggestion`），不靠日志文字或退出码判断。
3. **少改**：一次普通失败不引发改代码；只有结构化错误明确指向配置或 harness 时，才做一次针对性修复。
4. **新代码先确认归属**：任务确实需要新代码时，先问用户——写进现有仓库，还是放到项目/数据文件夹下用完即删？
5. **少说话**：执行前只回一条将执行的命令，提交后回 run_id，不长篇解释，不逐步请求确认。
6. **背景沉淀**：工作中发现 AI 事先不知道的背景信息、或一条能避免未来踩坑的特定经验
   （格式陷阱、宿主软件行为、设备口径等），主动问操作者要不要写进对应文档自己判断归属：
   开发方法论/背景 → `.zcode/skills/yifu-develop/SKILL.md`；ims/arivis 对接细节 →
   同目录 `ims-arivis-integration.md`；调用姿势 → `.zcode/skills/yifu-work/SKILL.md`；
  Semi3D 手工配准操作与踩坑 → DSH 用户技能库 `~/.dsh/skills/semi3d/SKILL.md`；
   都不合适则问是否新建文档。写入的文档进仓库，随工作持续优化。
7. **不乱放**：临时脚本和中间产物只进三个固定去处——项目文件夹 `<analysis_root>/_active/<项目>/`、
   样本级 `<样本>/Temp/`、仓库 `_tmp/`（gitignored）——绝不落仓库根、数据根、别的样本目录或随手新建的目录。
   自己本次产生的临时物用完即删；生产数据的删除仍须用户明确指示。
8. **验证要见证据、一步一步**：说"查过了 / 是对的"必须附可复查的证据（命令 + 输出关键行，或文件路径 + 数字），
   没实际执行过的验证不得声称；验证方式要和对象匹配（GUI / 宿主软件里要人眼看的东西直接交用户操作）。
   多步排查不擅自连环推进：做一步 → 摆证据 → 定下一步。
9. **说人话**：结论先行，一句话能说清的不用三句；不堆内部代号、缩写和长清单；关键数字直接给；
   汇报 = 结论 + 证据 + 下一步建议。
10. **代提交先读懂**：提交/推送非本会话产生的改动前，逐文件读 diff 并确认理解（不向用户罗列）；
    发现改动会撤销已提交的较新决定（陈旧 revert）时，停下来问。
11. **给用户的命令保持单行**：PowerShell 命令必须写成一行，不要用反引号 ` 续行——这个环境的 PowerShell 会把换行当作启动执行。多行块只可用于文档展示，并另附可直接复制的一行版本。

## 意图路由（开工先对号入座）

接手任务先判断属于哪条轨道，按表读前置材料再动手：

| 任务意图 | 轨道 | 先读 |
|---|---|---|
| 跑样本 / 补跑 / 出报告 / 查结果 / 操作 PM | 调用 | 本文件 + 根 `capabilities.json`（按需再读模块 manifest） |
| 做新程序 / 改工具 / 接新管线步骤 / 排查"结果不对"类症状 | 开发 | `.zcode/skills/yifu-develop/SKILL.md`（含症状排查、接线测试与测试纪律） |
| Imaris / arivis / 其他宿主软件对接 | 互操作 | `.zcode/skills/yifu-develop/ims-arivis-integration.md` |
| Semi3D 半自动/手动配准、contours/markers、warp image、配准 QC | 配准·宿主软件 | `~/.dsh/skills/semi3d/SKILL.md`（DSH 自动发现）+ 项目 `README` / `PROJECT.md` |
| 项目分析（组合指标 / 出图 / 交付） | 分析 | `.zcode/skills/yifu-work/SKILL.md` + 该项目 `PROJECT.md` |
| cFos 项目标准交付 / 补标准图 / 整理结果包 | 分析·标准交付 | `.zcode/skills/cfos-standard-delivery/SKILL.md` + `.zcode/skills/yifu-work/SKILL.md` + 项目 `PROJECT.md` |
| 移动 / 删除 / 清理 / 归档数据 | 运维 | 只读取证 → 向用户提案 → 拍板后执行，不先动手 |

拿不准属于哪条轨道时，先问一句再动。

> DSH 自动加载的技能目录是用户 `~/.dsh/skills/` 和仓库 `.dsh/skills/`；`.zcode/skills/` 是旧 ZCode 目录，DSH 不会自动发现。

## cfos：config 与参数

**总原则：template 已定的参数一律不重复写。** run config 只写覆盖项。

1. **run config**：每 run 一个，放样本目录。`config.json` 是基底；补跑依次 `config_1.json`、`config_2.json`…（PM 下拉自动出现）。
   缺省键自动继承：`config_1 ← 同目录 config.json ← config/config_cfos_template.json`（深合并；list/标量整体覆盖）。
2. **首次建 config.json 必查三项**：`project_name`；`input.resolution_xyz`（从 ims 元数据取，MegaSpim 恒 1.8/1.8/2.0）；
   `input.channels`（cfos 惯例 signal=ch1 / registration=ch0，非标准排布先核对）。
3. **跳过环节**：顶层布尔 `"skip_registration": true`、`"only_tubule": true`、`"only_region_analysis": true`
   （等效命令行旗标，PM 一键开始可用；断点续跑靠完成标记自动跳过已完成步骤）。
4. **基线默认值全部定在 `config/config_cfos_template.json` 里，照用不调**；要动先问用户。
   具体参数值需要时再读 template，不在本文重复维护（改参数只改 template 一处）。
   已证伪不采用：CC 度量 + 大迭代档（AIND 对照实验，形变过度）。
5. 血管任务不套 cfos template（等血管 template 固化）。
6. **cFos标准交付三件套（用户2026-12-28定稿，后更正矩阵版式）**：以后cFos标准交付必须同时有 ①全脑3D渲染三联图（no title，只有三视图+legend）②10个bregma位置热图 ③2×11区域3D热图组合图（上排xiong、下排ci，11个脑区横向排列）。**统一用 `.zcode/skills/cfos-standard-delivery/scripts/run_standard_delivery.py` 生成**（脚本已随skill入库；不要用repo通用heatmap/volume_heatmap_3d/bregma_mip程序，也不要用代表项目_archive里的旧副本）。细则、已验收样式、坐标/配色/轮廓参数、复现命令、输入与验收见 `.zcode/skills/cfos-standard-delivery/SKILL.md`；出交付图前先读，不再凭印象造样式。

## PM（Pipeline Monitor）

旧监视页 http://127.0.0.1:8766 迁移期保留（只读、不启任务）；日常用 DSH 里的
"Yifu 队列" 面板或 `yifu_jobs` / `yifu_job` / `yifu_submit` / `yifu_cancel` 工具
（仓库内插件 `dsh-plugin/yifu-pm`，与 CLI 读写同一份队列）。拿不准时把结构化错误和日志尾部报告给用户。

**新写的程序必须让队列可读（从简到繁）**：
1. 用 **wrap** 包装（零改动，默认姿势）：`python -m pipeline_modules.harness wrap --sample-dir <样本> --title <标题> -- <任意命令>`。
   自动挂任务/日志/心跳/取消；程序 stdout 打 `PROGRESS <done>/<total> [phase]` 行就有进度条。
2. Python 程序内三行接入：`from pipeline_modules.harness.progress import report, report_done, report_failed`；
   `report(done=42, total=100, phase="写 ims", sample_dir=...)`。
3. 兼容入口：已在跑的外部进程用 attach（status 文件首行 `RUNNING/ALL DONE/FAILED/CANCELLED` + 第二行 started_at）挂到队列。
   新流程不要再用它，用 wrap。
   进度文件字段等完整契约见 `pipeline_modules/harness/capability_manifest.json` 的 progress_protocol。

**看板用法（旧 PM 8766；DSH 面板只做队列监视，没有优先级/归档/分析页）**：
1. 两级结构：项目（批=父目录）→ 样本卡；`_active` 下的批排前面，其余批展开排在后面（样式略暗）。
2. 批头部最右侧 P0-P3 设项目紧急度（存 `_active/pm_board.json`，P 高置顶，再点取消）；样本卡：config 下拉 +
   "开始/继续"（一键断点续跑）；预计时长 chip；
   run 历史点击展开详情/QC 图/结果；"归档"删样本下 zarr/原始 ims/transforms（留 result*、visualization*、
   qc 和小文件）后把目录移入 `<root>/_archived`，并清掉该样本的任务记录与优先级。
3. 工具栏"环节耗时"：全部 run manifest 聚合的各模块中位/均值耗时（剔除 incomplete 与 >3 天离群）。
4. 工具栏"数据分析"（GET `/api/analytics`，只读、缓存 5 分钟、ECharts 本地渲染）：总览（每日 run 堆叠/机时趋势）、
   环节耗时（模块中位+IQR/P95、样本×单次耗时热力图）、对比（profile 箱线、批完成/中断、样本成功率）、
   资源（步骤峰值内存、排队等待趋势）。

**不报错的要点**：
1. 提交/启动 worker 一律用 **micromamba yifu env 的 python**——worker 解释器跟随提交者，系统 python 会拉起无依赖
   worker，任务秒退 ModuleNotFoundError。
2. `YIFU_ANALYSIS_ROOT` 缺省是 `H:\arivis-analysis`（本机存在）；换机器或数据在 `S:` 根时必须显式带
   `YIFU_ANALYSIS_ROOT=S:/Arivis_Analysis YIFU_ACTIVE_DIR=S:/Arivis_Analysis/_active`。
3. PM 启动（重启不杀任务；改后端需重启，改前端刷新 + Ctrl+F5）：
   `YIFU_ANALYSIS_ROOT=... micromamba run -n yifu python -m apps.pipeline_harness.main --port 8766`。
4. 刷新/GET 不启动任务、不写任务记录；提交、开始、取消、归档、设优先级才是显式写操作。
   运行中 external 任务显"失联"= 进程死了或心跳断了。
5. 失败 run 的 manifest 会写 `status: incomplete`（含出错步骤），环节耗时统计自动排除。


```bash
python -m pipeline_modules.visualization.annotate_tissue_sam_napari --sample-dir <sample_dir>
```

输入输出、QC 卷不存在时的错误指引等完整契约见 `pipeline_modules/visualization/capability_manifest.json`
的 `annotate_tissue_roi` 条目（本文不重复维护）。

## 标准入口

```bash
python -m pipeline_modules.harness preflight --sample-dir "S:/path/to/sample"              # 只读校验
python -m pipeline_modules.harness run --sample-dir "S:/path/to/sample" \
  --config "S:/path/to/sample/config.json"                                                 # 提交，返回 run_id
python -m pipeline_modules.harness cancel <run_id>                                          # 取消
```
