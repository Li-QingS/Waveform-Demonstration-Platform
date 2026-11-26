# 动态 NTN 平台升级开发报告

状态：已完成开发与整体验收；2026-11-13。未提交/推送 Git，未连接 USRP。

## 1. 架构和接口

公共信道、波形适配、任务统计、UI 分层，四个单波形页和比较页共用同一实现。核心模块不依赖 Qt 或硬件。

| 文件 | 职责 |
| --- | --- |
| simulation/dynamic_ntn_channel.py | DynamicNTNConfig 冻结配置；DynamicNTNRunContext.create/state_at/gains_at_samples/export_trajectory/from_trajectory；DynamicNTNChannel.apply_channel/channel_matrix |
| simulation/dynamic_ntn_adapter.py | DynamicWaveformConfig；frame_sample_count；simulate_dynamic_frame；真实 OFDM/OTFS/AFDM/FDIDM 收发与训练估计、FDIDM 自适应 |
| simulation/dynamic_waveform_compare.py | DynamicExperimentConfig、DynamicNTNRunner；后台有限任务、窗口聚合、独立轨迹统计；save_dynamic_result/load_dynamic_trajectory |
| ui/dynamic_ntn_widgets.py | 五页共用控制、曲线、运行所有权、导入导出和 AI 摘要；控件与图在一个复用组件中 |
| ui/base_waveform_tab.py | 四单波形共用安装、停止及视图切换机制 |
| ui/platform_ai_context.py | 动态上下文隔离：真实计数决定是否有结果；生成的信道轨迹标为模型状态；排除隐藏的旧静态图 |

具体页面改动：

| 页面 | 本次修改 |
| --- | --- |
| FDIDMTab | 安装共享动态子页、静态/动态启动互斥、停止与导航钩子；保留旧 α/β 控件/自适应页及返回后待刷新意图 |
| OfdmTab | 安装同一动态子页，进入/退出停止所属任务，旧实时与性能研究保留 |
| OTFSTab | 同上，动态收发走公共适配器，旧 DD 图和研究页保留 |
| AfdmTab | 同上，动态 c1/c2 独立配置，旧 CPP/CP 等研究保留 |
| WaveformCompareTab | 新增第三个动态三波形子页；按离开的模式停止任务，旧实时配对/自动扫描保留 |

新增生产模块共四个（channel、adapter、finite experiment runner、共用UI），没有新建第二套主窗口或逐波形 worker；无需修改 compare_workers.py 的旧契约。新增六个动态测试文件，旧 FDIDM smoke 只将固定两页签断言更新为三页并验证新子页归属，原实际自适应断言保留。README 与平台操作指引同步更新。

旧 leo_ntn_channel.py 提供唯一的三种 PDP 定义。旧静态收发机、core config/engine、解析 SharedWaveformBenchmark 和硬件数值链不改默认语义。新适配器复用旧比较后端的真实变换/modem以及现有 FDIDM 分数阶变换和粗细搜索器。

## 2. 参数演进与实际传播

物理时间 t（秒）映射 p=t/duration。配置 progress_knots，节点的 signed radial projection、spread、path loss 连续线性插值；phase 由频率的精确积分计算。阶段边界只是标记，不生成独立信道。

f_orbit(t)=Fc*(velocity/3.6)/c*radial(p)。接收传播只叠加 f_common(t)=(1-compensation)*f_orbit(t)+额外CFO 一次；不再叠加未补偿的轨道 Doppler。φ_common(t)=2π∫f_common(u)du。散射分量为固定 θ、初相的有限正弦和，额外相位 2π cos(θ)∫spread(u)du。LOS 路径使用独立固定初相，公共相位仍连续。32 个散射分量为默认值。

所选 profile 的物理时延、期望 PDP、LOS/散射路径结构全程不变。两条同延迟的 TDLC 路径在轨迹中仍独立，传播时相干叠加。物理模式对复数增益乘 10^(-loss_dB/20)；normalized 模式只去掉这个显式大尺度项，不对每帧随机衰落重归一化。

每条路径用 9 抽头 Hamming 窗 sinc 近似分数时延，共同数值延迟 4 个采样保留在信道中。接收窗口不前移；CP 与尾零保护覆盖全部 FIR 支撑。apply_channel 在输出样本的物理时间计算复增益，并对真实发送样本滤波。分块历史显式传入，随机查询不推进 RNG 或时间。

轨迹以模型版本、完整曲线、全部 θ/初相系数、PDP、FIR 等紧凑描述完整保存，可求任意采样点，而非仅保存 seed 或 401 个显示点。trajectory_id 为完整描述的哈希，包含 Fs；每次任务创建独立 run_id。导入校验完整描述及哈希，不改变采样率。

## 3. 波形、接收和统计

默认资源 M=16、T=4、CP=8、Fs=960 kHz，一个共同训练块、四个数据块、8 样本尾零保护，共128样本/帧。默认 .02 秒是压缩的参数化过境演进示例，不是实际卫星轨道时长。

OFDM 使用 IFFT/FFT；OTFS 使用共同资源上的 ISFFT/SFFT；AFDM 使用标准 DAFT chirp exp(-j2π c n²)，保留可调 c1/c2；FDIDM 使用已有分数阶变换再经 OFDM 时域映射。FDIDM (α,β)=(0,0) 与 OFDM，(1,1) 与该共同约定的 OTFS，已用实际发送/接收样本验证。

同一 frame_id 各分支共享 bits、共同训练、物理时间和同一复数噪声。训练与数据分别定标，完整帧能量相同；σ²=E_frame/(信息比特数*10^(Eb/N0/10))。噪声不随 Rx 路径损耗重新标定。

默认用一个共同训练估计延迟核系数（重复核合并，SVD/ridge稳定求解）和完整时域 LMMSE。训练接收不访问真增益、未来 Doppler 或真值矩阵。理想 CSI 另作显式参考，并保留相同训练开销。所有接收都假设已知帧定时、延迟核支持、发送定标；未实现标准同步/协议栈。

FDIDM 自适应复用现有粗细搜索与稳定/收益/冷却规则，评分来自历史训练估计的接收误差协方差，推荐只影响后续实际帧。预测SER、推荐/应用事件与实际硬判 SER 分开导出。完整 LMMSE 和块平稳估计下某些 α/β 的收益可能很小或不变，不强制切换或制造优势。

SER 从每个真实 QAM 硬判错误符号计数，BER 从实际错误比特计数；EVM 累加误差能量和参考能量后开方。窗口同时累加 Tx/Rx 能量、样本数、时间/进程边界、信息速率。三波形全部完成后才发布窗口。尾部不足一帧的时间不补伪数据，unused_tail_s 明确导出。

多 Eb/N0 共用同一轨迹银行，同一次重复的噪声单位样本配对；重复之间使用独立种子。95% bootstrap 以完整独立轨迹为聚类单位；单轨迹/零错误返回无正式区间，不绘制伪 [0,0]。取消保留完整窗口，正式汇总只使用已完成的轨迹/SNR 组。

## 4. 页面和导出

所有软件页均使用同一个 DynamicNTNExperimentPanel。旧静态参数与动态参数属于分别冻结的任务，动态视图隔离旧控制区域，任务互斥。四个单波形通过 Base 接入，比较页新增第三个动态子页，原实时对比与扫描保留。硬件两页不安装该组件。

主 SER 图统一为对数纵轴及 Satellite Pass Progress (%)；另有 Doppler/损耗随进程、等效 FIR 总功率/各径幅度随物理时间、时延-时间热图、Eb/N0 汇总和 FDIDM α/β。显示点可降采样，完整窗口统计始终保留。黑线功率包含同延迟路径的相干叠加与分数时延核重叠，不以各路径功率之和冒充实际合成功率。

JSON 包含冻结配置、完整轨迹描述、原始窗口统计、运行状态、版本及标识。CSV 的 experiment/trajectory 记录保存元数据与精确重放描述，window 行提供普通统计列及原始窗口JSON。导入默认使用文件中的第一条完整轨迹；可由核心 API 对其他 trajectory 记录分别重建上下文。导入不是仅凭 ID 从外部查找；不会访问网络或硬件。

## 5. 自动化验收

执行环境：仓库 .venv（Python 3.11，NumPy 1.26.0，已安装 PyQt5 / pyqtgraph）。默认系统 Python 缺少 pyqtgraph，因此最终验收全部使用 .venv，未以跳过 GUI 测试充当通过。

| 验证 | 实际结果 |
| --- | --- |
| 完整 pytest | **1017 passed in 129.20s**，无失败/跳过 |
| 新增动态测试 | 89 项，全部包含于上述完整运行：channel 25、adapter 22、experiment 14、acceptance 13、AI context 1、UI 14 |
| 五页 Qt 真收发 | FDIDM → OFDM → OTFS → AFDM → Compare 依次跑通，各至少2个完整窗口；比较页每窗三个分支齐全 |
| JSON/CSV跨页回放 | 两种格式均按 OFDM生成 → OTFS → AFDM → FDIDM → Compare 导入并再运行；17个物理时间点实际状态一致 |
| 原 FDIDM 自适应/静态/扫描/导航/硬件抽象 | 纳入完整回归；唯一旧测试调整是页签从2增为3，原实际自适应启动断言仍运行 |
| compileall | waveform_sim、tests、scripts 全部通过 |
| git diff --check | 通过；Git自动CRLF提示无空白错误，未新增依赖 |
| 原生Qt视觉检查 | 1400×900主窗口，比较页及FDIDM页完成20窗；FDIDM启用动态自适应完成9次搜索事件；原布局/风格保留 |

关键复核命令（PowerShell，仓库根目录）：

```powershell
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\python.exe' -m compileall -q waveform_sim tests scripts
git diff --check
```

新增 UI 测试还验证：启动失败保留此前结果、运行异常后重置重启、停止超时保留 owner 并回滚导航、导入B后清除A的图和导出归属、连续suspend保留FDIDM待恢复刷新。硬件回归为接口/仿真替身测试，不代表真实USRP测量。

本地原生Qt检查截图保存在 output/dynamic_ntn_compare.png 与 output/dynamic_ntn_fdidm.png（output 已由仓库忽略，不作为代码提交）。Windows offscreen backend 在本环境不绘制字体；视觉检查使用 windows backend + WA_DontShowOnScreen，未依赖无文字截图作结论。

已完成的核心测试覆盖：相同/不同 seed、乱序查询、分块一致、精确变频积分反例、相关衰落、三种 PDP、分数时延、补偿不重复计频、真实CP传播=时变算子、训练无真值访问、四波形端点、真实硬判、能量与噪声共享、FDIDM真实搜索及下一帧生效、取消原子性、完整 JSON/CSV 重放、重复与统计边界。

跨页面验收除 trajectory_id 外，以 array_equal 逐项核对 times_s、pass_progress、stage、path_gains、orbital_doppler_hz、residual_cfo_hz、doppler_spread_hz、path_loss_db、large_scale_gain、delays_s、powers_linear，配置也相同。JSON/CSV两条实际链路均通过，不以 ID 相同替代数据验证。

## 6. 默认参数的一次真实数值观察

两种模式均为 TDLC5-200、Fs=960kHz、.02s、两条独立轨迹、Eb/N0=8/16dB、每组20窗口，分别成功完成80窗口；以下每项共19200个QAM符号。此小样本仅说明实际传播和统计生效，不作波形普遍排名。

| 模式 | Eb/N0 | OFDM 错误/SER | OTFS 错误/SER | AFDM 错误/SER |
| --- | --- | --- | --- | --- |
| 实际链路 | 8 | 6015 / .313281 | 6079 / .316615 | 5977 / .311302 |
| 实际链路 | 16 | 1444 / .075208 | 1470 / .076563 | 1415 / .073698 |
| 大尺度补偿 | 8 | 1847 / .096198 | 1898 / .098854 | 1848 / .096250 |
| 大尺度补偿 | 16 | 159 / .008281 | 188 / .009792 | 160 / .008333 |

## 7. 启动和使用

在已安装 requirements 的环境运行 python -m waveform_sim.main。进入仿真，选择任一波形/比较页，再打开“动态 NTN 过境”。设置信道与收发窗口，点击开始。停止/完成后导出 JSON/CSV，在其他页导入。比较页固定同时跑 OFDM、OTFS、AFDM；FDIDM 在独立页研究 α/β。

运行中配置冻结；停止未完成时保留任务引用且不能重启/离页，待退出后重试。重置清除本页结果和导入轨迹。AI 读取当前动态任务的冻结配置与真实完整窗口，不混入旧静态图；仅有信道预览不视为已经传输。

## 8. 假设与限制

- 这是 SISO 教学/研究模型，固定 NTN PDP 加参数化过境曲线，没有轨道星历、距离/仰角求解、天线、RF、标准同步和绝对星地预算。默认 loss 是相对于归一化发送参考的大尺度衰减，非真实自由空间路径损耗预算。
- 有限正弦和近似相关散射，不保证任意有限轨迹的经验 PDP 精确等于期望 PDP；不逐帧强制归一化。
- 9 抽头 FIR 有幅频近似误差，非理想全通分数延迟；共同4采样数值延迟与全部保护开销明确计算。
- 单训练块采用块平稳估计，快变时会有跟踪误差；真值 CSI 仅为参考。完整LMMSE预算并不保证某波形有优势。
- 资源上限为64块/1024个QAM资源，自适应FDIDM另限512阶；最多25个Eb/N0、20重复、500窗口、总20000帧/10000窗口。超限明确报错，不静默截断。长时间、高维完整均衡不适合实时运行。
- 仅显示当前重复与Eb/N0的一组进程曲线，全部组数据保留在导出；信道图采用401点模型状态抽样，长过境的显示采样不足以重建快速衰落，精确物理轨迹以导出的解析状态为准。置信区间可信度受独立轨迹数限制。


## 9. V3：实验边界与动态研究重设计（2026-11-13）

针对用户运行后的反馈，重新组织了四单波形工作流和动态对比展示。本节为最新改版，前文1017项是V2验收记录。

### 单波形页面

四页顶部用一个“实验类型”选择器同时控制左参数和右结果，隐藏两套互不联动的旧tabbar，保留原widget和索引兼容业务与测试。实时时集中显示共享场景/收发分组；扫描时仅显示扫描设置，并说明固定基准沿用实时设置，可直接返回编辑。动态过境采用独立参数与结果。

OFDM/OTFS/AFDM摘要区分实际冻结的运行/结果配置与编辑中的下一次配置；FDIDM保留旧实时热更新行为，显示实际runtime_config，注明参数实时生效及α/β以自适应轨迹为准，不伪造冻结配置。扫描启动提前切换实验类型，避免切页停止逻辑取消刚创建的新任务；停止失败回滚选择器和结果视图。

### 动态对比的真实原因与改进

原默认M16、Fs960kHz、spread200，fd/Δf仅.0033；NTN原始时延短，且完整共同LMMSE和静态共同CSI使三种变换接近等效。接近的曲线本身是有效结果。现保留共同完整LMMSE，并增加明确标注的接收结构对照：OFDM单抽头、OTFS/AFDM两次稀疏PCG。接收方案切换不改变各波形的发送样本、实际时变信道和噪声；三波形始终共享信息比特、训练和能量口径。结构对照的差异包含接收预算，不归因为纯波形。

研究预设提供低动态基准、高动态共同训练、高动态理想CSI结构参考。高动态采用TDLC5-1200、M64/T7/CP8、Fs192kHz、.08s、spread200→1200→200、显式大尺度补偿，最大fd/Δf=.4。不修改PDP/时延、不为单个波形单独调噪声。

真实26帧、11648符号、16dB的诊断：共同训练/full SER为OFDM .125343、OTFS .138135、AFDM .123197；理想CSI/full为.001717、0、.001631。共同训练/practical仍相近，这是静态训练估计的跟踪瓶颈。理想CSI/practical的OFDM变为.007297，说明时变ICI下接收结构确实作用于真实硬判。小样本诊断不代表统计显著或普遍排名，零错误不代表零真实错误率。

### 阶段与回看

SER、Doppler、损耗图采用一致阶段底色、中文标签、两条边界和当前游标。最近接近参考线来自配置径向投影的零点；非50%节点和无过零点均已测试，不声称真实卫星过顶。

可按轨迹、Eb/N0和窗口回看，指标、实际信道功率/热图、轨迹标识及AI上下文一起切换。历史信道状态来自后台预计算缓存，不在GUI线程重新生成。阶段表按每个真实帧的物理中点归类，跨界窗口不整窗归类，只提交完整配对窗口；计数合计等于已发布帧。无覆盖阶段显示0帧/“—”，孤立正SER用小圆点显示，零错误仍为0。

修复了Qt tuple用户数据按对象身份查找导致分组重复的问题，改为值比较；修复回看仍读取最后窗AI/最后轨迹信道图，以及孤立正SER不显示的问题。

### 最新验收

最终完整 pytest：**1043 passed in 144.26s**，无失败/跳过或警告；compileall（waveform_sim/tests/scripts）及 git diff --check 通过。本轮新增26项：工作流12项、接收与阶段8项、展示6项。另更新原操作指引精确断言以匹配新入口，保持旧实际后端/收发测试。

原生Qt1400×940截图：output/redesign_ofdm_live.png、redesign_ofdm_study.png、redesign_dynamic_comparison.png、redesign_dynamic_phases.png；独立复核图位于output/dynamic-presentation-audit-20261113/。截图与运行日志保持在忽略的output内。核心无新依赖，不修改硬件路径，不提交或推送Git。

V3最终原生展示：新版平台已启动，高动态理想CSI结构参考运行完成后回看最近接近窗口；这是明确标注的结构参考，并非真实RF测量。未提交Git，HEAD仍为4d7cf82。

V3交互收尾：顶部状态明确为整次仿真的“运行终点”，回看进度单独标注“回看”，避免已完成98.9%与当前回看49%被误认为同一个游标；不改任何物理数据与统计。


## 10. 2026-11-27 GitHub 同步前验证

本次同步包含当前工作树的动态信道、导频跟踪、符号域预算接收、演进窗口统计、工作流及研究页细节、AI实验范围、FDIDM停止所有权修复和对应测试；此前撤销且未批准的全局视觉主题不在本次代码中。

完整本地命令 `.venv/Scripts/python.exe -m pytest -q`：**1127 passed in 187.78s**。`compileall -q waveform_sim tests scripts` 与 `git diff --check` 通过。硬件相关回归使用替身，不是USRP射频实测。README已校正CI无头GUI依赖和原过境预设说明；本次仅同步现有分支，不发布版本或合并默认分支。
