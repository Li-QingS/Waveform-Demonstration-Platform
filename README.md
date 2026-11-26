# FDIDM / OFDM / OTFS / AFDM 波形演示平台

基于 Python、PyQt5 和 pyqtgraph 的桌面实验平台，提供四种波形的本地仿真、星地链路参数研究、三波形配对比较，以及 USRP 硬件链路验证。平台 AI 助手可结合当前页面、图表和日志解释结果、提供操作指导。

纯仿真无需 USRP、GNU Radio 或 AI 服务。硬件验证和 AI 对话分别按需配置。

## 安装与启动

项目声明支持 **Python 3.10 及以上版本**；仓库的 CI 和 conda 环境使用 **Python 3.11**。以下命令在仓库根目录执行。

Windows PowerShell 本地仿真环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m waveform_sim.main
```

Linux / macOS 可在创建环境后用 `source .venv/bin/activate` 激活，再执行相同的安装和启动命令。依赖版本见 [requirements.txt](requirements.txt) 和 [pyproject.toml](pyproject.toml)。后文的 `python` 均指所选环境中的解释器。

## 页面与使用流程

启动后从首页选择“仿真”或“硬件验证”，再在工作区内选择页面。页面首次访问时加载；先配置参数，再手动启动任务。

| 工作区 / 页面 | 主要能力 |
| --- | --- |
| 仿真 / FDIDM 软波形 | α/β 参数、理论 SER 搜索、预测式自适应、性能面、星座与频谱、参数轨迹和时变信道观察 |
| 仿真 / OFDM | 实时星地链路；Eb/N0、残余 CFO、子载波间隔、时延缩放等性能研究；JSON 导出 |
| 仿真 / OTFS | 实时星地链路与 DD 能量显示；增加多普勒扩展、时隙数等研究维度；JSON 导出 |
| 仿真 / AFDM | 实时星地链路、c1/c2、CPP/CP 和有效 DAFT 信道；参数扫描与 JSON 导出 |
| 仿真 / 波形对比 | OFDM / OTFS / AFDM 实时配对比较与 Monte-Carlo 自动扫描；统一资源、载荷、物理信道和噪声；JSON 导出 |
| 硬件 / FDIDM 自适应验证 | GMI 有限波形库选择、A-B-B-A 真链路验证、α/β 性能面、链路诊断、观测窗口及日志导出 |
| 硬件 / 三波形链路测评 | 分别选择 OFDM / OTFS / AFDM，连接 USRP、发送文本、查看恢复文本、CRC、误码指标及图表 |

顶部可返回首页或切换工作区；`Alt+Home` 返回首页，`Ctrl+Q` 退出。离开功能页会先停止任务，再保留参数和最近结果；任务尚未退出或停止失败时，保留任务 / 设备引用并阻止离页、退出或重复启动，待停止完成后重试。硬件连接成功释放后，返回页面需重新连接并启动。

### 单波形实验导航

四个单波形页使用顶部“实验类型”同时切换参数和图表，不再分别选择左右两套实验页签。

- **实时链路实验**：左侧集中显示“星地场景”和“波形与接收”，两组共同控制本次链路。顶部始终显示信道和接收机。
- **参数扫描实验**：左侧只显示扫描变量、范围、帧数及导出；场景和收发基准沿用实时设置，可点击“编辑共享场景与收发设置”返回修改。运行/已有结果显示冻结配置，编辑草稿只影响下次运行。
- **动态 NTN 过境**：使用该实验自己的共享动态参数和结果，切换实验时先停止旧任务。

FDIDM对应“软波形实时实验 / 自适应与理论研究 / 动态 NTN 过境”，保留α/β、自适应和理论曲线；其旧实时后端支持参数热更新，与三页冻结配置分别标注。

### FDIDM 的两种自适应路径

**仿真侧**依据 CSI 快照进行预测 SER 粗细搜索，结合收益门限、连续推荐稳定性和冷却时间更新 α/β。可选择固定信道、动态块衰落、帧内快时变和连续多普勒，观察参数与性能随时间的变化。

**硬件侧**使用接收机相关 GMI 对有限波形库评分。库预算可选 4 / 16 / 36，接收机可选对角 K=0 或完整匹配对照，并提供快速、标准、保守鲁棒等级。GMI 按包含数据、保护、训练和控制开销的共同资源归一化，单位为 **nats / charged sample**；选择考虑不确定性和切换代价。默认关闭自适应，启用后，满足门限的候选进入 A-B-B-A 非回归验证。GMI 负责选择，EVM / SER / CRC 提供实际链路证据；候选得分提高本身不等于实测改善。完整匹配对照用于验证该模型下 GMI 对 α/β 的不变性。

### 共享动态 NTN 过境仿真

四个单波形页通过“实验类型 → 动态 NTN 过境”进入；比较页提供“动态 NTN 三波形对比”子页：FDIDM / OFDM / OTFS / AFDM 分别运行当前波形，波形对比页同时运行 OFDM、OTFS、AFDM。它们共用独立的动态信道引擎，保留原有实时仿真、性能研究与扫描入口；硬件页不使用此软件信道。

1. 进入动态子页，选择固定 NTN profile、过境物理时长、种子和参数演进。支持 NTN-TDLA100-200、NTN-TDLC5-200、NTN-TDLC5-1200。
2. 选择“实际链路”或“大尺度补偿”模式，设置 Eb/N0、独立轨迹重复次数、窗口与共同资源。两种模式的结果分别解读；默认时间是压缩的参数化演进示例，不代表真实卫星轨道周期。
3. 启动后查看以 `Satellite Pass Progress (%)` 为横轴的实际硬判 SER，以及 BER、EVM、Tx/Rx 基带功率和原始错误计数。阶段标记为 Approaching / Closest Approach / Receding。信道选项卡可查看 Doppler、损耗、功率、各径幅度和时延-时间图。
4. 完成或停止后导出 JSON / CSV，在其他软件页导入该文件可重放同一完整轨迹。导入保留原 Fs 和物理演进配置，修改波形资源不会重新抽取信道。多波形任务仅发布三个分支都完成的窗口；取消保留此前完整窗口。

配置在启动时冻结，物理时间按样本推进，与电脑运行耗时无关。相同时间的路径复增益由完整轨迹系数确定，查询与页面访问顺序不会推进或改变信道。比较分支共用信息数据、训练、噪声样本和完整帧能量；噪声按发送能量与信息比特的 Eb/N0 标定，不随接收路径损耗重设。

原过境模式默认采用共同训练估计与完整 LMMSE，假设已知帧定时、延迟支持和发送定标；理想 CSI 为单独标注的参考。FDIDM 使用实际 α/β 变换，动态自适应依据历史训练估计搜索，并将推荐/应用事件与实际 SER 分开记录。实际 SER 来自 QAM 硬判，零错误仍保存为 0。重复统计以独立完整轨迹为单位；单条轨迹或零错误不提供退化的 bootstrap 区间。

比较页的动态子页默认进入**低→中→高动态 BER 固定训练压力研究**，保留原过境预设。新场景固定 NTN-A100 的原始时延/PDP，逐渐增大残余 CFO 和 Doppler 扩展，采用大尺度补偿来隔离抗时变表现。默认研究使用 M64/T12、Fs960kHz、CP8、3 个共同导频和 Eb/N0=24dB，子载波间隔仍为15kHz；每帧有更长的物理时间跨度，能在标准 1200Hz NTN 扩展范围内观察帧内时变压力。另有 M256/T4、Fs3.84MHz 的短多径可分辨研究预设。默认研究为31窗口、8条独立轨迹，每窗口每轨迹4帧；计算量较大，可减少独立轨迹数。固定3导频是受控接收资源压力，结果不能解读为充分训练条件下的理论上限。

压力研究默认采用3个交织共同训练块，先从收到的导频估计频率中心，再用 CE-BEM 正则化估计数据块时变 CSI；整帧缓冲至尾导频到达后解码，训练/CP/保护能量全部计入 Eb/N0。三个波形都在各自符号域使用每行最大估计系数 K9、8次 PCG-LMMSE 预算；固定 AFDM c1=3/(2M)、c2=sqrt(2)/(2M)。支持选择共同完整 LMMSE、原实用接收结构和理想 CSI 对照。相同检测预算不代表完整 CSI/变换构造开销或实际耗时相等。主图保留原始窗口实线，并叠加5窗口中位趋势虚线；趋势线只改善阅读，不改变导出计数或统计结果。

主图可切换 BER/SER 和单轨迹/独立轨迹汇总。汇总仅纳入完整独立轨迹，按同一演进窗口的原始计数累加，95%区间按独立轨迹聚类重采样；取消不混入半条轨迹。JSON 保留原始窗口、逐帧导频/接收诊断及 progress_summary，CSV 增加 progress 记录。曲线不加偏移、不强制平滑或固定排名，阶段排序可以交叉；参见[重设计方案](markdown/dynamic_ntn_comparison/ber_stress_redesign.md)。

模型使用固定 NTN PDP、有限正弦和相关衰落、精确的变频相位积分及 9 抽头分数时延 FIR。JSON 保存完整生成系数、算法版本、曲线与 FIR，可重建任意采样时刻；CSV 的 trajectory 记录同样包含精确重放描述，window 记录提供常规统计列。显示轨迹和绘图可降采样，完整窗口统计不会丢弃。功率为归一化基带量，不是瓦特或 dBm；该模型不包含轨道星历、标准同步协议或完整射频链路预算。

图内底色和标签标明“接近 / 最近接近 / 远离”，最近接近参考线由配置的径向投影过零点推导；没有过零点时不强画50%参考。该模型没有星历，参考线不代表真实卫星过顶。完成后可选择轨迹、Eb/N0和窗口回看，游标、指标、信道图和AI上下文同步；分阶段页按实际帧中心归类累计，未覆盖的阶段显示“—”。

保留的原过境预设包括低动态基准、高动态共同训练、高动态理想CSI结构参考。高动态使用TDLC5-1200、M64、T7、Fs192kHz、spread=200→1200→200Hz，最大fd/子载波间隔=.4。该原过境预设的低动态基准仅.0033，三条曲线接近有物理原因。共同训练在快变信道下可能出现跟踪误码平台；理想CSI参考用于区分该瓶颈。另可选择“实用接收结构”：OFDM单抽头、OTFS/AFDM两次PCG；其差异包含检测预算，不能单独归因于波形。不预设哪种波形一定优胜。

架构与执行清单见 [动态 NTN SPEC](markdown/dynamic_ntn_comparison/spec.md)，具体改动、历史验收记录和当前模型限制见 [开发报告](markdown/dynamic_ntn_comparison/development_report.md)。

### 结果的适用范围

OFDM / OTFS / AFDM 独立研究页采用 NTN 时延功率轮廓与简化多径、多普勒模型，并提供训练或导频估计与理想 CSI 参考。三页的训练、前缀和接收机预算有所不同，曲线不能直接拼成同资源排名。

波形对比页使用独立的共同资源模型：实时比较默认理想 CSI，自动扫描默认共同导频估计 CSI，两者的默认检测器均为完整 LMMSE。“实际接收方案对照”使用不同检测器与计算预算，结果不能仅归因于波形。AFDM 可调整 c1/c2；FDIDM 在独立软波形页研究，不纳入三波形统一排名。

研究与对比结果保留真实误码计数，零误码仍为 0。独立研究页采用 95% Wilson 比特计数区间；波形对比页采用 95% 帧聚类 bootstrap 区间，零误码另用保守帧错误率上界标记。实时对比以压缩统计保留全部累计样本，成对差值重采样保持同帧对应关系。结果受信道、种子、帧数、同步与接收机假设限制，不保证某种波形普遍占优，也不代表完整标准一致性测试或星地链路预算。

## 可选：Windows USRP 硬件环境

[environment.yml](environment.yml) 提供 Python 3.11、GNU Radio 3.10、GNU Radio UHD、UHD 4.x 和 Qt 等依赖：

```powershell
conda env create -f environment.yml
conda activate waveform-demo-platform
python scripts/check_environment.py
python scripts/check_usrp.py
python -m waveform_sim.main
```

硬件验证需在同一运行环境中具备可导入的 `gnuradio` / `gnuradio.uhd`、匹配的 UHD 驱动与设备镜像，以及可被 UHD 发现的设备。检查脚本报告 `PASS` / `WARN`；纯仿真环境缺少硬件组件时出现 `WARN` 不影响仿真。

当前专用验证和 RF 端口诊断脚本面向 **USRP B210**。实际测试前应核对自己的设备序列号、TX/RX 通道与天线端口、中心频率、采样率和增益；有线回环需配置适当外部衰减，OTA 需使用合适的天线和发射条件。先连接 / 配置设备，再启动测试；设备可发现不代表链路已完成验证。其他 USRP 型号需单独适配与核验。

## 可选：平台 AI 助手

首页和全部实验页共用右下角 **AI** 悬浮入口，`Ctrl+J` 打开助手。对话窗口可与平台同时操作，切页保留可见对话、草稿和缩放；新问题读取当前页面快照，旧回答保留提问时的来源。

- 快捷入口：日志分析、运行结果图解释、异常原因排查、优化建议、操作指导。
- 输入：`Enter` 发送，`Shift+Enter` 换行；可复制或保存对话。
- 缩放：标题栏按钮、`Ctrl+滚轮` 或 `Ctrl++` / `Ctrl+-`，范围 80%–140%；`Ctrl+0` 恢复 100%。
- 数据来源：当前页图表、参数、运行状态和日志，也可选择历史 `.log` / `.txt`。历史日志支持 UTF-8 / GB18030，文件上限 16 MiB，发送的日志正文最多保留末尾 24,000 个字符。

结果解释会区分实验数据与静态信道轮廓、参考线；尚无实验结果时提示先运行。OFDM / OTFS / AFDM 保留结果生成时的实际运行配置，停止后编辑控件不会改写已有结果的参数。

只有发送问题或点击快捷入口时才会向配置的分析服务提交相关上下文。原始日志作为后台证据，不加入复制或保存的对话。助手提供解释与建议，不代替用户连接设备、启动实验或修改参数。同一时间只保留一个在途请求；取消会忽略晚返回的结果，已发出的服务端请求可能继续处理，须等其结束后才能再次发送。

### 管理员配置

助手通过 [ai_config.py](waveform_sim/service/ai_config.py) 加载后台配置，调用 DeepSeek 兼容的聊天接口。环境变量优先于本地保存值：

| 环境变量 | 用途 / 默认值 |
| --- | --- |
| `DEEPSEEK_API_KEY` | 管理员注入的 API 凭据；必需，无内置密钥 |
| `DEEPSEEK_BASE_URL` | API 基础地址；默认 `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 模型名称；代码默认 `deepseek-flash`，应按服务端实际可用模型配置 |

Windows 本地部署也可调用 `save_ai_config()`，将配置以当前 Windows 用户绑定的 DPAPI 数据保存到 `%LOCALAPPDATA%\WaveformDemonstrationPlatform\ai-config.dpapi`。请在运行平台的同一 Windows 用户下执行。先运行 `python` 进入交互式解释器，再执行以下代码；密钥以隐藏方式输入，不写进命令文本：

```python
from getpass import getpass
from waveform_sim.service.ai_config import (
    DEFAULT_AI_BASE_URL, DEFAULT_AI_MODEL, save_ai_config,
)
from waveform_sim.service.ai_log_analyzer import DeepSeekConfig

base_url = input("API base URL: ").strip() or DEFAULT_AI_BASE_URL
model = input("Model: ").strip() or DEFAULT_AI_MODEL
save_ai_config(DeepSeekConfig(base_url, model, getpass("API Key: ")))
```

环境变量方式可用于管理员管理的运行环境和 CI，也适用于不使用 Windows DPAPI 的部署。源码不读取 `.env` 文件；变量须由启动平台的进程继承。共享部署应由服务端保管密钥，向客户端提供受控接口。不要把实际密钥提交到仓库或写入实验日志。

API 地址需直接指向最终服务地址；平台拒绝自动重定向，避免把凭据转发到其他地址。成功响应正文上限为 2 MiB，超限会提示缩短模型输出后重试。

## 命令行工具

以下工具在仓库根目录运行；带参数的脚本可用 `--help` 查看完整选项。

| 命令 | 用途与输出 |
| --- | --- |
| `python scripts/check_environment.py` | Python / Qt / GNU Radio / UHD 环境与 USRP 探测 |
| `python scripts/check_usrp.py` | 通过 UHD 枚举设备 |
| `python scripts/run_self_test.py` | 无显示、无射频的 FDIDM 出帧与实验记录自检；临时产物在退出后清理 |
| `python scripts/study_ofdm_ntn.py --frames 40 --seed 42` | OFDM 研究；默认 `output/ofdm-ntn-study.json` |
| `python scripts/study_otfs_ntn.py --frames 40 --seed 42` | OTFS 研究；默认 `output/otfs-ntn-study.json` |
| `python scripts/study_afdm_ntn.py --frames 20 --seed 42` | AFDM 研究；默认 `output/afdm-ntn-study.json` |
| `python scripts/reproduce_gmi_paper_example.py --json artifacts/gmi-paper-example.json` | GMI 有限库数值示例与图；默认图为 `artifacts/gmi_paper_example.png`，`--no-figure` 只计算数值 |
| `python scripts/validate_alpha_beta_adaptation.py --output output/alpha-beta-validation.json` | 离线校验预测 SER 优化器；用于诊断与回归，硬件在线切换由 GMI 控制 |
| `python scripts/validate_gmi_hardware.py --help` | B210 固定 / 对角 GMI / 完整匹配验证；实测需显式提供 `--serial`、`--tx-gain`、`--rx-gain`，默认报告为 `log/gmi_hardware_validation.json` |
| `python scripts/diagnose_b210_rf_ports.py --help` | B210 RF 端口与增益扫描；实际运行会发射测试音，应显式指定自己的 `--serial` 与增益方案；结果逐条输出 JSON |

三种 NTN 研究脚本均支持 `--output` 自定义 JSON 路径。`--help` 只显示参数；硬件脚本的实际运行需要完成设备与射频链路配置。

## 日志与实验产物

- FDIDM 硬件页的“导出日志”默认保存为 `log/fdidm_debug_时间戳.log`；三波形硬件页同时在“测试日志”中显示运行记录。
- 三波形硬件页启动测试及各扫描点时自动创建 `runs/<run_id>/`，保存实际配置、事件和轮询采样的接收状态，结束或失败时写入报告。配置包括 AFDM c1/c2、均衡器及射频 / NTN 参数；取得有效接收帧状态后生成 `metrics.csv`。这些数据是轮询快照，并非逐帧完整日志。
- 独立研究页与波形对比页通过导出按钮保存 JSON，包含运行配置、原始计数和研究结果；保存路径由用户选择。
- 代码调用 `ExperimentService` 或 `LinkSimulator(auto_start_run=True)` 时，也可在 `runs/<run_id>/` 记录 `config.json`、`events.jsonl`、`metrics.csv`、`figures/`，结束时写入 `report.md`。除上述硬件页外，GUI 各页并非统一自动接入该记录流程。
- `output/`、`artifacts/`、`runs/` 和运行日志属于本地产物，不作为源码版本内容。

## 测试

安装 `requirements.txt` 后，可运行包含 Qt 界面用例的本地回归测试。Windows PowerShell 无显示模式：

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:MPLBACKEND = 'Agg'
python scripts/run_self_test.py
python -m pytest -q
python -m compileall waveform_sim
```

测试覆盖数值内核、NTN 模型、配对比较、GMI、硬件抽象与接收链路、实验记录、导航及 AI 上下文等；使用模拟对象的硬件测试不能代替 B210 实测。

[GitHub Actions CI](.github/workflows/ci.yml) 使用 Ubuntu、Python 3.11、`MPLBACKEND=Agg` 和 `QT_QPA_PLATFORM=offscreen`，安装完整 `requirements.txt` 及 Qt 运行库，并在 pytest 前检查 QApplication 与 pyqtgraph 能否无头启动。随后运行完整 pytest 与 compileall；无头 GUI 测试不代替原生窗口视觉检查，也不包含真实射频收发。

2026-11-27 同步前本地验证：使用仓库 `.venv` 运行完整 pytest，**1127 项通过**；`compileall`（waveform_sim / tests / scripts）与 `git diff --check` 通过。本次没有连接 USRP。

## 目录与技术参考

```text
waveform_sim/
  main.py          # 桌面入口：python -m waveform_sim.main
  core/            # 配置、调制、变换、指标和统一链路引擎
  simulation/      # FDIDM 自适应、NTN 研究、共同资源比较后端
  gmi/             # 资源契约、有限库、接收机相关评分与选择
  hardware/        # USRP 收发、同步、FEC、CSI、自适应及证据统计
  service/         # 实验记录、事件日志、AI 配置与分析服务
  diagnostics/     # 环境检查、快照和报告导出
  ui/              # 首页、工作区、实验页与全局 AI 助手
scripts/           # 可重复运行的研究、诊断与验证入口
tests/             # 数值、服务、硬件抽象和 Qt 回归测试
markdown/          # NTN 模型分析与波形对比技术说明
.github/workflows/ # 核心 CI
```

OFDM / OTFS / AFDM 的实时线程复用 [ntn_workers.py](waveform_sim/ui/ntn_workers.py)，通用控件和绘图辅助复用 [base_waveform_tab.py](waveform_sim/ui/base_waveform_tab.py)；各波形物理模型仍由独立的 `simulation/` 模块实现。

- [OFDM 星地链路分析](markdown/OFDM_NTN_ANALYSIS.md)
- [OTFS 星地链路分析](markdown/OTFS_NTN_ANALYSIS.md)
- [AFDM 星地链路分析](markdown/AFDM_NTN_ANALYSIS.md)
- [波形对比模型、比较契约与审计](markdown/WAVEFORM_COMPARE_AUDIT.md)
