"""Shared dynamic-NTN experiment controls and plots for all software pages."""
import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QDialog, QDialogButtonBox, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QStyle,
    QSlider, QProgressBar, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from .base_waveform_tab import InfoDetailButton

from ..simulation.dynamic_ntn_channel import DynamicNTNConfig, DynamicNTNRunContext
from ..simulation.dynamic_ntn_adapter import DynamicWaveformConfig, frame_sample_count
from ..simulation.dynamic_waveform_compare import (
    DynamicExperimentConfig, DynamicNTNRunner, load_dynamic_trajectory,
    save_dynamic_result,
)
from ..simulation.leo_ntn_channel import NTN_PROFILES


STAGES = ("Approaching", "Closest Approach", "Receding")
STAGE_NAMES = ("接近", "最近接近", "远离")
STRESS_NAMES = ("低动态", "中动态", "高动态")


COLORS = {"OFDM": (0, 114, 189), "OTFS": (217, 83, 25),
          "AFDM": (119, 172, 48), "FDIDM": (126, 47, 142)}


class _DetailSourceLabel(QLabel):
    """Retain the existing QLabel data API while syncing the compact entries."""

    changed = pyqtSignal()

    def setText(self, text):
        super().setText(text)
        self.changed.emit()


class DynamicNTNExperimentPanel(QWidget):
    """One run owner and one UI, reused without any waveform-specific channel."""

    def __init__(self, waveforms, parent=None, *, before_start=None, active_view=None, style_plot=None, default_scenario=None):
        super().__init__(parent)
        self.waveforms = tuple(waveforms)
        self.before_start = before_start
        self.active_view = active_view or (lambda: self.isVisible())
        self.style_plot = style_plot
        self.runner = None
        self.loaded_context = None
        self.last_result = None
        self._snapshot = {}
        self._render_signature = None
        self._trace_id = None
        self._fields = {}
        self._selection_updating = False
        self._selected_window = None
        self._phase_layers = []
        self._displayed_phase_rows = []
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(160)
        self.timer.timeout.connect(self.refresh)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.reset_button.clicked.connect(self.reset)
        self.load_button.clicked.connect(lambda: self.load_trajectory())
        self.export_button.clicked.connect(lambda: self.export_results())
        self.enabled_check.toggled.connect(self._on_enabled_changed)
        self.profile_combo.currentIndexChanged.connect(self._profile_defaults)
        self._set_busy(False)
        for widget in self._fields.values():
            signal = (widget.currentIndexChanged if isinstance(widget, QComboBox) else
                      widget.valueChanged if isinstance(widget, (QSpinBox, QDoubleSpinBox)) else
                      widget.textChanged if isinstance(widget, QLineEdit) else widget.toggled)
            signal.connect(self._update_configuration_preview)
        self.metric_combo.currentIndexChanged.connect(self._display_options_changed)
        self.source_combo.currentIndexChanged.connect(self._display_options_changed)
        self.scenario_combo.currentIndexChanged.connect(self._draft_scenario_changed)
        self.csi_combo.currentIndexChanged.connect(self._tracking_pilot_selection)
        self.slots_spin.valueChanged.connect(self._tracking_pilot_selection)
        if default_scenario == "increasing_dynamics":
            self.preset_combo.setCurrentIndex(self.preset_combo.findData("stress"))
            self._apply_research_preset()
        self._update_configuration_preview()

    @staticmethod
    def _combo(options):
        widget = QComboBox()
        for label, value in options:
            widget.addItem(label, value)
        return widget

    @staticmethod
    def _number(low, high, value, decimals=3):
        widget = QDoubleSpinBox()
        widget.setRange(low, high)
        widget.setDecimals(decimals)
        widget.setValue(value)
        return widget

    @staticmethod
    def _integer(low, high, value):
        widget = QSpinBox()
        widget.setRange(low, high)
        widget.setValue(value)
        return widget

    def _field(self, form, name, label, widget):
        widget.setObjectName(f"dynamic_ntn_{name}")
        widget.setAccessibleName(label)
        self._fields[name] = widget
        setattr(self, name, widget)
        form.addRow(label, widget)
        return widget

    def _form(self, title):
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(8, 8, 8, 8)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        self.control_tabs.addTab(scroll, title)
        return form

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)
        rail = QWidget()
        rail.setMinimumWidth(290)
        rail.setMaximumWidth(355)
        controls = QVBoxLayout(rail)
        controls.setContentsMargins(0, 0, 0, 0)
        self.enabled_check = QCheckBox("启用动态 NTN 信道")
        self.enabled_check.setChecked(True)
        controls.addWidget(self.enabled_check)
        actions = QGroupBox("动态实验")
        row = QHBoxLayout(actions)
        self.start_button = QPushButton("开始")
        self.start_button.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.stop_button = QPushButton("停止")
        self.stop_button.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.reset_button = QPushButton("重置")
        for button in (self.start_button, self.stop_button, self.reset_button):
            button.setMinimumHeight(28)
            row.addWidget(button)
        controls.addWidget(actions)
        self.control_tabs = QTabWidget()
        controls.addWidget(self.control_tabs, 1)
        form = self._form("信道")
        self._field(form, "scenario_combo", "实验场景", self._combo([
            ("参数化卫星过境", "pass"), ("低→中→高动态压力", "increasing_dynamics")]))
        self.preset_combo = self._combo([
            ("低动态基准", "baseline"), ("高动态研究 · 共同训练", "high_pilot"),
            ("高动态结构参考 · 理想CSI", "high_ideal"),
            ("动态 BER · 固定训练压力 M64/T12", "stress"),
            ("动态 BER · 时延分辨研究 M256", "stress_resolved")])
        self.apply_preset_button = QPushButton("载入研究预设")
        form.addRow(self.preset_combo, self.apply_preset_button)
        self.apply_preset_button.clicked.connect(self._apply_research_preset)
        self._field(form, "profile_combo", "NTN 模型", self._combo([(name, name) for name in NTN_PROFILES]))
        self.profile_combo.setCurrentIndex(self.profile_combo.findData("NTN-TDLC5-200"))
        self._field(form, "fc_spin", "载波频率 (GHz)", self._number(.1, 40, 2))
        self._field(form, "fs_spin", "采样率 (kHz)", self._number(16, 100_000, 960))
        self._field(form, "duration_spin", "物理过境时长 (s)", self._number(.000001, 20, .02, 12))
        self._field(form, "velocity_spin", "卫星速度 (km/h)", self._number(0, 40_000, 27_000, 0))
        self._field(form, "compensation_spin", "公共多普勒补偿 (%)", self._number(0, 100, 99.9, 6))
        self._field(form, "cfo_spin", "额外残余 CFO (Hz)", self._number(-200_000, 200_000, 0))
        self._field(form, "seed_spin", "随机种子", self._integer(0, 2_000_000_000, 42))
        self._field(form, "mode_combo", "大尺度链路口径", self._combo([
            ("实际链路：保留路径损耗", "physical"), ("抗信道能力：补偿大尺度损耗", "normalized")]))
        self._field(form, "knots_edit", "进程节点 (0..1)", QLineEdit("0, 0.5, 1"))
        self._field(form, "radial_edit", "各节点径向投影", QLineEdit("1, 0, -1"))
        self._field(form, "spread_edit", "各节点扩展 (Hz)", QLineEdit("200, 200, 200"))
        self._field(form, "loss_edit", "各节点路径损耗 (dB)", QLineEdit("12, 0, 12"))
        self._field(form, "bounds_edit", "阶段边界 (0..1)", QLineEdit("0.4, 0.6"))
        form = self._form("收发与统计")
        self._field(form, "mod_combo", "调制", self._combo([(name, name) for name in ("QPSK", "16QAM", "64QAM")]))
        self._field(form, "snr_edit", "Eb/N0 (dB，逗号分隔)", QLineEdit("12"))
        self._field(form, "windows_spin", "曲线点数", self._integer(1, 500, 101))
        self.windows_spin.setToolTip(
            "每个点对应一个非重叠统计窗口，至少包含一个完整收发帧；不使用插值补点。"
            "在采样时长固定时，增加点数会减少每点的统计帧数。"
        )
        self._field(form, "repetitions_spin", "独立轨迹数", self._integer(1, 20, 1))
        self._field(form, "fft_combo", "共同子载波数 M", self._combo([(str(n), n) for n in (16, 32, 64, 128, 256)]))
        self._field(form, "slots_spin", "共同数据块数 T", self._integer(1, 16, 4))
        self._field(form, "cp_spin", "普通 CP (采样)", self._integer(0, 128, 8))
        self._field(form, "receiver_combo", "接收方案", self._combo([
            ("共同完整 LMMSE · 受控参考", "full_mmse"), ("实用接收结构 · 不同检测预算", "practical"),
            ("同预算波形域 LMMSE", "domain_budget")]))
        if "FDIDM" in self.waveforms:
            self.receiver_combo.model().item(1).setEnabled(False)
            self.receiver_combo.model().item(2).setEnabled(False)
            self.preset_combo.model().item(self.preset_combo.findData("stress")).setEnabled(False)
            self.preset_combo.model().item(self.preset_combo.findData("stress_resolved")).setEnabled(False)
        self._field(form, "row_budget_spin", "每行系数预算 K", self._integer(1, 1024, 7))
        self._field(form, "iterations_spin", "共同迭代上限", self._integer(1, 64, 8))
        self._field(form, "pilot_blocks_spin", "共同训练块数", self._integer(1, 9, 1))
        self._field(form, "csi_combo", "CSI 口径", self._combo([
            ("共同训练 LS", "pilot"), ("理想 CSI 参考", "ideal"), ("共同导频 BEM 跟踪", "pilot_tracking")]))
        self._field(form, "alpha_spin", "FDIDM α", self._number(0, 2, 0))
        self._field(form, "beta_spin", "FDIDM β", self._number(0, 2, 0))
        self._field(form, "adaptive_check", "FDIDM α/β 自适应", QCheckBox("启用"))
        self._field(form, "c1_spin", "AFDM c1", self._number(0, .5, .05 / 16, 9))
        self._field(form, "c2_spin", "AFDM c2", self._number(0, .5, .05 / 16, 9))
        for name in ("alpha_spin", "beta_spin", "adaptive_check"):
            widget = self._fields[name]
            form.labelForField(widget).setVisible("FDIDM" in self.waveforms)
            widget.setVisible("FDIDM" in self.waveforms)
        for name in ("c1_spin", "c2_spin"):
            widget = self._fields[name]
            form.labelForField(widget).setVisible("AFDM" in self.waveforms)
            widget.setVisible("AFDM" in self.waveforms)
        pairing = "三波形共享物理时间、样本、信息数据和噪声口径。" if len(self.waveforms) > 1 else "信道按物理时间连续演进，收发与统计使用同一帧样本。"
        note = QLabel(pairing + "时长与采样率决定完整帧数，各统计窗口至少包含一帧；不足一帧的尾部不计入误码统计。动态参数在开始时冻结。功率单位为归一化基带能量/采样。")
        note.setWordWrap(True)
        form.addRow(note)
        form = self._form("轨迹与导出")
        self.load_button = QPushButton("导入轨迹 (JSON / CSV)")
        self.export_button = QPushButton("导出实验 (JSON / CSV)")
        form.addRow(self.load_button)
        form.addRow(self.export_button)
        self.trajectory_label = QLabel("未导入轨迹；开始后按当前配置生成。")
        self.trajectory_label.setWordWrap(True)
        form.addRow(self.trajectory_label)
        splitter.addWidget(rail)
        body = QWidget()
        plots = QVBoxLayout(body)
        plots.setContentsMargins(0, 0, 0, 0)
        # Preserve the source labels for state, AI context, and existing callers.
        # Full explanations live in the lower detail views, not above the chart.
        self.status_label = _DetailSourceLabel("尚未运行动态 NTN 实验。", body)
        self.phase_label = _DetailSourceLabel(parent=body)
        self.configuration_label = _DetailSourceLabel(parent=body)
        for source in (self.status_label, self.phase_label, self.configuration_label):
            source.setWordWrap(True)
            source.hide()
            source.changed.connect(self._update_run_detail_entries)
        display_row = QHBoxLayout()
        display_row.addWidget(QLabel("纵轴指标"))
        self.metric_combo = self._combo([("SER 符号错误率", "ser"), ("BER 比特错误率", "ber")])
        display_row.addWidget(self.metric_combo)
        display_row.addWidget(QLabel("曲线口径"))
        self.source_combo = self._combo([("单条轨迹回看", "individual"), ("完整独立轨迹汇总", "aggregate")])
        display_row.addWidget(self.source_combo)
        display_row.addStretch(1)
        plots.addLayout(display_row)
        timeline = QHBoxLayout()
        self.group_combo = QComboBox()
        self.group_combo.setMinimumWidth(175)
        timeline.addWidget(self.group_combo)
        self.follow_check = QCheckBox("跟随运行")
        self.follow_check.setChecked(True)
        timeline.addWidget(self.follow_check)
        timeline.addWidget(QLabel("回看窗口"))
        self.window_slider = QSlider(Qt.Horizontal)
        self.window_slider.setRange(0, 0)
        timeline.addWidget(self.window_slider, 1)
        self.pass_progress_bar = QProgressBar()
        self.pass_progress_bar.setRange(0, 1000)
        self.pass_progress_bar.setMaximumWidth(140)
        timeline.addWidget(self.pass_progress_bar)
        plots.addLayout(timeline)
        self.inspection_label = _DetailSourceLabel("开始后可回看各阶段窗口；阶段为参数化模型示意，并非轨道星历计算。", body)
        self.inspection_label.setWordWrap(True)
        self.inspection_label.hide()
        self.inspection_label.changed.connect(self._update_run_detail_entries)
        self.group_combo.currentIndexChanged.connect(self._inspect_group)
        self.window_slider.valueChanged.connect(self._inspect_window)
        self.follow_check.toggled.connect(lambda _: self._render_windows(self.snapshot()) if self.runner else None)
        self.result_tabs = QTabWidget()
        plots.addWidget(self.result_tabs, 1)
        performance = QWidget()
        performance_layout = QVBoxLayout(performance)
        self.ser_plot = self._plot("真实符号错误率随过境进程变化", "SER", log=True)
        performance_layout.addWidget(self.ser_plot, 1)
        self.ser_curves, self.trend_curves, self.stage_curves, self.zero_curves = {}, {}, {}, {}
        self.progress_intervals = {}
        for name in self.waveforms:
            raw_color, trend_color, stage_color = self._metric_series_colors(name)
            symbol = {"OFDM": "o", "OTFS": "s", "AFDM": "t", "FDIDM": "d"}[name]
            self.ser_curves[name] = self.ser_plot.plot(pen=pg.mkPen(raw_color, width=2), symbol=symbol, symbolSize=5, symbolBrush=raw_color, symbolPen=raw_color, name=name)
            trend_pen = pg.mkPen(trend_color, width=2, style=Qt.DashLine)
            self.trend_curves[name] = self.ser_plot.plot(pen=trend_pen, name=f"{name} 趋势")
            stage_pen = pg.mkPen(stage_color, width=3, style=Qt.DashDotLine)
            self.stage_curves[name] = self.ser_plot.plot(pen=stage_pen, symbol="d", symbolSize=8,
                                                         symbolBrush=stage_color, symbolPen=stage_color,
                                                         name=f"{name} 阶段均值")
            self.zero_curves[name] = self.ser_plot.plot(pen=None, symbol="t", symbolBrush=raw_color, symbolPen=raw_color)
            self.progress_intervals[name] = pg.ErrorBarItem(pen=pg.mkPen(raw_color))
            self.ser_plot.addItem(self.progress_intervals[name])
        self.metrics_table = QTableWidget(0, 8)
        self.metrics_table.setHorizontalHeaderLabels(["波形", "SER", "BER", "EVM %", "错误/符号", "错误/比特", "TX 功率", "RX 功率"])
        self.metrics_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.metrics_table.setMaximumHeight(155)
        self.metrics_table.setMinimumWidth(0)
        self.metrics_table.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # Fit the actual headings/counts instead of reserving a wide default
        # width per column. All eight columns remain available; unusually long
        # counters still use horizontal scrolling at small window sizes.
        self.metrics_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.metrics_table.horizontalHeader().setStretchLastSection(False)
        self.performance_footer = QWidget()
        self.performance_footer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        footer_layout = QHBoxLayout(self.performance_footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(10)
        footer_layout.addWidget(self.metrics_table, 21)
        self.run_details = QWidget()
        self.run_details.setMinimumWidth(0)
        self.run_details.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        details_layout = QVBoxLayout(self.run_details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(8)
        self.run_status_button = InfoDetailButton(self.run_details)
        self.run_status_button.clicked.connect(lambda: self._show_run_detail("status"))
        self.run_config_button = InfoDetailButton(self.run_details)
        # The platform assistant floats over this corner; reserve its text area.
        assistant_space = round(60 * self.logicalDpiX() / 96.0) + 20
        self.run_config_button.setContentsMargins(0, 0, assistant_space, 0)
        self.run_config_button.clicked.connect(lambda: self._show_run_detail("config"))
        details_layout.addWidget(self.run_status_button)
        details_layout.addWidget(self.run_config_button)
        footer_layout.addWidget(self.run_details, 10)
        performance_layout.addWidget(self.performance_footer)
        self._update_run_detail_entries()
        self.zero_note = QLabel("实线为原始窗口计数，细虚线为相邻5窗口中位趋势，粗点划线为低/中/高阶段均值；均不改变导出数据。零错误三角不是非零测量或置信上界。")
        self.zero_note.setWordWrap(True)
        self.zero_note.setContentsMargins(0, 0, assistant_space, 0)
        performance_layout.addWidget(self.zero_note)
        self.result_tabs.addTab(performance, "SER / 指标")
        self.stage_lines = [pg.InfiniteLine(angle=90, pen=pg.mkPen((120, 120, 120), style=Qt.DashLine)) for _ in range(2)]
        for line in self.stage_lines:
            self.ser_plot.addItem(line)
        self.phase_table = QTableWidget(0, 7)
        self.phase_table.setHorizontalHeaderLabels(["阶段", "波形", "帧数", "SER", "BER", "EVM %", "错误/总符号"])
        self.phase_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.phase_table.horizontalHeader().setStretchLastSection(True)
        phase_page = QWidget()
        phase_layout = QVBoxLayout(phase_page)
        phase_note = QLabel("按每帧物理中点归属阶段，累计真实错误计数；跨阶段窗口不会整窗归类。仅统计完整发布的窗口。")
        phase_note.setWordWrap(True)
        phase_layout.addWidget(phase_note)
        phase_layout.addWidget(self.phase_table)
        self.result_tabs.addTab(phase_page, "分阶段对比")
        self.doppler_plot = self._plot("公共轨道多普勒、残余 CFO 与多径扩展", "频率 (Hz)")
        self.doppler_curves = {name: self.doppler_plot.plot(pen=pg.mkPen(color, width=2), name=label)
                               for name, color, label in (("orbital_doppler_hz", (0, 114, 189), "公共轨道多普勒"),
                                   ("residual_cfo_hz", (217, 83, 25), "补偿后残余 CFO"),
                                   ("doppler_spread_hz", (119, 172, 48), "多径扩展"))}
        self.result_tabs.addTab(self.doppler_plot, "多普勒")
        self.loss_plot = self._plot("大尺度路径损耗", "路径损耗 (dB)")
        self.loss_curve = self.loss_plot.plot(pen=pg.mkPen(COLORS["OFDM"], width=2))
        self.result_tabs.addTab(self.loss_plot, "路径损耗")
        self.gain_plot = self._plot("等效信道总功率与各径幅度（401 点模型状态抽样）", "增益 (dB)")
        self.gain_plot.setLabel("bottom", "物理时间", units="s")
        self.gain_curves = []
        self.result_tabs.addTab(self.gain_plot, "路径增益")
        self.channel_plot = self._plot("共享信道路径功率（401 点模型状态抽样）", "时延 (ns)")
        self.channel_plot.setLabel("bottom", "物理时间", units="s")
        self.channel_image = pg.ImageItem(axisOrder="row-major")
        self.channel_plot.addItem(self.channel_image)
        self.result_tabs.addTab(self.channel_plot, "时延 / 时间")
        self.snr_plot = self._plot("独立轨迹汇总 SER–Eb/N0", "SER", log=True)
        self.snr_plot.setLabel("bottom", "Eb/N0", units="dB")
        self.snr_curves, self.snr_zero_curves, self.snr_intervals = {}, {}, {}
        for name in self.waveforms:
            raw_color, _, _ = self._metric_series_colors(name)
            self.snr_curves[name] = self.snr_plot.plot(pen=pg.mkPen(raw_color, width=2), symbol="o", symbolBrush=raw_color, symbolPen=raw_color, name=name)
            self.snr_zero_curves[name] = self.snr_plot.plot(
                pen=None, symbol="t", symbolBrush=raw_color, symbolPen=raw_color,
                name=f"{name} 零错误")
            self.snr_intervals[name] = pg.ErrorBarItem(pen=pg.mkPen(raw_color))
            self.snr_plot.addItem(self.snr_intervals[name])
        snr_page = QWidget()
        snr_layout = QVBoxLayout(snr_page)
        snr_layout.addWidget(self.snr_plot, 1)
        self.snr_zero_note = QLabel("三角表示零符号错误，原始 SER 仍为 0；图底位置仅用于显示，不是非零测量或置信上界。")
        self.snr_zero_note.setWordWrap(True)
        snr_layout.addWidget(self.snr_zero_note)
        self.result_tabs.addTab(snr_page, "SER–Eb/N0")
        if "FDIDM" in self.waveforms:
            self.indices_plot = self._plot("实际应用的 FDIDM α / β", "分数阶索引")
            self.alpha_curve = self.indices_plot.plot(pen=pg.mkPen(COLORS["FDIDM"], width=2), name="α")
            self.beta_curve = self.indices_plot.plot(pen=pg.mkPen(COLORS["AFDM"], width=2), name="β")
            self.result_tabs.addTab(self.indices_plot, "α / β 自适应")
        splitter.addWidget(body)
        splitter.setSizes([320, 1000])
        self._install_phase_layers()
        self._set_stage_bounds((.4, .6))

    def _run_detail_rows(self, kind):
        if kind == "status":
            return (
                ("运行状态", self.status_label.text()),
                ("阶段范围", self.phase_label.text()),
                ("回看窗口", self.inspection_label.text()),
            )
        return (("运行配置", self.configuration_label.text()),)

    def _update_run_detail_entries(self):
        if not hasattr(self, "run_status_button"):
            return
        for kind, button, title in (("status", self.run_status_button, "运行状态"),
                                    ("config", self.run_config_button, "运行配置")):
            rows = self._run_detail_rows(kind)
            summary = rows[0][1].replace("\n", " ")
            button.setDetails(title, summary)
            button.setAccessibleName(title)
            button.setToolTip("\n".join(f"{name}：{value}" for name, value in rows))

    def _show_run_detail(self, kind):
        title = "运行状态" if kind == "status" else "运行配置"
        rows = self._run_detail_rows(kind)
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.resize(780, 360)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 14, 16, 14)
        table = QTableWidget(len(rows), 2, dialog)
        table.setHorizontalHeaderLabels(["项目", "详情"])
        table.verticalHeader().hide()
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setWordWrap(True)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        for row, (name, value) in enumerate(rows):
            table.setItem(row, 0, QTableWidgetItem(name))
            cell = QTableWidgetItem(value)
            cell.setToolTip(value)
            table.setItem(row, 1, cell)
        layout.addWidget(table, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec_()
        dialog.deleteLater()
        (self.run_status_button if kind == "status" else self.run_config_button).setFocus()

    def _metric_series_colors(self, name):
        # A single waveform uses the first three MATLAB colors to distinguish
        # raw counts, the rolling trend, and pooled stage means. Comparisons
        # retain the waveform color and distinguish these roles by line style.
        if len(self.waveforms) == 1:
            return (0, 114, 189), (217, 83, 25), (237, 177, 32)
        color = COLORS[name]
        return color, color, color

    def _plot(self, title, label, log=False):
        plot = pg.PlotWidget(title=title)
        if self.style_plot is not None:
            self.style_plot(plot)
        else:
            plot.setBackground((250, 250, 250))
            plot.showGrid(x=True, y=True, alpha=.35)
        plot.setLabel("left", label)
        plot.setLabel("bottom", "Satellite Pass Progress", units="%")
        plot.setLogMode(y=log)
        plot.addLegend(
            offset=(8, 8), labelTextSize="10pt", labelTextColor="#252525",
            brush=pg.mkBrush(255, 255, 255, 235), pen=pg.mkPen(180, 180, 180),
        )
        return plot

    def _install_phase_layers(self):
        for plot in (self.ser_plot, self.doppler_plot, self.loss_plot):
            regions, labels = [], []
            for name, color in zip(STAGE_NAMES, ((0, 114, 189, 15), (110, 110, 110, 18), (217, 83, 25, 15))):
                region = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(*color), pen=pg.mkPen(None))
                region.setZValue(-10)
                plot.addItem(region, ignoreBounds=True)
                text = pg.TextItem(name, color=(65, 65, 65), anchor=(.5, 0))
                plot.addItem(text, ignoreBounds=True)
                regions.append(region)
                labels.append(text)
            closest = pg.InfiniteLine(angle=90, pen=pg.mkPen((126, 47, 142), style=Qt.DotLine),
                                      label="最近接近参考", labelOpts={"position": .7, "color": (100, 60, 110)})
            cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen((65, 65, 65), width=2))
            plot.addItem(closest, ignoreBounds=True)
            plot.addItem(cursor, ignoreBounds=True)
            self._phase_layers.append((plot, regions, labels, closest, cursor))
            plot.getViewBox().sigRangeChanged.connect(self._position_phase_labels)
            plot.setXRange(0, 100, padding=.01)
        self.closest_line = self._phase_layers[0][3]
        self.progress_cursor = self._phase_layers[0][4]

    def _position_phase_labels(self, *_):
        for plot, regions, labels, _, _ in self._phase_layers:
            low, high = plot.getViewBox().viewRange()[1]
            for region, label in zip(regions, labels):
                left, right = region.getRegion()
                label.setPos((left + right)/2, high - .025*(high-low))

    def _set_stage_bounds(self, bounds, config=None):
        stress = self._scenario() == "increasing_dynamics"
        names = STRESS_NAMES if stress else STAGE_NAMES
        self.phase_label.setText(f"{names[0]} 0–{100*bounds[0]:g}%  |  {names[1]} {100*bounds[0]:g}–{100*bounds[1]:g}%  |  {names[2]} {100*bounds[1]:g}–100%")
        for line, value in zip(self.stage_lines, bounds):
            line.setValue(100*value)
        edges = (0, *bounds, 1)
        cfg = config or {"progress_knots": (0, .5, 1), "radial_projection_values": (1, 0, -1)}
        crossings = []
        for a, b, va, vb in zip(cfg["progress_knots"][:-1], cfg["progress_knots"][1:],
                                 cfg["radial_projection_values"][:-1], cfg["radial_projection_values"][1:]):
            if va == 0:
                crossings.append(a)
            elif va * vb <= 0:
                crossings.append(a + (b-a)*va/(va-vb))
        closest = min(crossings, key=lambda p: abs(p-(bounds[0]+bounds[1])/2)) if crossings else None
        colors = ((119, 172, 48, 20), (0, 114, 189, 16), (217, 83, 25, 18)) if stress else ((0, 114, 189, 15), (110, 110, 110, 18), (217, 83, 25, 15))
        for plot, regions, labels, line, _ in self._phase_layers:
            for region, label, name, color, left, right in zip(regions, labels, names, colors, edges[:-1], edges[1:]):
                region.setRegion((100*left, 100*right))
                region.setBrush(pg.mkBrush(*color))
                label.setText(name)
            plot.setLabel("bottom", "信道动态演进进程" if stress else "Satellite Pass Progress", units="%")
            line.setVisible(not stress and closest is not None)
            if closest is not None:
                line.setValue(100*closest)
        self._position_phase_labels()
        self.phase_label.setMinimumHeight(self.phase_label.fontMetrics().lineSpacing())

    def _tracking_pilot_selection(self, *_):
        if self.csi_combo.currentData() == "pilot_tracking" and not self.is_running():
            if self.preset_combo.currentData() == "stress":
                self.pilot_blocks_spin.setValue(3)
            else:
                self.pilot_blocks_spin.setValue(3 if self.slots_spin.value() <= 4 else 5)

    def _scenario(self, snapshot=None):
        snapshot = self.snapshot() if snapshot is None else snapshot
        return snapshot.get("experiment_config", {}).get("scenario", self.scenario_combo.currentData())

    def _stage_name(self, progress, snapshot=None):
        snapshot = self.snapshot() if snapshot is None else snapshot
        bounds = snapshot.get("channel_config", {}).get("stage_bounds", (.4, .6))
        index = 0 if progress < bounds[0] else 1 if progress <= bounds[1] else 2
        return (STRESS_NAMES if self._scenario(snapshot) == "increasing_dynamics" else STAGE_NAMES)[index]

    def _draft_scenario_changed(self, *_):
        if self.runner is None:
            try:
                config = self.loaded_context.export_trajectory()["config"] if self.loaded_context else {
                    "progress_knots": self._values(self.knots_edit),
                    "radial_projection_values": self._values(self.radial_edit)}
                bounds = self.loaded_context.config.stage_bounds if self.loaded_context else self._values(self.bounds_edit)
                if len(bounds) == 2:
                    self._set_stage_bounds(bounds, config)
            except ValueError:
                pass
        self._display_options_changed()

    def _display_options_changed(self, *_):
        metric = self.metric_combo.currentData()
        label = metric.upper()
        stress = self._scenario() == "increasing_dynamics"
        title = ("真实比特错误率" if metric == "ber" else "真实符号错误率") + ("随动态增强变化" if stress else "随过境进程变化")
        self.ser_plot.setTitle(title)
        self.ser_plot.setLabel("left", label)
        self.snr_plot.setTitle(f"独立轨迹汇总 {label}–Eb/N0")
        self.snr_plot.setLabel("left", label)
        self.result_tabs.setTabText(0, f"{label} / 指标")
        self.result_tabs.setTabText(self.result_tabs.indexOf(self.snr_plot.parentWidget()), f"{label}–Eb/N0")
        self.zero_note.setText(f"零 {label} 仍为 0；图底三角仅标记零错误，不是非零测量或置信上界。汇总按完整独立轨迹累计原始计数；误差棒为可用的轨迹聚类区间。")
        self.snr_zero_note.setText(f"三角表示零错误，原始 {label} 仍为 0；图底位置仅用于显示，不是非零测量或置信上界。")
        self._selection_updating = True
        self.group_combo.clear()
        self.window_slider.setRange(0, 0)
        self._selection_updating = False
        self._selected_window = None
        self._render_signature = None
        if self.runner is not None:
            self._render_windows(self.snapshot())
        if self.last_result is not None:
            self._render_summary(self.last_result.get("summary", []))

    @staticmethod
    def _values(edit):
        values = tuple(float(value.strip()) for value in edit.text().split(",") if value.strip())
        if not values or not np.all(np.isfinite(values)):
            raise ValueError("参数列表必须为逗号分隔的有限数值")
        return values

    def _profile_defaults(self):
        try:
            count = len(self._values(self.knots_edit))
        except ValueError as exc:
            self.status_label.setText(f"进程节点有误：{exc}")
            return
        maximum = NTN_PROFILES[self.profile_combo.currentData()].maximum_doppler_hz
        self.spread_edit.setText(", ".join([str(maximum)] * count))

    def collect_configs(self):
        channel = self.loaded_context.config if self.loaded_context is not None else DynamicNTNConfig(
            profile=self.profile_combo.currentData(), carrier_frequency_hz=self.fc_spin.value()*1e9,
            sample_rate_hz=self.fs_spin.value()*1000, duration_s=self.duration_spin.value(),
            velocity_kmh=self.velocity_spin.value(), compensation_ratio=self.compensation_spin.value()/100,
            residual_cfo_hz=self.cfo_spin.value(), seed=self.seed_spin.value(),
            progress_knots=self._values(self.knots_edit), radial_projection_values=self._values(self.radial_edit),
            doppler_spread_hz_values=self._values(self.spread_edit), path_loss_db_values=self._values(self.loss_edit),
            stage_bounds=self._values(self.bounds_edit), large_scale_mode=self.mode_combo.currentData()).validated()
        waveform = DynamicWaveformConfig(
            fft_len=self.fft_combo.currentData(), n_slots=self.slots_spin.value(), cp_len=self.cp_spin.value(),
            mod_order=self.mod_combo.currentData(), seed=self.seed_spin.value(), csi_mode=self.csi_combo.currentData(), receiver_mode=self.receiver_combo.currentData(),
            fdidm_alpha=self.alpha_spin.value(), fdidm_beta=self.beta_spin.value(),
            fdidm_adaptive=self.adaptive_check.isChecked(), afdm_c1=self.c1_spin.value(), afdm_c2=self.c2_spin.value(),
            receiver_row_budget=self.row_budget_spin.value(), receiver_iterations=self.iterations_spin.value(),
            pilot_blocks=self.pilot_blocks_spin.value()).validated()
        experiment = DynamicExperimentConfig(waveforms=self.waveforms, ebn0_db_values=self._values(self.snr_edit),
            repetitions=self.repetitions_spin.value(), window_count=self.windows_spin.value(), scenario=self.scenario_combo.currentData()).validated()
        return channel, waveform, experiment

    def is_active(self):
        return bool(self.active_view())

    def is_running(self):
        return self.runner is not None and self.runner.is_alive()

    def snapshot(self):
        return self.runner.snapshot() if self.runner is not None else dict(self._snapshot)

    def _set_busy(self, busy):
        enabled = self.enabled_check.isChecked()
        for name, widget in self._fields.items():
            imported = self.loaded_context is not None and name in {
                "profile_combo", "fc_spin", "velocity_spin", "compensation_spin", "cfo_spin", "seed_spin",
                "mode_combo", "knots_edit", "radial_edit", "spread_edit", "loss_edit", "bounds_edit", "fs_spin", "duration_spin"}
            widget.setEnabled(not busy and enabled and not imported)
        self.apply_preset_button.setEnabled(not busy and enabled and self.loaded_context is None)
        self.preset_combo.setEnabled(not busy and self.loaded_context is None)
        self.start_button.setEnabled(not busy and enabled)
        self.stop_button.setEnabled(busy)
        self.reset_button.setEnabled(not busy)
        self.load_button.setEnabled(not busy)
        self.export_button.setEnabled(not busy and bool(self.last_result and self.last_result.get("windows")))

    def _on_enabled_changed(self, enabled):
        if not enabled and not self.stop():
            self.enabled_check.blockSignals(True)
            self.enabled_check.setChecked(True)
            self.enabled_check.blockSignals(False)
        self._set_busy(self.is_running())

    def start(self, _checked=False):
        if self.is_running() or not self.enabled_check.isChecked():
            return False
        previous = self.runner
        try:
            channel, waveform, experiment = self.collect_configs()
            runner = DynamicNTNRunner(context=self.loaded_context, channel_config=channel,
                waveform_config=waveform, experiment_config=experiment)
            if self.before_start is not None:
                self.before_start()
            self.runner = runner
            runner.start()
        except Exception as exc:
            if self.runner is not previous and not self.is_running():
                self.runner = previous
            self.status_label.setText(f"动态实验未启动：{exc}")
            self._set_busy(self.is_running())
            return False
        self.last_result = None
        self._render_signature = self._trace_id = None
        self._clear_plots()
        self._set_stage_bounds(channel.stage_bounds, runner.snapshot()["channel_config"])
        self._set_busy(True)
        self.status_label.setText("动态 NTN 计算中；横轴为物理过境进程。")
        self.timer.start()
        return True

    def stop(self, _checked=False, *, strict=False):
        if self.runner is not None:
            self.runner.stop()
            try:
                self.runner.wait(timeout=.05)
            except Exception as exc:
                self.status_label.setText(f"动态实验正在停止，任务退出前不能重启或离页：{exc}")
                self.timer.start()
                self._set_busy(True)
                if strict:
                    raise
                return False
            self.refresh()
        self.timer.stop()
        self._set_busy(False)
        return True

    def reset(self, _checked=False):
        if not self.stop():
            return False
        self.runner = self.loaded_context = self.last_result = None
        self._snapshot = {}
        self._trace_id = self._render_signature = None
        self._clear_plots()
        self.trajectory_label.setText("未导入轨迹；开始后按当前配置生成。")
        self.status_label.setText("已重置结果与导入轨迹，当前参数保留。")
        self._set_busy(False)
        return True

    def _clear_plots(self):
        for curve in (*self.ser_curves.values(), *self.trend_curves.values(), *self.stage_curves.values(), *self.zero_curves.values(), *self.snr_curves.values(),
                      *self.snr_zero_curves.values(), *self.doppler_curves.values(), self.loss_curve, *self.gain_curves):
            curve.clear()
        for interval in (*self.snr_intervals.values(), *self.progress_intervals.values()):
            interval.setData(x=np.array([]), y=np.array([]), top=np.array([]), bottom=np.array([]))
        self.channel_image.clear()
        self.metrics_table.setRowCount(0)
        self.phase_table.setRowCount(0)
        self._selected_window = None
        self._displayed_phase_rows = []
        self._selection_updating = True
        self.group_combo.clear()
        self.window_slider.setRange(0, 0)
        self.follow_check.setChecked(True)
        self._selection_updating = False
        self.pass_progress_bar.setValue(0)
        self.inspection_label.setText("尚无传输窗口；阶段为参数化模型示意。")
        for _, _, _, _, cursor in self._phase_layers:
            cursor.setValue(0)
        if hasattr(self, "alpha_curve"):
            self.alpha_curve.clear()
            self.beta_curve.clear()

    def refresh(self):
        if self.runner is None:
            return
        snapshot = self.runner.snapshot()
        self._snapshot = snapshot
        alive = self.runner.is_alive()
        pool_revision = tuple(dict.fromkeys((row["ebn0_db"], row["trajectory_count"])
                                            for row in snapshot.get("progress_summary", [])))
        signature = (len(snapshot["windows"]), snapshot["status"], snapshot.get("trajectory_id"), alive, pool_revision)
        if signature != self._render_signature:
            self._render_signature = signature
            if self.follow_check.isChecked() and snapshot.get("channel_trace") and snapshot.get("trajectory_id") != self._trace_id:
                self._render_channel(snapshot["channel_trace"])
                self._trace_id = snapshot["trajectory_id"]
            self._render_windows(snapshot)
            if snapshot.get("done") and not alive:
                self.last_result = self.runner.export_result()
                self._render_summary(self.last_result.get("summary", []))
        self._update_configuration_preview()
        status = snapshot["status"]
        stage = self._stage_name(snapshot.get("pass_progress", 0), snapshot) if snapshot.get("stage") else "等待首个完整窗口"
        state_text = {"ready": "待运行", "running": "运行中", "completed": "已完成", "cancelled": "已停止", "error": "失败"}.get(status, status)
        self.status_label.setText(f'仿真{state_text} · 运行终点 {snapshot.get("pass_progress", 0)*100:.1f}%（{stage}）· '
                                  f'已完成 {len(snapshot["windows"])} 个窗口'
                                  + (f' · {snapshot["error"]}' if snapshot.get("error") else ""))
        viewed = self._selected_window
        if viewed and viewed.get("scope") == "independent_trajectory_aggregate":
            self.trajectory_label.setText(f'run: {snapshot["run_id"]}\n汇总 {viewed["trajectory_count"]} 条完整独立轨迹')
        else:
            self.trajectory_label.setText(f'run: {snapshot["run_id"]}\n查看轨迹: {(viewed or snapshot)["trajectory_id"]}')
        if snapshot.get("done") and not alive:
            self.timer.stop()
            self._set_busy(False)

    def _render_windows(self, snapshot):
        aggregate = self.source_combo.currentData() == "aggregate"
        windows = snapshot.get("progress_summary", []) if aggregate else snapshot["windows"]
        if not windows:
            if aggregate:
                self._selected_window = None
                self._displayed_phase_rows = []
                self.metrics_table.setRowCount(0)
                self.phase_table.setRowCount(0)
                for curve in (*self.ser_curves.values(), *self.zero_curves.values()):
                    curve.clear()
                for interval in self.progress_intervals.values():
                    interval.setData(x=np.array([]), y=np.array([]), top=np.array([]), bottom=np.array([]))
                self.inspection_label.setText("汇总等待至少一条完整独立轨迹；未完成轨迹不混入比较曲线，可切换单条轨迹查看当前窗口。")
            return
        groups = list(dict.fromkeys((None if aggregate else w["repetition"], w["ebn0_db"]) for w in windows))
        self._selection_updating = True
        for repetition, snr in groups:
            if not any(self.group_combo.itemData(i) == (repetition, snr) for i in range(self.group_combo.count())):
                label = f"完整轨迹汇总 · Eb/N0 {snr:g} dB" if aggregate else f"轨迹 {repetition+1} · Eb/N0 {snr:g} dB"
                self.group_combo.addItem(label, (repetition, snr))
        if self.follow_check.isChecked():
            self.group_combo.setCurrentIndex(len(groups)-1)
        group = self.group_combo.currentData() or groups[-1]
        selected = [row for row in windows if (None if aggregate else row["repetition"], row["ebn0_db"]) == group]
        selected.sort(key=lambda row: row["window_index"])
        self.window_slider.setMaximum(len(selected)-1)
        if self.follow_check.isChecked():
            self.window_slider.setValue(len(selected)-1)
        latest = selected[min(self.window_slider.value(), len(selected)-1)]
        self._selected_window = latest
        if aggregate:
            self.trajectory_label.setText(f'run: {snapshot["run_id"]}\n汇总 {latest["trajectory_count"]} 条完整独立轨迹')
        else:
            self.trajectory_label.setText(f'run: {snapshot["run_id"]}\n查看轨迹: {latest["trajectory_id"]}')
        self._selection_updating = False
        progress = latest["progress_end"] if self.follow_check.isChecked() else (latest["progress_start"]+latest["progress_end"])/2
        if hasattr(self.runner, "channel_trace_for"):
            trace = self.runner.channel_trace_for(0 if aggregate else group[0])
            trace_id = trace.get("trajectory_id") if trace is not None else None
            if trace is not None and trace_id != self._trace_id:
                self._render_channel(trace)
                self._trace_id = trace_id
        stage = self._stage_name((latest["progress_start"] + latest["progress_end"])/2, snapshot)
        self.pass_progress_bar.setFormat("当前 %p%" if self.follow_check.isChecked() else "回看 %p%")
        self.pass_progress_bar.setValue(round(1000*progress))
        scope = (f"{latest['trajectory_count']} 条完整独立轨迹汇总；信道图为轨迹 1 示例" if aggregate else "单条轨迹；阶段统计按帧累计")
        self.inspection_label.setText(f"窗口 {latest['window_index']+1} · {latest['progress_start']*100:.1f}–{latest['progress_end']*100:.1f}% · 窗口中心阶段：{stage} · {scope}")
        for _, _, _, _, cursor in self._phase_layers:
            cursor.setValue(100*progress)
        phase_rows = snapshot.get("phase_summary", [])
        if aggregate:
            phase_rows = self._pooled_phases(phase_rows, group[1], latest["trajectory_ids"])
        else:
            phase_rows = [row for row in phase_rows if (row["repetition"], row["ebn0_db"]) == group]
        self._displayed_phase_rows = phase_rows
        self._render_phases(phase_rows)
        metric = self.metric_combo.currentData()
        stage_bounds = snapshot.get("channel_config", {}).get("stage_bounds", (.4, .6))
        stage_x = np.asarray([50*stage_bounds[0], 50*(stage_bounds[0] + stage_bounds[1]), 50*(1 + stage_bounds[1])])
        stage_map = {row.get("stage_index"): row for row in phase_rows}
        for name in self.waveforms:
            stage_y = []
            for stage_index in range(3):
                row = stage_map.get(stage_index)
                value = row["waveforms"][name].get(metric, np.nan) if row is not None else np.nan
                stage_y.append(value if value and value > 0 else np.nan)
            self.stage_curves[name].setData(stage_x, np.asarray(stage_y), connect="finite")
        shown = selected[::max(1, len(selected)//1500)]
        x = np.asarray([100*row["progress_end"] for row in shown])
        self.metrics_table.setRowCount(len(self.waveforms))
        for row_index, name in enumerate(self.waveforms):
            y = np.asarray([row["waveforms"][name][metric] for row in shown])
            positive = y[y > 0]
            floor = min(float(positive.min())/2, 1e-4) if positive.size else 1e-6
            if positive.size:
                self.ser_curves[name].setData(x, np.where(y > 0, y, np.nan), connect="finite")
                floor_trend = min(float(positive.min()) / 2, 1e-4)
                safe = np.where(y > 0, y, floor_trend)
                trend = np.asarray([np.median(safe[max(0, i-2):min(len(safe), i+3)]) for i in range(len(safe))])
                self.trend_curves[name].setData(x, trend)
            else:
                self.ser_curves[name].clear()
                self.trend_curves[name].clear()
            self.zero_curves[name].setData(x[y == 0], np.full(np.count_nonzero(y == 0), floor))
            interval_rows = [row for row in shown if row["waveforms"][name].get(f"{metric}_ci95") is not None and row["waveforms"][name][metric] > 0]
            interval = self.progress_intervals[name]
            if interval_rows:
                values = np.log10([row["waveforms"][name][metric] for row in interval_rows])
                lows = np.log10([max(row["waveforms"][name][f"{metric}_ci95"][0], 1e-12) for row in interval_rows])
                highs = np.log10([max(row["waveforms"][name][f"{metric}_ci95"][1], 1e-12) for row in interval_rows])
                interval.setData(x=np.asarray([100*row["progress_end"] for row in interval_rows]), y=values, bottom=values-lows, top=highs-values)
            else:
                interval.setData(x=np.array([]), y=np.array([]), top=np.array([]), bottom=np.array([]))
            values = latest["waveforms"][name]
            texts = [name, f'{values["ser"]:.4g}', f'{values["ber"]:.4g}', f'{values["evm_percent"]:.3g}',
                     f'{values["symbol_errors"]}/{values["total_symbols"]}', f'{values["bit_errors"]}/{values["total_bits"]}',
                     f'{values["tx_power"]:.4g}', f'{values["rx_power"]:.4g}']
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.metrics_table.setItem(row_index, column, item)
        if hasattr(self, "alpha_curve") and not aggregate:
            history = [value for row in selected for value in row["fdidm_parameters"]]
            if history:
                cfg = snapshot["channel_config"]
                p = [(value["frame_index"]+1)*self.runner.frame_samples/cfg["sample_rate_hz"]/cfg["duration_s"]*100 for value in history]
                self.alpha_curve.setData(p, [value["alpha"] for value in history])
                self.beta_curve.setData(p, [value["beta"] for value in history])

    def _inspect_group(self, *_):
        if self._selection_updating:
            return
        self.follow_check.setChecked(False)
        self.window_slider.setValue(0)
        self._render_windows(self.snapshot())

    def _inspect_window(self, *_):
        if self._selection_updating:
            return
        self.follow_check.setChecked(False)
        self._render_windows(self.snapshot())

    def _pooled_phases(self, rows, snr, trajectory_ids):
        selected = [row for row in rows if row["ebn0_db"] == snr and row["trajectory_id"] in trajectory_ids]
        pooled = {}
        for row in selected:
            stage = row["stage_index"]
            target = pooled.setdefault(stage, {"stage_index": stage, "ebn0_db": snr, "frames": 0, "trajectory_count": len(trajectory_ids), "waveforms": {name: {} for name in self.waveforms}})
            target["frames"] += row["frames"]
            for name in self.waveforms:
                for field in ("symbol_errors", "total_symbols", "bit_errors", "total_bits", "evm_error_energy", "reference_energy", "sample_count", "tx_energy", "rx_energy"):
                    target["waveforms"][name][field] = target["waveforms"][name].get(field, 0) + row["waveforms"][name][field]
        for target in pooled.values():
            for values in target["waveforms"].values():
                values["ser"] = values["symbol_errors"]/values["total_symbols"]
                values["ber"] = values["bit_errors"]/values["total_bits"]
                values["evm_percent"] = 100*np.sqrt(values["evm_error_energy"]/max(values["reference_energy"], 1e-300))
        return list(pooled.values())

    def _render_phases(self, rows):
        selected = {r["stage_index"]: r for r in rows}
        names = STRESS_NAMES if self._scenario() == "increasing_dynamics" else STAGE_NAMES
        self.phase_table.setRowCount(3*len(self.waveforms) if selected else 0)
        index = 0
        for stage_index in range(3) if selected else ():
            row = selected.get(stage_index)
            for name in self.waveforms:
                if row is None:
                    texts = (names[stage_index], name, "0", "—", "—", "—", "0/0")
                else:
                    values = row["waveforms"][name]
                    texts = (names[stage_index], name, str(row["frames"]),
                             f"{values['ser']:.5g}", f"{values['ber']:.5g}", f"{values['evm_percent']:.4g}",
                             f"{values['symbol_errors']}/{values['total_symbols']}")
                for column, text in enumerate(texts):
                    item = QTableWidgetItem(text)
                    if row is None:
                        item.setToolTip("此阶段尚无已发布的完整帧，不能计算错误率")
                    self.phase_table.setItem(index, column, item)
                index += 1

    def _apply_research_preset(self):
        if self.is_running() or self.loaded_context is not None:
            return
        if self.preset_combo.currentData() in {"stress", "stress_resolved"}:
            resolved = self.preset_combo.currentData() == "stress_resolved"
            m = 256 if resolved else 64
            t = 4 if resolved else 12
            cp = 16 if resolved else 8
            pilots = 3
            fs = m * 15000
            self.scenario_combo.setCurrentIndex(self.scenario_combo.findData("increasing_dynamics"))
            self.profile_combo.setCurrentText("NTN-TDLA100-200")
            self.fc_spin.setValue(2)
            self.fs_spin.setValue(fs / 1000)
            self.velocity_spin.setValue(27000)
            orbital = 2e9 * (27000 / 3.6) / 299792458
            self.compensation_spin.setValue(100 * (1 - 4000 / orbital))
            self.cfo_spin.setValue(0)
            self.seed_spin.setValue(42)
            self.mod_combo.setCurrentIndex(self.mod_combo.findData("QPSK"))
            self.snr_edit.setText("16" if resolved else "24")
            self.fft_combo.setCurrentIndex(self.fft_combo.findData(m))
            self.slots_spin.setValue(t)
            self.cp_spin.setValue(cp)
            self.pilot_blocks_spin.setValue(pilots)
            context = DynamicNTNRunContext.create(DynamicNTNConfig(profile="NTN-TDLA100-200", sample_rate_hz=fs, duration_s=1))
            resource = DynamicWaveformConfig(fft_len=m, n_slots=t, cp_len=cp, pilot_blocks=pilots)
            duration = 31 * 4 * frame_sample_count(resource, context) / fs
            self.duration_spin.setValue(np.ceil(duration * 1e12) / 1e12)
            self.windows_spin.setValue(31)
            self.repetitions_spin.setValue(8)
            self.spread_edit.setText("20, 400, 1200")
            self.knots_edit.setText("0, 0.5, 1")
            self.radial_edit.setText("0, 0.375, 1")
            self.loss_edit.setText("0, 0, 0")
            self.bounds_edit.setText("0.3333333333333333, 0.6666666666666666")
            self.mode_combo.setCurrentIndex(self.mode_combo.findData("normalized"))
            self.csi_combo.setCurrentIndex(self.csi_combo.findData("pilot_tracking"))
            if not resolved:
                self.pilot_blocks_spin.setValue(3)
            self.receiver_combo.setCurrentIndex(self.receiver_combo.findData("domain_budget"))
            self.row_budget_spin.setValue(9)
            self.iterations_spin.setValue(8)
            self.c1_spin.setValue(3 / (2*m))
            self.c2_spin.setValue(np.sqrt(2) / (2*m))
            self.metric_combo.setCurrentIndex(self.metric_combo.findData("ber"))
            self.source_combo.setCurrentIndex(self.source_combo.findData("aggregate"))
            self.status_label.setText(f"已载入低→中→高动态压力实验 M{m}；固定 NTN PDP 与共同预算。8 条独立轨迹、31 个窗口，时延分辨研究计算量较大；不预设波形排序。")
            self._draft_scenario_changed()
            self._update_configuration_preview()
            return
        self.scenario_combo.setCurrentIndex(self.scenario_combo.findData("pass"))
        high = self.preset_combo.currentData() != "baseline"
        self.profile_combo.setCurrentText("NTN-TDLC5-1200" if high else "NTN-TDLC5-200")
        self.fc_spin.setValue(2)
        self.velocity_spin.setValue(27000)
        self.compensation_spin.setValue(99.9)
        self.cfo_spin.setValue(0)
        self.seed_spin.setValue(42)
        self.mod_combo.setCurrentIndex(self.mod_combo.findData("QPSK"))
        self.fs_spin.setValue(192 if high else 960)
        self.fft_combo.setCurrentIndex(self.fft_combo.findData(64 if high else 16))
        self.slots_spin.setValue(7 if high else 4)
        self.cp_spin.setValue(8)
        self.pilot_blocks_spin.setValue(1)
        self.duration_spin.setValue(.08 if high else .02)
        self.windows_spin.setValue(12 if high else 101)
        self.repetitions_spin.setValue(1)
        self.spread_edit.setText("200, 1200, 200" if high else "200, 200, 200")
        self.knots_edit.setText("0, 0.5, 1")
        self.radial_edit.setText("1, 0, -1")
        self.loss_edit.setText("12, 0, 12")
        self.bounds_edit.setText("0.4, 0.6")
        self.mode_combo.setCurrentIndex(self.mode_combo.findData("normalized" if high else "physical"))
        self.csi_combo.setCurrentIndex(self.csi_combo.findData("ideal" if self.preset_combo.currentData() == "high_ideal" else "pilot"))
        self.receiver_combo.setCurrentIndex(0)
        self.c1_spin.setValue(.05/(64 if high else 16))
        self.c2_spin.setValue(.05/(64 if high else 16))
        self.metric_combo.setCurrentIndex(self.metric_combo.findData("ser"))
        self.source_combo.setCurrentIndex(self.source_combo.findData("individual"))
        self.status_label.setText("已载入参数化研究预设；需要重新运行生成结果。高动态不保证任何波形占优。")
        self._update_configuration_preview()

    def _update_configuration_preview(self, *_):
        snapshot = self.snapshot()
        frozen = bool(self.runner)
        cfg = snapshot.get("channel_config", {}) if frozen else (self.loaded_context.export_trajectory()["config"] if self.loaded_context else {})
        link = snapshot.get("waveform_config", {}) if frozen else {}
        profile = cfg.get("profile", self.profile_combo.currentData())
        fs = cfg.get("sample_rate_hz", self.fs_spin.value()*1000)
        m = link.get("fft_len", self.fft_combo.currentData())
        try:
            spread = max(cfg.get("doppler_spread_hz_values") or self._values(self.spread_edit))
            ratio = spread/(fs/m)
            radial = np.asarray(cfg.get("radial_projection_values") or self._values(self.radial_edit))
            fc = cfg.get("carrier_frequency_hz", self.fc_spin.value()*1e9)
            speed = cfg.get("velocity_kmh", self.velocity_spin.value())
            compensation = cfg.get("compensation_ratio", self.compensation_spin.value()/100)
            residual = cfg.get("residual_cfo_hz", self.cfo_spin.value())
            cfo_ratio = float(np.max(np.abs(fc*(speed/3.6)/299792458*(1-compensation)*radial + residual)))/(fs/m)
        except ValueError:
            ratio = float("nan")
            cfo_ratio = float("nan")
        receiver = link.get("receiver_mode", self.receiver_combo.currentData())
        csi = link.get("csi_mode", self.csi_combo.currentData())
        if receiver == "domain_budget":
            description = f"同预算波形域 LMMSE · 每行 K={link.get('receiver_row_budget', self.row_budget_spin.value())} · 共同迭代≤{link.get('receiver_iterations', self.iterations_spin.value())}"
        else:
            description = "共同完整 LMMSE（同检测预算参考）" if receiver == "full_mmse" else "OFDM 单抽头；OTFS/AFDM 稀疏2次迭代（不同检测预算）"
        pilots = link.get("pilot_blocks", self.pilot_blocks_spin.value())
        csi_note = {"ideal": "理想 CSI 结构参考", "pilot": "共同训练静态 CSI", "pilot_tracking": f"共同 {pilots} 导频 BEM 跟踪；整帧缓冲后解码"}[csi]
        stress = self._scenario(snapshot) == "increasing_dynamics"
        scenario_note = "受控动态压力演进，非轨道过境；" if stress else ""
        self.configuration_label.setText(f"{'本次冻结配置' if frozen else '待运行配置'}：{profile} · Fs={fs/1000:g} kHz · M={m} · 最大 fd/Δf={ratio:.3g}，|CFO|/Δf={cfo_ratio:.3g} · {description} · {csi_note}。{scenario_note}曲线依据真实错误计数，不预设三者排序。")

    def _render_channel(self, trace):
        x = np.asarray(trace["pass_progress"])*100
        times = np.asarray(trace["times_s"])
        for name, curve in self.doppler_curves.items():
            curve.setData(x, trace[name])
        self.loss_curve.setData(x, trace["path_loss_db"])
        encoded = trace["path_gains"]
        gains = np.asarray(encoded["real"]) + 1j*np.asarray(encoded["imag"])
        self.gain_plot.clear()
        self.gain_curves = []
        total = self.gain_plot.plot(times, 10*np.log10(np.maximum(trace["equivalent_channel_power"], 1e-30)),
                                   pen=pg.mkPen((0, 0, 0), width=2), name="等效信道总功率")
        self.gain_curves.append(total)
        for index in range(gains.shape[1]):
            self.gain_curves.append(self.gain_plot.plot(times, 20*np.log10(np.maximum(np.abs(gains[:, index]), 1e-15)),
                pen=pg.mkPen(pg.intColor(index, hues=max(3, gains.shape[1]))), name=f"路径 {index+1} 幅度"))
        delays = np.asarray(trace["delays_s"])*1e9
        upper = max(float(delays.max()), 1.0)
        bins = np.linspace(0, upper, 64)
        impulse = np.zeros((len(bins), len(x)), dtype=complex)
        for index, delay in enumerate(delays):
            impulse[np.argmin(np.abs(bins-delay))] += gains[:, index]
        self.channel_image.setImage(10*np.log10(np.maximum(np.abs(impulse)**2, 1e-12)), autoLevels=True)
        self.channel_image.setRect(QRectF(float(times[0]), 0, float(times[-1]-times[0]), upper))

    def _render_summary(self, summary):
        metric = self.metric_combo.currentData()
        positive = [row[metric] for row in summary if row.get(metric, 0) > 0]
        zero_level = min(min(positive) / 2, 1e-4) if positive else 1e-6
        for name in self.waveforms:
            rows = sorted((row for row in summary if row["waveform"] == name and metric in row), key=lambda row: row["ebn0_db"])
            if any(row[metric] > 0 for row in rows):
                self.snr_curves[name].setData([row["ebn0_db"] for row in rows],
                    [row[metric] if row[metric] > 0 else np.nan for row in rows], connect="finite")
            else:
                self.snr_curves[name].clear()
            zeros = [row for row in rows if row[metric] == 0]
            self.snr_zero_curves[name].setData(
                [row["ebn0_db"] for row in zeros], np.full(len(zeros), zero_level))
            interval_key = "ber_ci95" if metric == "ber" else "ci95"
            interval_rows = [row for row in rows if row.get(interval_key) is not None and row[metric] > 0]
            if interval_rows:
                middle = np.log10([row[metric] for row in interval_rows])
                lows = np.log10([max(row[interval_key][0], 1e-12) for row in interval_rows])
                highs = np.log10([max(row[interval_key][1], 1e-12) for row in interval_rows])
                self.snr_intervals[name].setData(x=np.asarray([row["ebn0_db"] for row in interval_rows]),
                    y=middle, bottom=middle-lows, top=highs-middle)
            else:
                self.snr_intervals[name].setData(x=np.array([]), y=np.array([]),
                                               top=np.array([]), bottom=np.array([]))

    def load_trajectory(self, path=None):
        if self.is_running():
            return False
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "加载完整动态 NTN 轨迹", "", "实验与轨迹 (*.json *.csv)")
        if not path:
            return False
        try:
            context = load_dynamic_trajectory(path)
        except Exception as exc:
            self.status_label.setText(f"轨迹未加载：{exc}")
            return False
        self.timer.stop()
        self.runner = self.last_result = None
        self._snapshot = {}
        self._trace_id = self._render_signature = None
        self._clear_plots()
        self.loaded_context = context
        self.scenario_combo.setCurrentIndex(self.scenario_combo.findData("pass"))
        cfg = context.config
        self._set_stage_bounds(cfg.stage_bounds, context.export_trajectory()["config"])
        self.profile_combo.setCurrentIndex(self.profile_combo.findData(cfg.profile))
        for widget, value in ((self.fc_spin, cfg.carrier_frequency_hz/1e9), (self.velocity_spin, cfg.velocity_kmh),
                              (self.compensation_spin, cfg.compensation_ratio*100), (self.cfo_spin, cfg.residual_cfo_hz),
                              (self.seed_spin, cfg.seed), (self.fs_spin, cfg.sample_rate_hz/1000),
                              (self.duration_spin, cfg.duration_s)):
            if isinstance(widget, QDoubleSpinBox):
                widget.setRange(min(widget.minimum(), value), max(widget.maximum(), value))
            widget.setValue(value)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(cfg.large_scale_mode))
        for widget, values in ((self.knots_edit, cfg.progress_knots), (self.radial_edit, cfg.radial_projection_values),
                               (self.spread_edit, cfg.doppler_spread_hz_values), (self.loss_edit, cfg.path_loss_db_values),
                               (self.bounds_edit, cfg.stage_bounds)):
            widget.setText(", ".join(str(value) for value in values))
        self.trajectory_label.setText(f'已导入 {context.trajectory_id}\nFs={cfg.sample_rate_hz/1000:g} kHz，T={cfg.duration_s:g} s')
        self.status_label.setText("完整轨迹已加载：信道配置只读，使用文件中的精确采样率和时长；不会重采样或生成另一条轨迹。重置后可重新配置。")
        self._set_busy(False)
        return True

    def export_results(self, path=None):
        if self.is_running() or not self.last_result or not self.last_result.get("windows"):
            return False
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "导出动态 NTN 实验", "dynamic_ntn_experiment.json", "JSON (*.json);;CSV (*.csv)")
        if not path:
            return False
        try:
            save_dynamic_result(path, self.last_result)
        except Exception as exc:
            self.status_label.setText(f"导出失败：{exc}")
            return False
        self.status_label.setText(f"动态实验已导出：{path}")
        return True

    def ai_context(self):
        snapshot = self.snapshot()
        selected = self._selected_window or {}
        aggregate = self.source_combo.currentData() == "aggregate"
        displayed_rows = snapshot.get("progress_summary", []) if aggregate else snapshot.get("windows", [])
        progress = (selected.get("progress_end", snapshot.get("pass_progress", 0)) if self.follow_check.isChecked()
                    else (selected.get("progress_start", 0) + selected.get("progress_end", 0))/2)
        return {"active": self.is_active(), "running": self.is_running(),
                "has_results": bool(displayed_rows), "status": snapshot.get("status", "ready"),
                "error": snapshot.get("error", ""), "run_id": snapshot.get("run_id"),
                "trajectory_id": None if aggregate else selected.get("trajectory_id", snapshot.get("trajectory_id")),
                "trajectory_ids": selected.get("trajectory_ids", []), "trajectory_count": selected.get("trajectory_count", 1 if selected else 0),
                "pass_progress": progress, "runtime_progress": snapshot.get("pass_progress", 0),
                "stage": self._stage_name(progress, snapshot), "ebn0_db": selected.get("ebn0_db", snapshot.get("ebn0_db")),
                "selected_window": self._selected_window, "phase_summary": self._displayed_phase_rows,
                "metric": self.metric_combo.currentData(), "curve_source": self.source_combo.currentData(),
                "scenario": self._scenario(snapshot),
                "channel_trace_scope": "representative_trajectory" if self.source_combo.currentData() == "aggregate" else "selected_trajectory",
                "inspection": {key: self._selected_window.get(key) for key in
                    ("repetition", "ebn0_db", "window_index", "trajectory_id", "progress_start", "progress_end")}
                    if self._selected_window else None,
                "repetition": None if aggregate else selected.get("repetition", snapshot.get("repetition")),
                "latest_window": (displayed_rows or [None])[-1],
                "config": {name: snapshot.get(name) for name in ("channel_config", "waveform_config", "experiment_config")}}

    def closeEvent(self, event):
        if not self.stop():
            event.ignore()
            return
        event.accept()
