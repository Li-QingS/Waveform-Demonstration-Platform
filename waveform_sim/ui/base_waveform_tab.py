from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                             QGroupBox, QPushButton, QLabel,
                             QDoubleSpinBox, QComboBox, QFormLayout, QTableWidget, QTableWidgetItem, QSplitter,
                             QDialog, QDialogButtonBox, QHeaderView, QStyle, QStyleOptionButton, QStylePainter,
                             QGridLayout, QSizePolicy,
                             QPlainTextEdit, QScrollArea, QSpinBox, QLineEdit, QCheckBox)
from PyQt5.QtCore import QEvent, QSize, Qt, QTimer
from PyQt5.QtGui import QPalette, QTextCursor
from dataclasses import asdict, is_dataclass
import pyqtgraph as pg
import numpy as np


class ScrollableStatusText(QPlainTextEdit):
    """Read-only scrollable text box with QLabel-like setText/text helpers.

    之前演示说明使用自动换行 QLabel，长文本会把底部信息区撑高，
    从而挤压 2×2 仿真图。这里改成固定高度的滚动文本框，
    兼容现有代码中的 setText()/text()/setWordWrap() 调用。
    """

    def __init__(self, text="", parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlainText(str(text))
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameStyle(QPlainTextEdit.StyledPanel)
        self.setMaximumBlockCount(1000)
        self.setStyleSheet(
            "QPlainTextEdit { background: #ffffff; border: 1px solid #cfcfcf; "
            "padding: 4px; font-family: 'Microsoft YaHei', 'SimSun', monospace; "
            "font-size: 9pt; }"
        )

    def setText(self, text):
        self.setPlainText(str(text))
        self.moveCursor(QTextCursor.Start)

    def text(self):
        return self.toPlainText()

    def setWordWrap(self, enabled):
        self.setLineWrapMode(QPlainTextEdit.WidgetWidth if enabled else QPlainTextEdit.NoWrap)

    def setAlignment(self, alignment):
        # QPlainTextEdit 不需要像 QLabel 一样设置整体对齐，这里保留兼容接口。
        return None


class ElidedValueLabel(QLabel):
    """A compact summary value with the complete text available on hover."""

    def __init__(self, text="--", parent=None):
        self._full_text = str(text)
        super().__init__(self._full_text, parent)
        self.setMinimumWidth(30)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setToolTip(self._full_text)

    def text(self):
        # Callers and exported snapshots still receive the unabridged value.
        return self._full_text

    def setText(self, text):
        self._full_text = str(text)
        self.setToolTip(self._full_text)
        self._update_elision()

    def _update_elision(self):
        super().setText(self.fontMetrics().elidedText(
            self._full_text, Qt.ElideRight, max(1, self.contentsRect().width())
        ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_elision()


class InfoDetailButton(QPushButton):
    """A two-line detail entry whose height follows text, not window height."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = ""
        self._summary = ""
        self.setObjectName("infoDetailButton")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(hint.width(), 2 * self.fontMetrics().lineSpacing() + 18)

    def minimumSizeHint(self):
        return QSize(0, self.sizeHint().height())

    def setDetails(self, title, summary):
        self._title = str(title)
        self._summary = str(summary)
        self._update_text()

    def _update_text(self):
        width = max(0, self.contentsRect().width() - 30)
        summary = self.fontMetrics().elidedText(self._summary, Qt.ElideRight, width)
        super().setText(f"{self._title}\n{summary}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_text()

    def paintEvent(self, event):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        painter = QStylePainter(self)
        painter.drawControl(QStyle.CE_PushButton, option)
        painter.drawItemText(
            self.contentsRect().adjusted(15, 8, -15, -8),
            Qt.AlignLeft | Qt.AlignVCenter, self.palette(), self.isEnabled(),
            self.text(), QPalette.ButtonText,
        )

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange) and hasattr(self, "_title"):
            self._update_text()
            self.updateGeometry()


class BaseWaveformTab(QWidget):
    # 右侧图形不再固定死尺寸；下面的数值作为最小尺寸，窗口放大时自动扩展。
    SMALL_PLOT_WIDTH = 270
    SMALL_PLOT_HEIGHT = 175
    WIDE_PLOT_WIDTH = 760
    WIDE_PLOT_HEIGHT = 230
    INFO_PANEL_WIDTH = 760

    def __init__(self, waveform_name="Unknown"):
        super().__init__()
        self.waveform_name = waveform_name
        self._tasks_suspended = False
        self.metric_value_labels = {}
        self.config_value_labels = {}
        # 保存信息面板左侧名称 QLabel，子类可重命名，避免 FDIDM 页面出现
        # “同步度量/CFO估计/FFT/CP”等与实际含义不一致的文字。
        self.info_name_labels = {}
        self.status_text_label = None
        self._auto_ber_snr_active = False
        self._ber_snr_sweep_thread = None
        self._init_ui()
        self._init_plot_style()

    def _init_ui(self):
        """初始化通用布局：左侧控制栏，右侧绘图区。"""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # 使用分割器，允许用户调整左右宽度；右侧区域随窗口放大优先扩展。
        splitter = QSplitter(Qt.Horizontal)
        self.main_splitter = splitter
        splitter.setChildrenCollapsible(False)
        main_layout.addWidget(splitter)

        self.controls_panel = self._create_controls_panel()
        splitter.addWidget(self.controls_panel)

        self.plot_panel = self._create_plot_panel()
        splitter.addWidget(self.plot_panel)

        splitter.setSizes([330, 1030])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _create_controls_panel(self) -> QWidget:
        """创建左侧控制面板。

        控制项较多时使用滚动区域，避免窗口高度较小时控件互相挤压；
        窗口放大后右侧绘图区会优先自适应扩展。
        """
        rail = QWidget()
        rail.setMinimumWidth(300)
        rail.setMaximumWidth(390)
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(0, 0, 0, 0)
        rail_layout.setSpacing(8)
        self.controls_rail_layout = rail_layout

        scroll = QScrollArea()
        self.controls_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)
        self.controls_content_layout = layout

        param_group = QGroupBox("基本参数")
        self.param_group = param_group
        self.param_layout = QVBoxLayout()
        self.param_layout.setContentsMargins(8, 8, 8, 8)
        self.param_layout.setSpacing(6)

        self.snr_layout = QHBoxLayout()
        self.snr_label = QLabel("Eb/N0:")
        self.snr_spin = QDoubleSpinBox()
        self.snr_spin.setRange(-20, 50)
        self.snr_spin.setValue(10)
        self.snr_spin.setSuffix(" dB")
        self.snr_layout.addWidget(self.snr_label)
        self.snr_layout.addWidget(self.snr_spin, stretch=1)
        self.param_layout.addLayout(self.snr_layout)

        # 兼容其他波形页面的通用控件；FDIDM 页面会隐藏这两行。
        self.cfo_layout = QHBoxLayout()
        self.cfo_label = QLabel("统一频偏 (CFO):")
        self.cfo_spin = QDoubleSpinBox()
        self.cfo_spin.setRange(-1000000, 1000000)
        self.cfo_spin.setValue(0)
        self.cfo_spin.setSuffix(" Hz")
        self.cfo_layout.addWidget(self.cfo_label)
        self.cfo_layout.addWidget(self.cfo_spin, stretch=1)
        self.param_layout.addLayout(self.cfo_layout)

        self.doppler_layout = QHBoxLayout()
        self.doppler_label = QLabel("多普勒扩展:")
        self.doppler_spin = QDoubleSpinBox()
        self.doppler_spin.setRange(0, 1000000)
        self.doppler_spin.setValue(20)
        self.doppler_spin.setSuffix(" Hz")
        self.doppler_layout.addWidget(self.doppler_label)
        self.doppler_layout.addWidget(self.doppler_spin, stretch=1)
        self.param_layout.addLayout(self.doppler_layout)

        param_group.setLayout(self.param_layout)
        layout.addWidget(param_group)

        btn_group = QGroupBox("运行控制")
        self.run_controls_group = btn_group
        btn_layout = QVBoxLayout()
        btn_layout.setContentsMargins(8, 8, 8, 8)
        btn_layout.setSpacing(6)

        self.btn_start = QPushButton("开始仿真")
        self.btn_start.setIcon(self.style().standardIcon(QStyle.SP_MediaPlay))
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setIcon(self.style().standardIcon(QStyle.SP_MediaStop))
        self.btn_stop.setEnabled(False)
        self.btn_auto_ber_snr = QPushButton("BER-Eb/N0 扫描")
        self.btn_stop_ber_snr = QPushButton("停止扫描")
        self.btn_stop_ber_snr.setEnabled(False)

        for btn in (self.btn_start, self.btn_stop, self.btn_auto_ber_snr, self.btn_stop_ber_snr):
            btn.setMinimumHeight(28)
        run_row = QHBoxLayout()
        run_row.addWidget(self.btn_start)
        run_row.addWidget(self.btn_stop)
        scan_row = QHBoxLayout()
        scan_row.addWidget(self.btn_auto_ber_snr)
        scan_row.addWidget(self.btn_stop_ber_snr)
        btn_layout.addLayout(run_row)
        btn_layout.addLayout(scan_row)

        for button, handler_name in (
            (self.btn_auto_ber_snr, "_start_auto_ber_snr_sweep"),
            (self.btn_stop_ber_snr, "_stop_auto_ber_snr_sweep"),
        ):
            handler = getattr(self, handler_name, None)
            if handler is None:
                button.setEnabled(False)
            else:
                button.clicked.connect(handler)
        btn_group.setLayout(btn_layout)
        layout.addStretch(1)

        scroll.setWidget(panel)
        rail_layout.addWidget(btn_group)
        rail_layout.addWidget(scroll, 1)
        return rail

    def _apply_small_plot_size(self, plot_widget: pg.PlotWidget, width: int, height: int):
        """设置绘图控件的最小尺寸；窗口放大时自动扩展。"""
        plot_widget.setMinimumSize(width, height)
        plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def _create_plot_panel(self) -> QWidget:
        """创建通用绘图区域"""
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(panel)
        layout.setAlignment(Qt.AlignTop)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # 四个同尺寸绘图区：频谱、星座、BER-时间、BER-Eb/N0
        plot_grid = QGridLayout()
        plot_grid.setHorizontalSpacing(10)
        plot_grid.setVerticalSpacing(10)
        plot_grid.setColumnStretch(0, 1)
        plot_grid.setColumnStretch(1, 1)
        plot_grid.setRowStretch(0, 1)
        plot_grid.setRowStretch(1, 1)

        # 频谱图
        self.spectrum_plot = pg.PlotWidget(title="频谱图 (Spectrum)")
        self._apply_small_plot_size(
            self.spectrum_plot,
            self.SMALL_PLOT_WIDTH,
            self.SMALL_PLOT_HEIGHT,
        )
        self.spectrum_plot.setLabel('left', '幅度', units='dB')
        self.spectrum_plot.setLabel('bottom', '频率', units='Hz')
        self.spectrum_plot.showGrid(x=True, y=True)
        plot_grid.addWidget(self.spectrum_plot, 0, 0)

        # 星座图
        self.constellation_plot = pg.PlotWidget(title="星座图 (Constellation)")
        self._apply_small_plot_size(
            self.constellation_plot,
            self.SMALL_PLOT_WIDTH,
            self.SMALL_PLOT_HEIGHT,
        )
        self.constellation_plot.setLabel('left', 'Q')
        self.constellation_plot.setLabel('bottom', 'I')
        self.constellation_plot.showGrid(x=True, y=True)
        self.constellation_plot.setAspectLocked(True)
        plot_grid.addWidget(self.constellation_plot, 0, 1)

        # BER 随时间变化曲线，尺寸与星座图保持一致
        self.ber_plot = pg.PlotWidget(title="误码率性能 (Estimated BER vs Time)")
        self._apply_small_plot_size(
            self.ber_plot,
            self.SMALL_PLOT_WIDTH,
            self.SMALL_PLOT_HEIGHT,
        )
        self.ber_plot.setLabel('left', 'Estimated BER')
        self.ber_plot.setLabel('bottom', '时间', units='s')
        self.ber_plot.setLogMode(y=True)
        self.ber_plot.showGrid(x=True, y=True)
        plot_grid.addWidget(self.ber_plot, 1, 0)

        # 新增：BER 随 Eb/N0 变化曲线
        self.ber_snr_plot = pg.PlotWidget(title="BER-Eb/N0 曲线 (BER vs Eb/N0)")
        self._apply_small_plot_size(
            self.ber_snr_plot,
            self.SMALL_PLOT_WIDTH,
            self.SMALL_PLOT_HEIGHT,
        )
        self.ber_snr_plot.setLabel('left', 'Estimated BER')
        self.ber_snr_plot.setLabel('bottom', 'Eb/N0', units='dB')
        self.ber_snr_plot.setLogMode(y=True)
        self.ber_snr_plot.showGrid(x=True, y=True)
        plot_grid.addWidget(self.ber_snr_plot, 1, 1)

        layout.addLayout(plot_grid, stretch=4)

        # 下方：实时信息面板，用来替代原来的大块空白区域
        self.info_panel = self._create_info_panel()
        layout.addWidget(self.info_panel, stretch=0)

        # 初始化图形项
        self.spectrum_curve = self.spectrum_plot.plot(pen='c')  # 青色
        self.constellation_scatter = pg.ScatterPlotItem(size=5, pen=pg.mkPen(None), brush=pg.mkBrush('g'))
        self.constellation_plot.addItem(self.constellation_scatter)
        self.ber_curve = self.ber_plot.plot(pen='r', symbol='o', symbolBrush='r', symbolSize=5)
        self.ber_snr_curve = self.ber_snr_plot.plot(pen='m', symbol='o', symbolBrush='m', symbolSize=5)

        return panel

    def _create_info_panel(self) -> QWidget:
        """Create two compact entries for detailed status tables.

        The value labels and status text remain as the data contract used by
        existing waveform pages and the AI context. Dense text is no longer
        permanently exposed below the plots.
        """
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        metric_group = QGroupBox("实时链路指标")
        metric_layout = QGridLayout(metric_group)
        metric_layout.setContentsMargins(6, 4, 6, 4)
        metric_layout.setHorizontalSpacing(6)
        metric_layout.setVerticalSpacing(1)
        self.metric_value_labels = self._add_value_rows(
            metric_layout,
            ["运行状态", "Eb/N0", "BER", "FER", "同步度量", "CFO估计"],
        )

        config_group = QGroupBox("帧/资源配置")
        config_layout = QGridLayout(config_group)
        config_layout.setContentsMargins(6, 4, 6, 4)
        config_layout.setHorizontalSpacing(6)
        config_layout.setVerticalSpacing(1)
        self.config_value_labels = self._add_value_rows(
            config_layout,
            ["波形", "FFT/CP", "调制", "采样率", "数据符号", "星座观察"],
        )
        # These groups are hidden data containers. Keeping them parented to the
        # page preserves the QLabel objects used by update_info_panel() and the
        # detail dialogs without taking space below the plots.
        for hidden_group in (metric_group, config_group):
            hidden_group.setParent(panel)
            hidden_group.hide()

        # Preserve the status text API for existing tests and AI context, but
        # keep the verbose text out of the permanent plot footer.
        self.status_text_label = ScrollableStatusText(
            "点击开始仿真后，这里会显示当前链路状态、同步结果和关键参数。"
        )
        self.status_text_label.setParent(panel)
        self.status_text_label.hide()

        self.metric_detail_button = InfoDetailButton(panel)
        self.metric_detail_button.setToolTip("打开实时链路状态详情表")
        self.metric_detail_button.clicked.connect(lambda: self._show_info_detail("metrics"))

        self.config_detail_button = InfoDetailButton(panel)
        # The global assistant sits at this corner. Keep the two lines readable
        # beneath it without changing the assistant's existing position.
        assistant_space = round(60 * self.logicalDpiX() / 96.0) + 20
        self.config_detail_button.setContentsMargins(0, 0, assistant_space, 0)
        self.config_detail_button.setToolTip("打开帧 / 资源配置详情表")
        self.config_detail_button.clicked.connect(lambda: self._show_info_detail("config"))

        # Plain native buttons are intentional: the two entries are commands,
        # not decorative cards or dashboard tiles.
        row.addWidget(self.metric_detail_button, stretch=1)
        row.addWidget(self.config_detail_button, stretch=1)

        self.update_info_panel(
            metrics={"运行状态": "未启动"},
            config={"波形": self.waveform_name},
        )
        return panel

    def _detail_rows(self, kind):
        labels = self.metric_value_labels if kind == "metrics" else self.config_value_labels
        names = self.info_name_labels
        metric_notes = {
            "运行状态": "状态", "Eb/N0": "dB", "BER": "Hz", "FER": "ns",
            "同步度量": "Hz / 相干时间", "CFO估计": "噪声与信道状态",
        }
        config_notes = {
            "波形": "波形名称", "FFT/CP": "帧结构", "调制": "调制方式",
            "采样率": "MHz", "数据符号": "符号数", "星座观察": "索引与速度",
        }
        rows = []
        notes = metric_notes if kind == "metrics" else config_notes
        for key, value_label in labels.items():
            name = names.get(key)
            title = name.text().rstrip(":") if name is not None else str(key)
            rows.append((title, value_label.text(), notes.get(key, "—")))
        return rows

    def _show_info_detail(self, kind):
        title = "实时链路状态" if kind == "metrics" else "帧 / 资源配置"
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        dialog.setModal(True)
        dialog.resize(720, 430)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        heading = QLabel(title)
        heading.setObjectName("infoDetailTitle")
        layout.addWidget(heading)

        table = QTableWidget(len(self._detail_rows(kind)), 3, dialog)
        table.setHorizontalHeaderLabels(["项目", "数值", "说明"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setSelectionMode(QTableWidget.NoSelection)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        for row, (name, value, note) in enumerate(self._detail_rows(kind)):
            table.setItem(row, 0, QTableWidgetItem(name))
            table.setItem(row, 1, QTableWidgetItem(value))
            table.setItem(row, 2, QTableWidgetItem(note or "—"))
        layout.addWidget(table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
        buttons.rejected.connect(dialog.reject)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        layout.addWidget(buttons)
        dialog.exec_()

    def _add_value_rows(self, grid_layout: QGridLayout, names):
        """向 QGridLayout 添加“名称: 数值”形式的多行 QLabel。

        value_labels 仍以原始字段名作为 key，保证子类已有 update_info_panel
        调用不需要改动；info_name_labels 额外保存左侧名称 QLabel，方便
        FDIDM 等页面把通用字段重命名成更准确的展示文字。
        """
        value_labels = {}
        for row, name in enumerate(names):
            name_label = QLabel(f"{name}:")
            name_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            value_label = ElidedValueLabel("--")
            value_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            value_label.setWordWrap(False)
            # Runtime descriptions may be hundreds of characters long.  They
            # must not enlarge the entire window; the full value is available
            # on hover and in the detail panel.
            value_label.setMinimumWidth(30)
            value_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            grid_layout.addWidget(name_label, row, 0)
            grid_layout.addWidget(value_label, row, 1)
            value_labels[name] = value_label
            self.info_name_labels[name] = name_label
        grid_layout.setColumnStretch(0, 0)
        grid_layout.setColumnStretch(1, 1)
        return value_labels

    def rename_info_rows(self, mapping):
        """重命名信息面板左侧字段名。

        mapping 的 key 仍使用创建时的原始字段名，value 是新的显示名。
        例如：{"同步度量": "SER指标"}。
        """
        for old_name, new_name in (mapping or {}).items():
            label = self.info_name_labels.get(old_name)
            if label is not None:
                label.setText(f"{new_name}:")

    def update_info_panel(self, metrics=None, config=None, status_text=None):
        """更新底部信息面板。子类可在刷新图形时调用。"""
        if metrics:
            for key, value in metrics.items():
                label = self.metric_value_labels.get(key)
                if label is not None:
                    label.setText(str(value))
                    label.setToolTip(str(value))

        if config:
            for key, value in config.items():
                label = self.config_value_labels.get(key)
                if label is not None:
                    label.setText(str(value))
                    label.setToolTip(str(value))

        if status_text is not None and self.status_text_label is not None:
            self.status_text_label.setText(str(status_text))
        if hasattr(self, "metric_detail_button"):
            metrics = self._detail_rows("metrics")
            config = self._detail_rows("config")
            def compact(rows, limit=38):
                parts = []
                for name, value, _ in rows:
                    value = str(value).replace("\n", " ")
                    if len(value) > limit:
                        value = value[:max(1, limit - 1)] + "…"
                    parts.append(f"{name}：{value}")
                return " · ".join(parts)
            metric_summary = compact(metrics[:2])
            config_summary = compact(config[:3])
            self.metric_detail_button.setDetails("实时链路状态", metric_summary)
            self.config_detail_button.setDetails("帧 / 资源配置", config_summary)
            self.metric_detail_button.setToolTip(
                "打开实时链路状态详情表\n" + "\n".join(f"{n}：{v}" for n, v, _ in metrics)
            )
            self.config_detail_button.setToolTip(
                "打开帧 / 资源配置详情表\n" + "\n".join(f"{n}：{v}" for n, v, _ in config)
            )
        if hasattr(self, 'workflow_summary_label'):
            self._refresh_workflow_summary()

    def _init_plot_style(self):
        """预留样式接口"""
        pass

    def suspend_tasks(self):
        """Quiesce the shared view after page-owned numerical jobs are stopped."""
        self._stop_dynamic_ntn(strict=True)
        backend = getattr(self, "tb", None)
        if backend is not None:
            backend.stop()
            backend.wait(timeout=1.5)
            self.tb = None
        self._tasks_suspended = True
        for timer in self.findChildren(QTimer):
            timer.stop()
        if hasattr(self, "_set_ui_enabled"):
            self._set_ui_enabled(True)
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.update_info_panel(metrics={"运行状态": "已停止"})

    def resume_tasks(self):
        """Make a page ready for explicit restart; never restart simulation."""
        if self._dynamic_ntn_view_active():
            self._tasks_suspended = True
            return
        self._tasks_suspended = False
        if hasattr(self, '_set_ui_enabled'):
            self._set_ui_enabled(self.tb is None)

    def closeEvent(self, event):
        try:
            self.suspend_tasks()
        except Exception:
            event.ignore()
            return
        super().closeEvent(event)

    def update_plots(self, spectrum_data=None, constellation_data=None, ber_data=None, ber_snr_data=None):
        """更新绘图接口"""
        if spectrum_data is not None:
            self.spectrum_curve.setData(spectrum_data[0], spectrum_data[1])

        if constellation_data is not None:
            self.constellation_scatter.setData(
                x=np.real(constellation_data),
                y=np.imag(constellation_data)
            )

        if ber_data is not None:
            self.ber_curve.setData(ber_data[0], ber_data[1])

        if ber_snr_data is not None and hasattr(self, "ber_snr_curve"):
            self.ber_snr_curve.setData(ber_snr_data[0], ber_snr_data[1])

    @staticmethod
    def _combo(items):
        box = QComboBox()
        for text, data in items:
            box.addItem(text, data)
        return box

    @staticmethod
    def _number(lo, hi, value, decimals=2, suffix=''):
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(decimals)
        spin.setValue(value)
        spin.setSuffix(suffix)
        return spin

    def _page(self, title):
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(8, 8, 8, 8)
        form.setVerticalSpacing(7)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        self.parameter_tabs.addTab(scroll, title)
        return form

    def _style_plot(self, plot):
        plot.setBackground((250, 250, 250))
        plot.showGrid(x=True, y=True, alpha=.35)
        for name in ('left', 'bottom'):
            plot.getAxis(name).setPen(pg.mkPen(60, 60, 60))
            plot.getAxis(name).setTextPen(pg.mkPen(60, 60, 60))
        plot.getViewBox().setBorder(pg.mkPen(225, 225, 225))
        plot.setMinimumSize(230, 165)

    @staticmethod
    def _upper_limit(errors, bits):
        if bits <= 0:
            return float('nan')
        z = 1.95996398454; p = errors / bits
        return (p + z*z/(2*bits) + z*np.sqrt(p*(1-p)/bits+z*z/(4*bits*bits))) / (1+z*z/bits)

    def _on_stop_clicked(self):
        if self._dynamic_ntn_busy():
            return self._stop_dynamic_ntn()
        return self._stop_live()

    def _install_dynamic_ntn(self):
        """Attach the same complete experiment panel to each software page."""
        from .dynamic_ntn_widgets import DynamicNTNExperimentPanel

        self.dynamic_ntn_panel = DynamicNTNExperimentPanel(
            (self.waveform_name,), self, before_start=self.suspend_tasks,
            active_view=self._dynamic_ntn_view_active, style_plot=self._style_plot)
        self.plot_tabs.addTab(self.dynamic_ntn_panel, "动态 NTN 过境")
        self._dynamic_ntn_previous_index = self.plot_tabs.currentIndex()
        self._dynamic_ntn_splitter_sizes = self.main_splitter.sizes()
        self.plot_tabs.currentChanged.connect(self._on_dynamic_ntn_view_changed)
        self._install_experiment_workflow()

    def _install_experiment_workflow(self):
        """One experiment selector owns both the parameter and result views."""
        self.experiment_combo = QComboBox()
        self.experiment_combo.setObjectName('experiment_mode')
        self.experiment_combo.addItems(
            ['软波形实时实验', '自适应与理论研究', '动态 NTN 过境'] if self.waveform_name == 'FDIDM'
            else ['实时链路实验', '参数扫描实验', '动态 NTN 过境'])
        header = QWidget()
        header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(4, 2, 4, 2)
        header_layout.setSpacing(8)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(QLabel('实验类型'))
        row.addWidget(self.experiment_combo)
        header_layout.addLayout(row, 0)
        purpose_label = QLabel('实验用途：')
        purpose_label.setObjectName('workflowPurposeLabel')
        header_layout.addWidget(purpose_label, 0)
        self.workflow_summary_label = QLabel()
        self.workflow_summary_label.setWordWrap(False)
        self.workflow_summary_label.setTextFormat(Qt.PlainText)
        self.workflow_summary_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.workflow_summary_label.setMinimumHeight(30)
        self.workflow_summary_label.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.workflow_summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        header_layout.addWidget(self.workflow_summary_label, 1)
        self.layout().insertWidget(0, header)
        # Base originally uses a horizontal layout. Put the header above the
        # existing splitter without changing the splitter's ownership or sizes.
        self.layout().setDirection(QVBoxLayout.TopToBottom)
        self.layout().setStretchFactor(header, 0)
        self.layout().setStretchFactor(self.main_splitter, 1)
        self.plot_tabs.tabBar().hide()
        self.parameter_tabs.tabBar().hide()
        self._workflow_groups = []
        pages = []
        while self.parameter_tabs.count():
            scroll = self.parameter_tabs.widget(0)
            title = self.parameter_tabs.tabText(0)
            self.parameter_tabs.removeTab(0)
            pages.append((title, scroll.takeWidget()))
            scroll.deleteLater()
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(4, 4, 4, 4)
        self.shared_config_note = QLabel('扫描只改变所选研究变量，其他基准沿用实时链路的场景与收发设置。')
        self.shared_config_note.setWordWrap(True)
        self.edit_shared_config_button = QPushButton('编辑共享场景与收发设置')
        self.edit_shared_config_button.clicked.connect(lambda: self._select_experiment(0))
        body.addWidget(self.shared_config_note)
        body.addWidget(self.edit_shared_config_button)
        for title, page in pages:
            title = ({'常用': '波形与帧结构', '信道': '信道场景',
                      '自适应': 'α/β 自适应设置', '统计': '理论曲线与统计设置'}.get(title, title)
                     if self.waveform_name == 'FDIDM' else
                     {'星地场景': '星地场景（实时 / 扫描共用）',
                      '波形与接收': '波形与接收（实时 / 扫描共用）', '性能研究': '参数扫描设置'}.get(title, title))
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(4, 8, 4, 4)
            group_layout.addWidget(page)
            body.addWidget(group)
            self._workflow_groups.append(group)
        body.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        self.parameter_tabs.addTab(scroll, '当前实验参数')
        self._workflow_refresh_timer = QTimer(self)
        self._workflow_refresh_timer.setSingleShot(True)
        self._workflow_refresh_timer.setInterval(40)
        self._workflow_refresh_timer.timeout.connect(self._refresh_workflow_summary)
        for widget in self.parameter_tabs.findChildren((QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QCheckBox)):
            signal = (widget.currentIndexChanged if isinstance(widget, QComboBox)
                      else widget.textChanged if isinstance(widget, QLineEdit)
                      else widget.toggled if isinstance(widget, QCheckBox) else widget.valueChanged)
            signal.connect(lambda *_: self._workflow_refresh_timer.start())
        self.experiment_combo.currentIndexChanged.connect(self._select_experiment)
        self.update_timer.timeout.connect(self._refresh_workflow_summary)
        for name in ('study_point', 'study_finished'):
            signal = getattr(self, name, None)
            if signal is not None:
                signal.connect(lambda *_: self._refresh_workflow_summary())
        self._sync_experiment_controls()

    def _select_experiment(self, index):
        self.plot_tabs.setCurrentIndex(index)
        return self.plot_tabs.currentIndex() == index

    def _sync_experiment_controls(self):
        if not hasattr(self, 'experiment_combo'):
            return
        index = self.plot_tabs.currentIndex()
        self.experiment_combo.blockSignals(True)
        self.experiment_combo.setCurrentIndex(index)
        self.experiment_combo.blockSignals(False)
        fdidm = self.waveform_name == 'FDIDM'
        for number, group in enumerate(self._workflow_groups):
            group.setVisible((number < 2 or index == 1) if fdidm else (number == 2 if index == 1 else number < 2))
        self.shared_config_note.setVisible(index == 1 and not fdidm)
        self.edit_shared_config_button.setVisible(index == 1 and not fdidm)
        self.run_controls_group.setTitle('' if fdidm and index == 0 else '自适应实验运行' if fdidm and index == 1 else '参数扫描运行' if index == 1 else '实时链路运行')
        self.btn_start.setVisible(index == 0 or fdidm)
        self.btn_stop.setVisible(index == 0 or fdidm)
        self.btn_start.setText('开始自适应实验' if fdidm and index == 1 else '开始实时仿真')
        self.btn_auto_ber_snr.setVisible(index == 1 and not fdidm)
        self.btn_stop_ber_snr.setVisible(index == 1)
        self._refresh_workflow_summary()

    def get_experiment_context(self):
        index = self.plot_tabs.currentIndex()
        mode = ('live', 'study', 'dynamic')[index]
        title = self.experiment_combo.itemText(index)
        if index == 2:
            snapshot = self.dynamic_ntn_panel.snapshot()
            config = snapshot.get('channel_config')
            return dict(mode=mode, mode_title=title, config_source='dynamic_run' if config else 'dynamic_draft',
                        channel_summary=(config or {}).get('profile', self.dynamic_ntn_panel.profile_combo.currentText()),
                        result_config=config, next_config=None)
        try:
            draft = (self._backend_kwargs() if self.waveform_name == 'FDIDM' else asdict(self._collect_config()))
            error = ''
        except (TypeError, ValueError) as exc:
            draft, error = {}, str(exc)
        result = getattr(self, '_study_config' if index == 1 else '_live_config', None)
        measured = bool(getattr(self, '_study_results', None) if index == 1 else
                        getattr(self, '_last_live_snapshot', None) or getattr(self, 'tb', None))
        running = bool(self._auto_ber_snr_active if index == 1 else getattr(self, 'tb', None))
        measured = measured or running
        frozen = asdict(result) if is_dataclass(result) and measured else None
        profile_widget = getattr(self, 'profile_combo', getattr(self, 'channel_combo', None))
        profile = draft.get('profile', draft.get('ntn_profile', profile_widget.currentText() if profile_widget else ''))
        estimator_widget = getattr(self, 'estimator_combo', getattr(self, 'decoder_combo', None))
        estimator = estimator_widget.currentText() if estimator_widget else ''
        equalizer_widget = getattr(self, 'equalizer_combo', None)
        equalizer = equalizer_widget.currentText() if equalizer_widget else ''
        summary = f'{profile} · {estimator}' + (f' / {equalizer}' if equalizer else '')
        if self.waveform_name == 'FDIDM' and self.tb is not None:
            runtime = getattr(self.tb, 'config', None)
            runtime = asdict(runtime) if is_dataclass(runtime) else {}
            profile = runtime.get('ntn_profile', runtime.get('channel_model', profile))
            summary = f'{profile} · {runtime.get("detector", estimator)}'
            if 'snr_db' in runtime:
                summary += f' · {runtime.get("snr_definition", "Eb/N0")} {runtime["snr_db"]:g} dB'
            return dict(mode=mode, mode_title=title, config_source='running_runtime',
                        channel_summary=summary, result_config=None, runtime_config=runtime,
                        next_config=draft, error=error)
        return dict(mode=mode, mode_title=title, config_source=('running' if running else 'result') if frozen else 'draft',
                    channel_summary=summary, result_config=frozen, next_config=draft, error=error)

    def _refresh_workflow_summary(self):
        context = self.get_experiment_context()
        source = '下一次配置' if context.get('result_config') and context['mode'] != 'dynamic' else '当前配置'
        if context['config_source'] == 'running_runtime':
            source = '运行中参数'
        text = f'{self.waveform_name} · {context["mode_title"]} | {source}：{context["channel_summary"]}'
        if context['config_source'] == 'running_runtime':
            text += ' | 运行中参数实时生效，α/β 以自适应轨迹为准'
        elif context.get('result_config') and context['mode'] != 'dynamic':
            cfg = context['result_config']
            state = '运行配置' if context['config_source'] == 'running' else '已显示结果'
            csi = {'pilot_ls': '导频 LS', 'training_ls': '训练 LS', 'ideal': '理想 CSI 参考'}.get(cfg.get('estimator'), '')
            text += f' | {state}：{cfg.get("profile", "")} · {csi} / {cfg.get("equalizer", "").upper()} · {cfg.get("modulation", "")} · Eb/N0={cfg.get("ebn0_db", "")} dB；修改设置只影响下一次运行。'
        elif context['mode'] == 'study' and self.waveform_name != 'FDIDM':
            text += ' | 扫描沿用实时链路的场景与收发基准'
        elif self.waveform_name == 'FDIDM' and context['mode'] != 'dynamic':
            text += ' | 当前为编辑参数，启动后生成结果'
        if context.get('error'):
            text += f' | 下一次配置尚未有效：{context["error"]}'
        if context['config_source'] == 'running_runtime':
            display_text = f"{context['channel_summary']} | 运行中参数实时生效"
        elif context.get('result_config') and context['mode'] != 'dynamic':
            cfg = context['result_config']
            next_cfg = context.get('next_config') or {}
            result_profile = cfg.get('profile', '')
            next_profile = next_cfg.get('profile', '')
            profile_text = result_profile
            if next_profile and next_profile != result_profile:
                profile_text = f"结果 {result_profile} · 下一次 {next_profile}"
            display_text = (
                f"已显示结果：{profile_text} · {cfg.get('modulation', '')} · "
                f"Eb/N0={cfg.get('ebn0_db', '')} dB；修改设置影响下一次运行"
            )
        elif context['mode'] == 'study' and self.waveform_name != 'FDIDM':
            display_text = f"扫描沿用共享链路基准：{context['channel_summary']}"
        elif self.waveform_name == 'FDIDM' and context['mode'] != 'dynamic':
            display_text = "在 NTN 星地信道下观察接收星座、SER 曲线和链路状态"
        else:
            display_text = text
        if self.waveform_name == 'FDIDM':
            purposes = {
                'live': '在 NTN 星地信道下观察接收星座、SER 曲线和链路状态',
                'study': '观察 α/β 自适应过程及理论 SER-SNR 性能',
                'dynamic': '观察 NTN 过境时的信道演变与收发性能',
            }
            display_text = purposes.get(context['mode'], display_text)
            if context['config_source'] == 'running_runtime':
                display_text += '；运行中参数实时生效'
        if context.get('error'):
            display_text = f"{display_text} | 配置需要检查"
        self.workflow_summary_label.setText(display_text)
        self.workflow_summary_label.setToolTip(text)

    def _dynamic_ntn_view_active(self):
        panel = getattr(self, "dynamic_ntn_panel", None)
        return panel is not None and self.plot_tabs.currentWidget() is panel

    def _dynamic_ntn_busy(self):
        panel = getattr(self, "dynamic_ntn_panel", None)
        return panel is not None and panel.is_running()

    def _static_tasks_allowed(self):
        return not (self._dynamic_ntn_view_active() or self._dynamic_ntn_busy())

    def _stop_dynamic_ntn(self, *, strict=False):
        panel = getattr(self, "dynamic_ntn_panel", None)
        return panel.stop(strict=strict) if panel is not None else True

    def _on_dynamic_ntn_view_changed(self, index):
        previous = self._dynamic_ntn_previous_index
        selected = self._dynamic_ntn_view_active()
        if index != previous:
            try:
                self.suspend_tasks()
            except Exception as exc:
                self.plot_tabs.blockSignals(True)
                self.plot_tabs.setCurrentIndex(previous)
                self.plot_tabs.blockSignals(False)
                self.update_info_panel(status_text=f"任务尚未停止，保持当前页面：{exc}")
                self._sync_experiment_controls()
                return
            if selected:
                self._dynamic_ntn_splitter_sizes = self.main_splitter.sizes()
            self.controls_panel.setVisible(not selected)
            if not selected:
                self.main_splitter.setSizes(self._dynamic_ntn_splitter_sizes)
                self.resume_tasks()
        self._dynamic_ntn_previous_index = index
        self._sync_experiment_controls()

    def _stop_live(self, strict=False):
        backend = self.tb
        if backend is not None:
            try:
                backend.stop()
                backend.wait(timeout=1.5)
            except Exception as exc:
                self._set_ui_enabled(False)
                self.update_info_panel(status_text=f'停止尚未完成：{exc}')
                if strict:
                    raise
                return False
            self._refresh_plots(force=True)
            self.tb = None
        self.update_timer.stop()
        self._set_ui_enabled(True)
        if backend is not None:
            self.update_info_panel(metrics={'运行状态': '已停止（保留结果）'})
        return True

    def _on_study_point(self, token, point):
        if token != self._study_token or self._tasks_suspended or not self._auto_ber_snr_active:
            return
        self._study_results.append(point)
        scale = 1000. if self._study_axis == 'spacing' else 1.
        x = np.array([p['axis_value']/scale for p in self._study_results])
        for key in self._study_curves:
            stats = [p['strategies'][key] for p in self._study_results]
            y = np.array([s['ber'] for s in stats])
            if np.any(y > 0):
                self._study_curves[key].setData(x, np.where(y > 0, y, np.nan), connect='finite')
            else:
                self._study_curves[key].setData([], [])
            zero = y == 0
            self._study_zero_curves[key].setData(x[zero], np.array([s['ci_high'] for s in stats])[zero])
            self._study_evm_curves[key].setData(x, [s.get('evm_percent', np.nan) for s in stats])
        values = point['strategies']; current = values['training_ls']
        row = self.result_table.rowCount(); self.result_table.insertRow(row)
        for col, text in enumerate((f'{point["axis_value"]/scale:g}', f'{current["ber"]:.3g}',
                f'{values["ideal"]["ber"]:.3g}', f'{values["uncompensated"]["ber"]:.3g}',
                f'{current["bit_errors"]}/{current["total_bits"]}',
                f'[{current["ci_low"]:.2g}, {current["ci_high"]:.2g}]', f'{current.get("evm_percent", np.nan):.2f}')):
            item = QTableWidgetItem(text); item.setToolTip(text)
            self.result_table.setItem(row, col, item)
        self.study_progress.setText(f'已完成 {len(self._study_results)} / {len(self._study_values)} 点')
