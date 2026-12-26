"""Functions for manipulating colors in Qt."""

from __future__ import annotations

__all__ = [
    "BetterColorBarItem",
    "BetterImageItem",
    "ColorCycleDialog",
    "ColorMapComboBox",
    "ColorMapGammaWidget",
    "color_to_QColor",
    "is_dark_mode",
    "matplotlib_colormap_name",
    "pg_colormap_from_name",
    "pg_colormap_names",
    "pg_colormap_powernorm",
    "pg_colormap_to_QPixmap",
]

import contextlib
import functools
import typing
import weakref
from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt
import pyqtgraph as pg
from qtpy import QtCore, QtGui, QtWidgets

import erlab
from erlab.interactive._colormap import (
    _ALL_COLORMAPS_LOADED,
    load_all_colormaps,
    matplotlib_colormap_name,
)

if typing.TYPE_CHECKING:
    from matplotlib.typing import ColorType

_POWER_NORM_LUT_CACHE_SIZE = 64


class ColorMapComboBox(QtWidgets.QComboBox):
    """Colormap selector with lazy thumbnails and optional external colormaps.

    The initial list contains Matplotlib colormaps and is populated when the widget is
    first shown. The context menu can load colormaps from the optional libraries that
    ERLabPy detects.

    Parameters
    ----------
    *args, **kwargs
        Arguments passed to :class:`qtpy.QtWidgets.QComboBox`.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.blockSignals(True)
        self.setPlaceholderText("Select colormap...")
        self.setToolTip("Colormap")
        self.setIconSize(QtCore.QSize(64, 16))

        self._populated: bool = False
        self._popup_open = False
        self.thumbnails_loaded: bool = False
        self.loaded_all: bool = False
        self.currentIndexChanged.connect(self.load_thumbnail)
        self.default_cmap: str | None = None

        sc_p = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Alt+Up"), self)
        sc_p.activated.connect(self._prev_idx)
        sc_m = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Alt+Down"), self)
        sc_m.activated.connect(self._next_idx)

        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)
        self._menu = QtWidgets.QMenu("Menu", self)
        self._menu.addAction("Load All Colormaps", self.load_all)

    @QtCore.Slot()
    def _populate(self) -> None:
        if self._populated or not erlab.interactive.utils.qt_is_valid(
            self
        ):  # pragma: no cover
            return
        self._populated = True
        for name in pg_colormap_names("matplotlib", exclude_local=True):
            self._add_colormap_item(name)
        if self.default_cmap is not None:
            self.setCurrentText(self.default_cmap)
        self.load_thumbnail(self.currentIndex())
        if erlab.interactive.utils.qt_is_valid(self):
            self.blockSignals(False)

    def ensure_populated(self) -> None:
        """Populate the colormap list before the combo box is shown."""
        if not self._populated:
            self._populate()

    def clear(self) -> None:
        with QtCore.QSignalBlocker(self):
            super().clear()
        self.thumbnails_loaded = False

    def showEvent(self, event: QtGui.QShowEvent | None) -> None:
        super().showEvent(event)
        if not self._populated:
            erlab.interactive.utils.single_shot(self, 0, self._populate)

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        self.blockSignals(True)
        super().closeEvent(event)

    @QtCore.Slot(QtCore.QPoint)
    def _show_menu(self, position: QtCore.QPoint) -> None:
        if not self.loaded_all:
            self._menu.popup(self.mapToGlobal(position))

    def load_thumbnail(self, index: int) -> None:
        if 0 <= index < self.count() and self.itemIcon(index).isNull():
            text = self.itemText(index)
            with contextlib.suppress(RuntimeError):
                self.setItemIcon(index, QtGui.QIcon(pg_colormap_to_QPixmap(text)))

    def load_all(self) -> None:
        self.ensure_populated()
        current_data = self.currentData()
        current_colormap = (
            current_data if isinstance(current_data, str) else self.currentText()
        )
        restored_current = False
        with QtCore.QSignalBlocker(self):
            load_all_colormaps()
            self.loaded_all = True
            self.clear()
            for name in pg_colormap_names("all", exclude_local=True):
                self._add_colormap_item(name)
            if current_colormap:
                restored_current = self._set_current_text_if_available(current_colormap)
            if not restored_current:
                self.setCurrentIndex(-1)
        if not restored_current:
            self.resetCmap()

    def _add_colormap_item(self, name: str, icon: QtGui.QIcon | None = None) -> None:
        matplotlib_name = matplotlib_colormap_name(name)
        if icon is None:
            self.thumbnails_loaded = False
            self.addItem(name, matplotlib_name)
        else:
            self.addItem(icon, name, matplotlib_name)

    def _find_colormap_index(self, text: str | None) -> int:
        if text is None:
            return -1
        index = self.findText(text)
        if index >= 0:
            return index
        index = self.findData(text)
        if index >= 0:
            return index
        return self.findData(matplotlib_colormap_name(text))

    def _set_current_text_if_available(self, text: str | None) -> bool:
        index = self._find_colormap_index(text)
        if index < 0:
            return False
        self.setCurrentIndex(index)
        return True

    # https://forum.qt.io/topic/105012/qcombobox-specify-width-less-than-content/11
    def showPopup(self) -> None:
        self.ensure_populated()
        maxWidth = self.maximumWidth()
        if maxWidth and maxWidth < 16777215:  # default maxwidth of QWidgets
            self.setPopupMinimumWidthForItems()
        if not self.thumbnails_loaded:
            for i in range(self.count()):
                self.load_thumbnail(i)
            self.thumbnails_loaded = True
        self._popup_open = True
        super().showPopup()

    def setPopupMinimumWidthForItems(self) -> None:
        view = self.view()
        fm = self.fontMetrics()
        maxWidth = max(
            fm.boundingRect(self.itemText(i)).width() for i in range(self.count())
        )
        if maxWidth and view is not None:
            view.setMinimumWidth(maxWidth)

    @QtCore.Slot()
    def _next_idx(self) -> None:
        self.wheelEvent(
            QtGui.QWheelEvent(
                QtCore.QPointF(0, 0),
                QtCore.QPointF(0, 0),
                QtCore.QPoint(0, 0),
                QtCore.QPoint(0, -15),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                QtCore.Qt.ScrollPhase.ScrollUpdate,
                True,
            )
        )

    @QtCore.Slot()
    def _prev_idx(self) -> None:
        self.wheelEvent(
            QtGui.QWheelEvent(
                QtCore.QPointF(0, 0),
                QtCore.QPointF(0, 0),
                QtCore.QPoint(0, 0),
                QtCore.QPoint(0, 15),
                QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier,
                QtCore.Qt.ScrollPhase.ScrollUpdate,
                True,
            )
        )

    def hidePopup(self) -> None:
        # Qt also calls this when the parent window hides. Only restore a
        # preview after a real popup, or a hide records a spurious color edit.
        if self._popup_open:
            self._popup_open = False
            self.activated.emit(self.currentIndex())
            self.textActivated.emit(self.currentText())
            self.currentIndexChanged.emit(self.currentIndex())
            self.currentTextChanged.emit(self.currentText())
        super().hidePopup()

    def setDefaultCmap(self, cmap: str) -> None:
        self.default_cmap = cmap
        if self._populated:
            self.setCurrentText(cmap)

    def resetCmap(self) -> None:
        if self.default_cmap is not None and self._set_current_text_if_available(
            self.default_cmap
        ):
            return
        if self.count():
            self.setCurrentIndex(0)

    def setCurrentIndex(self, index: int) -> None:
        """Set the current index and ensure its thumbnail is available."""
        super().setCurrentIndex(index)
        self.load_thumbnail(self.currentIndex())

    def current_matplotlib_name(self) -> str:
        """Return the selected colormap name as registered by Matplotlib."""
        data = self.currentData()
        if isinstance(data, str):
            return data
        return matplotlib_colormap_name(self.currentText())

    def setCurrentText(self, text: str | None) -> None:
        """Set the current text of the combobox."""
        if not self._populated:
            self._populate()
        if self._set_current_text_if_available(text):
            return
        if not self.loaded_all:
            current_text = self.currentText()
            self.load_all()
            if self._set_current_text_if_available(text):
                return
            self._set_current_text_if_available(current_text)


class ColorMapGammaWidget(QtWidgets.QWidget):
    """Slider and spinbox for adjusting colormap gamma.

    Signals
    -------
    valueChanged(float)

    """

    valueChanged = QtCore.Signal(float)  #: :meta private:

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        value: float = 1.0,
        slider_cls: type | None = None,
        spin_cls: type | None = None,
    ) -> None:
        super().__init__(parent=parent)
        layout = QtWidgets.QHBoxLayout(self)
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        if slider_cls is None:
            slider_cls = QtWidgets.QSlider
        if spin_cls is None:
            spin_cls = QtWidgets.QDoubleSpinBox

        self.spin = spin_cls(
            self,
            toolTip="Colormap gamma",
            decimals=2,
            wrapping=False,
            keyboardTracking=False,
            singleStep=0.1,
            minimum=0.01,
            maximum=99.99,
            value=value,
        )
        self.label = QtWidgets.QLabel("𝛾", self)
        self.label.setBuddy(self.spin)
        # self.label.setIndent(0)
        self.slider = slider_cls(
            self,
            toolTip="Colormap gamma",
            value=self.gamma_scale(value),
            singleStep=1,
            orientation=QtCore.Qt.Orientation.Horizontal,
        )
        self.slider.setMinimumWidth(75)
        self.spin.valueChanged.connect(self.spin_changed)

        self.slider.setRange(
            self.gamma_scale(self.spin.minimum()), self.gamma_scale(self.spin.maximum())
        )
        self.slider.valueChanged.connect(self.slider_changed)

        layout.addWidget(self.label)
        layout.addWidget(self.spin)
        layout.addWidget(self.slider)

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, value: float) -> None:
        self.spin.setValue(value)
        self.slider.setValue(self.gamma_scale(value))

    def spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(self.gamma_scale(value))
        self.slider.blockSignals(False)
        self.valueChanged.emit(value)

    def slider_changed(self, value: float) -> None:
        self.spin.setValue(self.gamma_scale_inv(value))

    def gamma_scale(self, y: float) -> int:
        return round(1e4 * np.log10(y))

    def gamma_scale_inv(self, x: float) -> float:
        return np.power(10, x * 1e-4)


class BetterImageItem(pg.ImageItem):
    """:class:`pyqtgraph.ImageItem` with improved colormap support.

    Parameters
    ----------
    image
        Image data
    **kwargs
        Additional arguments to :class:`pyqtgraph.ImageItem`.

    Signals
    -------
    sigColorChanged()
    sigLimitChanged(float, float)

    """

    sigColorChanged = QtCore.Signal()  #: :meta private:

    def __init__(self, image: npt.NDArray | None = None, **kwargs) -> None:
        super().__init__(image, **kwargs)

    def set_colormap(
        self,
        cmap: pg.ColorMap | str,
        gamma: float,
        reverse: bool = False,
        high_contrast: bool = False,
        zero_centered: bool = False,
        update: bool = True,
    ) -> None:
        cmap = _pg_colormap_powernorm_lut(
            cmap,
            gamma,
            reverse,
            high_contrast=high_contrast,
            zero_centered=zero_centered,
        )
        self.set_pg_colormap(cmap, update=update)

    def set_pg_colormap(self, cmap: pg.ColorMap, update: bool = True) -> None:
        self._colorMap = cmap
        self.setLookupTable(cmap.getStops()[1], update=update)
        self.sigColorChanged.emit()


class _DragContinuationEvent:
    """Forward a drag event after its start state was handled."""

    def __init__(self, event) -> None:
        self._event = event

    def isStart(self) -> bool:
        return False

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._event, name)


class TrackableLinearRegionItem(pg.LinearRegionItem):
    sigRegionChangeStarted = QtCore.Signal(object)  #: :meta private:

    def mouseDragEvent(self, ev) -> None:
        if (
            self.movable
            and ev.button() == QtCore.Qt.MouseButton.LeftButton
            and ev.isStart()
        ):
            ev.accept()
            button_down_pos = ev.buttonDownPos()
            self.cursorOffsets = [line.pos() - button_down_pos for line in self.lines]
            self.startPositions = [line.pos() for line in self.lines]
            self.moving = True
            self.sigRegionChangeStarted.emit(self)
            ev = _DragContinuationEvent(ev)
        super().mouseDragEvent(ev)


class _ColorBarLimitWidget(QtWidgets.QWidget):
    def __init__(self, colorbar: BetterColorBarItem) -> None:
        super().__init__()
        self.setGeometry(QtCore.QRect(0, 640, 242, 182))
        self.cb = colorbar

        layout = QtWidgets.QFormLayout(self)
        self.setLayout(layout)

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.max_spin = pg.SpinBox(dec=True, compactHeight=False, finite=False)
        self.min_spin = pg.SpinBox(dec=True, compactHeight=False, finite=False)
        self.rst_btn = QtWidgets.QPushButton("Reset")

        self.max_spin.setObjectName("_vmax_spin")
        self.min_spin.setObjectName("_vmin_spin")
        self.rst_btn.setObjectName("_vlim_reset_btn")

        layout.addRow("Max", self.max_spin)
        layout.addRow("Min", self.min_spin)
        layout.addRow(self.rst_btn)

        self.cb._span.sigRegionChanged.connect(self.region_changed)
        self.min_spin.sigValueChanged.connect(self.update_region)
        self.max_spin.sigValueChanged.connect(self.update_region)
        self.rst_btn.clicked.connect(self.reset)

    def _set_spin_values(self, mn: float, mx: float) -> None:
        self.max_spin.blockSignals(True)
        self.min_spin.blockSignals(True)
        self.max_spin.setValue(mx)
        self.min_spin.setValue(mn)
        self.max_spin.blockSignals(False)
        self.min_spin.blockSignals(False)

    @QtCore.Slot()
    def region_changed(self):
        mn, mx = self.cb.spanRegion()
        self._set_spin_values(mn, mx)

    @QtCore.Slot()
    def center_zero(self):
        old_min, old_max = self.cb.spanRegion()
        self.reset()

        mn, mx = self.cb.spanRegion()
        if mn < 0 < mx:
            half_len = min(abs(mn), abs(mx))
            self._set_spin_values(-half_len, half_len)
        else:
            self._set_spin_values(old_min, old_max)

        self.update_region()

    @QtCore.Slot()
    def reset(self):
        self._set_spin_values(-np.inf, np.inf)
        self.update_region()
        self.cb.vb.setRange(xRange=(0.0, 1.0), yRange=self.cb.limits, padding=0.0)

    @QtCore.Slot()
    def update_region(self):
        self.cb.setSpanRegion((self.min_spin.value(), self.max_spin.value()))

    def setVisible(self, visible: bool) -> None:
        super().setVisible(visible)
        if visible:
            self.region_changed()


class _ColorBarEditWidget(QtWidgets.QWidget):
    def __init__(self, colorbar: BetterColorBarItem) -> None:
        super().__init__()
        self.cb = colorbar

        layout = QtWidgets.QVBoxLayout(self)
        self.setLayout(layout)

        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self._cmap_combo = ColorMapComboBox()
        self._gamma_widget = ColorMapGammaWidget()
        self._reversed_check = QtWidgets.QCheckBox("Reverse")
        self._high_contrast_check = QtWidgets.QCheckBox("High Contrast")

        self._cmap_combo.currentTextChanged.connect(self.apply_changes)
        self._gamma_widget.valueChanged.connect(self.apply_changes)
        self._reversed_check.toggled.connect(self.apply_changes)
        self._high_contrast_check.toggled.connect(self.apply_changes)

        layout.addWidget(self._cmap_combo)
        layout.addWidget(self._gamma_widget)
        layout.addWidget(self._reversed_check)
        layout.addWidget(self._high_contrast_check)

    @QtCore.Slot()
    def apply_changes(self) -> None:
        cmap_name: str = self._cmap_combo.currentText()
        gamma: float = self._gamma_widget.value()
        reverse: bool = self._reversed_check.isChecked()
        high_contrast: bool = self._high_contrast_check.isChecked()
        self.cb.set_colormap(
            cmap_name,
            gamma,
            reverse=reverse,
            high_contrast=high_contrast,
        )

    def populate_cmap_info(self) -> None:
        self._cmap_combo._populate()
        with (
            QtCore.QSignalBlocker(self._cmap_combo),
            QtCore.QSignalBlocker(self._gamma_widget),
            QtCore.QSignalBlocker(self._reversed_check),
            QtCore.QSignalBlocker(self._high_contrast_check),
        ):
            cmap = self.cb.primary_image()._colorMap

            if hasattr(cmap, "_erlab_attrs"):
                self._cmap_combo.setCurrentText(cmap.name)
                self._gamma_widget.setValue(cmap._erlab_attrs["gamma"])
                self._reversed_check.setChecked(cmap._erlab_attrs["reverse"])
                self._high_contrast_check.setChecked(
                    cmap._erlab_attrs.get("high_contrast", False)
                )

    def setVisible(self, visible: bool) -> None:
        super().setVisible(visible)
        if visible:
            self.populate_cmap_info()


class BetterColorBarItem(pg.PlotItem):
    """Interactive colorbar for one or more :class:`BetterImageItem` objects.

    Parameters
    ----------
    parent
        Parent widget.
    image
        Image item or items whose colormap and intensity limits the colorbar controls.
    autoLevels
        Automatically update the color limits when image data changes.
    limits
        Fixed lower and upper bounds for the colorbar scale. If omitted, bounds are
        estimated from the primary image.
    pen, hoverPen, hoverBrush
        pyqtgraph style values for the movable limit region.
    show_colormap_edit_menu
        Include colormap controls in the context menu.
    **kargs
        Additional keyword arguments passed to :class:`pyqtgraph.PlotItem`.

    Notes
    -----
    The colorbar keeps weak references to its image items. Changing its region updates
    the displayed intensity limits of all live associated images.
    """

    sigColorChanged = QtCore.Signal()  #: :meta private:
    sigLevelsChangeFinished = QtCore.Signal()  #: :meta private:

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        image: Iterable[BetterImageItem] | BetterImageItem | None = None,
        autoLevels: bool = False,
        limits: tuple[float, float] | None = None,
        pen: QtGui.QPen | str = "c",
        hoverPen: QtGui.QPen | str = "m",
        hoverBrush: QtGui.QBrush | str = "#FFFFFF33",
        *,
        show_colormap_edit_menu: bool = True,
        _defer_context_menu_setup: bool = False,
        **kargs,
    ) -> None:
        super().__init__(parent, **kargs)

        self.setDefaultPadding(0)
        # self.hideButtons()
        self.setMenuEnabled(False, enableViewBoxMenu=True)
        self.vb.setMouseEnabled(x=False, y=True)

        self._colorbar = pg.ImageItem(
            np.linspace(0, 1, 4096).reshape((-1, 1)),
            axisOrder="row-major",
            autoDownsample=False,
        )
        self.addItem(self._colorbar)

        self._span = TrackableLinearRegionItem(
            (0, 1),
            "horizontal",
            swapMode="block",
            pen=pen,
            brush=pg.mkBrush(None),
            hoverPen=hoverPen,
            hoverBrush=hoverBrush,
        )
        self._span.setZValue(1000)
        self._span.lines[0].addMarker("<|>", size=6)
        self._span.lines[1].addMarker("<|>", size=6)

        self.addItem(self._span)

        self._fixed_limits: tuple[float, float] | None = None
        self._view_limits: tuple[float, float] | None = None
        self.setAutoLevels(autoLevels)
        self._images: set[weakref.ref[BetterImageItem]] = set()
        self._primary_image: weakref.ref[BetterImageItem] | None = None

        self._context_menu: QtWidgets.QMenu | None = None
        self._context_menu_ready = False
        self._show_colormap_edit_menu = show_colormap_edit_menu
        self._clim_menu: QtWidgets.QMenu | None = None
        self._clim_widget: _ColorBarLimitWidget | None = None
        self._clim_action: QtWidgets.QWidgetAction | None = None
        self._center_zero_action: QtGui.QAction | None = None
        self._cmap_menu: QtWidgets.QMenu | None = None
        self._cmap_widget: _ColorBarEditWidget | None = None
        self._cmap_action: QtWidgets.QWidgetAction | None = None
        if not _defer_context_menu_setup:
            self._ensure_context_menu()

        if image is not None:
            self.setImageItem(image)
        if limits is not None:
            self.setLimits(limits)
        self.setLabels(right=("", ""))
        self.set_dimensions()

    def _menu_for_context_setup(self) -> QtWidgets.QMenu | None:
        ensure_menu = getattr(self.vb, "_ensure_menu", None)
        if callable(ensure_menu):
            return ensure_menu()
        return self.vb.getMenu(None)

    def _ensure_context_menu(self) -> QtWidgets.QMenu | None:
        menu = self._menu_for_context_setup()
        if menu is None:
            return None
        if self._context_menu_ready and self._context_menu is menu:
            return menu

        menu.addSeparator()
        clim_menu = typing.cast("QtWidgets.QMenu", menu.addMenu("Edit color limits"))
        self._clim_menu = clim_menu
        clim_widget = _ColorBarLimitWidget(self)
        self._clim_widget = clim_widget
        clim_action = QtWidgets.QWidgetAction(clim_menu)
        self._clim_action = clim_action
        clim_action.setDefaultWidget(clim_widget)
        clim_menu.addAction(clim_action)
        if self.primary_image is not None:
            clim_widget.region_changed()

        center_zero_action = typing.cast("QtGui.QAction", menu.addAction("Center zero"))
        self._center_zero_action = center_zero_action
        center_zero_action.triggered.connect(clim_widget.center_zero)

        if self._show_colormap_edit_menu:
            cmap_menu = typing.cast("QtWidgets.QMenu", menu.addMenu("Edit colormap"))
            self._cmap_menu = cmap_menu
            cmap_widget = _ColorBarEditWidget(self)
            self._cmap_widget = cmap_widget
            cmap_action = QtWidgets.QWidgetAction(cmap_menu)
            self._cmap_action = cmap_action
            cmap_action.setDefaultWidget(cmap_widget)
            cmap_menu.addAction(cmap_action)

        self._context_menu = menu
        self._context_menu_ready = True
        return menu

    def getMenu(self) -> QtWidgets.QMenu:
        self._ensure_context_menu()
        return self.ctrlMenu

    def getContextMenus(self, event) -> QtWidgets.QMenu | None:
        self._ensure_context_menu()
        return super().getContextMenus(event)

    @property
    def images(self):
        return self._images

    @property
    def primary_image(self):
        return self._primary_image

    @property
    def levels(self) -> Sequence[float]:
        return self.primary_image().getLevels()

    @property
    def limits(self) -> tuple[float, float]:
        if self._fixed_limits is not None:
            return self._fixed_limits
        image = self.primary_image()
        limits = tuple(float(value) for value in image.quickMinMax(targetSize=2**16))
        if all(np.isfinite(value) for value in limits):
            return typing.cast("tuple[float, float]", limits)
        levels = image.getLevels()
        if levels is not None:
            finite_levels = tuple(float(value) for value in levels)
            if all(np.isfinite(value) for value in finite_levels):
                return typing.cast(
                    "tuple[float, float]",
                    tuple(sorted(finite_levels)),
                )
        return (0.0, 1.0)

    def _normalized_transform(self) -> QtGui.QTransform:
        mn, mx = self.limits
        span = mx - mn
        if not np.isfinite(mn):
            mn = 0.0
        if not np.isfinite(span) or span <= 0.0:
            span = 1.0
        tr = QtGui.QTransform()
        tr.translate(0.0, mn)
        tr.scale(1.0, span)
        return tr

    def _colorbar_image_transform(self) -> QtGui.QTransform:
        mn, mx = self.limits
        span = mx - mn
        if not np.isfinite(mn):
            mn = 0.0
        if not np.isfinite(span) or span <= 0.0:
            span = 1.0

        width = self._colorbar.width()
        height = self._colorbar.height()
        if width is None or width <= 0:
            width = 1.0
        if height is None or height <= 0:
            height = 1.0

        tr = QtGui.QTransform()
        tr.translate(0.0, mn)
        tr.scale(1.0 / width, span / height)
        return tr

    def _level_to_span_unit(self, value: float) -> float:
        mn, mx = self.limits
        span = mx - mn
        if value == -np.inf:
            return 0.0
        if value == np.inf:
            return 1.0
        if not np.isfinite(value):
            return 0.0
        if not np.isfinite(span) or span <= 0.0:
            return 0.0
        return float(np.clip((value - mn) / span, 0.0, 1.0))

    def _levels_to_span_units(self, levels: Sequence[float]) -> tuple[float, float]:
        return (
            self._level_to_span_unit(float(levels[0])),
            self._level_to_span_unit(float(levels[1])),
        )

    def _span_unit_to_level(self, value: float) -> float:
        mn, mx = self.limits
        span = mx - mn
        if not np.isfinite(span) or span <= 0.0:
            return float(mn)
        return float(mn + value * span)

    def _span_units_to_levels(self, levels: Sequence[float]) -> tuple[float, float]:
        return (
            self._span_unit_to_level(float(levels[0])),
            self._span_unit_to_level(float(levels[1])),
        )

    def _set_span_region(self, levels: Sequence[float]) -> None:
        self._span.setRegion(self._levels_to_span_units(levels))

    def _set_span_region_blocked(self, levels: Sequence[float]) -> None:
        with QtCore.QSignalBlocker(self._span):
            self._set_span_region(levels)

    def set_width(self, width: int) -> None:
        self.layout.setColumnFixedWidth(1, width)

    def set_dimensions(
        self,
        horiz_pad: int | None = None,
        vert_pad: int | None = None,
        font_size: float = 11.0,
    ) -> None:
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.showAxes((True, True, True, True), showValues=(False, False, True, False))
        self.getAxis("top").setHeight(vert_pad)
        self.getAxis("bottom").setHeight(vert_pad)
        self.getAxis("right").setWidth(horiz_pad)
        self.getAxis("left").setWidth(None)

        font = QtGui.QFont()
        font.setPointSizeF(float(font_size))
        for axis in ("left", "bottom", "right", "top"):
            self.getAxis(axis).setTickFont(font)

    @QtCore.Slot()
    def level_change(self) -> None:
        if not self.isVisible():
            return
        for img_ref in self.images:
            img_ref().setLevels(self.spanRegion())
        self.limit_changed()

    @QtCore.Slot()
    def level_change_fin(self) -> None:
        self.sigLevelsChangeFinished.emit()

    def spanRegion(self) -> tuple[float, float]:
        return self._span_units_to_levels(self._span.getRegion())

    def setSpanRegion(self, levels: tuple[float, float]) -> None:
        # Trigger region change start and finish signals to simulate drag
        self._span.sigRegionChangeStarted.emit(self._span)
        self._set_span_region(levels)
        self._span.sigRegionChangeFinished.emit(self._span)

    def setLimits(self, limits: tuple[float, float] | None) -> None:
        levels = None
        if self._primary_image is not None:
            levels = self.levels
            if levels is None:
                levels = self.spanRegion()

        self._fixed_limits = limits
        if self._primary_image is not None:
            if levels is not None:
                self._set_span_region_blocked(levels)
            self.limit_changed()

    def addImage(self, image: Iterable[BetterImageItem] | BetterImageItem) -> None:
        if not isinstance(image, Iterable):
            self._images.add(weakref.ref(image))
        else:
            for img in image:
                self._images.add(weakref.ref(img))

    def removeImage(self, image: Iterable[BetterImageItem] | BetterImageItem) -> None:
        if isinstance(image, Iterable):
            for img in image:
                self._images.remove(weakref.ref(img))
        else:
            self._images.remove(weakref.ref(image))

    def setImageItem(
        self,
        image: Iterable[BetterImageItem] | BetterImageItem,
        insert_in: pg.PlotItem | None = None,
    ) -> None:
        self.addImage(image)
        for img_ref in self._images:
            img = img_ref()
            if img is not None:
                if hasattr(img, "sigLevelsChanged"):
                    img.sigLevelsChanged.connect(self.image_level_changed)
                if hasattr(img, "sigImageChanged"):
                    img.sigImageChanged.connect(self.image_changed)

        for img_ref in self._images:
            img = img_ref()
            if img is not None and img.getColorMap() is not None:
                self._primary_image = img_ref
                break

        if self._primary_image is None:
            raise ValueError("ImageItem with a colormap was not found")
        # self.primary_image().sigLimitChanged.connect(self.limit_changed)

        # self.primary_image().sigImageChanged.connect(self.limit_changed)
        # self.primary_image().sigColorChanged.connect(self.color_changed)
        self.primary_image().sigColorChanged.connect(self._image_color_changed)
        # else:
        # print("hello")

        if insert_in is not None:
            insert_in.layout.addItem(self, 2, 5)
            insert_in.layout.setColumnFixedWidth(4, 5)

        self._span.blockSignals(True)
        if hasattr(self, "limits"):
            self._set_span_region(self.limits)
        self._span.blockSignals(False)

        self._span.sigRegionChanged.connect(self.level_change)
        self._span.sigRegionChangeFinished.connect(self.level_change_fin)
        self.image_changed()
        # self.color_changed()
        self.limit_changed()

    @QtCore.Slot()
    def _image_color_changed(self) -> None:
        self.limit_changed()
        self.sigColorChanged.emit()

    @property
    def colormap_properties(self) -> dict[str, typing.Any] | None:
        """Return the semantic ERLab colormap settings for the primary image."""
        if self._primary_image is None:
            return None
        image = self.primary_image()
        if image is None:
            return None
        cmap = image.getColorMap()
        if cmap is None:
            return None
        attrs = getattr(cmap, "_erlab_attrs", None)
        if not isinstance(attrs, dict):
            return None
        return {
            "cmap": cmap.name,
            "gamma": float(attrs.get("gamma", 1.0)),
            "reverse": bool(attrs.get("reverse", False)),
            "high_contrast": bool(attrs.get("high_contrast", False)),
            "zero_centered": bool(attrs.get("zero_centered", False)),
        }

    def set_colormap(
        self,
        cmap: pg.ColorMap | str,
        gamma: float,
        reverse: bool = False,
        high_contrast: bool = False,
        zero_centered: bool = False,
    ) -> None:
        """Apply one ERLab colormap configuration to every controlled image."""
        for image_ref in tuple(self.images):
            image = image_ref()
            if image is not None:
                image.set_colormap(
                    cmap,
                    gamma,
                    reverse=reverse,
                    high_contrast=high_contrast,
                    zero_centered=zero_centered,
                )

    def set_pg_colormap(self, cmap: pg.ColorMap) -> None:
        """Apply a raw pyqtgraph colormap to every controlled image."""
        for image_ref in tuple(self.images):
            image = image_ref()
            if image is not None:
                image.set_pg_colormap(cmap)

    def image_level_changed(self) -> None:
        levels = self.primary_image().getLevels()
        if levels is not None:
            self._set_span_region(levels)

    def image_changed(self) -> None:
        if self.levels is None:
            self.level_change()
        else:
            self._set_span_region_blocked(self.levels)
            self.limit_changed()
        if self._auto_levels:
            self.reset_levels()

    def reset_levels(self) -> None:
        self._set_span_region(self.limits)

    def setAutoLevels(self, value) -> None:
        self._auto_levels = bool(value)
        self._span.setVisible(not self._auto_levels)

        # self.isocurve.setParentItem(image)

    # def hideEvent(self, event: QtGui.QHideEvent):
    #     super().hideEvent(event)
    #     print("hide")

    # def showEvent(self, event: QtGui.QShowEvent):
    #     super().showEvent(event)
    #     # self._level_change()
    #     print("show")
    #     self.color_changed()
    #     self.limit_changed()

    # def setVisible(self, visible:bool, *args, **kwargs):
    # super().setVisible(visible, *args, **kwargs)
    # if visible:
    # self._level_change()
    # print('e')
    # self.isocurve.setVisible(visible, *args, **kwargs)

    def color_changed(self) -> None:
        if not self.isVisible():
            return
        cmap = self.primary_image()._colorMap
        if not cmap:
            return
        lut = cmap.getStops()[1]
        if self._colorbar.image.shape[0] != lut.shape[0]:
            self._colorbar.setImage(cmap.pos.reshape((-1, 1)))
        self._colorbar._colorMap = cmap
        self._colorbar.setLookupTable(lut, update=True)

    # def limit_changed(self, mn: float | None = None, mx: float | None = None):
    def limit_changed(self) -> None:
        if not self.isVisible():
            return
        if not hasattr(self, "limits"):
            return
        self.color_changed()
        # if (self._fixed_limits is not None) or (mn is None):
        mn, mx = self.limits
        self._colorbar.setTransform(self._colorbar_image_transform())
        self._span.setTransform(self._normalized_transform())
        if self.levels is not None:
            self._colorbar.setLevels(self._levels_to_span_units(self.levels))
        self._span.setBounds((0.0, 1.0))
        if self._view_limits != (mn, mx):
            self.vb.setRange(xRange=(0.0, 1.0), yRange=(mn, mx), padding=0.0)
            self._view_limits = (mn, mx)

    # def cmap_changed(self):
    #     cmap = self.imageItem()._colorMap
    #     # lut = self.imageItem().lut
    #     # lut = cmap.getLookupTable(nPts=4096)
    #     # lut = self._eff_lut_for_image(self.imageItem())
    #     # if lut is None:
    #         # lut = self.imageItem()._effectiveLut
    #     # if lut is not None:
    #         # print(lut)
    #     # if lut is None:
    #     lut = cmap.getStops()[1]
    #     # if not self.npts == lut.shape[0]:
    #     # self.npts = lut.shape[0]
    #     if not self._colorbar.image.shape[0] == lut.shape[0]:
    #         self._colorbar.setImage(cmap.pos.reshape((-1, 1)))
    #     self._colorbar._colorMap = cmap
    #     self._colorbar.setLookupTable(lut)
    #     # self._colorbar.setColorMap(cmap)

    def mouseDragEvent(self, ev) -> None:
        ev.ignore()


def is_dark_mode() -> bool:
    """Check if the system is in dark mode.

    If a QApplication is not running, this will always return False.
    """
    hints = QtGui.QGuiApplication.styleHints()
    if (
        hints is not None
        and hasattr(hints, "colorScheme")
        and hasattr(QtCore.Qt, "ColorScheme")
    ):
        return hints.colorScheme() == QtCore.Qt.ColorScheme.Dark

    # Fallback for Qt < 6.5
    default_palette = QtGui.QPalette()
    text = default_palette.color(QtGui.QPalette.ColorRole.WindowText)
    window = default_palette.color(QtGui.QPalette.ColorRole.Window)
    return text.lightness() > window.lightness()


def color_to_QColor(c: ColorType, alpha: float | None = None) -> QtGui.QColor:
    """Convert a matplotlib color to a :class:`PySide6.QtGui.QColor`.

    Parameters
    ----------
    c
        A valid matplotlib color. See the `matplotlib documentation
        <https://matplotlib.org/stable/tutorials/colors/colors.html>`_ for more
        information.
    alpha
        If supplied, applies transparency to the color.

    Returns
    -------
    PySide6.QtGui.QColor

    """
    import matplotlib.colors

    return QtGui.QColor.fromRgbF(*matplotlib.colors.to_rgba(c, alpha=alpha))


def pg_colormap_names(
    source: typing.Literal["local", "all", "matplotlib"] = "all",
    exclude_local: bool = False,
) -> list[str]:
    """
    Get all valid pyqtgraph colormap names.

    Parameters
    ----------
    source
        - "local": only built-in/pyqtgraph colormaps
        - "matplotlib": only matplotlib colormaps
        - "all": local + colorcet + matplotlib
    exclude_local
        If True, drop local colormaps from the final list.

    Returns
    -------
    list of str
        Ordered, de-duplicated list of colormap names.
    """
    global_exclude = erlab.interactive.options.model.colors.cmap.exclude
    loaded_all = _ALL_COLORMAPS_LOADED.get()
    return _pg_colormap_names_cached(
        source, exclude_local, tuple(sorted(global_exclude)), loaded_all
    )


@functools.cache
def _pg_colormap_names_cached(
    source: typing.Literal["local", "all", "matplotlib"],
    exclude_local: bool,
    global_exclude: tuple[str, ...],
    loaded_all: bool,
) -> list[str]:
    global_exclude_set = set(global_exclude)

    all_cmaps: list[str] = []

    if not exclude_local:
        all_cmaps += sorted(pg.colormap.listMaps())

    if source != "local":
        all_cmaps += sorted(
            cm
            for cm in pg.colormap.listMaps(source="matplotlib")
            if not cm.startswith("cet_") and not cm.endswith(("_r", "_r_i"))
        )

    if source == "all":
        all_cmaps += sorted(
            cm
            for cm in pg.colormap.listMaps(source="colorcet")
            if not cm.startswith("glasbey")
        )

    combined: list[str] = []
    seen: set[str] = set()
    for cm in all_cmaps:
        if cm in global_exclude_set:
            continue
        if cm not in seen:
            seen.add(cm)
            combined.append(cm)

    return combined


def pg_colormap_from_name(name: str, skipCache: bool = True) -> pg.ColorMap:
    """Get a :class:`pyqtgraph.ColorMap` from its name.

    Parameters
    ----------
    name
        A valid colormap name.
    skipCache
        Whether to skip cache, by default `True`. Passed onto
        :func:`pyqtgraph.colormap.get`.

    Returns
    -------
    pyqtgraph.ColorMap

    """
    cmap: pg.ColorMap | None = None
    with contextlib.suppress(ValueError):
        cmap = pg.colormap.get(name, source="matplotlib", skipCache=skipCache)

    if not cmap:
        with contextlib.suppress(FileNotFoundError, IndexError, KeyError):
            cmap = pg.colormap.get(name, skipCache=skipCache)
    if not cmap:
        with contextlib.suppress(KeyError):
            cmap = pg.colormap.get(name, source="colorcet", skipCache=skipCache)
    if not cmap and not _ALL_COLORMAPS_LOADED.get():
        with contextlib.suppress(ValueError, FileNotFoundError, IndexError, KeyError):
            load_all_colormaps()
            cmap = pg_colormap_from_name(name, skipCache=skipCache)
    if not cmap:
        raise RuntimeError(f"Colormap '{name}' not found in any source.")
    return cmap


def _powernorm_mapping(
    gamma: float,
    high_contrast: bool,
    zero_centered: bool,
    N: int,
) -> npt.NDArray[np.float64]:
    gamma = float(gamma)

    if gamma == 1.0:

        def mapping_fn(x):
            return x

    elif high_contrast:

        def mapping_fn(x):
            return 1 - np.power(np.flip(x), 1.0 / gamma)

    else:

        def mapping_fn(x):
            return np.power(x, gamma)

    x = np.linspace(0, 1, N)
    if zero_centered:
        mapping = np.piecewise(
            x,
            [x < 0.5, x >= 0.5],
            [
                lambda x: 0.5 - 0.5 * mapping_fn(-2 * x + 1),
                lambda x: 0.5 + 0.5 * mapping_fn(2 * x - 1),
            ],
        )
    else:
        mapping = mapping_fn(x)
    mapping[mapping > 1] = 1
    mapping[mapping < 0] = 0
    return mapping


@functools.lru_cache(maxsize=16)
def _normalized_lut_positions(N: int) -> npt.NDArray[np.float64]:
    pos = np.linspace(0, 1, N)
    pos.setflags(write=False)
    return pos


def _powernorm_lut(
    cmap: pg.ColorMap,
    gamma: float,
    reverse: bool,
    high_contrast: bool,
    zero_centered: bool,
    N: int,
) -> npt.NDArray[np.uint8]:
    mapping = _powernorm_mapping(gamma, high_contrast, zero_centered, N)
    if reverse:
        mapping = 1 - mapping
    lut = (cmap.mapToFloat(mapping) * 255).astype(np.ubyte)
    lut.setflags(write=False)
    return lut


@functools.lru_cache(maxsize=_POWER_NORM_LUT_CACHE_SIZE)
def _cached_powernorm_lut(
    name: str,
    gamma: float,
    reverse: bool,
    high_contrast: bool,
    zero_centered: bool,
    N: int,
) -> npt.NDArray[np.uint8]:
    cmap = pg_colormap_from_name(name, skipCache=True)
    return _powernorm_lut(
        cmap,
        gamma,
        reverse,
        high_contrast,
        zero_centered,
        N,
    )


def _pg_colormap_powernorm_lut(
    cmap: str | pg.ColorMap,
    gamma: float,
    reverse: bool = False,
    high_contrast: bool = False,
    zero_centered: bool = False,
    N: int = 65536,
) -> pg.ColorMap:
    # ImageTool only needs the byte LUT. Keep pg_colormap_powernorm() dense-float
    # for public callers that use ColorMap.mapToFloat(), mode=FLOAT, or .color.
    gamma = float(gamma)
    reverse = bool(reverse)
    high_contrast = bool(high_contrast)
    zero_centered = bool(zero_centered)
    N = int(N)

    if isinstance(cmap, str):
        name = cmap
        mapping = pg.ColorMap.CLIP
        lut = _cached_powernorm_lut(
            name,
            gamma,
            reverse,
            high_contrast,
            zero_centered,
            N,
        )
    else:
        name = cmap.name
        mapping = cmap.mapping_mode
        lut = _powernorm_lut(
            cmap,
            gamma,
            reverse,
            high_contrast,
            zero_centered,
            N,
        )

    pos = _normalized_lut_positions(N)
    cmap = pg.ColorMap(
        [0.0, 1.0],
        [(0, 0, 0, 255), (255, 255, 255, 255)],
        mapping=mapping,
        name=name,
    )
    cmap.pos = pos
    cmap.color = lut
    cmap.stopsCache = {pg.ColorMap.BYTE: (pos, lut)}
    cmap._erlab_attrs = {
        "gamma": gamma,
        "reverse": reverse,
        "high_contrast": high_contrast,
        "zero_centered": zero_centered,
    }
    return cmap


def pg_colormap_powernorm(
    cmap: str | pg.ColorMap,
    gamma: float,
    reverse: bool = False,
    high_contrast: bool = False,
    zero_centered: bool = False,
    N: int = 65536,
) -> pg.ColorMap:
    """Apply a power-law intensity mapping to a pyqtgraph colormap.

    Parameters
    ----------
    cmap
        Colormap name or :class:`pyqtgraph.ColorMap`. A name is resolved with
        :func:`pg_colormap_from_name` without using the pyqtgraph cache. A supplied
        ColorMap is modified in place.
    gamma
        Dimensionless power-law exponent. With the default contrast mode, normalized
        positions are mapped as ``x**gamma``.
    reverse
        Reverse the colormap before the power-law mapping.
    high_contrast
        Use ``1 - (1 - x)**(1 / gamma)`` instead of ``x**gamma``.
    zero_centered
        Apply the mapping separately below and above the midpoint so that ``0.5``
        remains fixed.
    N
        Number of uniformly spaced colormap positions in the returned map.

    Returns
    -------
    pyqtgraph.ColorMap
        Colormap with remapped floating-point colors and positions. A supplied
        ColorMap is the same object after modification. The result records `gamma`,
        `reverse`, `high_contrast`, and `zero_centered` in ``_erlab_attrs``.
    """
    if isinstance(cmap, str):
        cmap = pg_colormap_from_name(cmap, skipCache=True)

    gamma = float(gamma)
    mapping = _powernorm_mapping(gamma, high_contrast, zero_centered, N)

    if reverse:
        cmap.reverse()
    cmap.color = cmap.mapToFloat(mapping)
    cmap.pos = np.linspace(0, 1, N)
    pg.colormap._mapCache = {}  # disable cache to reduce memory usage

    cmap._erlab_attrs = {
        "gamma": gamma,
        "reverse": reverse,
        "high_contrast": high_contrast,
        "zero_centered": zero_centered,
    }
    return cmap


def _colormap_qpixmap(cmap: pg.ColorMap, w: int, h: int) -> QtGui.QPixmap:
    cmap_arr = cmap.getLookupTable(0, 1, w, alpha=True)[:, None]
    img = QtGui.QImage(cmap_arr, w, 1, QtGui.QImage.Format.Format_RGBA8888)
    return QtGui.QPixmap.fromImage(img).scaled(w, h)


@functools.cache
def _cached_colormap_qpixmap(name: str, w: int, h: int) -> QtGui.QPixmap:
    return _colormap_qpixmap(pg_colormap_from_name(name, skipCache=True), w, h)


def pg_colormap_to_QPixmap(
    cmap: str | pg.ColorMap, w: int = 64, h: int = 16, skipCache: bool = True
) -> QtGui.QPixmap:
    """Convert a :class:`pyqtgraph.ColorMap` to a ``w``-by-``h`` QPixmap thumbnail.

    Parameters
    ----------
    cmap
        The colormap.
    w, h
        Specifies the dimension of the pixmap.
    skipCache : bool, optional
        Whether to skip the pyqtgraph colormap cache when resolving a string colormap,
        by default `True`. Pass `False` to bypass the thumbnail cache and request the
        pyqtgraph-cached colormap.

    Returns
    -------
    PySide6.QtGui.QPixmap

    """
    if isinstance(cmap, str):
        name = matplotlib_colormap_name(cmap)
        w, h = int(w), int(h)
        if not skipCache:
            return _colormap_qpixmap(pg_colormap_from_name(name, skipCache=False), w, h)
        return QtGui.QPixmap(_cached_colormap_qpixmap(name, w, h))
    return _colormap_qpixmap(cmap, int(w), int(h))


class ColorCycleDialog(QtWidgets.QDialog):
    """Dialog for selecting a color cycle.

    This dialog takes a list of colors and allows the user to edit each color in the
    cycle, or overwrite the entire cycle by sampling from a colormap.

    Parameters
    ----------
    colors
        An iterable of colors to use as the initial color cycle.
    parent
        The parent widget for the dialog.
    preview_cursors
        If `True`, the preview will include cursor lines and spans with the selected
        colors.
    opacity_values
        A tuple of four float values representing the opacity for the cursor line,
        cursor line hover, span background, and span edge, respectively. Each value
        should be between 0 and 1, where 1 is fully opaque and 0 is fully transparent.
    default_colors
        An iterable of default colors to return to when the user clicks "Restore
        Defaults". If `None`, the restore defaults button will not be shown.

    """

    sigAccepted = QtCore.Signal(tuple)  #: :meta private:

    def __init__(
        self,
        colors: Iterable[QtGui.QColor],
        *,
        parent: QtWidgets.QWidget | None = None,
        preview_cursors: bool = False,
        opacity_values: tuple[float, float, float, float] = (0.95, 0.75, 0.15, 0.35),
        default_colors: Iterable[QtGui.QColor] | None = None,
    ) -> None:
        super().__init__(parent)
        self.original_colors: Iterable[QtGui.QColor] = colors
        self._colors: tuple[QtGui.QColor] = tuple(pg.mkColor(c) for c in colors)

        self.preview_cursors = preview_cursors
        self.opacity_values = opacity_values
        self.default_colors = default_colors
        self.setup_ui()

    @property
    def colors(self) -> tuple[QtGui.QColor]:
        """Return the current color cycle."""
        return self._colors

    @colors.setter
    def colors(self, colors: Iterable[QtGui.QColor]) -> None:
        """Set the color cycle to a new list of colors."""
        self._colors = tuple(pg.mkColor(c) for c in colors)
        for i, clr in enumerate(self._colors):
            self.color_btns[i].blockSignals(True)
            self.color_btns[i].setColor(clr)
            self.color_btns[i].blockSignals(False)
            self.curves[i].setPen(pg.mkPen(clr))

            if self.preview_cursors:
                clr_cursor = pg.mkColor(clr)
                clr_cursor_hover = pg.mkColor(clr)
                clr_span = pg.mkColor(clr)
                clr_span_edge = pg.mkColor(clr)

                clr_cursor.setAlphaF(self.opacity_values[0])
                clr_cursor_hover.setAlphaF(self.opacity_values[1])
                clr_span.setAlphaF(self.opacity_values[2])
                clr_span_edge.setAlphaF(self.opacity_values[3])

                self.lines[i].setPen(pg.mkPen(clr_cursor))
                self.lines[i].setHoverPen(pg.mkPen(clr_cursor_hover))

                for span_line in self.spans[i].lines:
                    span_line.setPen(pg.mkPen(clr_span_edge))
                self.spans[i].setBrush(pg.mkBrush(clr_span))

    def setup_ui(self):
        self.layout_ = QtWidgets.QVBoxLayout(self)
        self.setLayout(self.layout_)

        # Colormap selection
        cmap_group = QtWidgets.QGroupBox("Choose from colormap", self)
        self.layout_.addWidget(cmap_group)
        cmap_layout = QtWidgets.QHBoxLayout()
        cmap_group.setLayout(cmap_layout)

        self.cmap_combo = erlab.interactive.colors.ColorMapComboBox(self)
        self.cmap_combo.setToolTip("Select a colormap to sample colors from")
        self.cmap_combo.setDefaultCmap("coolwarm")
        cmap_layout.addWidget(self.cmap_combo)

        self.reverse_check = QtWidgets.QCheckBox("Reverse", self)
        self.reverse_check.setToolTip("Reverse the colormap")
        cmap_layout.addWidget(self.reverse_check)

        cmap_layout.addStretch()
        cmap_layout.addWidget(QtWidgets.QLabel("Range:"))
        self.start_spin = QtWidgets.QDoubleSpinBox(self)
        self.start_spin.setRange(0.0, 1.0)
        self.start_spin.setDecimals(2)
        self.start_spin.setSingleStep(0.1)
        self.start_spin.setValue(0.1)
        self.start_spin.setToolTip("Start of the colormap")
        cmap_layout.addWidget(self.start_spin)

        self.stop_spin = QtWidgets.QDoubleSpinBox(self)
        self.stop_spin.setRange(0.0, 1.0)
        self.stop_spin.setDecimals(2)
        self.stop_spin.setSingleStep(0.1)
        self.stop_spin.setValue(0.9)
        self.stop_spin.setToolTip("End of the colormap")
        cmap_layout.addWidget(self.stop_spin)
        cmap_layout.addStretch()

        self.apply_btn = QtWidgets.QPushButton("Apply", self)
        self.apply_btn.setToolTip("Sample colors from the colormap")
        self.apply_btn.clicked.connect(self.set_from_cmap)
        cmap_layout.addWidget(self.apply_btn)

        # Bottom layout
        bottom_layout = QtWidgets.QHBoxLayout()
        self.layout_.addLayout(bottom_layout)

        # Color editor
        editor_group = QtWidgets.QGroupBox("Edit Colors", self)
        bottom_layout.addWidget(editor_group)

        editor_layout = QtWidgets.QFormLayout(editor_group)
        editor_group.setLayout(editor_layout)

        self.color_btns = []
        for i, color in enumerate(self.colors):
            btn = pg.ColorButton(self)
            btn.colorDialog.setOption(
                QtWidgets.QColorDialog.ColorDialogOption.DontUseNativeDialog, False
            )
            btn.setColor(color)
            btn.setToolTip(f"Cursor {i}")
            btn.sigColorChanged.connect(self._update_color)
            self.color_btns.append(btn)
            editor_layout.addRow(f"Cursor {i}", btn)

        # Dialog buttons
        self.button_box = QtWidgets.QDialogButtonBox()
        btn_ok = self.button_box.addButton(
            QtWidgets.QDialogButtonBox.StandardButton.Ok,
        )
        btn_cancel = self.button_box.addButton(
            QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        )
        btn_reset = self.button_box.addButton(
            QtWidgets.QDialogButtonBox.StandardButton.Reset,
        )
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
        btn_reset.clicked.connect(self.reset)
        btn_reset.setToolTip("Reset to current colors")

        if self.default_colors is not None:
            btn_default = self.button_box.addButton(
                QtWidgets.QDialogButtonBox.StandardButton.RestoreDefaults
            )
            btn_default.clicked.connect(self.restore_defaults)
            btn_default.setToolTip("Restore from current user defaults")

        # Preview
        preview_group = QtWidgets.QGroupBox("Preview", self)
        bottom_layout.addWidget(preview_group)

        preview_group_layout = QtWidgets.QVBoxLayout(preview_group)
        preview_group.setLayout(preview_group_layout)

        self.plot_widget = pg.PlotWidget(preview_group)
        preview_group_layout.addWidget(self.plot_widget)

        self.curves = []
        self.lines = []
        self.spans = []
        for i in range(len(self.colors)):
            curve = pg.PlotDataItem(
                x=np.linspace(0, 1, 100),
                y=np.sin(np.linspace(0, 2 * np.pi, 100) + i * np.pi / 12),
                name=f"Cursor {i}",
            )
            self.curves.append(curve)
            self.plot_widget.addItem(curve)

            if self.preview_cursors:
                cursor_center = i * np.pi / 64 + np.pi / 64
                span_halfwidth = np.pi / 128 - 0.01
                line = pg.InfiniteLine(cursor_center, angle=90, movable=True)
                self.lines.append(line)
                self.plot_widget.addItem(line)

                span = pg.LinearRegionItem(
                    (cursor_center - span_halfwidth, cursor_center + span_halfwidth),
                    movable=False,
                )

                # Make the span move with the line
                def update_span(line=line, span=span, hw=span_halfwidth):
                    center = line.value()
                    span.setRegion((center - hw, center + hw))

                line.sigPositionChanged.connect(update_span)
                self.spans.append(span)
                self.plot_widget.addItem(span)

        self.layout_.addWidget(self.button_box)

        self.reset()  # Initialize with original colors

    @QtCore.Slot()
    def _update_color(self) -> None:
        """Update internal color state when a color button is changed."""
        sender = typing.cast("pg.ColorButton", self.sender())
        if sender in self.color_btns:
            sender.blockSignals(True)
            index = self.color_btns.index(sender)
            color_list = list(self.colors)
            color_list[index] = sender.color()
            self.colors = color_list
            sender.blockSignals(False)

    @QtCore.Slot()
    def set_from_cmap(self) -> None:
        """Set the color cycle from a colormap."""
        pg_cmap = pg_colormap_powernorm(
            self.cmap_combo.currentText(),
            gamma=1.0,
            reverse=self.reverse_check.isChecked(),
        )
        self.colors = pg_cmap.getLookupTable(
            start=self.start_spin.value(),
            stop=self.stop_spin.value(),
            nPts=len(self.colors),
            mode=pg_cmap.QCOLOR,
        )

    @QtCore.Slot()
    def reset(self) -> None:
        self.colors = self.original_colors

    @QtCore.Slot()
    def restore_defaults(self) -> None:
        """Restore the default colors if provided."""
        if self.default_colors is not None:  # pragma: no branch
            self.colors = self.default_colors

    def accept(self) -> None:
        """Accept the dialog and emit the new colors."""
        self.sigAccepted.emit(self.colors)
        super().accept()
