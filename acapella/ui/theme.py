"""Dark studio theme.

Colours are defined once here so the custom-painted views (arrangement, pitch
editor, meters) and the Qt widgets agree with each other.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette

# Acapella Studio: deep blue-black, with the logo's sunrise -- amber, coral, rose, violet, blue -- for what is alive.
BG_DEEP = "#0B0E14"
BG = "#11151D"
BG_RAISED = "#181D28"
BG_HOVER = "#212838"
LINE = "#2A3244"
LINE_SOFT = "#1D2330"
TEXT = "#ECEFF6"
TEXT_DIM = "#8F98AC"
TEXT_FAINT = "#5B6479"
ACCENT = "#8B5CFF"          # the logo's violet layer: selection, focus, active controls
ACCENT_DIM = "#4B3593"
TOGGLE_ON = "#B79CFF"       # a switched-on toggle: the whole button, never just its outline
ON_TOGGLE = "#14101F"       # the text and icon on it
WARM = "#FF8A4C"            # the coral layer: the playhead, highlights
RECORD = "#FF4D5E"
PLAY = "#2EC4B6"
WARN = "#FFC857"            # the amber layer
GRID = "#1C2230"
GRID_BAR = "#2C3447"
PLAYHEAD = "#FF8A4C"


#: Small icons the stylesheet draws with (an arrow on every drop-down, real steppers, a tick).
ICONS = (Path(__file__).resolve().parent / "icons").as_posix()

# ---------------------------------------------------------------------------- design tokens
# Colour roles -- each colour means one thing, so it can be read at a glance:
#   ACCENT (violet)  selection only
#   TOGGLE_ON (light violet, filled)  a button that is switched on
#   TEXT (white outline)  the control the Tab key is on; a mouse click never draws it
#   RECORD (red)     arm and record only
#   PLAY (teal)      "playing" only
#   track colours    only on clips and the track's own chip
#   WARN (amber)     something needs attention

#: Type scale, in px. Use these (or a QLabel role below), never a size of your own.
FONT_CAPTION = 11       # group captions, units, hints
FONT_BODY = 12          # everything by default
FONT_LABEL = 14         # a prominent value or control label
FONT_PANEL = 16         # a panel's title
FONT_WINDOW = 20        # a window's or empty state's title
FONT_READOUT = 28       # the transport's position (mono)

#: Spacing steps, in px: margins and gaps come from these.
SPACE_XS, SPACE_S, SPACE_M, SPACE_L, SPACE_XL = 4, 8, 12, 16, 24

#: Control heights, in px: compact (track headers), normal, large (transport).
HEIGHT_S, HEIGHT_M, HEIGHT_L = 24, 28, 36

#: Corner radii: controls and panels.
RADIUS_CONTROL, RADIUS_PANEL = 4, 8

UI_FONTS = '"Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "Helvetica Neue", Arial'
MONO_FONTS = '"Cascadia Mono", Consolas, Menlo, "DejaVu Sans Mono"'


def c(value: str, alpha: int = 255) -> QColor:
    colour = QColor(value)
    colour.setAlpha(alpha)
    return colour


def legible(value: str, floor: int = 170) -> QColor:
    """A track's colour made bright enough to read on the dark lanes: a grey or dark track colour drew
    notes nobody could see. Hue and saturation are kept; only the lightness is raised."""
    colour = QColor(value)
    h, s, l, a = colour.getHsl()
    if l < floor:
        colour.setHsl(max(0, h), s, floor, a)
    return colour


#: The logo's five layers, top to bottom.
LAYERS = ["#FFC857", "#FF8A4C", "#FF5A72", "#A35CFF", "#3FA7FF"]


def mono_font(size: int = 9) -> QFont:
    font = QFont()
    font.setFamilies(["Consolas", "Menlo", "DejaVu Sans Mono"])   # Windows, macOS, Linux
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(size)
    return font


STYLESHEET = f"""
/* Text colour and font for everything -- but no background: a blanket background painted a grey
   strip behind every label and checkbox in a dialog. Windows and panels set their own below. */
QWidget {{
    color: {TEXT};
    font-family: {UI_FONTS};
    font-size: {FONT_BODY}px;
}}
QMainWindow, QDialog, QWizard {{ background: {BG_DEEP}; }}
QMainWindow > QWidget, QDockWidget > QWidget, QTabWidget > QStackedWidget > QWidget,
QWidget[role="panel"] {{ background: {BG}; }}
QDialog QTabWidget > QStackedWidget > QWidget {{ background: transparent; }}
QFrame[role="card"] {{
    background: {BG_RAISED}; border: 1px solid {LINE}; border-radius: {RADIUS_PANEL}px;
}}
QDockWidget {{ color: {TEXT_DIM}; }}
QDockWidget::title {{ background: {BG}; padding: {SPACE_XS}px {SPACE_S}px; }}

/* ---- type roles (setProperty("role", ...)) ---- */
QLabel[role="caption"] {{ color: {TEXT_FAINT}; font-size: {FONT_CAPTION}px; }}
QLabel[role="dim"] {{ color: {TEXT_DIM}; }}
QLabel[role="label"] {{ font-size: {FONT_LABEL}px; }}
QLabel[role="title"] {{ font-size: {FONT_LABEL}px; font-weight: 600; color: {TEXT}; }}
QLabel[role="panel-title"] {{ font-size: {FONT_PANEL}px; font-weight: 600; color: {TEXT}; }}
QLabel[role="window-title"] {{ font-size: {FONT_WINDOW}px; font-weight: 600; color: {TEXT}; }}
QLabel[role="readout"] {{
    font-family: {MONO_FONTS}; font-size: {FONT_READOUT}px; color: {TEXT}; letter-spacing: 1px;
}}
QLabel[role="readout-small"] {{ font-family: {MONO_FONTS}; font-size: {FONT_CAPTION}px; color: {TEXT_DIM}; }}
/* Group captions are quieter than the values they label. */
QLabel[role="section"] {{
    color: {TEXT_FAINT}; font-size: 10px; font-weight: 600;
    letter-spacing: 1px; text-transform: uppercase;
    padding: {SPACE_XS}px 2px 2px 2px;
}}
QLabel[role="badge"] {{
    background: {BG_RAISED}; border: 1px solid {LINE}; border-radius: 9px;
    padding: 1px {SPACE_S}px; color: {TEXT_DIM}; font-size: {FONT_CAPTION}px;
}}
QLabel[role="badge-warn"] {{
    background: {BG_RAISED}; border: 1px solid {WARN}; border-radius: 9px;
    padding: 1px {SPACE_S}px; color: {WARN}; font-size: {FONT_CAPTION}px;
}}
QLabel[role="badge-bad"] {{
    background: {BG_RAISED}; border: 1px solid {RECORD}; border-radius: 9px;
    padding: 1px {SPACE_S}px; color: {RECORD}; font-size: {FONT_CAPTION}px;
}}
QPushButton[role="badge-button"] {{
    background: {ACCENT_DIM}; border: 1px solid {ACCENT}; border-radius: 9px;
    padding: 1px {SPACE_M}px; color: {TEXT}; font-size: {FONT_CAPTION}px; font-weight: 600;
}}
QPushButton[role="badge-button"]:hover {{ background: {ACCENT}; }}
QLabel[role="warn"] {{ color: {WARN}; }}
QLabel[role="bad"] {{ color: {RECORD}; }}

/* ---- buttons ---- */
QPushButton {{
    background: {BG_RAISED};
    border: 1px solid {LINE};
    border-radius: {RADIUS_CONTROL}px;
    padding: 5px 12px;
    color: {TEXT};
}}
QPushButton:hover {{ background: {BG_HOVER}; border-color: {TEXT_FAINT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled {{ color: {TEXT_FAINT}; border-color: {LINE_SOFT}; }}
/* On is the whole button lit; an outline alone did not say on or off. */
QPushButton:checked {{ background: {TOGGLE_ON}; border-color: {TOGGLE_ON}; color: {ON_TOGGLE}; }}
QPushButton:checked:hover {{ background: #C7B1FF; border-color: #C7B1FF; }}
QPushButton:checked:disabled {{ background: {ACCENT_DIM}; border-color: {ACCENT_DIM}; color: {TEXT_DIM}; }}
QPushButton[role="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: #9D75FF; }}
QPushButton[role="ghost"] {{ background: transparent; border-color: transparent; color: {TEXT_DIM}; }}
QPushButton[role="ghost"]:hover {{ background: {BG_HOVER}; color: {TEXT}; }}
QPushButton[role="danger"] {{ color: {RECORD}; }}
QPushButton[role="danger"]:hover {{ border-color: {RECORD}; }}
QPushButton[role="record"]:checked {{ background: {RECORD}; border-color: {RECORD}; }}
QPushButton[role="tiny"] {{ padding: 1px 3px; font-size: 10px; font-weight: 700; }}
/* Targets a mouse can hit: the piano roll's lane tabs (Velocity, Glide...) were 18 px high. */
ExpressionPanel QPushButton[role="tiny"] {{ min-height: {HEIGHT_S - 4}px; padding: 1px 6px; }}
QPushButton[role="plugin"] {{
    background: {BG_RAISED}; border: 1px solid {LINE}; border-radius: {RADIUS_CONTROL}px;
    padding: 2px {SPACE_S}px; font-size: {FONT_CAPTION}px; font-weight: 600;
}}
QPushButton[role="plugin"]:hover {{ border-color: {TEXT_FAINT}; background: {BG_HOVER}; }}

/* The transport: a big red Record, a prominent Play, everything else quiet. */
QAbstractButton[role="transport"] {{
    background: {BG_RAISED}; border: 1px solid {LINE}; border-radius: {RADIUS_CONTROL}px;
    min-width: {HEIGHT_L}px; min-height: {HEIGHT_L}px; padding: 0;
}}
QAbstractButton[role="transport"]:hover {{ background: {BG_HOVER}; border-color: {TEXT_FAINT}; }}
QAbstractButton[role="transport-play"] {{
    background: {BG_RAISED}; border: 1px solid {LINE}; border-radius: {RADIUS_CONTROL}px;
    min-width: 48px; min-height: {HEIGHT_L}px; padding: 0;
}}
QAbstractButton[role="transport-play"]:hover {{ background: {BG_HOVER}; border-color: {PLAY}; }}
QAbstractButton[role="transport-play"]:checked {{ background: #12413D; border-color: {PLAY}; }}
QAbstractButton[role="transport-record"] {{
    background: #3A1720; border: 1px solid #6E2633; border-radius: {RADIUS_CONTROL}px;
    min-width: 48px; min-height: {HEIGHT_L}px; padding: 0;
}}
QAbstractButton[role="transport-record"]:hover {{ background: #4A1C27; border-color: {RECORD}; }}
QAbstractButton[role="transport-record"]:checked {{ background: {RECORD}; border-color: {RECORD}; }}

QAbstractButton[role="transport-quiet"] {{
    background: transparent; border: 1px solid transparent; border-radius: {RADIUS_CONTROL}px;
    min-width: {HEIGHT_L}px; min-height: {HEIGHT_L}px; padding: 0;
}}
QAbstractButton[role="transport-quiet"]:hover {{ background: {BG_HOVER}; border-color: {LINE}; }}

QFrame[role="toolbar"] {{ background: {BG_DEEP}; border-bottom: 1px solid {LINE}; }}

/* The transport bar and its pieces. */
QFrame[role="transport-bar"] {{ background: {BG_DEEP}; border-bottom: 1px solid {LINE}; }}
QFrame[role="divider"] {{ background: {LINE_SOFT}; border: none; }}
QLabel[role="group-caption"] {{
    color: {TEXT_FAINT}; font-size: 10px; font-weight: 600; letter-spacing: 1px; padding: 0;
}}
QPushButton[role="compact"] {{ padding: 2px {SPACE_S}px; }}
QPushButton[role="compact-icon"] {{ padding: 2px; }}
/* Song | Loop: one segmented switch, one side always chosen. Quieter than a lit toggle, which means "on". */
QPushButton[role="segment-left"], QPushButton[role="segment-right"], QPushButton[role="segment-middle"] {{
    background: {BG_RAISED}; color: {TEXT_DIM}; border: 1px solid {LINE};
    padding: 2px {SPACE_M}px; font-weight: 600;
}}
QPushButton[role="segment-left"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
QPushButton[role="segment-right"] {{ border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none; }}
QPushButton[role="segment-middle"] {{ border-radius: 0; border-left: none; }}
QPushButton[role="segment-left"]:checked, QPushButton[role="segment-right"]:checked,
QPushButton[role="segment-middle"]:checked {{
    background: {ACCENT_DIM}; color: {TEXT}; border-color: {ACCENT_DIM};
}}

/* The editor zone's tabs (Notes, Pitch, Beat Box, Steps | Mixer): one level, underlined when chosen. */
QPushButton[role="zone-tab"] {{
    background: transparent; border: none; border-bottom: 2px solid transparent; border-radius: 0;
    padding: 5px 12px 4px 10px; color: {TEXT_DIM}; font-size: 13px; font-weight: 600;
}}
QPushButton[role="zone-tab"]:hover {{ color: {TEXT}; background: transparent; }}
QPushButton[role="zone-tab"]:checked {{ color: {TEXT}; background: transparent; border-bottom: 2px solid {ACCENT}; }}

QToolButton {{
    background: transparent; border: 1px solid transparent;
    border-radius: {RADIUS_CONTROL}px; padding: 4px;
}}
QToolButton:hover {{ background: {BG_HOVER}; border-color: {LINE}; }}
QToolButton:checked {{ background: {ACCENT_DIM}; border-color: {ACCENT_DIM}; }}
QToolButton[role="icon"] {{ padding: 3px; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG_DEEP};
    border: 1px solid {LINE};
    border-radius: 4px;
    padding: 4px 6px;
    selection-background-color: {ACCENT_DIM};
}}
QComboBox {{ padding-right: 20px; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
/* Without an arrow every drop-down read as a plain text box. */
QComboBox::down-arrow {{ image: url({ICONS}/qss/chevron-down.svg); width: 12px; height: 12px; }}
QComboBox::down-arrow:disabled {{ image: none; }}
/* Once any box property is set on a spin box, Qt's stylesheet style takes over
   sub-control layout -- and with no rule for the buttons it puts them side by
   side over the edit field: measured at 74 px, the field was x 7..43 and the up
   button x 26..50, so the count-in box read "2 ba" with the arrow painted on
   the r. Stacking them in a 16 px column at the right takes the field from 36
   px to 44 and the overlap to none.

   The marks are bars rather than triangles on purpose: the stylesheet style
   draws no glyph of its own once ::up-button has a rule, and it renders
   ::up-arrow's border box without mitring the corners, so the usual CSS
   triangle comes out square. A bar at the top of the upper button and one at
   the bottom of the lower reads as a stepper; an image would need an asset
   this app does not ship. */
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    width: 15px; border-left: 1px solid {LINE};
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 15px; border-left: 1px solid {LINE};
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {BG_HOVER};
}}
/* Real arrows (the two flat bars used before read as "=" or a grip, not up / down). */
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url({ICONS}/qss/chevron-up.svg); width: 10px; height: 10px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url({ICONS}/qss/chevron-down.svg); width: 10px; height: 10px;
}}
QSpinBox::up-arrow:disabled, QSpinBox::down-arrow:disabled,
QDoubleSpinBox::up-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
    image: none;
}}
QComboBox QAbstractItemView {{
    background: {BG_RAISED}; border: 1px solid {LINE};
    selection-background-color: {ACCENT_DIM};
}}

QSlider::groove:horizontal {{
    height: 4px; background: {BG_DEEP}; border-radius: 2px;
}}
/* Neutral fill: violet is reserved for selection and focus. */
QSlider::sub-page:horizontal {{ background: {TEXT_FAINT}; border-radius: 2px; }}

QSlider::handle:horizontal {{
    background: {TEXT}; width: 11px; margin: -5px 0; border-radius: 5px;
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT}; }}
/* A disabled slider looked live: dim the handle and the filled part. */
QSlider::handle:horizontal:disabled, QSlider::handle:vertical:disabled {{ background: {LINE}; }}
QSlider::sub-page:horizontal:disabled, QSlider::add-page:vertical:disabled {{ background: {LINE_SOFT}; }}
QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {TEXT_FAINT}; border-color: {LINE_SOFT};
}}
QSlider::groove:vertical {{ width: 4px; background: {BG_DEEP}; border-radius: 2px; }}
QSlider::add-page:vertical {{ background: {TEXT_FAINT}; border-radius: 2px; }}
QSlider::handle:vertical {{
    background: {TEXT}; height: 13px; margin: 0 -6px; border-radius: 3px;
}}

QScrollBar:vertical {{ background: {BG_DEEP}; width: 11px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3A4458; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {ACCENT_DIM}; }}
QScrollBar:horizontal {{ background: {BG_DEEP}; height: 11px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #3A4458; border-radius: 5px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {ACCENT_DIM}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QTabWidget::pane {{ border: 1px solid {LINE}; border-radius: {RADIUS_CONTROL}px; top: -1px; background: {BG}; }}
QTabBar::tab {{
    background: {BG}; border: 1px solid {LINE_SOFT}; border-bottom: none;
    padding: 6px 14px; margin-right: 2px;
    border-top-left-radius: 4px; border-top-right-radius: 4px;
    color: {TEXT_DIM};
}}
QTabBar::tab:selected {{
    background: {BG_RAISED}; color: {TEXT}; border-color: {LINE};
    border-bottom: 2px solid {ACCENT};
}}
QTabBar::tab:hover {{ color: {TEXT}; }}

QHeaderView::section {{
    background: {BG_RAISED}; border: none; border-right: 1px solid {LINE_SOFT};
    border-bottom: 1px solid {LINE}; padding: 5px; color: {TEXT_DIM};
}}
QTableWidget, QTreeWidget, QListWidget {{
    background: {BG_DEEP}; border: 1px solid {LINE}; border-radius: 4px;
    gridline-color: {LINE_SOFT}; selection-background-color: {ACCENT_DIM};
    alternate-background-color: {BG};
}}
QTableWidget::item:selected, QListWidget::item:selected {{ background: {ACCENT_DIM}; }}

QGroupBox {{
    border: 1px solid {LINE}; border-radius: {RADIUS_PANEL}px;
    margin-top: 14px; padding-top: 8px;
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 9px; padding: 0 4px;
    color: {TEXT_DIM}; font-size: 10px; font-weight: 700; letter-spacing: 1px;
}}

QCheckBox::indicator, QRadioButton::indicator {{
    width: 14px; height: 14px; border: 1px solid {LINE};
    border-radius: 3px; background: {BG_DEEP};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({ICONS}/qss/check.svg); }}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled {{ border-color: {LINE_SOFT}; background: {BG}; }}
QCheckBox::indicator:checked:disabled {{ background: {ACCENT_DIM}; }}
QCheckBox:disabled, QRadioButton:disabled, QLabel:disabled {{ color: {TEXT_FAINT}; }}
/* The transport's Count-in tick box: the whole row is the target, not a 16 px strip. */
TransportBar QCheckBox {{ min-height: {HEIGHT_S}px; }}
/* A round radio with a dot -- it rendered as a filled square, the same as a ticked checkbox. The
   radius must be half the full box (14 + 2 border = 16), and the dot is an image, not a thick border
   (which Qt draws square). */
QRadioButton::indicator {{ border-radius: 8px; }}
QRadioButton::indicator:checked {{
    background: {ACCENT}; border: 1px solid {ACCENT}; border-radius: 8px; image: url({ICONS}/radio_on.svg);
}}
QRadioButton::indicator:checked:disabled {{ background: {ACCENT_DIM}; border-color: {ACCENT_DIM}; }}

QSplitter::handle {{ background: {LINE_SOFT}; }}
QSplitter::handle:hover {{ background: {ACCENT_DIM}; }}

QStatusBar {{ background: {BG_DEEP}; border-top: 1px solid {LINE}; color: {TEXT_DIM}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{
    background: {BG_RAISED}; color: {TEXT};
    border: 1px solid {LINE}; padding: 4px;
}}
QMenuBar {{ background: {BG_DEEP}; }}
QMenuBar::item {{ background: transparent; padding: {SPACE_XS}px {SPACE_S}px; }}
QMenuBar::item:selected {{ background: {BG_HOVER}; }}
QMenu {{ background: {BG_RAISED}; border: 1px solid {LINE}; padding: {SPACE_XS}px 0; }}
QMenu::item {{ padding: 5px {SPACE_XL}px 5px {SPACE_M}px; }}
QMenu::item:selected {{ background: {ACCENT_DIM}; }}
QProgressBar {{
    background: {BG_DEEP}; border: 1px solid {LINE};
    border-radius: 3px; height: 6px; text-align: center;
}}
QProgressBar::chunk {{ background: {ACCENT_DIM}; border-radius: 3px; }}

/* -- States every control needs, set once here (the polish review found fields with no focus or
      hover cue, tool buttons with no pressed state, unstyled menu separators and Qt's white
      scroll-area corner). -- */
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {TEXT_FAINT}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {ACCENT}; }}
QPlainTextEdit, QTextEdit {{
    background: {BG_DEEP}; border: 1px solid {LINE}; border-radius: 4px; padding: 4px;
    selection-background-color: {ACCENT_DIM};
}}
QComboBox QAbstractItemView::item {{ padding: 4px 8px; min-height: 20px; }}
QComboBox QAbstractItemView::item:hover {{ background: {BG_HOVER}; }}
QToolButton:pressed {{ background: {LINE}; }}
QToolButton:disabled {{ color: {TEXT_FAINT}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 4px 8px; }}
QMenu::item:disabled {{ color: {TEXT_FAINT}; }}
QMenu::indicator {{ width: 12px; height: 12px; margin-left: 6px; }}
/* Styling the menu's parts drops Qt's own submenu arrow: draw ours, and leave the shortcut column room. */
QMenu::right-arrow {{ image: url({ICONS}/qss/chevron-right.svg); width: 10px; height: 10px; margin-right: 8px; }}
QMenu::item {{ padding-right: 28px; }}
QMenu::indicator:checked {{ image: url({ICONS}/qss/check.svg); }}
QAbstractItemView {{ outline: none; }}
/* Qt's own focus frame (a white or dotted box inside the button) looked crude: focus is the
   white border, and only when the Tab key got there (see _install_focus_marker): a clicked button used
   to keep a violet outline that looked like "on". */
QPushButton, QToolButton, QCheckBox, QRadioButton {{ outline: none; }}
QPushButton[kbfocus="true"]:focus, QToolButton[kbfocus="true"]:focus {{ border-color: {TEXT}; }}
QListWidget::item:hover, QTreeWidget::item:hover {{ background: {BG_HOVER}; }}
QHeaderView::section:hover {{ color: {TEXT}; }}
QAbstractScrollArea::corner {{ background: {BG_DEEP}; border: none; }}
QScrollBar::handle:vertical:pressed, QScrollBar::handle:horizontal:pressed {{ background: {ACCENT}; }}
QSlider::handle:horizontal:pressed, QSlider::handle:vertical:pressed {{ background: {ACCENT}; }}
QSlider::handle:vertical:hover {{ background: {ACCENT}; }}
QTabBar::tab:disabled {{ color: {TEXT_FAINT}; }}
QToolTip {{ border-radius: 6px; padding: 6px 8px; }}
/* A disabled spin box can't be stepped: no empty arrow column with a divider beside the number. */
QSpinBox::up-button:disabled, QSpinBox::down-button:disabled,
QDoubleSpinBox::up-button:disabled, QDoubleSpinBox::down-button:disabled {{ width: 0px; border: none; }}
"""


def apply(app) -> None:
    # Setting a style sheet re-styles every widget alive; doing it again with the same sheet on a busy app
    # (a long test run keeps thousands of widgets) took minutes for nothing.
    if app.styleSheet() == STYLESHEET:
        return
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, c(BG))
    palette.setColor(QPalette.ColorRole.WindowText, c(TEXT))
    palette.setColor(QPalette.ColorRole.Base, c(BG_DEEP))
    palette.setColor(QPalette.ColorRole.AlternateBase, c(BG))
    palette.setColor(QPalette.ColorRole.Text, c(TEXT))
    palette.setColor(QPalette.ColorRole.Button, c(BG_RAISED))
    palette.setColor(QPalette.ColorRole.ButtonText, c(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, c(ACCENT_DIM))
    palette.setColor(QPalette.ColorRole.HighlightedText, c(TEXT))
    palette.setColor(QPalette.ColorRole.ToolTipBase, c(BG_RAISED))
    palette.setColor(QPalette.ColorRole.ToolTipText, c(TEXT))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)
    _install_tooltip_wrapper(app)
    _install_focus_marker(app)


def _install_focus_marker(app) -> None:
    """Mark a button the keyboard moved to (``kbfocus``), so the stylesheet outlines it. Qt has no
    :focus-visible, and :focus alone also outlined every button just clicked."""
    from PySide6.QtCore import QEvent, QObject, Qt
    from PySide6.QtWidgets import QAbstractButton

    if getattr(app, "_focus_marker", None) is not None:
        return
    by_key = (Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
              Qt.FocusReason.ShortcutFocusReason)

    class _Mark(QObject):
        def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
            kind = event.type()
            if kind in (QEvent.Type.FocusIn, QEvent.Type.FocusOut) and isinstance(obj, QAbstractButton):
                on = kind == QEvent.Type.FocusIn and event.reason() in by_key
                if bool(obj.property("kbfocus")) != on:
                    obj.setProperty("kbfocus", on)
                    obj.style().unpolish(obj)
                    obj.style().polish(obj)
            return False

    app._focus_marker = _Mark(app)
    app.installEventFilter(app._focus_marker)


#: Plain tooltips longer than this are shown as a wrapped paragraph.
TOOLTIP_WRAP_AT = 70


def _has_own_tooltips(obj) -> bool:
    """Widgets of ours that answer tooltip events themselves (a tip per part they draw) keep doing so."""
    return any(cls.__module__.startswith("acapella") and ("event" in cls.__dict__ or "viewportEvent" in cls.__dict__)
               for cls in type(obj).__mro__)


def _install_tooltip_wrapper(app) -> None:
    """Qt shows a plain-text tooltip on one line however long it is: a tip of a few sentences ran off the
    screen. Rich text wraps, so a long plain tip is turned into a paragraph just before it shows."""
    from PySide6.QtCore import QEvent, QObject

    if getattr(app, "_strata_tooltip_wrapper", None) is not None:
        return

    class _Wrap(QObject):
        def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
            if event.type() == QEvent.Type.ToolTip and hasattr(obj, "toolTip") \
                    and not _has_own_tooltips(obj):
                tip = obj.toolTip()
                if tip and len(tip) > TOOLTIP_WRAP_AT and not tip.lstrip().startswith("<"):
                    import html

                    from PySide6.QtWidgets import QToolTip

                    # Shown wrapped; the widget keeps its own plain text (code reads tooltips back).
                    body = html.escape(tip).replace("\n", "<br>")
                    # A table is the one width Qt's rich text honours: ~45-70 characters a line.
                    width = int(min(440, max(260, len(tip) * 2.2)))
                    QToolTip.showText(event.globalPos(),
                                      f"<table width='{width}'><tr><td>{body}</td></tr></table>", obj)
                    return True
            return False

    app._strata_tooltip_wrapper = _Wrap(app)
    app.installEventFilter(app._strata_tooltip_wrapper)
