"""Persona 30 — a see-through desktop checklist for a 30-day change, in three 10-day phases.

- Shows today's day (Day 7 / 30) and which phase you're in.
- Each phase has its own checklist; tick things off every day. A new day starts fresh.
- The 10 dots are the days of this phase: they fill up as you complete days. Click one to fix a past day.
- Type in the box and press Enter to add a habit. Right-click a habit to rename or delete it.
- Double-click a phase name to rename it.
- Drag the top to move it. Right-click anywhere else for options (stay on top, see-through, restart, quit).
"""
import datetime as dt
import json
import os
import sys

from PySide6.QtCore import QPoint, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu,
                               QVBoxLayout, QWidget)

APP = "Persona30"
DATA_DIR = os.path.join(os.path.expanduser("~"), "Library", "Application Support", APP) \
    if sys.platform == "darwin" else os.path.join(os.path.expanduser("~"), "." + APP.lower())
DATA = os.path.join(DATA_DIR, "data.json")
DAYS, PHASE_LEN = 30, 10

ACCENTS = ["#ff8fb8", "#a58bff", "#ffc35a"]      # one color per phase
INK = "#ffffff"
SOFT = "rgba(255,255,255,0.62)"


# ---------------------------------------------------------------- data
def today():
    return dt.date.today()


def load():
    try:
        with open(DATA) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d.setdefault("start", today().isoformat())
    d.setdefault("phases", [{"name": n, "items": []} for n in ("Phase 1 · Reset", "Phase 2 · Build", "Phase 3 · Become")])
    d.setdefault("done", {})          # date -> list of item texts checked that day
    d.setdefault("pos", None)
    d.setdefault("on_top", False)
    d.setdefault("opacity", 0.55)
    # the starter routine (starter.json): added once per version; an updated version replaces the old
    # starter lines but keeps anything you added yourself
    starter = os.path.join(os.path.dirname(os.path.abspath(__file__)), "starter.json")
    try:
        with open(starter, encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = None
    applied = d.get("starter_version", 1 if d.get("starter_applied") else 0)
    if st and applied < st.get("version", 1):
        items = d["phases"][st.get("phase", 0)]["items"]
        old = set(st.get("old_items", [])) | set(d.get("starter_items", []))
        mine = [it for it in items if it not in old and it not in st["items"]]
        items[:] = list(st["items"]) + mine
        d["starter_version"] = st.get("version", 1)
        d["starter_items"] = list(st["items"])
        save(d)
    return d


def save(d):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = DATA + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    os.replace(tmp, DATA)


# ---------------------------------------------------------------- pieces
class DayDots(QWidget):
    """Ten dots for the current phase. Filled by how much of that day's list you finished."""
    picked = Signal(object)

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setFixedHeight(30)
        self.setCursor(Qt.PointingHandCursor)

    def _rects(self):
        w = self.width()
        gap = w / PHASE_LEN
        r = min(10.0, gap * 0.36)
        return [QRectF(gap * i + gap / 2 - r, 15 - r, 2 * r, 2 * r) for i in range(PHASE_LEN)]

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        o = self.owner
        accent = QColor(ACCENTS[o.phase_of(o.view_date)])
        for i, rect in enumerate(self._rects()):
            date = o.phase_start(o.phase_of(o.view_date)) + dt.timedelta(days=i)
            frac = o.fraction(date)
            future = date > today()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 40 if future else 70))
            p.drawEllipse(rect)
            if frac > 0 and not future:
                if frac >= 1:
                    p.setBrush(accent)
                    p.drawEllipse(rect)
                else:                                  # partly done: fill from the bottom
                    path = QPainterPath()
                    path.addEllipse(rect)
                    p.save()
                    p.setClipRect(QRectF(rect.left(), rect.bottom() - rect.height() * frac, rect.width(), rect.height() * frac))
                    p.fillPath(path, accent)
                    p.restore()
            if date == o.view_date:
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(255, 255, 255, 230), 2))
                p.drawEllipse(rect.adjusted(-3, -3, 3, 3))
            elif date == today():
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(255, 255, 255, 120), 1.5, Qt.DashLine))
                p.drawEllipse(rect.adjusted(-3, -3, 3, 3))

    def mousePressEvent(self, e):
        o = self.owner
        for i, rect in enumerate(self._rects()):
            if rect.adjusted(-4, -4, 4, 4).contains(e.position()):
                date = o.phase_start(o.phase_of(o.view_date)) + dt.timedelta(days=i)
                if date <= today():
                    self.picked.emit(date)
                return


class PhaseBar(QWidget):
    """Three segments, one per 10-day phase, showing overall progress through the 30 days."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setFixedHeight(8)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        o = self.owner
        w, gap = self.width(), 6
        seg = (w - 2 * gap) / 3
        day = o.day_number(today())
        for k in range(3):
            x = k * (seg + gap)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 50))
            p.drawRoundedRect(QRectF(x, 0, seg, 8), 4, 4)
            filled = min(max(day - k * PHASE_LEN, 0), PHASE_LEN) / PHASE_LEN
            if filled > 0:
                p.setBrush(QColor(ACCENTS[k]))
                p.drawRoundedRect(QRectF(x, 0, seg * filled, 8), 4, 4)


class Item(QWidget):
    toggled = Signal(str)
    menu = Signal(str, QPoint)

    def __init__(self, text, checked, accent):
        super().__init__()
        self.text, self.checked, self.accent = text, checked, accent
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(30)
        self.hover = False

    def _font(self):
        f = QFont(self.font())
        f.setPointSizeF(13)
        return f

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        fm = QFontMetrics(self._font())
        r = fm.boundingRect(QRect(0, 0, max(50, w - 42), 2000), Qt.TextWordWrap, self.text)
        return max(30, r.height() + 12)

    def sizeHint(self):
        return QSize(280, self.heightForWidth(280))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height()
        if self.hover:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 25))
            p.drawRoundedRect(QRectF(0, 0, self.width(), h), 8, 8)
        box = QRectF(8, h / 2 - 9, 18, 18)
        if self.checked:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(self.accent))
            p.drawEllipse(box)
            pen = QPen(QColor("#ffffff"), 2.2)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawPolyline([box.topLeft() + QPoint(5, 9), box.topLeft() + QPoint(8, 12), box.topLeft() + QPoint(13, 6)])
        else:
            p.setPen(QPen(QColor(255, 255, 255, 170), 1.6))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(box)
        f = self._font()
        f.setStrikeOut(self.checked)
        p.setFont(f)
        p.setPen(QColor(255, 255, 255, 140 if self.checked else 240))
        p.drawText(QRectF(36, 0, self.width() - 42, h), Qt.AlignVCenter | Qt.TextWordWrap, self.text)

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.toggled.emit(self.text)

    def contextMenuEvent(self, e):
        self.menu.emit(self.text, e.globalPos())


# ---------------------------------------------------------------- the widget
class Widget(QWidget):
    def __init__(self):
        super().__init__()
        self.d = load()
        self.view_date = today()
        self.drag = None
        self.setWindowTitle(APP)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._apply_flags()
        self.setFixedWidth(340)

        self.panel = QFrame(self)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.panel)
        lay = QVBoxLayout(self.panel)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        top = QHBoxLayout()
        self.day_lbl = QLabel()
        self.day_lbl.setStyleSheet(f"color:{INK}; font-size:22px; font-weight:700;")
        self.streak_lbl = QLabel()
        self.streak_lbl.setStyleSheet(f"color:{SOFT}; font-size:12px;")
        top.addWidget(self.day_lbl)
        top.addStretch()
        top.addWidget(self.streak_lbl)
        lay.addLayout(top)

        self.phase_lbl = QLabel()
        self.phase_lbl.setStyleSheet("font-size:13px; font-weight:600;")
        self.phase_lbl.setToolTip("Double-click to rename this phase")
        self.phase_lbl.mouseDoubleClickEvent = lambda e: self.rename_phase()
        lay.addWidget(self.phase_lbl)
        self.bar = PhaseBar(self)
        lay.addWidget(self.bar)
        self.dots = DayDots(self)
        self.dots.picked.connect(self.pick_day)
        lay.addWidget(self.dots)
        self.view_lbl = QLabel()
        self.view_lbl.setStyleSheet(f"color:{SOFT}; font-size:11px;")
        lay.addWidget(self.view_lbl)

        self.items_box = QVBoxLayout()
        self.items_box.setSpacing(2)
        lay.addLayout(self.items_box)

        self.entry = QLineEdit()
        self.entry.setPlaceholderText("+ add a habit, press Enter")
        self.entry.setStyleSheet("QLineEdit{background:rgba(255,255,255,0.12); border:1px solid rgba(255,255,255,0.18);"
                                 "border-radius:9px; padding:6px 10px; color:white; font-size:13px;}"
                                 "QLineEdit:focus{border:1px solid rgba(255,255,255,0.45);}")
        self.entry.returnPressed.connect(self.add_item)
        lay.addWidget(self.entry)

        self.msg = QLabel()
        self.msg.setAlignment(Qt.AlignCenter)
        self.msg.setStyleSheet(f"color:{INK}; font-size:12px;")
        lay.addWidget(self.msg)

        self.refresh()
        if self.d["pos"]:
            self.move(*self.d["pos"])
        else:
            scr = QApplication.primaryScreen().availableGeometry()
            self.move(scr.right() - 340, scr.top() + 40)
        # roll over to a new day at midnight (checks every minute)
        self.last_day = today()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(60_000)

    # ---------- dates
    def start(self):
        return dt.date.fromisoformat(self.d["start"])

    def day_number(self, date):
        return (date - self.start()).days + 1

    def phase_of(self, date):
        return int(min(max(self.day_number(date) - 1, 0), DAYS - 1) // PHASE_LEN)

    def phase_start(self, k):
        return self.start() + dt.timedelta(days=k * PHASE_LEN)

    def items_for(self, date):
        k = self.phase_of(date)
        ph = self.d["phases"][k]
        if not ph["items"] and k > 0 and self.d["phases"][k - 1]["items"] and date <= today():
            ph["items"] = list(self.d["phases"][k - 1]["items"])   # new phase starts with last phase's list
            save(self.d)
        return ph["items"]

    def fraction(self, date):
        items = self.items_for(date)
        if not items:
            return 0.0
        done = set(self.d["done"].get(date.isoformat(), []))
        return sum(1 for i in items if i in done) / len(items)

    def streak(self):
        n, date = 0, today()
        if self.fraction(date) < 1:
            date -= dt.timedelta(days=1)
        while date >= self.start() and self.fraction(date) >= 1:
            n += 1
            date -= dt.timedelta(days=1)
        return n

    # ---------- look
    def _apply_flags(self):
        flags = Qt.FramelessWindowHint | Qt.Tool
        flags |= Qt.WindowStaysOnTopHint if self.d["on_top"] else Qt.WindowStaysOnBottomHint
        self.setWindowFlags(flags)

    def refresh(self):
        n = self.day_number(today())
        k = self.phase_of(self.view_date)
        accent = ACCENTS[k]
        a = self.d["opacity"]
        self.panel.setStyleSheet(f"QFrame{{background:rgba(28,24,40,{a}); border:1px solid rgba(255,255,255,0.22);"
                                 f"border-radius:18px;}} QLabel{{background:transparent; border:none;}}")
        if n > DAYS:
            self.day_lbl.setText("30 / 30 ✓")
        elif n < 1:
            self.day_lbl.setText(f"Starts in {1 - n}d")
        else:
            self.day_lbl.setText(f"Day {n} / {DAYS}")
        s = self.streak()
        self.streak_lbl.setText(f"🔥 {s} day streak" if s else "")
        ph = self.d["phases"][k]
        p0 = k * PHASE_LEN + 1
        self.phase_lbl.setText(f"<span style='color:{accent}'>{ph['name']}</span>"
                               f"<span style='color:{SOFT}; font-weight:400'>  · days {p0}–{p0 + PHASE_LEN - 1}</span>")
        if self.view_date != today():
            self.view_lbl.setText(f"Editing Day {self.day_number(self.view_date)} ({self.view_date:%b %-d}) · click today's dot to go back")
            self.view_lbl.show()
        else:
            self.view_lbl.hide()
        while self.items_box.count():
            w = self.items_box.takeAt(0).widget()
            if w:
                w.deleteLater()
        done = set(self.d["done"].get(self.view_date.isoformat(), []))
        items = self.items_for(self.view_date)
        for text in items:
            it = Item(text, text in done, accent)
            it.toggled.connect(self.toggle)
            it.menu.connect(self.item_menu)
            self.items_box.addWidget(it)
        if not items:
            hint = QLabel("No habits yet. Add what the new you does every day ↓")
            hint.setWordWrap(True)
            hint.setStyleSheet(f"color:{SOFT}; font-size:12px; padding:4px 2px;")
            self.items_box.addWidget(hint)
        f = self.fraction(self.view_date)
        if items and f >= 1:
            self.msg.setText("All done today ✨ the new you showed up." if self.view_date == today() else "Day complete ✓")
        elif items:
            left = len(items) - sum(1 for i in items if i in done)
            self.msg.setText(f"{left} to go")
        else:
            self.msg.setText("")
        self.bar.update()
        self.dots.update()
        self.adjustSize()

    # ---------- actions
    def toggle(self, text):
        key = self.view_date.isoformat()
        done = self.d["done"].setdefault(key, [])
        if text in done:
            done.remove(text)
        else:
            done.append(text)
        save(self.d)
        self.refresh()

    def add_item(self):
        text = self.entry.text().strip()
        self.entry.clear()
        items = self.items_for(self.view_date)
        if text and text not in items:
            items.append(text)
            save(self.d)
            self.refresh()

    def item_menu(self, text, pos):
        m = QMenu(self)
        ren, rem = m.addAction("Rename…"), m.addAction("Delete")
        up, down = m.addAction("Move up"), m.addAction("Move down")
        act = m.exec(pos)
        items = self.items_for(self.view_date)
        i = items.index(text)
        if act == ren:
            new, ok = QInputDialog.getText(self, APP, "Rename habit:", text=text)
            new = new.strip()
            if ok and new and new not in items:
                items[i] = new
                for lst in self.d["done"].values():
                    if text in lst:
                        lst[lst.index(text)] = new
        elif act == rem:
            items.pop(i)
        elif act == up and i > 0:
            items[i - 1], items[i] = items[i], items[i - 1]
        elif act == down and i < len(items) - 1:
            items[i + 1], items[i] = items[i], items[i + 1]
        save(self.d)
        self.refresh()

    def rename_phase(self):
        k = self.phase_of(self.view_date)
        new, ok = QInputDialog.getText(self, APP, f"Name for phase {k + 1}:", text=self.d["phases"][k]["name"])
        if ok and new.strip():
            self.d["phases"][k]["name"] = new.strip()
            save(self.d)
            self.refresh()

    def pick_day(self, date):
        self.view_date = date
        self.refresh()

    def tick(self):
        if today() != self.last_day:
            self.last_day = today()
            self.view_date = today()
            self.refresh()

    # ---------- window behaviour
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self.drag is not None and e.buttons() & Qt.LeftButton:
            self.move(e.globalPosition().toPoint() - self.drag)

    def mouseReleaseEvent(self, e):
        if self.drag is not None:
            self.drag = None
            self.d["pos"] = [self.x(), self.y()]
            save(self.d)

    def contextMenuEvent(self, e):
        m = QMenu(self)
        top = QAction("Always on top", m, checkable=True, checked=self.d["on_top"])
        m.addAction(top)
        clear = m.addAction("More see-through")
        solid = m.addAction("Less see-through")
        m.addSeparator()
        restart = m.addAction("Restart the 30 days from today…")
        m.addSeparator()
        quit_ = m.addAction("Quit (comes back when you log in)")
        act = m.exec(e.globalPos())
        if act == top:
            self.d["on_top"] = top.isChecked()
            self._apply_flags()
            self.show()
            join_all_spaces(self)
        elif act == clear:
            self.d["opacity"] = max(0.15, self.d["opacity"] - 0.1)
        elif act == solid:
            self.d["opacity"] = min(0.95, self.d["opacity"] + 0.1)
        elif act == restart:
            ok = QInputDialog.getText(self, APP, "Type RESTART to start Day 1 today (your habits are kept):")
            if ok[1] and ok[0].strip().upper() == "RESTART":
                self.d["start"] = today().isoformat()
                self.d["done"] = {}
                self.view_date = today()
        elif act == quit_:
            QApplication.quit()
            return
        save(self.d)
        self.refresh()


def hide_dock_icon():
    """Run like a widget: no Dock icon, no app switcher entry (needs pyobjc on macOS)."""
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApplication
        NSApplication.sharedApplication().setActivationPolicy_(1)   # accessory
    except Exception:
        pass


def join_all_spaces(w):
    """Show on every desktop Space, and stay put when you switch Spaces."""
    if sys.platform != "darwin":
        return
    try:
        import objc
        view = objc.objc_object(c_void_p=int(w.winId()))
        view.window().setCollectionBehavior_((1 << 0) | (1 << 4))  # canJoinAllSpaces | stationary
    except Exception:
        pass


def main():
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    hide_dock_icon()
    w = Widget()
    w.show()
    join_all_spaces(w)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
