"""A bounded numeric control for the terminal."""

from math import exp, log

from rich.text import Text
from textual.binding import Binding
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget


class Slider(Widget, can_focus=True):
    ALLOW_SELECT = False
    DEFAULT_CSS = """
    Slider { height: 3; padding: 0 1; }
    Slider.-compact { height: 2; }
    Slider:hover { background: #1a1934; }
    Slider:focus { background: #282047; }
    """
    BINDINGS = [
        Binding("left", "step(-1)", show=False),
        Binding("right", "step(1)", show=False),
        Binding("pagedown", "jump(-1)", show=False),
        Binding("pageup", "jump(1)", show=False),
        Binding("home", "minimum", show=False),
        Binding("end", "maximum", show=False),
        Binding("r", "recommended", "Recommended"),
    ]
    value = reactive(0.0)

    class Changed(Message):
        def __init__(self, slider, value):
            super().__init__()
            self.slider = slider
            self.value = value

    def __init__(self, title, value, minimum, maximum, *, integer, id, recommended=None,
                 step=None, unit="", scale=1, special=None, logarithmic=False, description="", short_title=None,
                 compact=False):
        super().__init__(id=id, classes="-compact" if compact else "")
        self.compact = compact
        self.title = title
        self.short_title = short_title
        self.minimum = minimum
        self.maximum = maximum
        self.integer = integer
        self.recommended = recommended
        self.step = step or (1 if integer else 0.01)
        self.unit = unit
        self.scale = scale
        self.special = special or {}
        self.logarithmic = logarithmic
        self.value = value
        reference = (f"{self._label(minimum)} to {self._label(maximum)}"
                     + (f"  ·  R resets to {self._label(recommended)}" if recommended is not None else ""))
        self.tooltip = f"{description}\n\n{reference}" if description else reference

    def _label(self, value):
        return self.special.get(value, f"{value * self.scale:g}{self.unit}")

    def _fraction(self, value):
        value = min(self.maximum, max(self.minimum, value))
        if self.logarithmic:
            return log(value / self.minimum) / log(self.maximum / self.minimum)
        return (value - self.minimum) / (self.maximum - self.minimum)

    def render(self):
        width = max(1, self.content_size.width)
        thumb = round(self._fraction(self.value) * (width - 1))
        marker = None if self.recommended is None else round(self._fraction(self.recommended) * (width - 1))
        value = self._label(self.value)
        title_width = max(0, width - len(value) - 1)
        title = self.title if len(self.title) <= title_width else self.short_title or self.title
        title = title[:title_width]
        text = Text(no_wrap=True, overflow="crop")
        text.append(title.ljust(max(0, width - len(value))))
        text.append(value, style="bold #69efff")
        text.append("\n")
        for index in range(width):
            if index == thumb:
                text.append("◆", style="bold #a0f6ff")
            elif index == marker:
                text.append("┿", style="bold #ff72cb")
            else:
                text.append("━" if index < thumb else "─", style="#32c9e3" if index < thumb else "#544b79")
        if self.compact:
            return text
        low, high = self._label(self.minimum), self._label(self.maximum)
        text.append("\n" + low, style="#948eae")
        space = max(0, width - len(low) - len(high))
        recommended = "" if self.recommended is None else f"┿ {self._label(self.recommended)}"
        if recommended and len(recommended) + 2 <= space:
            gap = space - len(recommended)
            text.append(" " * (gap // 2) + recommended, style="#c583b9")
            space = gap - gap // 2
        text.append(" " * space + high, style="#948eae")
        return text

    def _adjust(self, value):
        value = min(self.maximum, max(self.minimum, value))
        value = round(value) if self.integer else round(value, 2)
        if value != self.value:
            self.value = value
            self.post_message(self.Changed(self, value))

    def action_step(self, direction):
        self._adjust(self.value + direction * self.step)

    def action_jump(self, direction):
        if self.logarithmic:
            self._point_fraction(self._fraction(self.value) + direction * 0.1)
            return
        span = (self.maximum - self.minimum) / 10
        self._adjust(self.value + direction * (max(1, round(span)) if self.integer else span))

    def action_minimum(self):
        self._adjust(self.minimum)

    def action_maximum(self):
        self._adjust(self.maximum)

    def action_recommended(self):
        if self.recommended is not None:
            self._adjust(self.recommended)

    def _point_fraction(self, fraction):
        fraction = min(1, max(0, fraction))
        if self.logarithmic:
            self._adjust(self.minimum * exp(fraction * log(self.maximum / self.minimum)))
        else:
            self._adjust(self.minimum + fraction * (self.maximum - self.minimum))

    def _point(self, x):
        self._point_fraction(x / max(1, self.content_size.width - 1))

    def on_mouse_down(self, event):
        offset = event.get_content_offset_capture(self)
        if event.button == 1 and offset.y == 1:
            event.stop()
            self.focus()
            self.capture_mouse()
            self._point(offset.x)

    def on_mouse_move(self, event):
        if self.app.mouse_captured is self:
            event.stop()
            self._point(event.get_content_offset_capture(self).x)

    def on_mouse_up(self, event):
        if event.button == 1 and self.app.mouse_captured is self:
            event.stop()
            self._point(event.get_content_offset_capture(self).x)
            self.release_mouse()
