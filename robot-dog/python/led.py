"""LED matrix message queue. Pure Python.

The sketch shows one text at a time (short text still, long text scrolls
once). This queue plays messages one after another so a status word like
"SUCCESS" doesn't cut off the message before it. The main loop calls
due(now) every tick and sends whatever it returns with Bridge.call("led_text").
"""
from collections import deque

MATRIX_W = 13
CHAR_W = 5                 # must match the sketch's Font_5x7 advance
SCROLL_STEP_S = 0.090      # must match SCROLL_STEP_MS in the sketch
STILL_HOLD_S = 1.5         # how long a short (non-scrolling) text counts as "showing"


def clean(text, limit=60):
    """Printable ASCII only (the font has nothing else)."""
    text = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(text))
    return " ".join(text.split())[:limit]


def duration(text):
    w = len(text) * CHAR_W
    if w <= MATRIX_W:
        return STILL_HOLD_S
    return (MATRIX_W + w + 1) * SCROLL_STEP_S + 0.2


class LedQueue:
    def __init__(self, maxlen=6):
        self.q = deque(maxlen=maxlen)
        self.busy_until = 0.0

    def push(self, text, now):
        """Queue text; returns the estimated time it will have finished showing."""
        text = clean(text)
        if not text:
            return now
        self.q.append(text)
        t = max(now, self.busy_until)
        for item in self.q:
            t += duration(item)
        return t

    def due(self, now):
        """Next text to send to the matrix, or None."""
        if self.q and now >= self.busy_until:
            text = self.q.popleft()
            self.busy_until = now + duration(text)
            return text
        return None

    def clear(self):
        self.q.clear()
        self.busy_until = 0.0
