#!/usr/bin/env python3
"""
FM Radio UI
============
AC Delco-inspired interface for the FM Stereo Receiver.
Run this file, not fm_stereo.py directly.

Usage:
    python fm_radio_ui.py
    python fm_radio_ui.py --freq 90.1e6
    python fm_radio_ui.py --freq 90.1e6 --no-agc --gain 7.7
    python fm_radio_ui.py --log drive.csv
"""

import argparse
import datetime
import json
import math
import re
import os
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import traceback
from collections import deque
from tkinter import ttk
import numpy as np
from PIL import Image, ImageEnhance, ImageTk

# Import the GNU Radio backend
from fm_stereo import FMStereoReceiver, pi_call_candidates
try:                                     # AM band (and C-QUAM AM stereo)
    from am_receiver import AMReceiver
    _AM_ERR = None
except Exception as _e:
    AMReceiver, _AM_ERR = None, str(_e)
try:                                     # cassette deck: needs miniaudio + sounddevice
    import tape_deck
    _TAPE_ERR = None
except Exception as _e:                  # the radio still works without it
    tape_deck, _TAPE_ERR = None, str(_e)


# FM band limits (North America). Channels are the odd tenths 87.5 ... 107.9.
# 87.7 is shown and stored as 87.7; the backend receives it on 87.75 MHz.
FM_MIN = 87.5e6
FM_MAX = 107.9e6
FM_STEP = 0.2e6   # 200 kHz channel spacing
FM_CHANNELS = int(round((FM_MAX - FM_MIN) / FM_STEP)) + 1
AM_MIN  = 530e3
AM_MAX  = 1710e3
AM_STEP = 10e3    # US 10 kHz channels
BANDS   = {'FM': (FM_MIN, FM_MAX, FM_STEP), 'AM': (AM_MIN, AM_MAX, AM_STEP)}

# Seek: stop on a channel whose circle CNR (median of 20 ms windows) clears this.
# 10 dB is roughly "listenable in mono". Lower it to stop on weaker stations.
SEEK_MIN_CNR_DB = 6.0
SEEK_QUICK_N    = 3      # windows for the first look (an empty channel is rejected here)
SEEK_CONFIRM_N  = 8      # windows needed to stop
SEEK_TIMEOUT_S  = 1.0    # move on if a channel produces no measurements
# If seek ever skips stations you can tune by hand, the dongle's retune latency
# is longer than the backend's TUNE_SETTLE_S (0.15 s); raise that a little.

# RDS dot-matrix display
RDS_CHARS       = 12     # characters across
RDS_DOT_PITCH   = 3      # pixels from dot to dot
RDS_DOT_SIZE    = 2      # pixels per dot
RDS_DOT_ON      = '#00e8cc'
RDS_DOT_OFF     = '#0d2623'   # faint unlit grid; '#0a0f0e' hides it
RDS_PS_HOLD_S   = 6.0    # show the station name this long before scrolling RadioText
RDS_SCROLL_S    = 0.25   # RadioText scroll step (one character)

# VFD legends right of the digits, laid out like the '89 Delco:
#     AM   MW   LW
#     SCAN      50
#     FM   STEREO
# Every legend is printed on the glass, so unlit ones stay faintly visible
# (ghosts, like the real display in sunlight). AM, MW, LW and 50 never light.
# The three rows line up with the top, middle and bottom of the LED digits.
LEGEND_FONT  = 'Eurostile'
LEGEND_SIZE  = 10           # shrinks automatically if the digits are too short
LEGEND_LIT   = '#00e8cc'
LEGEND_GHOST = '#0f2a27'    # '#0a0f0e' hides unlit legends entirely

# Faceplate printing above the buttons
FACE_FONT  = ('Eurostile', 9, 'bold')
FACE_FG    = '#9a9a9a'
FACE_ARMED = '#ff8800'      # SET armed

# Silver push buttons (drawn, not images): face gradient top -> bottom per tint
BUTTON_TINTS = {
    None:    ('#f2f2f2', '#a4a4a4'),     # brushed silver
    'amber': ('#ffdca6', '#c4862a'),     # SET armed
    'green': ('#cdf3da', '#4f9f6a'),     # AGC on
}
BUTTON_TRIM   = '#000000'
BUTTON_BRUSH  = 0.11                     # strength of the brushed-aluminium grain (0 = smooth)
BUTTON_INK    = '#202020'                # arrows / numbers on the faces
BUTTON_BIG    = (62, 34)                 # seek / tune / scan
BUTTON_SMALL  = (56, 24)                 # ADV window
BUTTON_ROW    = (50, 24)                 # ADV
# Faceplate push buttons, as on the Delco: thin, square, black edge
BTN_SCAN      = (44, 11)                 # SCAN / SEEK
BTN_PRESET    = (36, 11)
BTN_SET       = (14, 12)                 # almost square
BTN_DNR       = (14, 13)                 # square
BTN_PWR       = (13, 27)                 # tall
TRANSPORT_H   = 30                       # rewind / STOP EJECT / fast forward height
DISPLAY_EXTRA = 120                      # empty glass left of the display contents
DISPLAY_RIGHT = 40                       # ...and right of the STEREO / SET legends
DOOR_H        = 40                       # cassette door, framed AUTO REVERSE section
DOOR_TAB_H    = 18                       # the lip under it, as wide as the transport keys
BADGE_SIZE    = (46, 17)                 # the white rectangle over the cassette door
BADGE_FONT    = ('Cairo', 9, 'bold')      # badge text (ADV); falls back if Cairo isn't installed
POWER_SLEEP_S = 60                       # PWR off: mute now, stop the flowgraph after this
DNR_SQUEEZE   = 0.75                     # Broadway, condensed to this width

# Concentric knobs (drawn), modelled on the '89 Delco: spun-aluminium cap
# (turns and pushes, no pointer) inside a smooth black "O" ring with a tab
# that swings along a printed scale on the left.
KNOB_SIZE     = 79                       # outer diameter of the ring
KNOB_CAP_FRAC = 0.72                     # cap diameter / ring diameter
KNOB_RING     = '#0e0e0e'
KNOB_RING_EDGE = '#5a5a5a'
KNOB_SPUN     = ('#565656', '#f4f4f4')   # spun aluminium: dark streak -> bright streak
KNOB_LIGHT_DEG = 20                      # where the bright streaks sit
TAB_SWING     = 40.0                     # degrees each way from the 9 o'clock rest
TUNE_DETENT   = 15.0                     # degrees of drag per channel
WHEEL_DEG     = 15.0                     # degrees per mouse-wheel notch

# Volume / balance / fader (shown on the dot matrix while turning)
VOLUME_STEPS   = 30
VOLUME_DEFAULT = 26
VOLUME_DB_STEP = 1.5                     # dB per volume step (step 30 = unity)
BAL_STEPS      = 10                      # each side of centre
MSG_HOLD_S     = 1.5
PRESET_NUMBERS = False                   # blank preset faces, like the Delco; True = 1..4

# Advanced window spectrum
SPEC_W, SPEC_H  = 512, 190
SPEC_RANGE_DB   = 70                     # dB shown top to bottom
SPEC_AVG        = 0.35                   # smoothing (0..1, higher = faster)

# Clock and scan
CLOCK_FREQ_HOLD_S = 5.0     # in clock mode, show the frequency this long after tuning
SCAN_DWELL_S      = 5.0     # scan: listen this long on each station
SET_TIMEOUT_S     = 10.0    # SET gives up if no preset is chosen

# Tone sliders
TONE_RANGE_DB  = 12         # +/- dB (matches the backend)
TONE_DETENT_DB = 1          # snaps to 0 within this while dragging

# Constellation (ADV window)
CONST_SIZE  = 180           # pixels, each of the before / after scopes
CONST_DECAY = 0.82          # phosphor persistence per frame (0..1)

# Night mode: automatic switching at local sunset / sunrise (Atlanta by default)
NIGHT_LAT, NIGHT_LON = 33.74, -84.37

# Day / night (headlights) palettes. Every drawn widget reads THEME when it
# draws, so switching is just "swap the palette and repaint". At night the
# display dims and the faceplate printing glows a warm backlit amber-white.
DAY = dict(
    vfd_lit='#00e8cc', vfd_ghost='#0f2a27', dot_on='#00e8cc', dot_off='#0d2623', led=1.0,
    plate='#1a1a1a', door_print='#d6d6d6', badge='#e8e8e8',
    pwr='#e2782b', arrow_on='#ffaa1e', arrow_off='#5c5638', door='#121212', door_edge='#8a8a8a',
    face='#d6d6d6', tints={None: ('#f2f2f2', '#a4a4a4'), 'amber': ('#ffdca6', '#c4862a'),
                           'green': ('#cdf3da', '#4f9f6a')},
    ink='#202020', bevel=('#ffffff', '#6a6a6a'), bevel_down=('#7a7a7a', '#e0e0e0'),
    spun=('#565656', '#f4f4f4'), lathe='#9a9a9a', ring_edge='#5a5a5a', slot='#050505',
    hint_fill='#222222', hint_edge='#2f2f2f', hint_ink='#5e5e5e')
NIGHT = dict(
    vfd_lit='#00826f', vfd_ghost='#071512', dot_on='#00826f', dot_off='#071311', led=0.45,
    plate='#000000', door_print='#3a3a3a', badge='#3a3a3a',
    pwr='#b8622a', arrow_on='#c7841a', arrow_off='#36321f', door='#0c0c0c', door_edge='#2e2e2e',
    face='#c99b5e', tints={None: ('#8e8e8e', '#4c4c4c'), 'amber': ('#8f7a58', '#5a4322'),
                           'green': ('#71907c', '#2f5c3e')},
    ink='#161616', bevel=('#a6a6a6', '#383838'), bevel_down=('#444444', '#8a8a8a'),
    spun=('#2c2c2c', '#8e8e8e'), lathe='#555555', ring_edge='#343434', slot='#030303',
    hint_fill='#060606', hint_edge='#141414', hint_ink='#2c2c2c')
THEME = dict(DAY)


def _font_file(*names):
    """Path to an installed TrueType font, or None."""
    dirs = [os.path.join(os.environ.get('WINDIR', r'C:\Windows'), 'Fonts'),
            os.path.expanduser('~/AppData/Local/Microsoft/Windows/Fonts'),
            '/usr/share/fonts/truetype', os.path.expanduser('~/.fonts')]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p
    return None


def condensed_text(text, colour, px=13, squeeze=DNR_SQUEEZE, bg=None):
    """Render text in Broadway and squeeze it horizontally (the Delco DNR
    lettering is a narrow Broadway-like face). None if Broadway isn't installed."""
    path = _font_file('BROADW.TTF', 'broadw.ttf', 'Broadway.ttf')
    if not path:
        return None
    from PIL import ImageDraw, ImageFont
    f = ImageFont.truetype(path, px)
    l, t, r, b = f.getbbox(text)
    im = Image.new('RGB', (r - l + 2, b - t + 2), bg or THEME['plate'])
    ImageDraw.Draw(im).text((1 - l, 1 - t), text, font=f, fill=colour)
    im = im.resize((max(1, int(im.width * squeeze)), im.height), Image.LANCZOS)
    return ImageTk.PhotoImage(im)


def sun_times(day, lat=NIGHT_LAT, lon=NIGHT_LON):
    """Local sunrise and sunset as datetimes for a date (NOAA algorithm,
    offline, accurate to a minute or two). Returns (None, None) at the poles."""
    n = day.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
           - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
           - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    c = (math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(dec))
         - math.tan(la) * math.tan(dec))
    if abs(c) > 1:
        return None, None
    ha = math.degrees(math.acos(c))
    utc_off = datetime.datetime.now().astimezone().utcoffset().total_seconds() / 60
    noon = 720 - 4 * lon - eqt + utc_off                     # minutes after local midnight
    base = datetime.datetime.combine(day, datetime.time())
    return (base + datetime.timedelta(minutes=noon - 4 * ha),
            base + datetime.timedelta(minutes=noon + 4 * ha))


# Directory containing led_0.png … led_9.png (same folder as this script)
_ASSET_DIR = os.path.dirname(os.path.abspath(__file__))

# Remembered settings (presets, last station, volume...). Next to the script;
# if that folder isn't writable, the user's home folder is used instead.
SETTINGS_NAME     = 'fm_radio_settings.json'
SETTINGS_FALLBACK = os.path.join(os.path.expanduser('~'), '.' + SETTINGS_NAME)


# ---------------------------------------------------------------------------
# AC Delco-style LED digit display
# ---------------------------------------------------------------------------
# Uses the hand-drawn led_0..9 PNG images, scaled with nearest-neighbour so
# the pixel structure stays crisp.  The decimal point is a canvas oval in the
# gap zone to the right of each digit cell.
# ---------------------------------------------------------------------------

class LedDisplay(tk.Canvas):
    """
    Image-based LED digit display using the hand-drawn led_N.png assets.

    Parameters
    ----------
    parent     : tk parent widget
    num_digits : number of digit slots
    scale      : upscale factor applied with nearest-neighbour resampling.
                 2 = 2x pixel-perfect; 1.25 = 125% etc.
    gap        : gap in pixels between digit cells
    dp_size    : diameter of the decimal-point dot (pixels)
    bg         : canvas / bezel background colour
    asset_dir  : directory containing led_0.png through led_9.png
    """

    _DIGITS = '0123456789'

    def __init__(self, parent, num_digits=4, scale=1, gap=4,
                 dp_size=5, bg='#0a0f0e', asset_dir=_ASSET_DIR, **kwargs):

        self._num_digits = num_digits
        self._scale      = scale
        self._gap        = gap
        self._dp_size    = dp_size
        self._bg         = bg

        src = Image.open(os.path.join(asset_dir, 'led_0.png')).convert('RGBA')
        sw = max(1, round(src.width  * scale))
        sh = max(1, round(src.height * scale))
        self._dw = sw
        self._dh = sh

        # Load and scale all 10 digit images onto a solid background, plus a
        # dimmed set for night mode
        bg_rgba = (10, 15, 14, 255)
        self._img_sets = {}
        for level in sorted({DAY['led'], NIGHT['led']}):
            imgs = {}
            for d in self._DIGITS:
                raw    = Image.open(os.path.join(asset_dir, f'led_{d}.png')).convert('RGBA')
                scaled = raw.resize((sw, sh), Image.NEAREST)
                canvas = Image.new('RGBA', (sw, sh), bg_rgba)
                canvas.paste(scaled, mask=scaled.split()[3])
                if level != 1.0:
                    rgb = ImageEnhance.Brightness(canvas.convert('RGB')).enhance(level)
                    canvas = rgb.convert('RGBA')
                imgs[d] = ImageTk.PhotoImage(canvas)
            self._img_sets[level] = imgs
        self._tk_images = self._img_sets[THEME['led']]
        self._last_text, self._colon_on = ' ' * num_digits, False

        blank = Image.new('RGBA', (sw, sh), bg_rgba)
        self._tk_blank = ImageTk.PhotoImage(blank)

        pad     = 8
        dp_slot = dp_size + gap
        cell_w  = sw + dp_slot
        total_w = num_digits * cell_w - gap + pad * 2
        total_h = sh + pad * 2

        super().__init__(parent, width=total_w, height=total_h,
                         bg=bg, highlightthickness=0, **kwargs)

        self._digit_ids = []
        self._dp_ids    = []
        self._teal      = THEME['vfd_lit']

        for i in range(num_digits):
            x = pad + i * cell_w
            y = pad

            iid = self.create_image(x, y, anchor='nw', image=self._tk_blank)
            self._digit_ids.append(iid)

            dpx = x + sw + gap
            dpy = y + sh - dp_size * 3
            dp  = self.create_oval(dpx, dpy, dpx + dp_size, dpy + dp_size,
                                   fill=bg, outline='')
            self._dp_ids.append(dp)

        # Digit geometry, so other widgets (the VFD legends) can line up with it
        self.digit_top    = pad
        self.digit_height = sh

        # Clock colon: two dots in the gap after the second digit
        self._colon_ids = []
        if num_digits >= 4:
            cx = pad + cell_w + sw + gap
            for fy in (0.32, 0.68):
                cy = pad + round(sh * fy) - dp_size // 2
                self._colon_ids.append(self.create_oval(
                    cx, cy, cx + dp_size, cy + dp_size, fill=bg, outline=''))

        self.set_text(' ' * num_digits)

    def set_colon(self, on):
        self._colon_on = on
        for cid in self._colon_ids:
            self.itemconfig(cid, fill=self._teal if on else self._bg)

    def retheme(self):
        """Pick the digit images / dot colour for the current THEME and redraw."""
        self._tk_images = self._img_sets.get(THEME['led'], self._tk_images)
        self._teal = THEME['vfd_lit']
        self.set_text(self._last_text)
        self.set_colon(self._colon_on)

    def set_text(self, text):
        """
        Render a string such as '90.5' or '107.9'.
        A '.' immediately after a digit lights that digit's decimal point
        without consuming a slot.  Left-pads with spaces as needed.
        """
        self._last_text = text
        slots = []
        i = 0
        while i < len(text):
            ch = text[i]
            dp = False
            if i + 1 < len(text) and text[i + 1] == '.':
                dp = True
                i += 2
            else:
                i += 1
            slots.append((ch, dp))

        while len(slots) < self._num_digits:
            slots.insert(0, (' ', False))
        slots = slots[-self._num_digits:]

        for idx, (ch, dp) in enumerate(slots):
            self.itemconfig(self._digit_ids[idx],
                            image=self._tk_images.get(ch, self._tk_blank))
            self.itemconfig(self._dp_ids[idx],
                            fill=self._teal if dp else self._bg)


# ---------------------------------------------------------------------------
# Silver push button with black edge trim, drawn line by line on a canvas
# ---------------------------------------------------------------------------

def _mix(c0, c1, t):
    """Blend two #rrggbb colours, t = 0..1."""
    a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x + (y - x) * t):02x}' for x, y in zip(a, b))


class SilverButton(tk.Canvas):
    """Brushed-aluminium face (fine horizontal grain over a light gradient),
    black trim, slightly rounded corners, and a pressed state (gradient
    flips, legend drops a pixel; the grain stays put, like real metal)."""

    def __init__(self, parent, size=BUTTON_BIG, text='', font=None,
                 command=None, bg='#1a1a1a', radius=4, trim=2):
        w, h = size
        super().__init__(parent, width=w, height=h, bg=bg,
                         highlightthickness=0, bd=0)
        self._bw, self._bh, self._r, self._t = w, h, radius, trim
        self._text = text
        self._font = font or ('Helvetica', 12, 'bold')
        self._command = command
        self._tint = None
        self._pressed = False
        self.bind('<ButtonPress-1>', self._press)
        self.bind('<ButtonRelease-1>', self._release)
        self.bind('<Leave>', lambda e: self._pressed and self._draw(False))
        self.bind('<Enter>', lambda e: self._pressed and self._draw(True))
        self._draw(False)

    def set_tint(self, tint):
        if tint != self._tint:
            self._tint = tint
            self._draw(False)

    def _rounded(self, x0, y0, x1, y1, r, colour_at):
        """Fill a rounded rectangle one horizontal line at a time."""
        h = y1 - y0
        for i in range(h):
            d = min(i, h - 1 - i)                     # distance to top/bottom edge
            inset = r - (r * r - (r - d) ** 2) ** 0.5 if d < r else 0
            inset = int(round(inset))
            self.create_line(x0 + inset, y0 + i, x1 - inset, y0 + i,
                             fill=colour_at(i, i / max(h - 1, 1)))

    @staticmethod
    def _grain(i):
        """Fixed pseudo-random brightness per line, -1..1 (the brushing)."""
        v = math.sin(i * 12.9898 + 4.1414) * 43758.5453
        return 2 * (v - math.floor(v)) - 1

    def _draw(self, down):
        self.delete('all')
        w, h, r, t = self._bw, self._bh, self._r, self._t
        top, bot = THEME['tints'][self._tint]
        if down:
            top, bot = bot, top
        self._rounded(0, 0, w, h, r + 1, lambda i, f: BUTTON_TRIM)

        def face(i, f):
            c = _mix(top, bot, f)
            g = self._grain(i) * BUTTON_BRUSH
            return _mix(c, '#ffffff' if g > 0 else '#000000', abs(g))
        self._rounded(t, t, w - t, h - t, max(r - 1, 1), face)
        hi, lo = THEME['bevel'] if not down else THEME['bevel_down']
        self.create_line(t + r, t, w - t - r, t, fill=hi)            # bevel highlight
        self.create_line(t + r, h - t - 1, w - t - r, h - t - 1, fill=lo)
        if self._text:
            self.create_text(w / 2, h / 2 + (1 if down else 0), text=self._text,
                             font=self._font, fill=THEME['ink'])

    def retheme(self):
        self._draw(False)

    def _press(self, _e):
        self._pressed = True
        self._draw(True)

    def _release(self, e):
        was = self._pressed
        self._pressed = False
        self._draw(False)
        if was and 0 <= e.x < self._bw and 0 <= e.y < self._bh and self._command:
            self._command()


# ---------------------------------------------------------------------------
# Concentric knob drawn on a canvas
# ---------------------------------------------------------------------------

class ConcentricKnob(tk.Canvas):
    """Delco-style concentric knob with its faceplate legends, all drawn:

        VOL -(o)- BAL            <- top legend: cap function, ring function
      R
      <|    [spun cap]           <- tab on the ring swings between the
      L      O ring                  scale letters on the left
        [=] PROG - RCL           <- push function

    Mouse: scroll or drag over the cap turns the cap, over the ring turns the
    ring; a click on the cap without dragging is a push. Callbacks get the
    degrees turned (clockwise positive) and the source: 'wheel' or 'drag'."""

    def __init__(self, parent, cap_name='VOL', ring_name='BAL', push_name='PROG - RCL',
                 scale=('R', 'L'), size=KNOB_SIZE, on_cap=None, on_push=None,
                 on_ring=None, bg='#1a1a1a'):
        self._ro = size / 2 - 2
        self._rc = self._ro * KNOB_CAP_FRAC
        lm, tm = 30, 20                                  # room for scale / legends
        w, h = int(lm + size + 10), int(tm + size + 20)
        super().__init__(parent, width=w, height=h, bg=bg, highlightthickness=0, bd=0)
        self._cx, self._cy = lm + size / 2, tm + size / 2
        self._names = (cap_name, ring_name, push_name, scale)
        self._on_cap, self._on_push, self._on_ring = on_cap, on_push, on_ring
        self.cap_angle = 0.0                             # kept for callers; a spun cap shows no angle
        self.ring_angle = -90.0                          # tab at 9 o'clock = centre
        self._grab, self._last, self._moved, self._down = None, 0.0, 0.0, False
        self._font = tkfont.Font(family='Eurostile', size=8, weight='bold')
        self.bind('<ButtonPress-1>', self._press)
        self.bind('<B1-Motion>', self._motion)
        self.bind('<ButtonRelease-1>', self._release)
        self.bind('<MouseWheel>', lambda e: self._wheel(e, 1 if e.delta > 0 else -1))
        self.bind('<Button-4>', lambda e: self._wheel(e, 1))      # X11 wheel up
        self.bind('<Button-5>', lambda e: self._wheel(e, -1))     # X11 wheel down
        self._draw_static()
        self._draw_cap()
        self._draw_tab()

    def set_angles(self, cap=None, ring=None):
        if cap is not None:
            self.cap_angle = cap
        if ring is not None and ring != self.ring_angle:
            self.ring_angle = ring
            self._draw_tab()

    # -- geometry --
    def _part(self, x, y):
        r = math.hypot(x - self._cx, y - self._cy)
        if r <= self._rc:
            return 'cap'
        if r <= self._ro + 9:                            # ring, including its tab
            return 'ring'
        return None

    def _angle(self, x, y):
        return math.degrees(math.atan2(x - self._cx, -(y - self._cy)))   # 0 = up, clockwise

    def _pt(self, ang, r):
        a = math.radians(ang)
        return self._cx + r * math.sin(a), self._cy - r * math.cos(a)

    # -- mouse --
    def _press(self, e):
        self._grab = self._part(e.x, e.y)
        self._last, self._moved = self._angle(e.x, e.y), 0.0
        if self._grab == 'cap':
            self._down = True
            self._draw_cap()

    def _motion(self, e):
        if not self._grab or math.hypot(e.x - self._cx, e.y - self._cy) < 6:
            return
        a = self._angle(e.x, e.y)
        d = (a - self._last + 180) % 360 - 180
        self._last = a
        self._moved += abs(d)
        if self._down and self._moved > 4:               # a turn, not a push
            self._down = False
            self._draw_cap()
        self._turn(self._grab, d, 'drag')

    def _release(self, _e):
        push = self._grab == 'cap' and self._moved <= 4
        self._grab = None
        if self._down:
            self._down = False
            self._draw_cap()
        if push and self._on_push:
            self._on_push()

    def _wheel(self, e, sign):
        self._turn(self._part(e.x, e.y) or 'cap', sign * WHEEL_DEG, 'wheel')

    def _turn(self, part, deg, src):
        cb = self._on_cap if part == 'cap' else self._on_ring
        if cb:
            cb(deg, src)

    # -- drawing --
    def _draw_static(self):
        cx, cy, ro, rc = self._cx, self._cy, self._ro, self._rc
        cap_name, ring_name, push_name, (top, bottom) = self._names
        f, ink = self._font, THEME['face']

        # top legend:  CAP -(o)- RING
        y = cy - ro - 11
        wl, wr = f.measure(cap_name), f.measure(ring_name)
        total = wl + 6 + 14 + 6 + wr
        x = cx - total / 2
        self.create_text(x, y, text=cap_name, anchor='w', font=f, fill=ink)
        x += wl + 3
        self.create_line(x, y, x + 20, y, fill=ink)
        self.create_oval(x + 6, y - 4, x + 14, y + 4, outline=ink)
        self.create_oval(x + 8.5, y - 1.5, x + 11.5, y + 1.5, fill=ink, outline='')
        self.create_text(x + 23, y, text=ring_name, anchor='w', font=f, fill=ink)

        # bottom legend: push symbol + push function
        y = cy + ro + 11
        tw = f.measure(push_name)
        x = cx - (tw + 14) / 2
        self.create_line(x, y + 4, x + 10, y + 4, fill=ink, width=2)      # base
        self.create_rectangle(x + 2, y - 3, x + 8, y + 1, outline=ink)    # button
        self.create_text(x + 14, y, text=push_name, anchor='w', font=f, fill=ink)

        # scale on the left for the ring tab: top letter, speaker, bottom letter
        sx = cx - ro - 18
        self.create_text(sx, cy - ro * 0.62, text=top, font=f, fill=ink)
        self.create_text(sx, cy + ro * 0.62, text=bottom, font=f, fill=ink)
        self.create_rectangle(sx - 4, cy - 2, sx - 1, cy + 2, outline=ink)
        self.create_polygon(sx - 1, cy - 2, sx + 4, cy - 5, sx + 4, cy + 5, sx - 1, cy + 2,
                            outline=ink, fill='')

        # the O ring
        self.create_oval(cx - ro, cy - ro, cx + ro, cy + ro, fill=KNOB_RING,
                         outline=THEME['ring_edge'], width=1)
        self.create_oval(cx - ro + 3, cy - ro + 3, cx + ro - 3, cy + ro - 3,
                         outline='#262626', width=1)

    def _draw_cap(self):
        """Spun aluminium: radial streaks whose brightness follows the light."""
        self.delete('cap')
        cx, cy, rc = self._cx, self._cy, self._rc
        dark, bright = THEME['spun']
        if self._down:
            dark, bright = _mix(dark, '#000000', 0.25), _mix(bright, '#000000', 0.25)
        self.create_oval(cx - rc - 1, cy - rc - 1, cx + rc + 1, cy + rc + 1,
                         fill='#000000', outline='', tags='cap')
        n = 72
        for k in range(n):
            th = k * 360 / n
            lum = 0.5 + 0.4 * math.cos(math.radians(2 * (th - KNOB_LIGHT_DEG)))
            lum += 0.06 * math.sin(k * 2.399)            # fixed pseudo-random brushing
            self.create_arc(cx - rc, cy - rc, cx + rc, cy + rc, start=90 - th - 360 / n,
                            extent=360 / n + 0.6, style=tk.PIESLICE, outline='',
                            fill=_mix(dark, bright, min(max(lum, 0.0), 1.0)), tags='cap')
        for fr in (0.92, 0.55):                          # faint lathe rings
            r = rc * fr
            self.create_oval(cx - r, cy - r, cx + r, cy + r, outline=THEME['lathe'], tags='cap')
        self.create_oval(cx - rc, cy - rc, cx + rc, cy + rc, outline='#3a3a3a',
                         width=2, tags='cap')
        self.tag_raise('tab')

    def _draw_tab(self):
        self.delete('tab')
        ro, a = self._ro, self.ring_angle
        p = [self._pt(a - 7, ro - 1), self._pt(a - 4, ro + 7),
             self._pt(a + 4, ro + 7), self._pt(a + 7, ro - 1)]
        self.create_polygon(*[c for xy in p for c in xy], fill=KNOB_RING,
                            outline=THEME['ring_edge'], tags='tab')

    def retheme(self):
        self.delete('all')
        self._draw_static()
        self._draw_cap()
        self._draw_tab()


# ---------------------------------------------------------------------------
# Vertical tone slider (Delco style): dark slot, ridged silver cap
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ADV dashboard pieces: tooltips, segmented LED bar meters, annunciator lamps
# ---------------------------------------------------------------------------
DASH_BG      = '#0a0f0e'
DASH_W       = SPEC_W + 40 + 10 + 190      # spectrum + history, the window's content width
SEG_OFF      = '#14211f'
SEG_ON       = {'good': '#3ae070', 'fair': '#f2c232', 'poor': '#ff4b3a', 'help': '#00e8cc'}
LAMP_OFF     = '#18201f'
LAMP_INK_OFF = '#34433f'
SCOPE_FG     = {'before': (255, 150, 50), 'after': (0, 232, 204)}   # amber as received, cyan cleaned up
HIST_BEFORE, HIST_AFTER, HIST_SHADE = '#b8742a', '#00e8cc', '#0e322c'


def _seg_colour(style, f, mark=None):
    """Colour of one meter segment by its position along the bar."""
    if style == 'high':                       # bigger is better
        return SEG_ON['poor'] if f < 0.3 else SEG_ON['fair'] if f < 0.57 else SEG_ON['good']
    if style == 'low':                        # smaller is better
        return SEG_ON['good'] if f < 0.2 else SEG_ON['fair'] if f < 0.45 else SEG_ON['poor']
    if style == 'limit':                      # fine up to the mark, red past it
        return SEG_ON['good'] if f <= (mark or 1.0) else SEG_ON['poor']
    return SEG_ON['help']                     # a helper at work


class Tooltip:
    """One or two sentences of help after a short hover. Works on whole
    widgets, or on regions of a canvas through a lookup(x, y) function."""

    def __init__(self, root):
        self.root, self._tip, self._job, self._cur = root, None, None, None

    def bind(self, widget, text):
        widget.bind('<Enter>', lambda e: self._want(e, text), add='+')
        widget.bind('<Leave>', lambda e: self._want(e, None), add='+')

    def bind_regions(self, canvas, lookup):
        canvas.bind('<Motion>', lambda e: self._want(e, lookup(e.x, e.y)), add='+')
        canvas.bind('<Leave>', lambda e: self._want(e, None), add='+')

    def _want(self, e, text):
        if callable(text):
            text = text()
        if text == self._cur and (self._tip is not None or self._job is not None):
            return
        self._hide()
        self._cur = text
        if text:
            x, y = e.x_root + 14, e.y_root + 16
            self._job = self.root.after(400, lambda: self._show(x, y, text))

    def _show(self, x, y, text):
        self._job = None
        tw = tk.Toplevel(self.root)
        tw.wm_overrideredirect(True)
        try:
            tw.attributes('-topmost', True)
        except tk.TclError:
            pass
        tk.Label(tw, text=text, justify=tk.LEFT, wraplength=320, font=('Helvetica', 9),
                 fg='#e6eeec', bg='#1b2523', padx=9, pady=6, highlightthickness=1,
                 highlightbackground='#3f6f68').pack()
        tw.wm_geometry(f'+{x}+{y}')
        self._tip = tw

    def _hide(self):
        if self._job is not None:
            self.root.after_cancel(self._job)
            self._job = None
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None
        self._cur = None


class MeterPanel(tk.Canvas):
    """Rows of segmented LED bar meters (name, bar, value). Segments take the
    colour of their place on the bar, like a real LED meter; an optional
    white tick marks a limit, and a 'ghost' line can show a second value."""
    NAME_W, VALUE_W, SEGS = 112, 72, 26

    def __init__(self, parent, width, height):
        super().__init__(parent, width=width, height=height, bg=DASH_BG, highlightthickness=0)
        self._pw, self._ph, self._keys, self._ids = width, height, None, {}

    def set_rows(self, rows):
        """rows: (key, name, style, tip, mark) with mark a 0..1 tick or None."""
        keys = [r[0] for r in rows]
        if keys == self._keys:
            return
        self.delete('all')
        self._keys, self._ids = keys, {}
        rh = (self._ph - 8) / max(len(rows), 1)
        x0, x1 = self.NAME_W, self._pw - self.VALUE_W
        sw = (x1 - x0) / self.SEGS
        for i, (key, name, style, tip, mark) in enumerate(rows):
            y = 4 + i * rh
            ym = y + rh / 2
            self.create_text(9, ym, anchor='w', text=name, font=('Helvetica', 8, 'bold'), fill='#8fbfb6')
            segs = [self.create_rectangle(x0 + j * sw + 1, ym - 4, x0 + (j + 1) * sw - 1, ym + 4,
                                          fill=SEG_OFF, outline='') for j in range(self.SEGS)]
            if mark is not None:
                xm = x0 + mark * (x1 - x0)
                self.create_line(xm, ym - 7, xm, ym + 7, fill='#e0e0e0')
            ghost = self.create_line(0, 0, 0, 0, fill='#ffffff', width=2, state='hidden')
            val = self.create_text(self._pw - 8, ym, anchor='e', text='', font=('Courier', 9, 'bold'),
                                   fill='#cfeee8')
            self._ids[key] = dict(segs=segs, lit=-1, ghost=ghost, val=val, ym=ym, x0=x0, x1=x1,
                                  y0=y, y1=y + rh, tip=tip,
                                  cols=[_seg_colour(style, (j + 0.5) / self.SEGS, mark)
                                        for j in range(self.SEGS)])

    def show(self, key, frac, text, ghost=None):
        d = self._ids.get(key)
        if d is None:
            return
        n = int(round(max(0.0, min(1.0, frac)) * self.SEGS))
        if n != d['lit']:
            for j, s in enumerate(d['segs']):
                if d['lit'] < 0 or (j < n) != (j < d['lit']):
                    self.itemconfig(s, fill=d['cols'][j] if j < n else SEG_OFF)
            d['lit'] = n
        if ghost is None:
            self.itemconfig(d['ghost'], state='hidden')
        else:
            xg = d['x0'] + max(0.0, min(1.0, ghost)) * (d['x1'] - d['x0'])
            self.coords(d['ghost'], xg, d['ym'] - 6, xg, d['ym'] + 6)
            self.itemconfig(d['ghost'], state='normal')
        self.itemconfig(d['val'], text=text)

    def tip_at(self, x, y):
        for d in self._ids.values():
            if d['y0'] <= y < d['y1']:
                return d['tip']
        return None


class SignalBars(tk.Canvas):
    """Cell-phone style bars: the overall signal, strength and quality together."""
    N = 5

    def __init__(self, parent):
        super().__init__(parent, width=64, height=52, bg=DASH_BG, highlightthickness=0)
        self._bars = []
        for i in range(self.N):
            x, hgt = 5 + i * 11, 8 + i * 7
            self._bars.append(self.create_rectangle(x, 40 - hgt, x + 8, 40, fill=SEG_OFF, outline=''))
        self._cap = self.create_text(32, 47, text='', font=('Helvetica', 7, 'bold'), fill='#6f9f98')
        self._state = None

    def show(self, n, grade, caption):
        col = SEG_ON.get(grade, SEG_OFF)
        if (n, col, caption) == self._state:
            return
        self._state = (n, col, caption)
        for i, b in enumerate(self._bars):
            self.itemconfig(b, fill=col if i < n else SEG_OFF)
        self.itemconfig(self._cap, text=caption)


class LampStrip(tk.Canvas):
    """Annunciator lamps, two rows, lit in their own colour when active."""
    LW, LH, COLS = 68, 17, 4

    def __init__(self, parent):
        super().__init__(parent, width=self.COLS * (self.LW + 4) + 2, height=2 * (self.LH + 4) + 2,
                         bg=DASH_BG, highlightthickness=0)
        self._keys, self._ids = None, {}

    def set_lamps(self, lamps):
        """lamps: (key, label, colour, tip)."""
        keys = [l[0] for l in lamps]
        if keys == self._keys:
            return
        self.delete('all')
        self._keys, self._ids = keys, {}
        for i, (key, label, colour, tip) in enumerate(lamps):
            x = 2 + (i % self.COLS) * (self.LW + 4)
            y = 2 + (i // self.COLS) * (self.LH + 4)
            r = self.create_rectangle(x, y, x + self.LW, y + self.LH, fill=LAMP_OFF, outline='#27332f')
            t = self.create_text(x + self.LW / 2, y + self.LH / 2 + 1, text=label,
                                 font=('Helvetica', 7, 'bold'), fill=LAMP_INK_OFF)
            self._ids[key] = dict(r=r, t=t, c=colour, on=None, box=(x, y, x + self.LW, y + self.LH), tip=tip)

    def show(self, key, on):
        d = self._ids.get(key)
        if d is None or d['on'] == bool(on):
            return
        d['on'] = bool(on)
        self.itemconfig(d['r'], fill=d['c'] if on else LAMP_OFF, outline=d['c'] if on else '#27332f')
        self.itemconfig(d['t'], fill='#081010' if on else LAMP_INK_OFF)

    def tip_at(self, x, y):
        for d in self._ids.values():
            x0, y0, x1, y1 = d['box']
            if x0 <= x <= x1 and y0 <= y <= y1:
                return d['tip']
        return None


# Plain-English help, shown on hover
TIPS = dict(
    quality="How clean the station sounds after all the processing, measured from the FM signal "
            "itself. The white tick shows where it was before the echo canceller. Above 20 dB is clean; "
            "below 10 dB you will hear noise.",
    strength="How far the station stands above the background noise of the band. Strong stations "
             "read 30 dB or more.",
    echo="Distortion from the signal arriving by more than one path, bouncing off buildings and hills. "
         "It makes FM sound harsh and splattery, and a plain SDR can only play it back as-is.",
    eqfix="The echo canceller learns the reflections and subtracts them, the way a car radio's DSP "
          "tuner does. This is how much cleaner it makes the signal. It switches itself in only "
          "when there are echoes to fix.",
    nr="Removes hiss between words and notes on weak stations, using the empty parts of the FM "
       "signal to measure the noise. It stays out of the way on strong stations.",
    static="When the signal briefly drops out, trims the treble and stereo for a few milliseconds so "
           "the crackle doesn't come through. Quick bursts of multipath (picket fencing) pull just the "
           "stereo, where that noise is loudest.",
    stereo="How much stereo separation is let through. Weak signals blend toward mono to stay quiet, "
           "like a car radio. 100% is full stereo.",
    treble="On noisy signals the highs roll off gently, where most of the hiss lives. 100% is full treble.",
    bw="Width of the receiver's filter. On a weak station it narrows to just the station to cut noise; "
       "it never narrows on loud music. The white tick is how wide the station really is.",
    mod="How hard the station is modulating. 75 kHz (the tick) is 100%, the legal limit in the US.",
    am_quality="Carrier-to-noise ratio of the AM station in a 10 kHz channel. Above 25 dB is clean.",
    am_adj="How strong the neighbouring stations are next to this one. High readings mean splatter "
           "and whistles, so the receiver narrows its filter.",
    am_bw="Width of the AM filter: wide on clean stations for full audio, narrow on weak ones or with "
          "loud neighbours.",
    am_pilot="Strength of the 25 Hz C-QUAM pilot tone that tells the receiver a station is in AM stereo.",
    am_stereo="How much stereo is let through. Weak signals blend toward mono.",
    am_level="Carrier level at the receiver, in dB below full scale.",
    scope_fm="Each dot is a sample of the radio wave. A clean FM signal draws a thin ring; echoes and noise "
             "smear it into a fuzzy donut. Left: as received. Right: after the echo canceller.",
    scope_am="Left: the carrier as received, spinning around the circle. Right: after the receiver "
             "locks onto it, mono AM collapses to a line and C-QUAM stereo opens into an arc.",
    hist_fm="Signal quality over the last 30 seconds: amber as received, cyan after cleanup. Shading "
            "marks the time the echo canceller was working.",
    hist_am="AM signal quality over the last 30 seconds. Shading marks AM stereo.",
    spec="MPX shows the FM baseband: mono audio to 15 kHz, the 19 kHz stereo pilot, stereo audio at "
         "23 to 53 kHz and RDS data at 57 kHz. RF shows the radio channel itself.",
    sw_blend="Blend toward mono when the signal gets noisy, like a car radio.",
    sw_hicut="Roll off the treble when the signal gets noisy.",
    sw_nr="Spectral noise reduction on weak stations.",
    sw_static="Trim treble and stereo during brief dropouts, and stereo during multipath bursts.",
    sw_eq="Echo canceller (adaptive equalizer). AUTO uses it only when it measurably helps.",
    sw_bw="Receiver filter width. AUTO narrows only on weak stations and never on loud music.",
    bars="Overall reception, strength and quality together, like the bars on a phone. "
         "Five bars is a clean, strong station; one bar is barely there.",
    rds_ps="The station's name as it sends it over RDS (some stations scroll it), with the call "
           "letters, frequency and program type.",
    rds_rt="RadioText: what's playing, or whatever message the station is sending.",
    rds_detail="PI: the station's RDS code. TP / TA: traffic program, and a traffic announcement in "
               "progress. Music or speech. Clock: the station's own clock. AF: other frequencies "
               "carrying the same station. Groups per second (about 11 when all get through) and the "
               "share of blocks lost to noise or echoes.",
    lamp_stereo="The station's stereo pilot is received and stereo is playing.",
    lamp_rds="RDS data (station name, song text) is being decoded.",
    lamp_echo="The echo canceller is in use.",
    lamp_nr="Noise reduction is removing hiss.",
    lamp_static="Static cut is trimming a dropout or a multipath burst.",
    lamp_mp="Echoes (multipath) detected on this station.",
    lamp_agc="Automatic gain control is setting the tuner gain.",
    lamp_clip="The tuner is overloading. AGC will back the gain off.",
    lamp_lock="The receiver has locked onto the AM carrier.",
    lamp_amst="C-QUAM AM stereo is playing.",
    lamp_pilot="The C-QUAM stereo pilot is present.",
)


class HintButton(tk.Canvas):
    """A small, flat, low-contrast button that nearly disappears into the
    faceplate; the lettering lights up under the mouse."""

    def __init__(self, parent, text, command, w=34, h=14):
        super().__init__(parent, width=w, height=h, bg=THEME['plate'], highlightthickness=0, bd=0,
                         cursor='hand2')
        self._text, self._cmd, self._bw, self._bh, self._hot = text, command, w, h, False
        self._font = tkfont.Font(family='Helvetica', size=7, weight='bold')
        self.bind('<Enter>', lambda e: self._hover(True))
        self.bind('<Leave>', lambda e: self._hover(False))
        self.bind('<ButtonRelease-1>', lambda e: self._cmd())
        self.retheme()

    def _hover(self, hot):
        self._hot = hot
        self.retheme()

    def retheme(self):
        self.delete('all')
        self.create_rectangle(0, 0, self._bw - 1, self._bh - 1, fill=THEME['hint_fill'],
                              outline=THEME['hint_edge'])
        self.create_text(self._bw / 2, self._bh / 2, text=self._text, font=self._font,
                         fill=THEME['face'] if self._hot else THEME['hint_ink'])


class ToneSlider(tk.Canvas):
    """TREBLE / BASS slider. Drag the cap (snaps to centre near 0), scroll for
    1 dB steps, double-click to centre. on_change(db) is called on change."""

    def __init__(self, parent, label, height, value=0, on_change=None, bg='#1a1a1a'):
        self._font = tkfont.Font(family='Eurostile', size=8, weight='bold')
        self._sw, self._sh = max(40, self._font.measure(label) + 8), height
        super().__init__(parent, width=self._sw, height=height, bg=bg,
                         highlightthickness=0, bd=0)
        self._label, self.value, self._on_change = label, int(value), on_change
        self._top, self._bot = 24, height - 12               # slot travel
        self.bind('<ButtonPress-1>', self._drag)
        self.bind('<B1-Motion>', self._drag)
        self.bind('<Double-Button-1>', lambda e: self._set(0))
        self.bind('<MouseWheel>', lambda e: self._set(self.value + (1 if e.delta > 0 else -1)))
        self.bind('<Button-4>', lambda e: self._set(self.value + 1))
        self.bind('<Button-5>', lambda e: self._set(self.value - 1))
        self.retheme()

    def _y_for(self, v):
        mid = (self._top + self._bot) / 2
        return mid - (self._bot - self._top) / 2 * v / TONE_RANGE_DB

    def _drag(self, e):
        mid = (self._top + self._bot) / 2
        v = (mid - e.y) / ((self._bot - self._top) / 2) * TONE_RANGE_DB
        v = 0 if abs(v) <= TONE_DETENT_DB else round(v)
        self._set(v)

    def _set(self, v):
        v = int(min(max(v, -TONE_RANGE_DB), TONE_RANGE_DB))
        if v != self.value:
            self.value = v
            self._draw_cap()
            if self._on_change:
                self._on_change(v)

    def set_value(self, v):
        self.value = int(v)
        self._draw_cap()

    def retheme(self):
        self.delete('all')
        cx = self._sw / 2
        self.create_text(cx, 8, text=self._label, font=self._font, fill=THEME['face'])
        self.create_rectangle(cx - 3, self._top - 4, cx + 3, self._bot + 4,
                              fill=THEME['slot'], outline=THEME['ring_edge'])
        mid = (self._top + self._bot) / 2
        for y in (self._top, mid, self._bot):                # end and centre marks
            self.create_line(cx + 8, y, cx + 13, y, fill=THEME['face'])
        self._draw_cap()

    def _draw_cap(self):
        self.delete('cap')
        cx, y = self._sw / 2, self._y_for(self.value)
        top, bot = THEME['tints'][None]
        a = 9                                                # square cap, 18 x 18
        for i in range(2 * a):                               # brushed aluminium, light from above
            c = _mix(top, bot, i / (2 * a - 1))
            g = SilverButton._grain(i + 7) * BUTTON_BRUSH
            self.create_line(cx - a, y - a + i, cx + a, y - a + i,
                             fill=_mix(c, '#ffffff' if g > 0 else '#000000', abs(g)), tags='cap')
        hi, lo = THEME['bevel']
        self.create_line(cx - a, y - a, cx + a, y - a, fill=hi, tags='cap')        # bevel
        self.create_line(cx - a, y + a - 1, cx + a, y + a - 1, fill=lo, tags='cap')
        self.create_rectangle(cx - a - 1, y - a - 1, cx + a, y + a, outline='#000000', tags='cap')
        self.create_line(cx - a + 2, y, cx + a - 1, y, fill=THEME['ring_edge'], tags='cap')   # index line
        self.create_line(cx - a + 2, y + 1, cx + a - 1, y + 1, fill=hi, tags='cap')


# ---------------------------------------------------------------------------
# VFD-style 5x7 dot-matrix display (RDS)
# ---------------------------------------------------------------------------
# Each glyph is 7 rows of 5 bits (MSB = left), printable ASCII only; the
# backend already folds RDS characters onto ASCII.

FONT_5X7 = {
    ' ': '00 00 00 00 00 00 00', '!': '04 04 04 04 00 00 04', '"': '0A 0A 0A 00 00 00 00',
    '#': '0A 0A 1F 0A 1F 0A 0A', '$': '04 0F 14 0E 05 1E 04', '%': '18 19 02 04 08 13 03',
    '&': '0C 12 14 08 15 12 0D', "'": '0C 04 08 00 00 00 00', '(': '02 04 08 08 08 04 02',
    ')': '08 04 02 02 02 04 08', '*': '00 04 15 0E 15 04 00', '+': '00 04 04 1F 04 04 00',
    ',': '00 00 00 00 0C 04 08', '-': '00 00 00 1F 00 00 00', '.': '00 00 00 00 00 0C 0C',
    '/': '00 01 02 04 08 10 00', '0': '0E 11 13 15 19 11 0E', '1': '04 0C 04 04 04 04 0E',
    '2': '0E 11 01 02 04 08 1F', '3': '1F 02 04 02 01 11 0E', '4': '02 06 0A 12 1F 02 02',
    '5': '1F 10 1E 01 01 11 0E', '6': '06 08 10 1E 11 11 0E', '7': '1F 01 02 04 08 08 08',
    '8': '0E 11 11 0E 11 11 0E', '9': '0E 11 11 0F 01 02 0C', ':': '00 0C 0C 00 0C 0C 00',
    ';': '00 0C 0C 00 0C 04 08', '<': '02 04 08 10 08 04 02', '=': '00 00 1F 00 1F 00 00',
    '>': '08 04 02 01 02 04 08', '?': '0E 11 01 02 04 00 04', '@': '0E 11 01 0D 15 15 0E',
    'A': '0E 11 11 11 1F 11 11', 'B': '1E 11 11 1E 11 11 1E', 'C': '0E 11 10 10 10 11 0E',
    'D': '1C 12 11 11 11 12 1C', 'E': '1F 10 10 1E 10 10 1F', 'F': '1F 10 10 1E 10 10 10',
    'G': '0E 11 10 17 11 11 0F', 'H': '11 11 11 1F 11 11 11', 'I': '0E 04 04 04 04 04 0E',
    'J': '07 02 02 02 02 12 0C', 'K': '11 12 14 18 14 12 11', 'L': '10 10 10 10 10 10 1F',
    'M': '11 1B 15 15 11 11 11', 'N': '11 11 19 15 13 11 11', 'O': '0E 11 11 11 11 11 0E',
    'P': '1E 11 11 1E 10 10 10', 'Q': '0E 11 11 11 15 12 0D', 'R': '1E 11 11 1E 14 12 11',
    'S': '0F 10 10 0E 01 01 1E', 'T': '1F 04 04 04 04 04 04', 'U': '11 11 11 11 11 11 0E',
    'V': '11 11 11 11 11 0A 04', 'W': '11 11 11 15 15 15 0A', 'X': '11 11 0A 04 0A 11 11',
    'Y': '11 11 11 0A 04 04 04', 'Z': '1F 01 02 04 08 10 1F', '[': '0E 08 08 08 08 08 0E',
    '\\': '00 10 08 04 02 01 00', ']': '0E 02 02 02 02 02 0E', '^': '04 0A 11 00 00 00 00',
    '_': '00 00 00 00 00 00 1F', '`': '08 04 02 00 00 00 00', 'a': '00 00 0E 01 0F 11 0F',
    'b': '10 10 16 19 11 11 1E', 'c': '00 00 0E 10 10 11 0E', 'd': '01 01 0D 13 11 11 0F',
    'e': '00 00 0E 11 1F 10 0E', 'f': '06 09 08 1C 08 08 08', 'g': '00 0F 11 11 0F 01 0E',
    'h': '10 10 16 19 11 11 11', 'i': '04 00 0C 04 04 04 0E', 'j': '02 00 06 02 02 12 0C',
    'k': '10 10 12 14 18 14 12', 'l': '0C 04 04 04 04 04 0E', 'm': '00 00 1A 15 15 11 11',
    'n': '00 00 16 19 11 11 11', 'o': '00 00 0E 11 11 11 0E', 'p': '00 00 1E 11 1E 10 10',
    'q': '00 00 0D 13 0F 01 01', 'r': '00 00 16 19 10 10 10', 's': '00 00 0E 10 0E 01 1E',
    't': '08 08 1C 08 08 09 06', 'u': '00 00 11 11 11 13 0D', 'v': '00 00 11 11 11 0A 04',
    'w': '00 00 11 11 15 15 0A', 'x': '00 00 11 0A 04 0A 11', 'y': '00 00 11 11 0F 01 0E',
    'z': '00 00 1F 02 04 08 1F', '{': '02 04 04 08 04 04 02', '|': '04 04 04 04 04 04 04',
    '}': '08 04 04 02 04 04 08', '~': '00 00 08 15 02 00 00',
}


class DotMatrix(tk.Canvas):
    """One line of 5x7 dot-matrix characters drawn as individual dots."""

    def __init__(self, parent, chars=RDS_CHARS, pitch=RDS_DOT_PITCH, dot=RDS_DOT_SIZE,
                 on=RDS_DOT_ON, off=RDS_DOT_OFF, bg='#0a0f0e', pad=4, **kwargs):
        self._chars, self._on, self._off = chars, on, off
        cell = 6 * pitch                                   # 5 dot columns + 1 gap
        width  = chars * cell - pitch + dot + 2 * pad
        height = 6 * pitch + dot + 2 * pad
        super().__init__(parent, width=width, height=height, bg=bg,
                         highlightthickness=0, **kwargs)
        self._glyphs = {ch: [int(v, 16) for v in rows.split()]
                        for ch, rows in FONT_5X7.items()}
        self._dots = []
        for c in range(chars):
            x0 = pad + c * cell
            self._dots.append([[self.create_rectangle(
                x0 + k * pitch, pad + r * pitch,
                x0 + k * pitch + dot, pad + r * pitch + dot,
                fill=off, outline='') for k in range(5)] for r in range(7)])
        self._shown = [' '] * chars

    def retheme(self):
        """Recolour every dot for the current THEME."""
        self._on, self._off = THEME['dot_on'], THEME['dot_off']
        text = ''.join(c or ' ' for c in self._shown)
        self._shown = [None] * self._chars
        self.set_text(text)

    def set_text(self, text):
        text = text[:self._chars].ljust(self._chars)
        for i, ch in enumerate(text):
            if self._shown[i] == ch:
                continue
            self._shown[i] = ch
            rows = self._glyphs.get(ch, self._glyphs[' '])
            for r in range(7):
                for k in range(5):
                    lit = (rows[r] >> (4 - k)) & 1
                    self.itemconfig(self._dots[i][r][k], fill=self._on if lit else self._off)


# RBDS (North American) programme type names
_PTY_NAMES = ['None', 'News', 'Information', 'Sports', 'Talk', 'Rock', 'Classic Rock',
              'Adult Hits', 'Soft Rock', 'Top 40', 'Country', 'Oldies', 'Soft',
              'Nostalgia', 'Jazz', 'Classical', 'R&B', 'Soft R&B', 'Language',
              'Religious Music', 'Religious Talk', 'Personality', 'Public', 'College']


def _pty_name(pty):
    if pty is None:
        return '--'
    if pty < len(_PTY_NAMES):
        return _PTY_NAMES[pty]
    return {29: 'Weather', 30: 'Emergency Test', 31: 'Emergency'}.get(pty, str(pty))


# ---------------------------------------------------------------------------
# Mixtape builder (opens from the cassette door)
# ---------------------------------------------------------------------------

METER_STEPS_DB  = [-20, -10, -7, -5, -3, -1, 0, 1, 3, 6]   # red from 0 dB up
METER_ATTACK_MS = 10
METER_RELEASE_MS = 300
METER_HOLD_S    = 1.5


class LevelMeter(tk.Canvas):
    """L/R LED ladders for tape level, peak-reading: fast attack, slow fall,
    and the highest LED held for a moment."""

    def __init__(self, parent, bg='#111111'):
        n = len(METER_STEPS_DB)
        self._led_w, self._gap = 18, 4
        w = 22 + n * (self._led_w + self._gap) + 4
        super().__init__(parent, width=w, height=50, bg=bg, highlightthickness=0)
        self._leds = [[], []]
        for row, ch in enumerate('LR'):
            y = 6 + row * 18
            self.create_text(8, y + 5, text=ch, fill='#888888', font=('Courier', 8, 'bold'))
            for i, db in enumerate(METER_STEPS_DB):
                x = 22 + i * (self._led_w + self._gap)
                self._leds[row].append(self.create_rectangle(x, y, x + self._led_w, y + 10, outline=''))
        for i, db in enumerate(METER_STEPS_DB):
            x = 22 + i * (self._led_w + self._gap) + self._led_w / 2
            self.create_text(x, 44, text=f'{db:+d}' if db else '0', fill='#888888', font=('Courier', 7))
        self._lvl, self._hold, self._t = [-60.0, -60.0], [(-60.0, 0.0), (-60.0, 0.0)], time.monotonic()
        self.set_levels(None)

    def set_levels(self, levels):
        """levels: (L dB, R dB) of the latest audio, or None for silence."""
        now = time.monotonic()
        dt, self._t = now - self._t, now
        for ch in range(2):
            new = levels[ch] if levels else -60.0
            cur = self._lvl[ch]
            if new > cur:
                cur += (new - cur) * min(1.0, dt * 1000 / METER_ATTACK_MS)
            else:
                cur = max(new, cur - dt * 1000 / METER_RELEASE_MS * 20)        # ~20 dB per release time
            self._lvl[ch] = cur
            hv, ht = self._hold[ch]
            if cur >= hv or now - ht > METER_HOLD_S:
                self._hold[ch] = (cur, now)
            hold = self._hold[ch][0]
            for i, db in enumerate(METER_STEPS_DB):
                red = db >= 0
                lit = cur >= db or (hold >= db and not any(hold >= d for d in METER_STEPS_DB[i + 1:]))
                self.itemconfig(self._leds[ch][i], fill=('#ff3a2a' if red else '#ffc83a') if lit
                                else ('#3a1612' if red else '#3a3018'))


class TapeSettingsWindow(tk.Toplevel):
    """Playback settings for the tape in the deck (no re-recording): type,
    condition, dropouts, azimuth, with a live level meter."""

    BG, FG, DIM = '#1a1a1a', '#d0d0d0', '#808080'

    def __init__(self, app, spec):
        super().__init__(app.root)
        self.app, self.spec = app, spec
        self.title(f'Tape settings: {spec.label}')
        self.configure(bg=self.BG)
        self.resizable(False, False)
        lab = dict(bg=self.BG, fg=self.FG, font=FACE_FONT)
        btn = dict(bg='#2a2a2a', fg=self.FG, activebackground='#004422', relief=tk.FLAT,
                   font=FACE_FONT, padx=8)
        rec = tape_deck.REC_DECKS.get(spec.deck, {}).get('name', spec.deck)
        tk.Label(self, text=f'Recorded on: {rec}, record level {spec.rec_level:+.1f} dB',
                 bg=self.BG, fg=self.DIM, font=('Helvetica', 8)).pack(anchor='w', padx=10, pady=(10, 2))
        self.meter = LevelMeter(self)
        self.meter.pack(padx=10, pady=(4, 8))

        opt = tk.Frame(self, bg=self.BG)
        opt.pack(fill=tk.X, padx=10)
        self._type = tk.StringVar(value=tape_deck.TAPE_TYPES[spec.tape_type]['name'])
        self._cond = tk.StringVar(value=tape_deck.CONDITIONS[spec.condition][0])
        for text, var, choices in (
                ('TYPE', self._type, [v['name'] for v in tape_deck.TAPE_TYPES.values()]),
                ('CONDITION', self._cond, [c[0] for c in tape_deck.CONDITIONS])):
            tk.Label(opt, text=text, **lab).pack(side=tk.LEFT, padx=(0, 4))
            m = tk.OptionMenu(opt, var, *choices, command=lambda _v: self._apply())
            m.config(bg='#2a2a2a', fg=self.FG, activebackground='#004422', relief=tk.FLAT,
                     highlightthickness=0, font=FACE_FONT)
            m['menu'].config(bg='#2a2a2a', fg=self.FG)
            m.pack(side=tk.LEFT, padx=(0, 12))
        sl = tk.Frame(self, bg=self.BG)
        sl.pack(fill=tk.X, padx=10, pady=(6, 0))
        sc = dict(orient=tk.HORIZONTAL, length=170, bg=self.BG, fg=self.FG, troughcolor='#2a2a2a',
                  highlightthickness=0, font=('Courier', 8))
        tk.Label(sl, text='DROPOUTS', **lab).pack(side=tk.LEFT)
        self._drop = tk.Scale(sl, from_=0, to=100, **sc)
        self._drop.set(int(spec.dropout * 100))
        self._drop.pack(side=tk.LEFT, padx=(4, 12))
        tk.Label(sl, text='AZIMUTH', **lab).pack(side=tk.LEFT)
        self._az = tk.Scale(sl, from_=0, to=30, resolution=0.5, **sc)
        self._az.set(spec.azimuth)
        self._az.pack(side=tk.LEFT, padx=4)
        for w in (self._drop, self._az):                  # apply when let go, not every pixel
            w.bind('<ButtonRelease-1>', lambda e: self._apply())
        tk.Label(self, text='Type here only changes how this deck plays the tape; the hiss and\n'
                            'saturation recorded onto it stay as recorded.',
                 bg=self.BG, fg=self.DIM, font=('Helvetica', 8), justify=tk.LEFT
                 ).pack(anchor='w', padx=10, pady=(4, 2))
        bot = tk.Frame(self, bg=self.BG)
        bot.pack(fill=tk.X, padx=10, pady=(4, 10))
        self._msg = tk.Label(bot, text='', bg=self.BG, fg=self.DIM, font=('Courier', 8))
        self._msg.pack(side=tk.LEFT)
        tk.Button(bot, text='Close', command=self.destroy, **btn).pack(side=tk.RIGHT, padx=2)
        tk.Button(bot, text='Save', command=self._save, **dict(btn, bg='#004422', fg='#ffffff')
                  ).pack(side=tk.RIGHT, padx=6)
        self._tick()

    def _collect(self):
        sp = self.spec
        sp.tape_type = next(k for k, v in tape_deck.TAPE_TYPES.items() if v['name'] == self._type.get())
        sp.condition = [c[0] for c in tape_deck.CONDITIONS].index(self._cond.get())
        sp.dropout = self._drop.get() / 100.0
        sp.azimuth = float(self._az.get())
        return sp

    def _apply(self):
        sp = self._collect()
        self.app._tape_settings_changed(sp)
        self._msg.config(text='Applied (not saved)')

    def _save(self):
        sp = self._collect()
        self.app._tape_settings_changed(sp)
        if sp.path:
            sp.save(sp.path)
            self._msg.config(text='Saved to the .tape file')

    def _tick(self):
        if not self.winfo_exists():
            return
        d = self.app.deck
        playing = d is not None and d.loaded and d.mode == 'play' and self.app.power_on
        self.meter.set_levels(d.meter if playing else None)
        self.after(33, self._tick)


class TapeWindow(tk.Toplevel):
    """Create a tape: side A / side B songs, tape length, type, condition,
    dropouts and azimuth, then record it to "<Label> - Side A/B.wav" plus
    "<Label>.tape". Songs that run past the end of a side are cut off."""

    BG, FG, DIM = '#1a1a1a', '#d0d0d0', '#808080'
    AUDIO = [('Audio', '*.mp3 *.flac *.wav *.ogg'), ('All files', '*.*')]

    def __init__(self, app, spec):
        super().__init__(app.root)
        self.app = app
        self.spec = tape_deck.TapeSpec.from_dict(spec.to_dict())
        self.spec.wav_a, self.spec.wav_b, self.spec.path = spec.wav_a, spec.wav_b, spec.path
        self.title('Create tape')
        self.configure(bg=self.BG)
        self.resizable(False, False)
        self.protocol('WM_DELETE_WINDOW', self._close)
        self._dur, self._job, self._prog, self._cancel = {}, None, None, False
        lab = dict(bg=self.BG, fg=self.FG, font=FACE_FONT)
        btn = dict(bg='#2a2a2a', fg=self.FG, activebackground='#004422', relief=tk.FLAT,
                   font=FACE_FONT, padx=8)

        top = tk.Frame(self, bg=self.BG)
        top.pack(fill=tk.X, padx=10, pady=(10, 4))
        tk.Label(top, text='LABEL', **lab).pack(side=tk.LEFT)
        self._label = tk.StringVar(value=self.spec.label)
        tk.Entry(top, textvariable=self._label, width=30, bg='#2a2a2a', fg=self.FG,
                 insertbackground=self.FG, relief=tk.FLAT).pack(side=tk.LEFT, padx=6)

        sides = tk.Frame(self, bg=self.BG)
        sides.pack(padx=10)
        self._lists, self._bars, self._times = {}, {}, {}
        for col, side in enumerate(('A', 'B')):
            f = tk.Frame(sides, bg=self.BG)
            f.grid(row=0, column=col, padx=6, pady=4, sticky='n')
            hdr = tk.Frame(f, bg=self.BG)
            hdr.pack(fill=tk.X)
            tk.Label(hdr, text=f'SIDE {side}', **lab).pack(side=tk.LEFT)
            self._times[side] = tk.Label(hdr, text='', bg=self.BG, fg=self.DIM, font=('Courier', 8))
            self._times[side].pack(side=tk.RIGHT)
            lb = tk.Listbox(f, width=44, height=14, bg='#101010', fg=self.FG, selectmode=tk.EXTENDED,
                            selectbackground='#004422', relief=tk.FLAT, activestyle='none',
                            font=('Courier', 8))
            lb.pack()
            self._lists[side] = lb
            bar = tk.Canvas(f, width=320, height=8, bg='#101010', highlightthickness=0)
            bar.pack(fill=tk.X, pady=(3, 3))
            self._bars[side] = bar
            bf = tk.Frame(f, bg=self.BG)
            bf.pack()
            other = 'B' if side == 'A' else 'A'
            for text, cmd in (('Add...', lambda s=side: self._add(s)),
                              ('Remove', lambda s=side: self._remove(s)),
                              ('Up', lambda s=side: self._move(s, -1)),
                              ('Down', lambda s=side: self._move(s, +1)),
                              (f'To side {other}', lambda s=side, o=other: self._to_other(s, o))):
                tk.Button(bf, text=text, command=cmd, **dict(btn, padx=6)).pack(side=tk.LEFT, padx=2)

        opt = tk.Frame(self, bg=self.BG)
        opt.pack(fill=tk.X, padx=10, pady=(8, 2))
        self._length = tk.StringVar(value=self.spec.length)
        self._type = tk.StringVar(value=tape_deck.TAPE_TYPES[self.spec.tape_type]['name'])
        self._cond = tk.StringVar(value=tape_deck.CONDITIONS[self.spec.condition][0])
        self._deck = tk.StringVar(value=tape_deck.REC_DECKS[self.spec.deck]['name'])
        for text, var, choices in (
                ('DECK', self._deck, [v['name'] for v in tape_deck.REC_DECKS.values()]),
                ('TAPE', self._length, list(tape_deck.TAPE_LENGTHS)),
                ('TYPE', self._type, [v['name'] for v in tape_deck.TAPE_TYPES.values()]),
                ('CONDITION', self._cond, [c[0] for c in tape_deck.CONDITIONS])):
            tk.Label(opt, text=text, **lab).pack(side=tk.LEFT, padx=(0, 4))
            m = tk.OptionMenu(opt, var, *choices, command=lambda _v: self._refresh())
            m.config(bg='#2a2a2a', fg=self.FG, activebackground='#004422', relief=tk.FLAT,
                     highlightthickness=0, font=FACE_FONT)
            m['menu'].config(bg='#2a2a2a', fg=self.FG)
            m.pack(side=tk.LEFT, padx=(0, 12))

        sl = tk.Frame(self, bg=self.BG)
        sl.pack(fill=tk.X, padx=10, pady=(2, 0))
        sc = dict(orient=tk.HORIZONTAL, length=200, bg=self.BG, fg=self.FG, troughcolor='#2a2a2a',
                  highlightthickness=0, font=('Courier', 8))
        tk.Label(sl, text='DROPOUTS', **lab).pack(side=tk.LEFT)
        self._drop = tk.Scale(sl, from_=0, to=100, **sc)
        self._drop.set(int(self.spec.dropout * 100))
        self._drop.pack(side=tk.LEFT, padx=(4, 16))
        tk.Label(sl, text='AZIMUTH (arc-min)', **lab).pack(side=tk.LEFT)
        self._az = tk.Scale(sl, from_=0, to=30, resolution=0.5, **sc)
        self._az.set(self.spec.azimuth)
        self._az.pack(side=tk.LEFT, padx=4)
        rl = tk.Frame(self, bg=self.BG)
        rl.pack(fill=tk.X, padx=10, pady=(4, 0))
        tk.Label(rl, text='RECORD LEVEL (dB)', **lab).pack(side=tk.LEFT)
        self._rec = tk.Scale(rl, from_=-6, to=6, resolution=0.5, **sc)
        self._rec.set(self.spec.rec_level)
        self._rec.pack(side=tk.LEFT, padx=(4, 12))
        self.meter = LevelMeter(rl, bg=self.BG)
        self.meter.pack(side=tk.LEFT)
        tk.Label(self, text='Deck, songs, length, type and record level are recorded onto the tape '
                            '(hotter: louder and less hiss,\nmore saturation). Condition, azimuth and '
                            'dropouts apply when it plays: change them any time in Tape settings.',
                 bg=self.BG, fg=self.DIM, font=('Helvetica', 8), justify=tk.LEFT
                 ).pack(anchor='w', padx=10, pady=(2, 4))

        pf = tk.Frame(self, bg=self.BG)
        pf.pack(fill=tk.X, padx=10)
        self._pbar = tk.Canvas(pf, width=440, height=8, bg='#101010', highlightthickness=0)
        self._pbar.pack(side=tk.LEFT)
        self._ptext = tk.Label(pf, text='', bg=self.BG, fg=self.DIM, font=('Courier', 8))
        self._ptext.pack(side=tk.LEFT, padx=8)

        bot = tk.Frame(self, bg=self.BG)
        bot.pack(fill=tk.X, padx=10, pady=(6, 10))
        self._b_open = tk.Button(bot, text='Open tape...', command=self._open, **btn)
        self._b_open.pack(side=tk.LEFT, padx=2)
        self._b_clear = tk.Button(bot, text='Clear all', command=self._clear_all, **btn)
        self._b_clear.pack(side=tk.LEFT, padx=2)
        self._b_close = tk.Button(bot, text='Close', command=self._close, **btn)
        self._b_close.pack(side=tk.RIGHT, padx=2)
        self._b_rec = tk.Button(bot, text='Record tape...', command=self._record,
                                **dict(btn, bg='#004422', fg='#ffffff', padx=12))
        self._b_rec.pack(side=tk.RIGHT, padx=6)
        self._refresh()

    # -- model <-> widgets --
    def _collect(self):
        sp = self.spec
        sp.label = self._label.get().strip() or 'Mixtape'
        sp.length = self._length.get()
        sp.tape_type = next(k for k, v in tape_deck.TAPE_TYPES.items() if v['name'] == self._type.get())
        sp.condition = [c[0] for c in tape_deck.CONDITIONS].index(self._cond.get())
        sp.dropout = self._drop.get() / 100.0
        sp.azimuth = float(self._az.get())
        sp.deck = next(k for k, v in tape_deck.REC_DECKS.items() if v['name'] == self._deck.get())
        sp.rec_level = float(self._rec.get())
        return sp

    def _duration(self, p):
        if p not in self._dur:
            self._dur[p] = tape_deck.probe_duration(p)
        return self._dur[p]

    def _refresh(self):
        sp = self._collect()
        durs = {p: self._duration(p) for p in sp.side_a + sp.side_b}
        side_s, segs_a, segs_b = tape_deck.plan_sides(sp, durs, tape_deck.REC_DECKS[sp.deck]['speed'])
        mm = lambda v: f'{int(v // 60)}:{int(v % 60):02d}'
        for side, paths, segs in (('A', sp.side_a, segs_a), ('B', sp.side_b, segs_b)):
            laid = {}
            for s0, s1, p in segs:
                laid.setdefault(p, []).append(s1 - s0)
            lb = self._lists[side]
            sel = lb.curselection()
            lb.delete(0, tk.END)
            seen = {}
            for i, p in enumerate(paths):
                d = durs.get(p)
                k = seen.get(p, 0)
                seen[p] = k + 1
                got = laid.get(p, [])
                if d is None:
                    note = '  (unreadable)'
                elif k >= len(got):
                    note = "  (won't fit)"
                elif got[k] < d - 0.5:
                    note = '  (cut off)'
                else:
                    note = ''
                t = mm(d) if d else '--:--'
                lb.insert(tk.END, f'{i + 1:2d} {t:>6s}  {os.path.basename(p)[:28]}{note}')
            for i in sel:
                if i < lb.size():
                    lb.selection_set(i)
            used = sum((durs.get(p) or 0) + tape_deck.GAP_S for p in paths) - (tape_deck.GAP_S if paths else 0)
            bar = self._bars[side]
            bar.delete('all')
            w = int(bar['width'])
            frac = used / side_s if side_s else 0
            bar.create_rectangle(0, 0, int(w * min(frac, 1.0)), 8, fill='#2a7a64', outline='')
            if frac > 1:
                bar.create_rectangle(int(w / frac), 0, w, 8, fill='#a03a2a', outline='')
            longest = ' (longest)' if sp.length == 'Longest' else ''
            self._times[side].config(text=f'{mm(used)} / {mm(side_s)}{longest}',
                                     fg='#e06a50' if frac > 1 else self.DIM)

    # -- list editing --
    def _paths(self, side):
        return self.spec.side_a if side == 'A' else self.spec.side_b

    def _add(self, side):
        from tkinter import filedialog
        files = filedialog.askopenfilenames(parent=self, title=f'Add songs to side {side}',
                                            filetypes=self.AUDIO)
        self._paths(side).extend(files)
        self._refresh()

    def _remove(self, side):
        lst = self._paths(side)
        for i in sorted(self._lists[side].curselection(), reverse=True):
            del lst[i]
        self._refresh()

    def _move(self, side, d):
        lst, lb = self._paths(side), self._lists[side]
        sel = lb.curselection()
        if len(sel) != 1:
            return
        i, j = sel[0], sel[0] + d
        if 0 <= j < len(lst):
            lst[i], lst[j] = lst[j], lst[i]
            self._refresh()
            lb.selection_clear(0, tk.END)
            lb.selection_set(j)

    def _to_other(self, side, other):
        src, dst = self._paths(side), self._paths(other)
        for i in sorted(self._lists[side].curselection()):
            dst.append(src[i])
        for i in sorted(self._lists[side].curselection(), reverse=True):
            del src[i]
        self._refresh()

    # -- files / actions --
    def _open(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(parent=self, title='Open tape', initialdir=self.app.tape_folder,
                                       filetypes=[('Tape', '*.tape'), ('All files', '*.*')])
        if not p:
            return
        try:
            self.spec = tape_deck.TapeSpec.load(p)
        except Exception:
            return
        self._label.set(self.spec.label)
        self._length.set(self.spec.length)
        self._type.set(tape_deck.TAPE_TYPES[self.spec.tape_type]['name'])
        self._cond.set(tape_deck.CONDITIONS[self.spec.condition][0])
        self._drop.set(int(self.spec.dropout * 100))
        self._az.set(self.spec.azimuth)
        self._deck.set(tape_deck.REC_DECKS[self.spec.deck]['name'])
        self._rec.set(self.spec.rec_level)
        self._refresh()

    def _clear_all(self):
        """Empty both sides and the tape name, for a fresh tape."""
        self.spec.side_a.clear()
        self.spec.side_b.clear()
        self.spec.path = self.spec.wav_a = self.spec.wav_b = None
        self._label.set('')
        self._refresh()

    def _record(self):
        from tkinter import filedialog, messagebox
        sp = self._collect()
        if not (sp.side_a or sp.side_b):
            self._ptext.config(text='Add some songs first')
            return
        folder = filedialog.askdirectory(parent=self, title='Record the tape into this folder',
                                         initialdir=self.app.tape_folder, mustexist=False)
        if not folder:
            return
        os.makedirs(folder, exist_ok=True)
        name = ''.join(c for c in sp.label if c not in '\\/:*?"<>|').strip() or 'Mixtape'
        if os.path.exists(os.path.join(folder, f'{name}.tape')) and not messagebox.askyesno(
                'Create tape', f'"{name}" already exists in that folder. Record over it?', parent=self):
            return
        self.app.tape_folder = folder
        targets = {os.path.normcase(os.path.abspath(os.path.join(folder, f'{name} - Side {x}.wav')))
                   for x in 'AB'}
        ds = self.app.deck.spec if self.app._tape_active() else None
        if ds is not None and {os.path.normcase(os.path.abspath(p)) for p in (ds.wav_a, ds.wav_b)} & targets:
            self.app._tape_eject()                       # can't record over the tape that's playing
        for b in (self._b_open, self._b_clear, self._b_rec):
            b.config(state=tk.DISABLED)
        self._b_close.config(text='Cancel')
        self._cancel, self._prog, self._result, self._levels = False, (0.0, 'Starting'), None, None
        rec = tape_deck.TapeSpec.from_dict(sp.to_dict())

        def work():
            try:
                def prog(f, t, lv=None):
                    self._prog, self._levels = (f, t), lv
                self._result = tape_deck.record_tape(rec, folder, progress=prog,
                                                     cancel=lambda: self._cancel)
            except Exception as e:
                self._result = e
            self._prog = None
        threading.Thread(target=work, daemon=True).start()
        self._poll()

    def _poll(self):
        p = self._prog
        w = int(self._pbar['width'])
        self._pbar.delete('all')
        if p is not None:
            self._pbar.create_rectangle(0, 0, int(w * p[0]), 8, fill='#2a7a64', outline='')
            self._ptext.config(text=f'{p[1]}  {100 * p[0]:3.0f}%')
            self.meter.set_levels(self._levels)
            self._job = self.after(50, self._poll)
            return
        self.meter.set_levels(None)
        self._job = None
        res = self._result
        if isinstance(res, tape_deck.TapeSpec):
            self.destroy()
            self.app._insert_tape(res)
            return
        for b in (self._b_open, self._b_clear, self._b_rec):
            b.config(state=tk.NORMAL)
        self._b_close.config(text='Close')
        self._ptext.config(text='Cancelled' if res is None else f'Failed: {res}')
        self._refresh()

    def _close(self):
        if self._job is not None:                     # recording: this is Cancel
            self._cancel = True
            return
        self.app._draft_spec = self._collect()
        self.destroy()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class FMRadioApp:
    def __init__(self, root, freq=None, rf_gain=None, agc=None, lmr_gain=1.0,
                 log_path=None, record_iq=None, am_source=None, upconverter_hz=None):
        self.root    = root
        self.root.title("FM Radio")
        self.root.resizable(False, False)

        # Remembered settings; anything given explicitly (command line) wins
        saved = self._load_settings()

        # Tuner state
        self.band    = saved.get('band', 'FM')
        self.fm_freq = saved.get('freq', 90.5e6)
        self.am_freq = saved.get('am_freq', 750e3)
        if freq is not None:                      # --freq picks the band too
            self.band = 'AM' if freq < 30e6 else 'FM'
            if self.band == 'AM':
                self.am_freq = freq
            else:
                self.fm_freq = freq
        if AMReceiver is None:
            self.band = 'FM'
        self.freq    = self.am_freq if self.band == 'AM' else self.fm_freq
        self.am_source, self.upconverter_hz = am_source or 'direct_q', upconverter_hz
        self._restart_req = False
        self.rf_gain = rf_gain if rf_gain is not None else saved.get('gain', 8.7)
        self.agc_on  = agc if agc is not None else saved.get('agc', True)
        self.running = True
        self.tb      = None

        # Backend init args stored so reconnect can rebuild with same settings
        self._backend_args = dict(
            lmr_gain=lmr_gain,
            log_path=log_path,
            record_iq=record_iq,
        )

        # Gain slider bookkeeping: the last value the AGC pushed onto the slider,
        # so a user drag can be told apart from the AGC moving it
        self._slider_auto_val = None

        # Presets: 4 user-programmable slots
        self.presets = saved.get('presets', [90.1e6, 90.5e6, 94.5e6, 96.1e6])
        self.am_presets = saved.get('am_presets', [680e3, 750e3, 1380e3, 1690e3])

        # SET mode: True while waiting for the user to pick a slot to overwrite
        self._set_mode = False

        # Seek state (None when not seeking) and RDS display state
        self._seek_state = None
        self._seek_job   = None
        self._rds_mode   = 'ps'
        self._rds_t      = 0.0
        self._rt_pos     = 0
        self._rt_text    = ''

        # Knobs: volume / balance / fader and the tune knob's detent counters
        self.volume  = saved.get('volume', VOLUME_DEFAULT)
        self.balance = saved.get('balance', 0)
        self.fader   = saved.get('fader', 0)
        self._acc    = {'vol': 0.0, 'bal': 0.0, 'fade': 0.0, 'tune': 0.0}
        self._wheel_t, self._wheel_streak = 0.0, 0
        self._msg, self._msg_until = '', 0.0

        # Display: frequency or clock (Program Recall), and VFD legend states
        self._clock_mode    = saved.get('clock', False)

        # Power, DNR, night mode, tone, enhancements, PI -> call overrides
        self.power_on   = bool(saved.get('power', True))
        self._radio_run = True                    # flowgraph wanted (stays up 60 s after PWR off)
        self._power_job = None
        self.dnr_on     = saved.get('dnr', False)
        self.night      = saved.get('night', False)
        self.night_auto = saved.get('night_auto', False)
        self.rds_shown  = bool(saved.get('rds_shown', True))
        self.bass_db    = saved.get('bass', 0)
        self.treble_db  = saved.get('treble', 0)
        self.blend_on   = saved.get('blend', True)
        self.hicut_on   = saved.get('hicut', True)
        self.eq_mode    = saved.get('eq_mode', 'auto')
        self.if_mode    = saved.get('if_mode', 'auto')
        self.dip_hicut     = bool(saved.get('dip_hicut', True))
        self.noise_red     = bool(saved.get('noise_reduction', True))
        self.badge_text    = saved.get('badge_text', '')
        self.pi_calls   = saved.get('pi_calls', {})
        self._set_job   = None
        self._buttons, self._face_labels = [], []
        self._themed_marks, self._themed_images = [], []
        self.deck = None                          # tape_deck.TapeDeck, created on first insert
        self.tape_spec, self._tape_resume = None, ('A', 0.0)
        self._draft_spec = None                       # what the Create tape window last held
        self._tset_win = None
        tp = saved.get('tape') or {}
        if tape_deck and isinstance(tp.get('file'), str) and os.path.isfile(tp['file']):
            try:
                self.tape_spec = tape_deck.TapeSpec.load(tp['file'])
                side = tp.get('side') if tp.get('side') in ('A', 'B') else 'A'
                pos = tp.get('pos') if isinstance(tp.get('pos'), (int, float)) else 0.0
                self._tape_resume = (side, float(pos))
            except Exception:
                self.tape_spec = None
        self.tape_folder = saved.get('tape_folder') or os.path.join(_ASSET_DIR, 'Tapes')
        self._tape_win = None
        self._deck_mode = None
        self._adv_errors = set()
        THEME.clear()
        THEME.update(NIGHT if self.night else DAY)
        self._theme_night = self.night            # palette the widgets are drawn in
        self._freq_until    = 0.0
        self._shown_display = None
        self._legend_state  = {}

        self.fm_freq = self._snap_in('FM', self.fm_freq)
        self.am_freq = self._snap_in('AM', self.am_freq)
        self.freq = self._snap(self.freq)

        # Dongle reconnect bookkeeping
        self._error_count  = 0
        self._reconnecting = False
        self._MAX_ERRORS   = 5   # consecutive blend failures before reconnect

        self._build_ui()

        threading.Thread(target=self._run_backend_loop, daemon=True).start()

        self._schedule_update()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Backend lifecycle
    # ------------------------------------------------------------------

    def _run_backend_loop(self):
        """
        Outer loop: (re)starts the GNU Radio flowgraph whenever the dongle
        disappears or throws a fatal error.  Retries indefinitely with a 3 s
        back-off until self.running is cleared on window close.
        """
        while self.running:
            if not self._radio_run:               # off for a while: no flowgraph, no dongle
                time.sleep(0.1)
                continue
            self._reconnecting = False
            self._error_count  = 0
            self._set_status('Connecting...')

            try:
                self._restart_req = False
                if self.band == 'AM':
                    self.tb = AMReceiver(freq=self.freq, rf_gain=self.rf_gain, agc=self.agc_on,
                                         am_source=self.am_source,
                                         upconverter_hz=self.upconverter_hz)
                else:
                    self.tb = FMStereoReceiver(
                        freq=self.freq,
                        rf_gain=self.rf_gain,
                        agc=self.agc_on,
                        **self._backend_args
                    )
                self.tb.set_output_gain(*self._output_gains())   # volume / balance
                self.tb.set_tone(self.bass_db, self.treble_db)
                self.tb.set_enhancements(blend=self.blend_on, hicut=self.hicut_on)
                self.tb.set_eq_mode(self.eq_mode)
                if hasattr(self.tb, 'set_if_mode'):
                    self.tb.set_if_mode(self.if_mode)
                if hasattr(self.tb, 'set_dip_hicut'):
                    self.tb.set_dip_hicut(self.dip_hicut)
                    self.tb.set_noise_reduction(self.noise_red)
                self._radio_mute()
                self.tb.start()
                self._set_status('Ready')
                self._blend_loop()      # blocks until errors accumulate

            except Exception as e:
                self._set_status(f'Error: {e}')

            finally:
                # Always attempt a clean teardown before possibly restarting
                tb, self.tb = self.tb, None
                if tb is not None:
                    # carry gain/AGC state across a reconnect
                    self.rf_gain = tb.gain_db
                    self.agc_on  = tb.agc_enabled
                    try:
                        tb.stop()
                        tb.wait()
                        tb.close()
                    except Exception:
                        pass

            if not self.running:
                break
            if not self._radio_run:
                self._set_status('Off')
                continue
            if self._restart_req:                 # band switch: straight back in
                continue

            # Back-off before retry, interruptible at 100 ms resolution
            self._reconnecting = True
            self._set_status('Dongle lost, retrying in 3 s...')
            for _ in range(30):
                if not self.running:
                    break
                time.sleep(0.1)

    def _blend_loop(self):
        """
        Inner loop: calls update_blend() every 20 ms while the flowgraph is
        healthy.  Returns once _MAX_ERRORS consecutive failures are seen,
        which tells _run_backend_loop to tear down and reconnect.
        """
        while self.running and self._radio_run and not self._restart_req:
            try:
                self.tb.update_blend()
                self._error_count = 0
            except Exception:
                self._error_count += 1
                if self._error_count >= self._MAX_ERRORS:
                    return
            time.sleep(0.02)

    def _set_status(self, msg):
        """Thread-safe status bar update."""
        try:
            self.root.after(0, lambda: self.status_var.set(msg))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Remembered settings
    # ------------------------------------------------------------------

    @staticmethod
    def _settings_paths():
        return [os.path.join(_ASSET_DIR, SETTINGS_NAME), SETTINGS_FALLBACK]

    def _load_settings(self):
        """Read the settings file; anything missing or malformed falls back
        to the defaults instead of stopping the radio from starting."""
        raw = {}
        for path in self._settings_paths():
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                break
            except (OSError, ValueError):
                continue
        out = {}

        def num(key, lo, hi, cast=float):
            v = raw.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
                return cast(v)
            return None

        def mhz(v):
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and FM_MIN / 1e6 <= v <= FM_MAX / 1e6:
                return self._snap_in('FM', v * 1e6)
            return None

        def khz(v):
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and AM_MIN / 1e3 <= v <= AM_MAX / 1e3:
                return self._snap_in('AM', v * 1e3)
            return None

        pa = raw.get('am_presets_khz')
        if isinstance(pa, list) and len(pa) == 4 and all(khz(v) for v in pa):
            out['am_presets'] = [khz(v) for v in pa]
        if khz(raw.get('last_am_khz')):
            out['am_freq'] = khz(raw['last_am_khz'])
        if raw.get('band') in ('FM', 'AM'):
            out['band'] = raw['band']

        p = raw.get('presets_mhz')
        if isinstance(p, list) and len(p) == 4 and all(mhz(v) for v in p):
            out['presets'] = [mhz(v) for v in p]
        if mhz(raw.get('last_freq_mhz')):
            out['freq'] = mhz(raw['last_freq_mhz'])
        for key, name, lo, hi in (('volume', 'volume', 0, VOLUME_STEPS),
                                  ('balance', 'balance', -BAL_STEPS, BAL_STEPS),
                                  ('fader', 'fader', -BAL_STEPS, BAL_STEPS)):
            v = num(key, lo, hi, int)
            if v is not None:
                out[name] = v
        g = num('gain_db', 0.0, 50.0)
        if g is not None:
            out['gain'] = g
        for key, name in (('agc', 'agc'), ('clock_display', 'clock'), ('dnr', 'dnr'),
                          ('night', 'night'), ('night_auto', 'night_auto'), ('rds_shown', 'rds_shown'),
                          ('stereo_blend', 'blend'), ('hi_cut', 'hicut')):
            if isinstance(raw.get(key), bool):
                out[name] = raw[key]
        for key, name in (('bass_db', 'bass'), ('treble_db', 'treble')):
            v = num(key, -TONE_RANGE_DB, TONE_RANGE_DB, int)
            if v is not None:
                out[name] = v
        if raw.get('eq_mode') in ('off', 'on', 'auto'):
            out['eq_mode'] = raw['eq_mode']
        if raw.get('if_mode') in ('auto', 'wide', 'narrow'):
            out['if_mode'] = raw['if_mode']
        for k in ('dip_hicut', 'noise_reduction'):
            if isinstance(raw.get(k), bool):
                out[k] = raw[k]
        if isinstance(raw.get('badge_text'), str):
            out['badge_text'] = raw['badge_text'][:16]
        if isinstance(raw.get('power'), bool):
            out['power'] = raw['power']
        if isinstance(raw.get('tape'), dict):
            out['tape'] = raw['tape']
        if isinstance(raw.get('tape_folder'), str):
            out['tape_folder'] = raw['tape_folder']
        calls = raw.get('pi_calls')
        if isinstance(calls, dict):
            out['pi_calls'] = {k.upper(): v.upper() for k, v in calls.items()
                               if isinstance(k, str) and isinstance(v, str)
                               and re.fullmatch(r'[0-9A-Fa-f]{4}', k)
                               and re.fullmatch(r'[A-Za-z]{3,4}', v)}
        return out

    def _save_settings(self):
        """Write the settings atomically (temp file + rename)."""
        data = {
            'presets_mhz':    [round(f / 1e6, 1) for f in self.presets],
            'last_freq_mhz':  round((self.freq if self.band == 'FM' else self.fm_freq) / 1e6, 1),
            'band':           self.band,
            'am_presets_khz': [round(f / 1e3) for f in self.am_presets],
            'last_am_khz':    round((self.freq if self.band == 'AM' else self.am_freq) / 1e3),
            'volume':         self.volume,
            'balance':        self.balance,
            'fader':          self.fader,
            'agc':            bool(self.agc_on),
            'gain_db': round(float(self.rf_gain), 1),
            'clock_display':  bool(self._clock_mode),
            'power':          bool(self.power_on),
            'bass_db':        int(self.bass_db),
            'treble_db':      int(self.treble_db),
            'dnr':            bool(self.dnr_on),
            'night':          bool(self.night),
            'night_auto':     bool(self.night_auto),
            'rds_shown':      bool(self.rds_shown),
            'stereo_blend':   bool(self.blend_on),
            'hi_cut':         bool(self.hicut_on),
            'eq_mode':        self.eq_mode,
            'if_mode':        self.if_mode,
            'dip_hicut':      bool(self.dip_hicut),
            'noise_reduction': bool(self.noise_red),
            'badge_text':     self.badge_text,
            'pi_calls':       dict(sorted(self.pi_calls.items())),
        }
        if self._tape_active():                       # where the tape is, for next time
            self._tape_resume = (self.deck.side, self.deck.pos)
        if self.tape_spec is not None and self.tape_spec.path:
            data['tape'] = dict(file=self.tape_spec.path, side=self._tape_resume[0],
                                pos=round(self._tape_resume[1], 2))
        data['tape_folder'] = self.tape_folder
        for path in self._settings_paths():
            tmp = path + '.tmp'
            try:
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, path)
                return True
            except OSError:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        self._set_status('Could not save settings')
        return False

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = self.root
        root.configure(bg='#1a1a1a')

        # Faceplate: knobs stacked on the left (volume over tune), then the
        # display with ADV to its right, and the button row underneath
        face = tk.Frame(root, bg='#1a1a1a')
        face.pack(padx=14, pady=12)

        # Left section: knobs (volume over tune), TREBLE / BASS sliders beside
        # them, and DNR / PWR in the lower corner
        left = tk.Frame(face, bg='#1a1a1a')
        left.pack(side=tk.LEFT, padx=(0, 10))
        self.vol_knob = ConcentricKnob(left, 'VOL', 'BAL', 'PROG - RCL', ('R', 'L'),
                                       on_cap=self._vol_turn,
                                       on_push=self._prog_rcl,            # Program Recall
                                       on_ring=self._bal_turn)
        self.vol_knob.grid(row=0, column=0)
        self.tune_knob = ConcentricKnob(left, 'TUNE', 'FADE', 'AM - FM', ('F', 'R'),
                                        on_cap=self._tune_turn,
                                        on_push=self._am_fm,               # AM/FM
                                        on_ring=self._fade_turn)
        self.tune_knob.grid(row=1, column=0, pady=(4, 0))
        kh = int(self.vol_knob['height'])
        self.treble_slider = ToneSlider(left, 'TREBLE', kh, self.treble_db, self._treble_change)
        self.treble_slider.grid(row=0, column=1, padx=(2, 4))
        self.bass_slider = ToneSlider(left, 'BASS', kh, self.bass_db, self._bass_change)
        self.bass_slider.grid(row=1, column=1, padx=(2, 4), pady=(4, 0))
        corner = tk.Frame(left, bg='#1a1a1a')
        corner.grid(row=1, column=2, sticky='s', pady=(0, 10))
        cell = tk.Frame(corner, bg='#1a1a1a')
        cell.pack(pady=2)
        self._face_button(cell, 'DNR', size=BTN_DNR, padx=0, square=True, broadway=True,
                          command=self._toggle_dnr)
        cell = tk.Frame(corner, bg='#1a1a1a')
        cell.pack(pady=(6, 2))
        self._face_button(cell, 'PWR', size=BTN_PWR, padx=0, square=True, colour='pwr',
                          command=self._toggle_power)

        center = tk.Frame(face, bg='#1a1a1a')
        center.pack(side=tk.LEFT)
        disp_row = tk.Frame(center, bg='#1a1a1a')
        disp_row.pack()

        # ── LED frequency display ──────────────────────────────────────
        seg_frame = tk.Frame(disp_row, bg='#0a0f0e', padx=6, pady=6)
        seg_frame.pack(side=tk.LEFT)
        # the glass is wider than what's lit on it: digits and legends sit to the right
        upper = tk.Frame(seg_frame, bg='#0a0f0e')
        upper.pack(fill=tk.X)
        tk.Frame(upper, bg='#0a0f0e', width=DISPLAY_EXTRA, height=1).pack(side=tk.LEFT)
        top_row = tk.Frame(upper, bg='#0a0f0e')
        top_row.pack(side=tk.LEFT)
        tk.Frame(upper, bg='#0a0f0e', width=DISPLAY_RIGHT, height=1).pack(side=tk.LEFT)

        self.seg_display = LedDisplay(
            top_row, num_digits=4, scale=1, gap=3,
            dp_size=4, bg='#0a0f0e', asset_dir=_ASSET_DIR,
        )
        self.seg_display.pack(side=tk.LEFT)

        # VFD legends to the right of the digits
        self._build_legends(top_row).pack(side=tk.LEFT, anchor='n', padx=(2, 0))

        # RDS dot-matrix line under the frequency, across the whole glass
        root.update_idletasks()
        cell = 6 * RDS_DOT_PITCH
        self.rds_chars = max(RDS_CHARS, (upper.winfo_reqwidth() - 8 + RDS_DOT_PITCH - RDS_DOT_SIZE) // cell)
        self.rds_display = DotMatrix(seg_frame, chars=self.rds_chars,
                                     on=THEME['dot_on'], off=THEME['dot_off'])
        if self.rds_shown:
            self.rds_display.pack(pady=(2, 0))

        self._refresh_display()

        # ── Buttons under the display: SCAN SEEK P1 P2 P3 P4 SET ──────
        row = tk.Frame(center, bg='#1a1a1a')
        row.pack(pady=(12, 0), anchor='w')
        self._face_button(row, 'SCAN', size=BTN_SCAN, padx=(0, 3), square=True, command=self._scan)
        self._face_button(row, 'SEEK', size=BTN_SCAN, padx=3, square=True,
                          command=lambda: self._seek(+1))
        gap1 = tk.Frame(row, bg='#1a1a1a', width=1, height=1)
        gap1.pack(side=tk.LEFT)
        num = ('Eurostile', 7, 'bold')
        self.preset_btns = []
        for i in range(4):
            _, btn = self._face_button(
                row, None, size=BTN_PRESET, padx=3, font=num, square=True, marker=True,
                text=str(i + 1) if PRESET_NUMBERS else '',
                command=lambda idx=i: self._preset_press(idx))
            self.preset_btns.append(btn)
        gap2 = tk.Frame(row, bg='#1a1a1a', width=1, height=1)
        gap2.pack(side=tk.LEFT)
        # SET: lights the SET legend until a preset is chosen (or it times out)
        self.set_lbl, self.set_btn = self._face_button(
            row, 'SET', size=BTN_SET, padx=(3, 0), square=True, command=self._toggle_set_mode)

        # spread the row across the display: wider gaps after SEEK and before SET
        root.update_idletasks()
        span = seg_frame.winfo_reqwidth()
        spare = max(span - row.winfo_reqwidth(), 20)
        gap1.config(width=int(spare * 0.45))
        gap2.config(width=spare - int(spare * 0.45))

        # ── Cassette deck: AUTO REVERSE door, transport, direction arrows ──
        self._build_deck(center, span)

        # ADV, low-key, under the TUNE / AM-FM knob (also right-click or F12)
        adv = HintButton(left, 'ADV', self._toggle_advanced)
        adv.grid(row=2, column=0, pady=(6, 0))
        self._buttons.append(adv)

        # the white rectangle over the door, under presets 1 and 2 (placed
        # once the window is laid out, from where those buttons really are)
        self._badge = tk.Canvas(center, width=BADGE_SIZE[0], height=BADGE_SIZE[1], bg='#1a1a1a',
                                highlightthickness=0)
        self._draw_badge()
        root.after(50, self._place_badge)
        self._door.bind('<Configure>', lambda e: self._place_badge())   # follows the door

        # Knob positions (restored volume / balance / fader)
        self._apply_output_gain()
        self.tune_knob.set_angles(ring=-90 + TAB_SWING * self.fader / BAL_STEPS)

        # Hidden service menu: right-click on the faceplate, or F12
        root.bind('<Button-3>', lambda e: self._toggle_advanced())
        root.bind('<F12>', lambda e: self._toggle_advanced())
        # Keyboard: left/right tune, up/down volume
        root.bind('<Left>', lambda e: self._tune_turn(-WHEEL_DEG, 'key'))
        root.bind('<Right>', lambda e: self._tune_turn(WHEEL_DEG, 'key'))
        root.bind('<Up>', lambda e: self._vol_turn(WHEEL_DEG, 'key'))
        root.bind('<Down>', lambda e: self._vol_turn(-WHEEL_DEG, 'key'))

        self._build_advanced()
        self._apply_plate()
        self._night_check()
        if not self.power_on:
            self._schedule_sleep()

    # ------------------------------------------------------------------
    # Power, DNR, knob pushes, tone, night mode
    # ------------------------------------------------------------------

    def _radio_mute(self):
        """The radio is muted while the power is off, a tape is in, or seek /
        scan is moving between channels. Every change goes through here."""
        tb = self.tb
        if tb is None:
            return
        st = self._seek_state
        moving = bool(st) and not st.get('parked')
        tb.set_mute((not self.power_on) or self._tape_active() or moving)

    def _toggle_power(self):
        """Off: mute at once and show the clock; the flowgraph keeps running
        for POWER_SLEEP_S so switching back on is instant, then stops (frees
        the dongle). On: unmute (restarting the flowgraph if it had stopped)."""
        self._seek_cancel()
        if self._set_mode:
            self._disarm_set_mode()
        self.power_on = not self.power_on
        self._msg_until = 0.0
        if self.deck:
            self.deck.set_power(self.power_on)
        if self.power_on:
            if self._power_job:
                self.root.after_cancel(self._power_job)
                self._power_job = None
            self._radio_run = True
        else:
            self.rds_display.set_text('')
            self._rds_clear()
            self._schedule_sleep()
        self._radio_mute()
        self._refresh_display()

    def _schedule_sleep(self):
        if self._power_job:
            self.root.after_cancel(self._power_job)
        self._power_job = self.root.after(int(POWER_SLEEP_S * 1000), self._radio_sleep)

    def _radio_sleep(self):
        self._power_job = None
        if not self.power_on:
            self._radio_run = False

    def _toggle_dnr(self):
        if not self.power_on:
            return
        self.dnr_on = not self.dnr_on            # works on tape (GM's single-ended NR)
        if self.deck:
            self.deck.set_dnr(self.dnr_on)
        self._flash('DNR ON' if self.dnr_on else 'DNR OFF')

    def _prog_rcl(self):
        """PROG - RCL: with a tape in, program change (flip sides); on the
        radio, recall (clock / frequency)."""
        if not self.power_on:
            return
        if self._set_mode:
            self._disarm_set_mode()
        if self._tape_active():
            self.deck.flip()
            return
        self._toggle_display()

    def _am_fm(self):
        """Tune knob push: switch band. Each band keeps its own frequency and presets."""
        if not self.power_on or self._tape_active():
            return
        if self._set_mode:
            self._disarm_set_mode()
        if AMReceiver is None:
            self._flash('FM ONLY')
            self._set_status(f'AM unavailable: {_AM_ERR}')
            return
        self._seek_cancel()
        if self.band == 'FM':
            self.fm_freq, self.band, self.freq = self.freq, 'AM', self.am_freq
        else:
            self.am_freq, self.band, self.freq = self.freq, 'FM', self.fm_freq
        self._rds_clear()
        self._freq_until = time.monotonic() + CLOCK_FREQ_HOLD_S
        self._shown_display = None
        self._refresh_display()
        self._restart_req = True                 # the backend loop builds the other receiver
        if self._adv_visible:
            self._spec_reset()
        self._save_settings()

    def _treble_change(self, v):
        self.treble_db = v
        if self.tb:
            self.tb.set_tone(self.bass_db, self.treble_db)
        if self.deck:
            self.deck.set_tone(self.bass_db, self.treble_db)
        if self.power_on:
            self._flash(f'TREBLE {v:+d}' if v else 'TREBLE  0')

    def _bass_change(self, v):
        self.bass_db = v
        if self.tb:
            self.tb.set_tone(self.bass_db, self.treble_db)
        if self.deck:
            self.deck.set_tone(self.bass_db, self.treble_db)
        if self.power_on:
            self._flash(f'BASS {v:+d}' if v else 'BASS  0')

    def _set_night(self, night):
        """Headlights on/off: swap the palette and repaint everything drawn."""
        self.night = night = bool(night)
        if hasattr(self, '_night_var'):
            self._night_var.set(night)
        if night == self._theme_night:
            return
        self._theme_night = night
        THEME.clear()
        THEME.update(NIGHT if night else DAY)
        self.seg_display.retheme()
        self.rds_display.retheme()
        for w in self._buttons + [self.vol_knob, self.tune_knob,
                                  self.treble_slider, self.bass_slider]:
            w.retheme()
        for lbl, key in self._face_labels:
            lbl.config(fg=THEME[key])
        for cv in self._themed_marks:
            cv.itemconfig('m', fill=THEME['face'])
        for lbl, text, key in self._themed_images:
            img = condensed_text(text, THEME[key])
            if img is not None:
                lbl.config(image=img)
                lbl._img = img
        self._draw_deck_face()
        self._legend_state.clear()
        for name in self.legends:
            self._legend_canvas.itemconfig(self.legends[name], fill=THEME['vfd_ghost'])
        self._apply_plate()

    def _apply_plate(self):
        """Faceplate colour (dark grey by day, black at night) on every widget
        that sits on it, including the drawn buttons, knobs and sliders."""
        plates, new = {DAY['plate'], NIGHT['plate']}, THEME['plate']

        def walk(w):
            for c in w.winfo_children():
                if isinstance(c, tk.Toplevel):
                    continue
                try:
                    if str(c.cget('bg')).lower() in plates:
                        c.config(bg=new)
                except (tk.TclError, TypeError):
                    pass
                walk(c)
        self.root.config(bg=new)
        walk(self.root)

    def _night_check(self):
        """Every minute: follow sunset / sunrise when automatic night mode is on."""
        if self.night_auto:
            rise, sset = sun_times(datetime.date.today())
            if rise is not None:
                now = datetime.datetime.now()
                self._set_night(not (rise <= now < sset))
        self.root.after(60_000, self._night_check)

    # ------------------------------------------------------------------
    # Knobs
    # ------------------------------------------------------------------

    def _knob_steps(self, key, deg, src, per_step):
        """Turn degrees into whole steps: wheel notches and keys are one step
        each, drags accumulate until they cross a detent."""
        if src in ('wheel', 'key'):
            return 1 if deg > 0 else -1
        self._acc[key] += deg
        n = int(self._acc[key] / per_step)
        self._acc[key] -= n * per_step
        return n

    def _tune_turn(self, deg, src):
        if not self.power_on or self._tape_active():
            return
        n = self._knob_steps('tune', deg, src, TUNE_DETENT)
        if src == 'wheel':                         # spin fast and it speeds up
            now = time.monotonic()
            self._wheel_streak = self._wheel_streak + 1 if now - self._wheel_t < 0.12 else 0
            self._wheel_t = now
            n *= 1 if self._wheel_streak < 4 else 2 if self._wheel_streak < 10 else 5
        if n:
            self._seek_cancel()
            self._tune_to(self._wrap(self.freq + n * self._step()))

    def _vol_turn(self, deg, src):
        if not self.power_on:
            return
        n = self._knob_steps('vol', deg, src, 300 / VOLUME_STEPS)
        if n:
            self.volume = min(max(self.volume + n, 0), VOLUME_STEPS)
            self._apply_output_gain()
            self._flash(f'VOLUME {self.volume:2d}')

    def _bal_turn(self, deg, src):
        if not self.power_on:
            return
        # clockwise swings the tab up toward R
        n = self._knob_steps('bal', deg, src, TAB_SWING / BAL_STEPS)
        if n:
            self.balance = min(max(self.balance + n, -BAL_STEPS), BAL_STEPS)
            self._apply_output_gain()
            self._flash('BAL CENTER' if self.balance == 0 else
                        f"BAL {'L' if self.balance < 0 else 'R'}{abs(self.balance):2d}")

    def _fade_turn(self, deg, src):
        if not self.power_on:
            return
        # Front/rear fader: turns and shows, but there are no rear speakers.
        # Clockwise swings the tab up toward F.
        n = self._knob_steps('fade', deg, src, TAB_SWING / BAL_STEPS)
        if n:
            self.fader = min(max(self.fader + n, -BAL_STEPS), BAL_STEPS)
            self.tune_knob.set_angles(ring=-90 + TAB_SWING * self.fader / BAL_STEPS)
            self._flash('FADE CENTER' if self.fader == 0 else
                        f"FADE {'F' if self.fader > 0 else 'R'}{abs(self.fader):2d}")

    def _output_gains(self):
        v = self.volume
        g = 0.0 if v <= 0 else 10 ** ((v - VOLUME_STEPS) * VOLUME_DB_STEP / 20)
        b = self.balance / BAL_STEPS
        return g * (1 - b if b > 0 else 1), g * (1 + b if b < 0 else 1)

    def _apply_output_gain(self):
        self.vol_knob.set_angles(ring=-90 + TAB_SWING * self.balance / BAL_STEPS)
        if self.tb:
            self.tb.set_output_gain(*self._output_gains())
        if self.deck:
            self.deck.set_output_gain(*self._output_gains())

    def _flash(self, msg):
        """Show a short message on the dot matrix (volume, balance, ...)."""
        self._msg, self._msg_until = msg, time.monotonic() + MSG_HOLD_S
        self.rds_display.set_text(msg.center(self.rds_chars))

    def _build_legends(self, parent):
        """Canvas of VFD legends whose three rows sit on the digits' top,
        middle and bottom. Returns the canvas (caller packs it)."""
        d = self.seg_display
        top, h = d.digit_top, d.digit_height
        size = LEGEND_SIZE
        while True:
            f = tkfont.Font(family=LEGEND_FONT, size=size, weight='bold')
            asc, desc = f.metrics('ascent'), f.metrics('descent')
            cap = round(asc * 0.72)                   # height of the capital letters
            if 3 * cap + 2 * max(2, cap // 3) <= h or size <= 6:
                break
            size -= 1
        self._legend_font = f                          # keep a reference (Tk fonts are GC'd)

        w = f.measure
        sp = round(w('M') * 0.6)                       # space between words on a row
        width = max(w('AM') + w('MW') + w('LW') + 2 * sp,
                    w('SCAN') + w('SET') + w('50') + 2 * sp,
                    w('FM') + w('STEREO') + sp)
        cv = tk.Canvas(parent, width=width + 4, height=d.winfo_reqheight(),
                       bg='#0a0f0e', highlightthickness=0)

        # place each row so the middle of its capitals lands on the target line
        rows = (top + cap / 2, top + h / 2, top + h - cap / 2)
        y = lambda r: rows[r] - (asc - desc) / 2 + cap / 2
        x0, x1 = 2, 2 + width
        self.legends = {}

        def put(name, x, row, anchor):
            self.legends[name] = cv.create_text(x, y(row), text=name, anchor=anchor,
                                                font=f, fill=THEME['vfd_ghost'])
        put('AM', x0, 0, 'w')
        put('MW', (x0 + w('AM') + x1 - w('LW')) / 2, 0, 'center')
        put('LW', x1, 0, 'e')
        put('SCAN', x0, 1, 'w')
        put('SET', (x0 + w('SCAN') + x1 - w('50')) / 2, 1, 'center')
        put('50', x1, 1, 'e')
        put('FM', x0, 2, 'w')
        put('STEREO', x1, 2, 'e')
        self._legend_canvas = cv
        return cv

    def _set_legend(self, name, lit):
        if self._legend_state.get(name) != lit:
            self._legend_state[name] = lit
            self._legend_canvas.itemconfig(self.legends[name],
                                           fill=THEME['vfd_lit'] if lit else THEME['vfd_ghost'])

    def _face_button(self, parent, label, size=BUTTON_BIG, padx=4, text='',
                     font=None, command=None, anchor='s', square=False,
                     colour='face', marker=False, broadway=False):
        """A silver button with its label (if any) printed on the faceplate
        above it. square=True gives the Delco faceplate style (square corners,
        1 px black edge). marker=True prints the small square seen above the
        preset buttons instead of a label. Columns are bottom-aligned so
        labelled and unlabelled buttons sit on the same line."""
        col = tk.Frame(parent, bg='#1a1a1a')
        col.pack(side=tk.LEFT, padx=padx, anchor=anchor)
        lbl = None
        if marker:
            lbl = tk.Canvas(col, width=size[0], height=6, bg='#1a1a1a', highlightthickness=0)
            lbl.create_rectangle(size[0] / 2 - 3, 1, size[0] / 2 + 3, 5, fill=THEME['face'],
                                 outline='', tags='m')
            lbl.pack(pady=(0, 3))
            self._themed_marks.append(lbl)
        elif label:
            img = condensed_text(label, THEME[colour]) if broadway else None
            if img is not None:
                lbl = tk.Label(col, image=img, bg='#1a1a1a', bd=0)
                lbl._img = img
                self._themed_images.append((lbl, label, colour))
            else:
                fnt = ('Broadway', 9) if broadway and 'Broadway' in tkfont.families() else FACE_FONT
                lbl = tk.Label(col, text=label, font=fnt, fg=THEME[colour], bg='#1a1a1a')
                self._face_labels.append((lbl, colour))
            lbl.pack(pady=(0, 2))
        kw = dict(radius=0, trim=1) if square else {}
        btn = SilverButton(col, size=size, text=text, font=font, command=command, **kw)
        btn.pack()
        self._buttons.append(btn)
        return lbl, btn

    # ------------------------------------------------------------------
    # ADV window: spectrum, AGC, readouts, status line
    # ------------------------------------------------------------------

    def _build_advanced(self):
        win = tk.Toplevel(self.root)
        win.withdraw()
        win.title('Advanced')
        win.configure(bg='#1a1a1a')
        win.resizable(False, False)
        win.protocol('WM_DELETE_WINDOW', self._toggle_advanced)
        self._adv, self._adv_visible = win, False
        tips = self._tips = Tooltip(self.root)
        P = '#1a1a1a'
        am = lambda: self.band == 'AM'

        # ---- banner: signal bars, the RDS readout, annunciator lamps
        hd = tk.Frame(win, bg=DASH_BG, highlightthickness=1, highlightbackground='#22302d')
        hd.pack(fill=tk.X, padx=10, pady=(10, 8))
        r1 = tk.Frame(hd, bg=DASH_BG)
        r1.pack(fill=tk.X)
        self._bars = SignalBars(r1)
        self._bars.pack(side=tk.LEFT, padx=(8, 10), pady=(8, 0))
        tips.bind(self._bars, TIPS['bars'])
        self._ps_var, self._id_var = tk.StringVar(value=''), tk.StringVar(value='')
        ps = tk.Label(r1, textvariable=self._ps_var, font=('Courier', 20, 'bold'), fg=LEGEND_LIT,
                      bg=DASH_BG, anchor='w', width=8)
        ps.pack(side=tk.LEFT, pady=(6, 0))
        idl = tk.Label(r1, textvariable=self._id_var, font=('Helvetica', 9, 'bold'), fg='#8fbfb6',
                       bg=DASH_BG, anchor='w', justify=tk.LEFT, width=22)
        idl.pack(side=tk.LEFT, padx=(10, 0), pady=(6, 0))
        for w in (ps, idl):
            tips.bind(w, TIPS['rds_ps'])
        self._lamps = LampStrip(r1)
        self._lamps.pack(side=tk.RIGHT, padx=8, pady=6)
        tips.bind_regions(self._lamps, self._lamps.tip_at)
        self._rt_var, self._rdsd_var = tk.StringVar(value=''), tk.StringVar(value='')
        rt = tk.Label(hd, textvariable=self._rt_var, font=('Courier', 10, 'bold'), fg='#cfeee8',
                      bg=DASH_BG, anchor='w', width=86)
        rt.pack(fill=tk.X, padx=(12, 8), pady=(2, 0))
        tips.bind(rt, TIPS['rds_rt'])
        det = tk.Label(hd, textvariable=self._rdsd_var, font=('Courier', 8), fg='#5f9f95',
                       bg=DASH_BG, anchor='w', width=104)
        det.pack(fill=tk.X, padx=(12, 8), pady=(1, 6))
        tips.bind(det, TIPS['rds_detail'])

        # ---- before / after scopes and the meters
        r2 = tk.Frame(win, bg=P)
        r2.pack(padx=10, anchor='w')
        self._scope = {}
        for k in ('before', 'after'):
            cv = tk.Canvas(r2, width=CONST_SIZE, height=CONST_SIZE, bg=DASH_BG, highlightthickness=0)
            cv.pack(side=tk.LEFT, padx=(0, 6))
            self._scope[k] = cv
            tips.bind(cv, lambda: TIPS['scope_am' if am() else 'scope_fm'])
        self._meters = MeterPanel(r2, DASH_W - 2 * CONST_SIZE - 12, CONST_SIZE)
        self._meters.pack(side=tk.LEFT)
        tips.bind_regions(self._meters, self._meters.tip_at)

        # ---- spectrum and 30 s history
        head = tk.Frame(win, bg=P)
        head.pack(fill=tk.X, padx=10, pady=(10, 2))
        self._spec_title = tk.Label(head, text='', font=FACE_FONT, fg=FACE_FG, bg=P)
        self._spec_title.pack(side=tk.LEFT)
        self._spec_mode = tk.StringVar(value='MPX')
        rb = dict(indicatoron=False, font=FACE_FONT, fg='#cfcfcf', bg='#2a2a2a', selectcolor='#004422',
                  activebackground='#004422', activeforeground='#ffffff', relief=tk.FLAT)
        for m in ('MPX', 'RF'):
            tk.Radiobutton(head, text=m, value=m, variable=self._spec_mode, width=4,
                           command=self._spec_reset, **rb).pack(side=tk.RIGHT, padx=2)
        r3 = tk.Frame(win, bg=P)
        r3.pack(padx=10, anchor='w')
        self._spec = tk.Canvas(r3, width=SPEC_W + 40, height=SPEC_H + 22,
                               bg='#0a0f0e', highlightthickness=0)
        self._spec.pack(side=tk.LEFT)
        tips.bind(self._spec, TIPS['spec'])
        self._hist = tk.Canvas(r3, width=DASH_W - SPEC_W - 50, height=SPEC_H + 22,
                               bg=DASH_BG, highlightthickness=0)
        self._hist.pack(side=tk.LEFT, padx=(10, 0))
        tips.bind(self._hist, lambda: TIPS['hist_am' if am() else 'hist_fm'])
        self._hist_pts, self._hist_key = deque(maxlen=300), None
        self._spec_reset()

        # ---- switches
        cb = dict(font=FACE_FONT, fg='#cfcfcf', bg=P, selectcolor='#2a2a2a',
                  activebackground=P, activeforeground='#ffffff', highlightthickness=0, bd=0)
        lab = dict(font=FACE_FONT, fg=FACE_FG, bg=P)
        c1 = tk.Frame(win, bg=P)
        c1.pack(fill=tk.X, padx=10, pady=(12, 0))
        tk.Label(c1, text='HELPERS', width=15, anchor='w', **lab).pack(side=tk.LEFT)
        self._blend_var = tk.BooleanVar(value=self.blend_on)
        self._hicut_var = tk.BooleanVar(value=self.hicut_on)
        self._nr_var = tk.BooleanVar(value=self.noise_red)
        self._nb_var = tk.BooleanVar(value=self.dip_hicut)
        for text, var, cmd, tip in (('Stereo blend', self._blend_var, self._enh_changed, 'sw_blend'),
                                    ('Treble cut', self._hicut_var, self._enh_changed, 'sw_hicut'),
                                    ('Noise reduction', self._nr_var, self._fm_assist_changed, 'sw_nr'),
                                    ('Static cut', self._nb_var, self._fm_assist_changed, 'sw_static')):
            w = tk.Checkbutton(c1, text=text, variable=var, command=cmd, **cb)
            w.pack(side=tk.LEFT, padx=(0, 12))
            tips.bind(w, TIPS[tip])

        c2 = tk.Frame(win, bg=P)
        c2.pack(fill=tk.X, padx=10, pady=(6, 0))
        tk.Label(c2, text='ECHO CANCELLER', width=15, anchor='w', **lab).pack(side=tk.LEFT)
        self._eq_var = tk.StringVar(value=self.eq_mode)
        for m in ('off', 'on', 'auto'):
            w = tk.Radiobutton(c2, text=m.upper(), value=m, variable=self._eq_var, width=5,
                               command=self._enh_changed, **rb)
            w.pack(side=tk.LEFT, padx=1)
            tips.bind(w, TIPS['sw_eq'])
        tk.Label(c2, text='BANDWIDTH', **lab).pack(side=tk.LEFT, padx=(24, 8))
        self._if_var = tk.StringVar(value=self.if_mode)
        for m in ('auto', 'wide', 'narrow'):
            w = tk.Radiobutton(c2, text=m.upper(), value=m, variable=self._if_var, width=7,
                               command=self._if_changed, **rb)
            w.pack(side=tk.LEFT, padx=1)
            tips.bind(w, TIPS['sw_bw'])

        nf = tk.Frame(win, bg=P)
        nf.pack(fill=tk.X, padx=10, pady=(6, 0))
        tk.Label(nf, text='DISPLAY', width=15, anchor='w', **lab).pack(side=tk.LEFT)
        self._night_var = tk.BooleanVar(value=self.night)
        self._night_auto_var = tk.BooleanVar(value=self.night_auto)
        tk.Checkbutton(nf, text='Headlights', variable=self._night_var,
                       command=self._night_manual, **cb).pack(side=tk.LEFT)
        tk.Checkbutton(nf, text='automatic at sunset', variable=self._night_auto_var,
                       command=self._night_auto_changed, **cb).pack(side=tk.LEFT, padx=(10, 0))
        self._rds_var = tk.BooleanVar(value=self.rds_shown)
        tk.Checkbutton(nf, text='RDS line', variable=self._rds_var,
                       command=self._rds_shown_changed, **cb).pack(side=tk.LEFT, padx=(10, 0))
        tk.Label(nf, text='Badge', **lab).pack(side=tk.LEFT, padx=(14, 4))
        self._badge_var = tk.StringVar(value=self.badge_text)
        be = tk.Entry(nf, textvariable=self._badge_var, width=10, bg='#2a2a2a', fg='#cfcfcf',
                      insertbackground='#cfcfcf', relief=tk.FLAT)
        be.pack(side=tk.LEFT)
        be.bind('<Return>', lambda e: self._badge_changed())
        be.bind('<FocusOut>', lambda e: self._badge_changed())

        # AGC: on = receiver picks the gain; moving the slider is a manual
        # override that switches AGC off; press AGC to hand it back.
        gain_frame = tk.Frame(win, bg=P)
        gain_frame.pack(fill=tk.X, padx=10, pady=(10, 8))
        tk.Label(gain_frame, text='TUNER GAIN', width=15, anchor='w', **lab).pack(side=tk.LEFT)
        self.agc_btn = SilverButton(gain_frame, size=BUTTON_SMALL, text='AGC',
                                    font=FACE_FONT, command=self._toggle_agc)
        self.agc_btn.pack(side=tk.LEFT, padx=(0, 8))
        self._style_agc_btn()

        self.gain_var = tk.DoubleVar(value=self.rf_gain)
        tk.Scale(gain_frame, variable=self.gain_var,
                 from_=0, to=49.6, resolution=0.1, showvalue=False,
                 orient=tk.HORIZONTAL, length=220,
                 bg=P, fg='#555555', troughcolor='#2a2a2a',
                 highlightthickness=0,
                 command=self._on_gain_change).pack(side=tk.LEFT)
        self.gain_label = tk.Label(gain_frame, text='', font=('Courier', 9),
                                   fg='#7fbfb3', bg=P, width=11, anchor='w')
        self.gain_label.pack(side=tk.LEFT, padx=(6, 0))
        self._update_gain_label(self.rf_gain)

        self.status_var = tk.StringVar(value='Starting...')
        tk.Label(win, textvariable=self.status_var, font=('Courier', 8),
                 fg='#555555', bg='#111111', anchor='w', padx=8).pack(
            fill=tk.X, side=tk.BOTTOM, ipady=3)

    def _enh_changed(self):
        self.blend_on, self.hicut_on = self._blend_var.get(), self._hicut_var.get()
        self.eq_mode = self._eq_var.get()
        if self.tb:
            self.tb.set_enhancements(blend=self.blend_on, hicut=self.hicut_on)
            self.tb.set_eq_mode(self.eq_mode)

    def _fm_assist_changed(self):
        self.dip_hicut, self.noise_red = self._nb_var.get(), self._nr_var.get()
        if self.tb and hasattr(self.tb, 'set_dip_hicut'):
            self.tb.set_dip_hicut(self.dip_hicut)
            self.tb.set_noise_reduction(self.noise_red)

    def _badge_changed(self):
        t = self._badge_var.get().strip()[:16]
        if t != self.badge_text:
            self.badge_text = t
            self._draw_badge()
            self._place_badge()
            self._save_settings()

    def _if_changed(self):
        self.if_mode = self._if_var.get()
        if self.tb and hasattr(self.tb, 'set_if_mode'):
            self.tb.set_if_mode(self.if_mode)

    def _night_manual(self):
        """Headlights switched by hand: that choice wins, so automatic goes off."""
        if self.night_auto:
            self.night_auto = False
            self._night_auto_var.set(False)
        self._set_night(self._night_var.get())

    def _rds_shown_changed(self):
        """Hide the RDS line and the glass is exactly the head unit's."""
        self.rds_shown = self._rds_var.get()
        if self.rds_shown:
            self.rds_display.pack(pady=(2, 0))
        else:
            self.rds_display.pack_forget()

    def _night_auto_changed(self):
        self.night_auto = self._night_auto_var.get()
        if self.night_auto:
            rise, sset = sun_times(datetime.date.today())
            if rise is not None:
                now = datetime.datetime.now()
                self._set_night(not (rise <= now < sset))

    # ------------------------------------------------------------------
    # ADV dashboard: scopes, meters, lamps, headline, history
    # ------------------------------------------------------------------

    def _scopes_reset(self):
        """Grid, unit circle, titles and empty phosphor images for both scopes."""
        n = CONST_SIZE
        self._scope_buf = {k: np.zeros((n, n), np.float32) for k in self._scope}
        self._scope_img, self._scope_photo, self._scope_cap = {}, {}, {}
        titles = {'before': 'AS RECEIVED',
                  'after': 'CARRIER LOCKED' if self.band == 'AM' else 'AFTER CLEANUP'}
        for k, cv in self._scope.items():
            cv.delete('all')
            self._scope_img[k] = cv.create_image(0, 0, anchor='nw')
            c, r = n / 2, n * 0.34
            cv.create_line(c, 20, c, n - 20, fill='#14302c')
            cv.create_line(20, c, n - 20, c, fill='#14302c')
            cv.create_oval(c - r, c - r, c + r, c + r, outline='#2a5a54', dash=(2, 3))
            col = '#%02x%02x%02x' % SCOPE_FG[k]
            cv.create_text(7, 6, anchor='nw', text=titles[k], font=('Helvetica', 8, 'bold'), fill=col)
            self._scope_cap[k] = cv.create_text(n - 7, n - 6, anchor='se', text='',
                                                font=('Courier', 9, 'bold'), fill=col)

    def _scopes_draw(self):
        """Phosphor-style scatter of the channel IQ, before and after: each frame
        adds a 2-D histogram of the newest samples, older frames fade."""
        tb = self.tb
        if not tb or not self.power_on:
            return
        if self.band == 'AM':
            src = {'before': tb.snapshot('iq'), 'after': tb.snapshot('post')}
            caps = {'before': f"C/N {tb.cnr_db:4.1f} dB",
                    'after': 'locked' if getattr(tb, 'locked', False) else 'searching'}
        else:
            pre = tb.snapshot('pre')
            src = {'before': pre, 'after': tb.snapshot('post') if tb.eq_active else pre}
            caps = {'before': f"{tb.pre_cnr_db:4.1f} dB", 'after': f"{tb.cnr_db:4.1f} dB"}
        n = CONST_SIZE
        r = n * 0.34
        bg = np.array([10, 15, 14], np.float32)
        for k, z in src.items():
            z = np.asarray(z)
            if len(z) and np.any(z):
                z = z / max(np.sqrt(np.mean(np.abs(z) ** 2)), 1e-9)       # unit circle
                h, _, _ = np.histogram2d(n / 2 - r * z.imag, n / 2 + r * z.real,
                                         bins=n, range=[[0, n], [0, n]])
                buf = self._scope_buf[k]
                buf *= CONST_DECAY
                buf += h.astype(np.float32)
                lvl = 1 - np.exp(-buf / 2.5)                             # soft saturation
                fg = np.array(SCOPE_FG[k], np.float32)
                rgb = (bg + lvl[..., None] * (fg - bg)).astype(np.uint8)
                ph = ImageTk.PhotoImage(Image.fromarray(rgb, 'RGB'))
                self._scope_photo[k] = ph
                self._scope[k].itemconfig(self._scope_img[k], image=ph)
                self._scope[k].tag_lower(self._scope_img[k])
            self._scope[k].itemconfig(self._scope_cap[k], text=caps[k])

    def _hist_draw(self, am):
        """Last 30 s of signal quality: before (amber) and after (cyan),
        shaded while the echo canceller (FM) or AM stereo was working."""
        cv = self._hist
        cv.delete('all')
        w, h = int(cv['width']), int(cv['height'])
        x0, x1, y0, y1 = 28, w - 6, 22, h - 18
        top = 40.0 if am else 35.0
        cv.create_text(7, 6, anchor='nw', text='LAST 30 SECONDS', font=('Helvetica', 8, 'bold'),
                       fill='#8fbfb6')
        yv = lambda v: y1 - (y1 - y0) * max(0.0, min(top, v)) / top
        for v in (10, 20, 30) + ((40,) if am else ()):
            cv.create_line(x0, yv(v), x1, yv(v), fill='#14302c')
            cv.create_text(x0 - 4, yv(v), anchor='e', text=str(v), font=('Courier', 7), fill='#3f6f68')
        cv.create_text(x0, h - 8, anchor='w', text='dB', font=('Courier', 7), fill='#3f6f68')
        pts = list(self._hist_pts)
        if len(pts) >= 2:
            step = (x1 - x0) / (self._hist_pts.maxlen - 1)
            xs = [x1 - (len(pts) - 1 - i) * step for i in range(len(pts))]
            i = 0
            while i < len(pts):                                   # shaded spans
                if pts[i][2]:
                    j = i
                    while j + 1 < len(pts) and pts[j + 1][2]:
                        j += 1
                    cv.create_rectangle(xs[i], y0, xs[j], y1, fill=HIST_SHADE, outline='')
                    i = j + 1
                else:
                    i += 1
            if not am:
                cv.create_line(*[c for x, p in zip(xs, pts) for c in (x, yv(p[0]))], fill=HIST_BEFORE)
            cv.create_line(*[c for x, p in zip(xs, pts) for c in (x, yv(p[1]))], fill=HIST_AFTER, width=2)
        if not am:
            cv.create_text(x1, h - 8, anchor='e', text='before', font=('Courier', 7, 'bold'), fill=HIST_BEFORE)
            cv.create_text(x1 - 48, h - 8, anchor='e', text='after', font=('Courier', 7, 'bold'), fill=HIST_AFTER)

    def _signal_bars(self, q, snr):
        """Five bars from quality (CNR you hear) and, on FM, strength (SNR)."""
        clamp = lambda v: max(0.0, min(1.0, v))
        if q < 3 and (snr is None or snr < 6):
            self._bars.show(0, None, 'NO SIGNAL')
            return
        s = clamp((q - 3) / 30) if snr is None else 0.6 * clamp((q - 3) / 25) + 0.4 * clamp((snr - 5) / 35)
        n = max(1, min(5, int(math.ceil(s * 5 - 1e-9))))
        self._bars.show(n, 'good' if n >= 4 else 'fair' if n == 3 else 'poor',
                        ('POOR', 'WEAK', 'FAIR', 'GOOD', 'EXCELLENT')[n - 1])

    def _rds_show(self, tb):
        """Full RDS readout: name, call, PTY / PTYN, RadioText and the details strip."""
        mhz = f"{self.freq / 1e6:.1f} MHz"
        pi = tb.rds_pi
        if pi is None:
            self._ps_var.set('')
            self._id_var.set(mhz + ('\nRDS found, reading...' if tb.rds_synced else '\nno RDS yet'))
            self._rt_var.set('')
            self._rdsd_var.set('')
            return
        call = self._call_for(tb)
        pty = _pty_name(tb.rds_pty) if tb.rds_pty else ''
        ptyn = tb.rds_ptyn
        if ptyn and ptyn.lower() != pty.lower():
            pty = f"{pty} ({ptyn})" if pty else ptyn
        self._ps_var.set(tb.rds_ps if tb.rds_ps.strip() else (call or ''))
        self._id_var.set(f"{call or 'PI ' + format(pi, '04X')}   {mhz}\n{pty}")
        self._rt_var.set(tb.rds_rt or '')
        flag = lambda v: '--' if v is None else ('yes' if v else 'no')
        ct = tb.rds_ct
        ct = ct.strftime('%I:%M %p').lstrip('0') if ct else '--'
        af = tb.rds_af
        afs = ' '.join(f"{f:.1f}" for f in af[:5]) + (f" +{len(af) - 5}" if len(af) > 5 else '') if af else '--'
        ms = '--' if tb.rds_ms is None else ('music' if tb.rds_ms else 'speech')
        self._rdsd_var.set(f"PI {pi:04X}   TP {flag(tb.rds_tp)}  TA {flag(tb.rds_ta)}   {ms}   "
                          f"clock {ct}   AF {afs}   {tb.rds_rate:4.1f} groups/s   "
                          f"{tb.rds_bler:3.0f}% lost")

    def _dash_update(self):
        tb = self.tb
        am = self.band == 'AM'
        if not tb or not self.power_on:
            self._bars.show(0, None, 'OFF' if not self.power_on else '')
            for v in (self._ps_var, self._id_var, self._rt_var, self._rdsd_var):
                v.set('')
            return
        grade = lambda q, fair, good: 'good' if q >= good else 'fair' if q >= fair else 'poor'

        key = (self.band, round(self.freq))
        if key != self._hist_key:
            self._hist_key = key
            self._hist_pts.clear()

        if am:
            self._lamps.set_lamps([
                ('lock', 'LOCKED', SEG_ON['good'], TIPS['lamp_lock']),
                ('amst', 'AM STEREO', SEG_ON['help'], TIPS['lamp_amst']),
                ('pilot', 'PILOT', SEG_ON['help'], TIPS['lamp_pilot']),
                ('agc', 'AGC', SEG_ON['good'], TIPS['lamp_agc']),
                ('clip', 'CLIP', SEG_ON['poor'], TIPS['lamp_clip'])])
            self._lamps.show('lock', getattr(tb, 'locked', False))
            self._lamps.show('amst', tb.stereo_indicator)
            self._lamps.show('pilot', tb.pilot_on)
            self._lamps.show('agc', tb.agc_enabled)
            self._lamps.show('clip', tb.clip_pct > 0.01)

            self._meters.set_rows([
                ('q', 'Signal quality', 'high', TIPS['am_quality'], None),
                ('lvl', 'Carrier level', 'high', TIPS['am_level'], None),
                ('adj', 'Neighbours', 'low', TIPS['am_adj'], None),
                ('bw', 'Bandwidth', 'help', TIPS['am_bw'], None),
                ('pil', 'Stereo pilot', 'help', TIPS['am_pilot'], None),
                ('st', 'Stereo', 'help', TIPS['am_stereo'], None)])
            q = tb.cnr_db
            self._meters.show('q', q / 40, f"{q:4.1f} dB")
            self._meters.show('lvl', (tb.channel_dbfs + 60) / 60, f"{tb.channel_dbfs:5.1f}")
            self._meters.show('adj', (tb.adj_db + 40) / 50, f"{tb.adj_db:+4.0f} dB")
            bw = tb.bw / 1e3
            self._meters.show('bw', bw / 10, 'wide' if tb.bw >= tb.AM_WIDE_HZ else f"{bw:4.1f} kHz")
            self._meters.show('pil', tb.pilot_ratio_db / 30 if tb.pilot_on else 0,
                              f"{100 * tb.pilot_level:4.1f}%" if tb.pilot_on else 'none')
            self._meters.show('st', tb.current_blend if tb.pilot_on else 0,
                              f"{100 * tb.current_blend:3.0f}%" if tb.pilot_on else 'mono')

            self._signal_bars(q, None)
            self._ps_var.set(f"{self.freq / 1e3:.0f} AM")
            self._id_var.set(('C-QUAM AM STEREO' if tb.stereo_indicator else
                              'C-QUAM, blended to mono' if tb.pilot_on else 'AM, mono')
                             + ('\ncarrier locked' if getattr(tb, 'locked', False) else '\nsearching for carrier'))
            src = {'direct_q': 'Q-branch direct sampling', 'native': 'native HF tuning',
                   'upconverter': f"upconverter +{tb.UPCONVERTER_HZ / 1e6:.0f} MHz"}.get(tb.am_source, '')
            self._rt_var.set(f"Carrier offset {tb.carrier_hz:+.0f} Hz   level {tb.channel_dbfs:.1f} dBFS")
            self._rdsd_var.set(f"Source: {src}   No RDS on AM")
            self._hist_pts.append((q, q, tb.stereo_indicator))
            self._hist_draw(True)
            return

        # ---- FM
        self._lamps.set_lamps([
            ('stereo', 'STEREO', SEG_ON['help'], TIPS['lamp_stereo']),
            ('rds', 'RDS', SEG_ON['help'], TIPS['lamp_rds']),
            ('echo', 'ECHO FIX', SEG_ON['good'], TIPS['lamp_echo']),
            ('nr', 'NOISE RED', SEG_ON['good'], TIPS['lamp_nr']),
            ('mp', 'MULTIPATH', SEG_ON['fair'], TIPS['lamp_mp']),
            ('static', 'STATIC CUT', SEG_ON['fair'], TIPS['lamp_static']),
            ('agc', 'AGC', SEG_ON['good'], TIPS['lamp_agc']),
            ('clip', 'CLIP', SEG_ON['poor'], TIPS['lamp_clip'])])
        nr = tb.nr_reduction_db if getattr(tb, 'noise_reduction', False) else 0.0
        dip = tb.dip_activity if getattr(tb, 'dip_hicut', False) else 0.0
        mp = max(0.0, tb.mp_excess_db, tb.eq_gain_db if tb.eq_active else 0.0)
        self._lamps.show('stereo', tb.stereo_indicator)
        self._lamps.show('rds', tb.rds_synced)
        self._lamps.show('echo', tb.eq_active)
        self._lamps.show('nr', nr > 0.5)
        self._lamps.show('mp', tb.eq_gate or mp >= tb.EQ_MP_ON_DB)
        self._lamps.show('static', dip > 0.02)
        self._lamps.show('agc', tb.agc_enabled)
        self._lamps.show('clip', tb.clip_pct > 0.01)

        self._meters.set_rows([
            ('q', 'Signal quality', 'high', TIPS['quality'], None),
            ('snr', 'Signal strength', 'high', TIPS['strength'], None),
            ('mp', 'Echoes', 'low', TIPS['echo'], None),
            ('eq', 'Echo canceller', 'help', TIPS['eqfix'], None),
            ('nr', 'Noise reduction', 'help', TIPS['nr'], None),
            ('dip', 'Static cut', 'help', TIPS['static'], None),
            ('st', 'Stereo', 'help', TIPS['stereo'], None),
            ('tr', 'Treble', 'help', TIPS['treble'], None),
            ('bw', 'Bandwidth', 'help', TIPS['bw'], None),
            ('mod', 'Modulation', 'limit', TIPS['mod'], 0.75)])
        q, pre = tb.cnr_db, tb.pre_cnr_db
        snr = tb.spec_snr_db if tb.spec_snr_db is not None else 0.0
        self._meters.show('q', q / 35, f"{q:4.1f} dB",
                          ghost=pre / 35 if tb.eq_active and abs(q - pre) > 0.5 else None)
        self._meters.show('snr', snr / 50, f"{snr:4.1f} dB")
        self._meters.show('mp', mp / 25, f"{mp:4.1f} dB")
        if tb.eq_active:
            self._meters.show('eq', tb.eq_gain_db / 15, f"+{max(0.0, tb.eq_gain_db):.1f} dB")
        else:
            self._meters.show('eq', 0, 'off' if tb.eq_mode == 'off'
                              else 'learning' if tb.eq_gate else 'standby')
        self._meters.show('nr', nr / 12, 'off' if not getattr(tb, 'noise_reduction', False)
                          else 'idle' if nr < 0.1 else f"-{nr:.1f} dB")
        self._meters.show('dip', dip, f"{100 * dip:3.0f}%" if getattr(tb, 'dip_hicut', False) else 'off')
        self._meters.show('st', tb.current_blend if tb.stereo_indicator else 0,
                          f"{100 * tb.current_blend:3.0f}%" if tb.stereo_indicator else 'mono')
        self._meters.show('tr', tb.current_treble, f"{100 * tb.current_treble:3.0f}%")
        ifk = tb.if_khz or tb.IF_WIDE_KHZ
        occ = tb.occupied_khz
        self._meters.show('bw', min(ifk, 100) / 100,
                          'wide' if ifk >= tb.IF_WIDE_KHZ else f"\u00b1{ifk:3.0f} kHz",
                          ghost=min(occ, 100) / 100 if occ else None)
        dev = tb.dev_khz or 0.0
        self._meters.show('mod', dev / 100, f"{dev:3.0f} kHz")

        self._signal_bars(q, snr)
        self._rds_show(tb)
        self._hist_pts.append((pre, q, tb.eq_active))
        self._hist_draw(False)

    def _toggle_advanced(self):
        if self._adv_visible:
            self._adv.withdraw()
            self._adv_visible = False
        else:
            self._adv.deiconify()
            self._adv.lift()
            self._adv_visible = True
            self._spec_reset()
            self._spec_loop()

    def _spec_reset(self):
        """(Re)draw the spectrum grid for the current mode."""
        cv, mode = self._spec, self._spec_mode.get()
        cv.delete('all')
        x0, y0 = 34, 6
        self._spec_avg, self._spec_top = None, None
        for k in range(0, SPEC_RANGE_DB + 1, 10):            # horizontal dB lines
            y = y0 + SPEC_H * k / SPEC_RANGE_DB
            cv.create_line(x0, y, x0 + SPEC_W, y, fill='#14302c')
        self._spec_db_ids = [cv.create_text(x0 - 4, y0 + SPEC_H * k / SPEC_RANGE_DB,
                                            text='', anchor='e', font=('Courier', 7),
                                            fill='#3f6f68')
                             for k in range(0, SPEC_RANGE_DB + 1, 10)]
        if self.band == 'AM' and mode == 'RF':
            self._spec_title.config(text='CHANNEL SPECTRUM  (+/-24 kHz, dB re FS)')
            marks = [(-20, '-20'), (-10, '-10'), (0, '0'), (10, '+10'), (20, '+20')]
            fx = lambda khz: x0 + SPEC_W * (khz + 24) / 48
        elif self.band == 'AM':
            self._spec_title.config(text='AUDIO SPECTRUM  (L+R, dB re 100% modulation)')
            marks = [(5, '5'), (10, '10'), (15, '15'), (20, '20')]
            fx = lambda khz: x0 + SPEC_W * khz / 24
        elif mode == 'RF':
            self._spec_title.config(text='CHANNEL SPECTRUM  (+/-120 kHz, dB re FS)')
            marks = [(-100, '-100'), (-50, '-50'), (0, '0'), (50, '+50'), (100, '+100')]
            fx = lambda khz: x0 + SPEC_W * (khz + 120) / 240
        else:
            self._spec_title.config(text='MPX SPECTRUM  (dB re 75 kHz deviation)')
            marks = [(15, '15'), (19, '19'), (38, '38'), (53, '53'), (57, '57'), (100, '100')]
            fx = lambda khz: x0 + SPEC_W * khz / 120
        for khz, txt in marks:
            x = fx(khz)
            cv.create_line(x, y0, x, y0 + SPEC_H, fill='#14302c')
            cv.create_text(x, y0 + SPEC_H + 9, text=txt, font=('Courier', 7), fill='#3f6f68')
        self._spec_line = cv.create_line(x0, y0 + SPEC_H, x0 + SPEC_W, y0 + SPEC_H,
                                         fill=LEGEND_LIT, width=1)
        self._spec_x0, self._spec_y0 = x0, y0
        if getattr(self, '_scope', None):
            self._scopes_reset()

    def _spec_loop(self):
        if not self._adv_visible:
            return
        for job in (self._spec_draw, self._scopes_draw, self._dash_update):
            try:
                job()
            except Exception as e:                     # report each kind of fault once
                key = (job.__name__, type(e).__name__)
                if key not in self._adv_errors:
                    self._adv_errors.add(key)
                    traceback.print_exc()
        self.root.after(100, self._spec_loop)

    def _spec_draw(self):
        tb = self.tb
        if not tb:
            return
        mode = self._spec_mode.get()
        if mode == 'RF':
            x = tb.snapshot('iq')
            n = len(x)
            w = np.hanning(n).astype(np.float32)
            p = np.abs(np.fft.fftshift(np.fft.fft(x * w))) ** 2 / (np.sum(w) ** 2)
        else:
            x = tb.snapshot('mpx')
            n = len(x)
            w = np.hanning(n).astype(np.float32)
            # amplitude re a full-deviation sine (1.8 in MPX units)
            full = getattr(tb, 'MPX_FULL', 1.8)
            p = (2 * np.abs(np.fft.rfft(x * w))[:n // 2] / np.sum(w) / full) ** 2
        if not np.any(p):
            return
        if self._spec_avg is None or len(self._spec_avg) != len(p):
            self._spec_avg = p
        else:
            self._spec_avg += SPEC_AVG * (p - self._spec_avg)
        cols = SPEC_W
        db = 10 * np.log10(self._spec_avg[: len(self._spec_avg) // cols * cols]
                           .reshape(cols, -1).max(axis=1) + 1e-20)
        if mode == 'RF':                                     # follow the signal level
            want = np.ceil(db.max() / 10) * 10 + 10
            self._spec_top = want if self._spec_top is None else \
                max(want, self._spec_top - 0.5)
            top = self._spec_top
        else:
            top = 0.0
        for k, tid in enumerate(self._spec_db_ids):
            self._spec.itemconfig(tid, text=f'{top - 10 * k:.0f}')
        y = self._spec_y0 + SPEC_H * np.clip((top - db) / SPEC_RANGE_DB, 0, 1)
        xs = self._spec_x0 + np.arange(cols)
        self._spec.coords(self._spec_line, *np.column_stack((xs, y)).ravel().tolist())

    # ------------------------------------------------------------------
    # Display: frequency or clock
    # ------------------------------------------------------------------

    def _toggle_display(self):
        self._clock_mode = not self._clock_mode
        self._freq_until = 0.0
        self._refresh_display()

    def _refresh_display(self):
        """Frequency (FM lit) or 12-hour clock with colon (FM dark). In clock
        mode, tuning shows the frequency for CLOCK_FREQ_HOLD_S."""
        show_freq = (self.power_on and not self._tape_active()
                     and (not self._clock_mode or self._seek_state is not None
                          or time.monotonic() < self._freq_until))
        if show_freq:
            shown = (f'{self.freq / 1e3:.0f}' if self.band == 'AM' else f'{self.freq / 1e6:.1f}', False)
        else:
            t = datetime.datetime.now()
            shown = (f'{t.hour % 12 or 12:2d}{t.minute:02d}', True)
        if shown != self._shown_display:
            self._shown_display = shown
            self.seg_display.set_text(shown[0])
            self.seg_display.set_colon(shown[1])
        self._set_legend('FM', show_freq and self.band == 'FM')
        self._set_legend('AM', show_freq and self.band == 'AM')

    def _freq_text(self):
        return f'{self.freq / 1e3:.0f} kHz' if self.band == 'AM' else f'{self.freq / 1e6:.1f} MHz'

    # ------------------------------------------------------------------
    # Cassette deck
    # ------------------------------------------------------------------

    def _build_deck(self, parent, width):
        """AUTO REVERSE door (click it to build a tape), then rewind,
        STOP EJECT and fast forward, with the amber direction arrows outside."""
        self._door = tk.Canvas(parent, width=width, height=DOOR_H + DOOR_TAB_H, bg='#1a1a1a',
                               highlightthickness=0, cursor='hand2')
        self._door.pack(pady=(BADGE_SIZE[1] + 20, 0), anchor='w')   # 10 px each side of the badge;
                                                                     # the keys sit right under the lip
        self._door.bind('<Button-1>', self._door_menu)
        # transport: arrows flush with the door's inner edges, buttons fill between
        tr = tk.Frame(parent, bg='#1a1a1a')
        tr.pack(anchor='w')
        bw = max(int((width - 68) / 3), 40)
        self._tab_x = (28, 28 + 3 * bw + 12)       # rewind's left edge to fast forward's right edge
        self._arrow_l = tk.Canvas(tr, width=14, height=TRANSPORT_H, bg='#1a1a1a', highlightthickness=0)
        self._arrow_l.pack(side=tk.LEFT, padx=(8, 6))
        small = ('Eurostile', 7, 'bold')
        self._face_button(tr, None, size=(bw, TRANSPORT_H), padx=(0, 6), square=True,
                          text='\u25c0', font=('Helvetica', 9), command=self._tape_rew)
        self._face_button(tr, None, size=(bw, TRANSPORT_H), padx=(0, 6), square=True,
                          text='STOP EJECT', font=small, command=self._tape_eject)
        self._face_button(tr, None, size=(bw, TRANSPORT_H), padx=(0, 6), square=True,
                          text='\u25b6', font=('Helvetica', 9), command=self._tape_ff)
        self._arrow_r = tk.Canvas(tr, width=14, height=TRANSPORT_H, bg='#1a1a1a', highlightthickness=0)
        self._arrow_r.pack(side=tk.LEFT, padx=(0, 8))
        self._draw_deck_face()

    def _draw_deck_face(self):
        if not hasattr(self, '_door'):
            return
        cv = self._door
        cv.delete('all')
        w, h = int(cv['width']), int(cv['height'])
        top = DOOR_H - 1                                   # the framed section...
        tx0, tx1 = self._tab_x                             # ...and the lip, over the transport keys
        tx1 -= 1
        cv.create_polygon(1, 1, w - 2, 1, w - 2, top, tx1, top, tx1, h - 1, tx0, h - 1, tx0, top, 1, top,
                          fill=THEME['door'], outline='#000000')
        cv.create_rectangle(16, 7, w - 17, top - 6, outline=THEME['door_edge'])
        cv.create_text(w / 2, top / 2 + 0.5, text='A U T O   R E V E R S E',
                       font=('Eurostile', 8, 'bold'), fill=THEME['door_print'])   # never lit
        if hasattr(self, '_badge'):
            self._draw_badge()
        m = TRANSPORT_H / 2
        for c, pts in ((self._arrow_l, (12, m - 5, 12, m + 5, 2, m)),
                       (self._arrow_r, (2, m - 5, 2, m + 5, 12, m))):
            c.delete('all')
            c.create_polygon(*pts, fill=THEME['arrow_off'], outline='', tags='a')
        self._deck_lit = None

    def _draw_badge(self):
        cv = self._badge
        cv.delete('all')
        w, h = BADGE_SIZE
        text = getattr(self, 'badge_text', '')
        if text:
            fam = BADGE_FONT[0] if BADGE_FONT[0] in tkfont.families() else 'Helvetica'
            f = tkfont.Font(family=fam, size=BADGE_FONT[1], weight=BADGE_FONT[2])
            w = max(w, f.measure(text) + 14)
            h = max(h, f.metrics('linespace') + 4)
        cv.config(width=w, height=h)
        cv.create_rectangle(0, 0, w - 1, h - 1, outline=THEME['badge'], width=1)
        if text:
            cv.create_text(w / 2, h / 2 - 1, text=text, fill=THEME['badge'], font=(fam, BADGE_FONT[1], BADGE_FONT[2]))

    def _place_badge(self):
        """Centre the rectangle under presets 1 and 2, sitting on the door's top edge."""
        try:
            a, b = self.preset_btns[0], self.preset_btns[1]
            cx = ((a.winfo_rootx() + a.winfo_width() / 2) + (b.winfo_rootx() + b.winfo_width() / 2)) / 2
            bw, bh = int(self._badge['width']), int(self._badge['height'])
            x = cx - self._badge.master.winfo_rootx() - bw / 2
            y = self._door.winfo_y() - bh - 10
            if a.winfo_width() <= 1:
                raise tk.TclError
            self._badge.place(x=int(x), y=int(y))
            self._badge.lift()
        except tk.TclError:
            self.root.after(100, self._place_badge)

    def _tape_active(self):
        return self.deck is not None and self.deck.loaded

    def _update_deck(self):
        """Direction arrows and deck notices, polled with the rest of the UI."""
        if not hasattr(self, '_arrow_l'):
            return
        st = self.deck.status() if self.deck else dict(loaded=False, mode='stop', side='A', msg=None)
        on = st['loaded'] and self.power_on
        lit = (on and st['side'] == 'B', on and st['side'] == 'A')
        if lit != self._deck_lit:
            self._deck_lit = lit
            self._arrow_l.itemconfig('a', fill=THEME['arrow_on'] if lit[0] else THEME['arrow_off'])
            self._arrow_r.itemconfig('a', fill=THEME['arrow_on'] if lit[1] else THEME['arrow_off'])
        if not on:
            return
        if st['msg']:
            self._flash(st['msg'])

    def _tape_text(self):
        """Dot-matrix line while a tape is in: side and position (MM:SS from
        the end of the leader), with the winding direction when winding."""
        d = self.deck
        if d is None or not d.loaded or d.mode in ('stop', 'reverse'):
            return ''.center(self.rds_chars)
        t = max(0.0, d.pos - tape_deck.LEADER_S)
        mmss = f'{int(t // 60):02d}:{int(t % 60):02d}'
        text = {'play': f'{d.side}  {mmss}', 'ff': f'{mmss}  >>', 'rew': f'<<  {mmss}',
                'search': f'SEARCH {mmss}'}.get(d.mode, '')
        return text.center(self.rds_chars)

    def _door_menu(self, event):
        """Click the cassette door: play / choose / create / eject."""
        if tape_deck is None:
            self._flash('NO DECK')
            self._set_status(f'Cassette deck unavailable: {_TAPE_ERR} '
                             f'(pip install miniaudio sounddevice)')
            return
        m = tk.Menu(self.root, tearoff=0)
        spec = self.tape_spec
        can_play = spec is not None and spec.recorded and not (
            self._tape_active() and self.deck.mode != 'stop')
        name = f' ({spec.label})' if spec is not None and spec.recorded else ''
        m.add_command(label=f'Play current tape{name}', command=self._play_current,
                      state=tk.NORMAL if can_play else tk.DISABLED)
        m.add_command(label='Choose tape...', command=self._choose_tape)
        m.add_command(label='Create tape...', command=self._open_tape_window)
        m.add_command(label='Tape settings...', command=self._open_tape_settings,
                      state=tk.NORMAL if spec is not None and spec.recorded else tk.DISABLED)
        m.add_separator()
        m.add_command(label='Stop and eject', command=self._tape_eject,
                      state=tk.NORMAL if self._tape_active() else tk.DISABLED)
        try:
            m.tk_popup(event.x_root, event.y_root)
        finally:
            m.grab_release()

    def _open_tape_window(self):
        if self._tape_win is not None and self._tape_win.winfo_exists():
            self._tape_win.lift()
            return
        self._tape_win = TapeWindow(self, self._draft_spec or self.tape_spec
                                    or tape_deck.TapeSpec(length='Longest'))

    def _open_tape_settings(self):
        if self._tset_win is not None and self._tset_win.winfo_exists():
            self._tset_win.lift()
            return
        spec = self.deck.spec if self._tape_active() else self.tape_spec
        if spec is not None:
            self._tset_win = TapeSettingsWindow(self, spec)

    def _play_current(self):
        if self._tape_active():
            self.deck.play()
        elif self.tape_spec is not None:
            self._insert_tape(self.tape_spec, *self._tape_resume)

    def _choose_tape(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(
            parent=self.root, title='Choose tape', initialdir=self.tape_folder,
            filetypes=[('Tapes', '*.tape *.wav'), ('All files', '*.*')])
        if not p:
            return
        try:
            spec = tape_deck.TapeSpec.load(p)
        except Exception as e:
            self._flash('BAD TAPE')
            self._set_status(f'Cassette: {e}')
            return
        self.tape_folder = os.path.dirname(p)
        self._insert_tape(spec)

    def _insert_tape(self, spec, side='A', pos=0.0):
        """Put a tape in and play. Like a car deck, inserting a tape switches
        the unit on; the radio mutes and the clock shows."""
        if not spec.recorded:
            self._flash('NOT RECORDED')
            return
        self._seek_cancel()
        if self._set_mode:
            self._disarm_set_mode()
        if not self.power_on:
            self._toggle_power()
        try:
            if self.deck is None:
                self.deck = tape_deck.TapeDeck()
            self.deck.set_output_gain(*self._output_gains())
            self.deck.set_tone(self.bass_db, self.treble_db)
            self.deck.set_dnr(self.dnr_on)
            self.deck.set_power(self.power_on)
            self.deck.load(spec, side, pos)
        except Exception as e:
            self._flash('DECK ERROR')
            self._set_status(f'Cassette deck: {e}')
            return
        self.tape_spec = spec
        self._radio_mute()
        self._rds_clear()
        self._save_settings()

    def _tape_settings_changed(self, spec):
        """Type / condition / azimuth / dropouts edited for the tape that's playing."""
        if self._tape_active() and self.deck.spec is not None and (
                self.deck.spec is spec or (spec.path and self.deck.spec.path == spec.path)):
            self.deck.retune(spec.condition, spec.azimuth, spec.dropout, spec.tape_type)
        cur = self.tape_spec
        if cur is not None and cur is not spec and spec.path and cur.path == spec.path:
            cur.tape_type, cur.condition = spec.tape_type, spec.condition
            cur.azimuth, cur.dropout = spec.azimuth, spec.dropout

    def _tape_eject(self):
        """The tape keeps its place: put it back in and it carries on."""
        if not self._tape_active() or not self.power_on:
            return
        self._tape_resume = (self.deck.side, self.deck.pos)
        self.deck.eject()
        self._radio_mute()
        self._flash('EJECT')
        self._save_settings()

    def _tape_rew(self):
        if self._tape_active() and self.power_on:
            self.deck.rewind()

    def _tape_ff(self):
        if self._tape_active() and self.power_on:
            self.deck.fast_forward()

    # ------------------------------------------------------------------
    # Preset logic
    # ------------------------------------------------------------------

    def _toggle_set_mode(self):
        """Arm SET: the SET legend lights until a preset is pressed, SET is
        pressed again, SET_TIMEOUT_S passes, or another control is used."""
        if not self.power_on or self._tape_active():
            return
        if self._set_mode:
            self._disarm_set_mode()
            return
        self._seek_cancel()
        self._set_mode = True
        self._set_legend('SET', True)
        self._set_job = self.root.after(int(SET_TIMEOUT_S * 1000), self._disarm_set_mode)

    def _disarm_set_mode(self):
        self._set_mode = False
        if self._set_job:
            self.root.after_cancel(self._set_job)
            self._set_job = None
        self._set_legend('SET', False)

    def _preset_press(self, idx):
        if not self.power_on or self._tape_active():
            return
        if self._set_mode:
            # Save current frequency into this slot
            self._presets()[idx] = self.freq
            self._disarm_set_mode()
            self._save_settings()
            self._set_status(f'Saved {self._freq_text()} to P{idx + 1}')
        else:
            self._seek_cancel()
            self._tune_to(self._presets()[idx])

    # ------------------------------------------------------------------
    # Tuning
    # ------------------------------------------------------------------

    @staticmethod
    def _snap_in(band, freq):
        """Nearest channel in a band, clamped to its edges."""
        lo, hi, st = BANDS[band]
        n = int(round((hi - lo) / st)) + 1
        idx = min(max(int(round((freq - lo) / st)), 0), n - 1)
        return round(lo + idx * st, -3)

    def _step(self):
        return BANDS[self.band][2]

    def _nchan(self):
        lo, hi, st = BANDS[self.band]
        return int(round((hi - lo) / st)) + 1

    def _snap(self, freq):
        return self._snap_in(self.band, freq)

    def _wrap(self, freq):
        """Nearest channel, wrapping around the band ends (for seek)."""
        lo, hi, st = BANDS[self.band]
        idx = int(round((freq - lo) / st)) % self._nchan()
        return round(lo + idx * st, -3)

    def _presets(self):
        return self.am_presets if self.band == 'AM' else self.presets

    def _tune_to(self, freq):
        freq = self._snap(freq)
        self.freq = freq
        self._freq_until = time.monotonic() + CLOCK_FREQ_HOLD_S
        self._refresh_display()
        self._rds_clear()
        if self.tb:
            self.tb.set_freq(freq)
        if self._set_mode:
            self._disarm_set_mode()

    def _tune_up(self):
        self._seek_cancel()
        self._tune_to(self.freq + self._step())

    def _tune_down(self):
        self._seek_cancel()
        self._tune_to(self.freq - self._step())

    # ------------------------------------------------------------------
    # Seek: step channel by channel (muted), judge each one by circle CNR
    # ------------------------------------------------------------------

    def _seek(self, direction):
        if not self.power_on:
            return
        if self._tape_active():                  # tape: music search to the next song
            self.deck.music_search()
            return
        if self._seek_state:                     # pressing seek again stops here
            self._seek_cancel()
            return
        if not self.tb:
            return
        if self._set_mode:
            self._disarm_set_mode()
        self._seek_state = dict(dir=direction, start=self.freq, steps=0, t0=0.0)
        self._radio_mute()
        self._seek_next()

    def _scan(self):
        """Seek up, listen SCAN_DWELL_S on each station, stop at the top of the
        band (back on the last station found). Press again to keep this one."""
        if not self.power_on or self._tape_active():
            return
        st = self._seek_state
        if st and st.get('scan'):
            self._seek_finish(None if st['parked'] else st['found'])
            return
        if st:
            self._seek_cancel()
        if not self.tb:
            return
        if self._set_mode:
            self._disarm_set_mode()
        self._seek_state = dict(dir=+1, start=self.freq, steps=0, t0=0.0,
                                scan=True, found=None, parked=False)
        self._radio_mute()
        self._seek_next()

    def _scan_resume(self):
        self._seek_job = None
        st = self._seek_state
        if not st or not self.tb:
            self._seek_cancel()
            return
        st['parked'] = False
        self._radio_mute()
        self._seek_next()

    def _seek_next(self):
        st = self._seek_state
        if not st or not self.tb:
            self._seek_cancel()
            return
        st['steps'] += 1
        if st['steps'] >= self._nchan():         # all the way round: nothing found
            self._seek_finish(st['start'])
            return
        nxt = self._wrap(self.freq + st['dir'] * self._step())
        if st.get('scan') and nxt < self.freq:   # scan ends at the top of the band
            self._seek_finish(st['found'] if st['found'] is not None else st['start'])
            return
        self._tune_to(nxt)
        st['t0'] = time.monotonic()
        st.pop('verify', None)
        self._seek_job = self.root.after(60, self._seek_check)

    def _seek_check(self):
        self._seek_job = None
        st = self._seek_state
        if not st or not self.tb:
            self._seek_cancel()
            return
        vals = self.tb.cnr_since_tune()
        waited = time.monotonic() - st['t0']
        if len(vals) < SEEK_QUICK_N:
            if waited > SEEK_TIMEOUT_S:
                self._seek_next()
            else:
                self._seek_job = self.root.after(20, self._seek_check)
            return
        q = float(np.median(vals))
        thr = getattr(self.tb, 'SEEK_MIN_DB', SEEK_MIN_CNR_DB)   # each band its own measure
        if len(vals) < SEEK_CONFIRM_N:
            if q < thr - 3.0:                    # clearly empty: move on now
                self._seek_next()
            else:
                self._seek_job = self.root.after(20, self._seek_check)
            return
        if q < thr:
            self._seek_next()
            return
        # Passed. Before stopping, take SEEK_CONFIRM_N more readings and require
        # those to pass as well, so samples from the previous channel still in
        # the USB/flowgraph buffers can never be what stopped the seek.
        if 'verify' not in st:
            st['verify'] = len(vals)
        fresh = vals[st['verify']:]
        if len(fresh) < SEEK_CONFIRM_N:
            if waited > SEEK_TIMEOUT_S + 0.5:
                self._seek_next()
            else:
                self._seek_job = self.root.after(20, self._seek_check)
            return
        if float(np.median(fresh)) >= thr:
            if st.get('scan'):                   # scan: listen a while, then move on
                st['found'], st['parked'] = self.freq, True
                self._radio_mute()
                self._seek_job = self.root.after(int(SCAN_DWELL_S * 1000), self._scan_resume)
            else:
                self._seek_finish(None)          # stay on this station
        else:
            self._seek_next()

    def _seek_finish(self, freq):
        self._seek_state = None
        if self._seek_job:
            self.root.after_cancel(self._seek_job)
            self._seek_job = None
        if freq is not None:
            self._tune_to(freq)
        self._radio_mute()

    def _seek_cancel(self):
        if self._seek_state or self._seek_job:
            self._seek_finish(None)

    # ------------------------------------------------------------------
    # RDS dot-matrix: station name, then RadioText scrolled through, repeat.
    # The name is the PS; until the PS arrives (or if a station never sends
    # one) the call letters decoded from the PI code stand in.
    # ------------------------------------------------------------------

    def _rds_clear(self):
        self._rds_mode, self._rds_t, self._rt_pos = 'ps', time.monotonic(), 0
        self.rds_display.set_text('')

    def _call_for(self, tb):
        """Call letters for the station: an override from the settings file
        first; else, if the PI isn't call-derived but swapping its first digit
        gives a call that the station itself puts in its PS or RadioText,
        learn that (and save it); else the standard RBDS decode."""
        pi = tb.rds_pi
        if pi is None:
            return ''
        key = f'{pi:04X}'
        if key in self.pi_calls:
            return self.pi_calls[key]
        text = f' {tb.rds_ps} {tb.rds_rt} '.upper()
        for cand in pi_call_candidates(pi):
            if re.search(rf'\b{cand}\b', text):
                self.pi_calls[key] = cand
                self._save_settings()
                return cand
        return tb.rds_call or ''

    def _rds_update(self, tb):
        if time.monotonic() < self._msg_until:
            self.rds_display.set_text(self._msg.center(self.rds_chars))
            return
        if self._tape_active():                  # no RDS on a cassette
            self.rds_display.set_text(self._tape_text())
            return
        if self.band == 'AM':
            moving = self._seek_state and not self._seek_state.get('parked')
            self.rds_display.set_text(('AM STEREO' if tb.stereo_indicator and not moving else '')
                                      .center(self.rds_chars))
            return
        if self._seek_state and not self._seek_state.get('parked'):
            self.rds_display.set_text('')
            return
        now = time.monotonic()
        name = tb.rds_ps.strip() or self._call_for(tb)
        rt = tb.rds_rt.strip()

        if self._rds_mode == 'ps':
            if rt and (not name or now - self._rds_t >= RDS_PS_HOLD_S):
                self._rds_mode, self._rds_t, self._rt_pos = 'rt', now, 0
                self._rt_text = ' ' * self.rds_chars + rt + ' ' * self.rds_chars
            else:
                self.rds_display.set_text(name.center(self.rds_chars))
                return

        # RadioText marquee, one character per step
        if now - self._rds_t >= RDS_SCROLL_S:
            self._rds_t = now
            self._rt_pos += 1
            if self._rt_pos > len(self._rt_text) - self.rds_chars:
                self._rds_mode, self._rds_t = 'ps', now
                self.rds_display.set_text(name.center(self.rds_chars))
                return
        self.rds_display.set_text(self._rt_text[self._rt_pos:self._rt_pos + self.rds_chars])

    def _on_gain_change(self, val):
        gain = float(val)
        # Tk calls this for AGC-driven slider moves too; ignore those
        if self._slider_auto_val is not None and abs(gain - self._slider_auto_val) < 0.05:
            return
        self._slider_auto_val = None
        self.agc_on = False                    # manual override
        if self.tb:
            self.tb.set_manual_gain(gain)
            gain = self.tb.gain_db             # snapped to a real tuner step
        self.rf_gain = gain
        self._style_agc_btn()
        self._update_gain_label(gain)

    def _toggle_agc(self):
        self.agc_on = not self.agc_on
        if self.tb:
            self.tb.set_agc(self.agc_on)
        self._style_agc_btn()

    def _style_agc_btn(self):
        self.agc_btn.set_tint('green' if self.agc_on else None)

    def _update_gain_label(self, gain):
        mode = 'AGC' if self.agc_on else 'MAN'
        self.gain_label.config(text=f'{mode} {gain:4.1f} dB')

    # ------------------------------------------------------------------
    # UI update loop (~20 Hz)
    # ------------------------------------------------------------------

    def _schedule_update(self):
        self._update_ui()
        self.root.after(50, self._schedule_update)

    def _update_ui(self):
        st = self._seek_state
        self._refresh_display()
        self._set_legend('SCAN', bool(st and st.get('scan')))
        self._set_legend('SET', self._set_mode)
        self._update_deck()

        tb = self.tb
        if not tb or not self.power_on:
            self._set_legend('STEREO', False)
            if not self.power_on:
                self.rds_display.set_text('')
            elif time.monotonic() >= self._msg_until:
                self.rds_display.set_text(self._tape_text() if self._tape_active() else '')
            return

        try:
            # STEREO (kept dark while seek/scan is moving between channels,
            # and while a tape plays: the indicator belongs to the tuner)
            searching = bool(st) and not st.get('parked')
            self._set_legend('STEREO', tb.stereo_indicator and not searching
                             and not self._tape_active())

            self._rds_update(tb)

            # AGC moves the slider; remember the value so it is not taken as a drag
            if tb.agc_enabled:
                g = tb.gain_db
                if abs(self.gain_var.get() - g) > 0.05:
                    self._slider_auto_val = g
                    self.gain_var.set(g)
                self.rf_gain = g
                self._update_gain_label(g)


        except Exception:
            pass

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def _on_close(self):
        if self._seek_state and self._seek_state.get('start') is not None \
                and not self._seek_state.get('parked'):
            self.freq = self._seek_state['start']      # don't remember a half-finished seek
        self._seek_state = None
        self._save_settings()
        self.running = False
        if self.deck:
            try:
                self.deck.eject()
            except Exception:
                pass
        tb, self.tb = self.tb, None
        if tb is not None:
            try:
                tb.stop()
                tb.wait()
                tb.close()
            except Exception:
                pass
        self.root.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='FM Radio UI')
    parser.add_argument('--freq',       type=float, default=None,
                        help='frequency in Hz (default: last station played)')
    parser.add_argument('--gain',       type=float, default=None,
                        help='manual gain, or AGC starting point (dB; default: remembered)')
    parser.add_argument('--no-agc',     action='store_true',
                        help='start in manual gain (default: remembered)')
    parser.add_argument('--lmr-gain',   type=float, default=1.0)
    parser.add_argument('--log',        default=None,
                        help='CSV of receiver metrics (for tuning)')
    parser.add_argument('--record-iq',  default=None,
                        help='raw IQ recording, int8 at 2.4 Msps (4.8 MB/s)')
    parser.add_argument('--am-source',  default='direct_q', choices=('direct_q', 'native', 'upconverter'),
                        help='AM: Q-branch direct sampling (RTL-SDR Blog V3), native HF tuning '
                             '(RTL-SDR Blog V4) or an external upconverter')
    parser.add_argument('--upconverter-hz', type=float, default=125e6,
                        help='upconverter offset for --am-source upconverter (default 125 MHz)')
    args = parser.parse_args()

    root = tk.Tk()

    style = ttk.Style(root)
    style.theme_use('default')
    style.configure('Horizontal.TProgressbar',
                    background='#00e8cc', troughcolor='#2a2a2a',
                    bordercolor='#1a1a1a', lightcolor='#00e8cc',
                    darkcolor='#00e8cc')

    FMRadioApp(root,
               freq=args.freq,
               rf_gain=args.gain,
               agc=False if args.no_agc else None,
               lmr_gain=args.lmr_gain,
               log_path=args.log,
               record_iq=args.record_iq,
               am_source=args.am_source,
               upconverter_hz=args.upconverter_hz)

    root.mainloop()


if __name__ == '__main__':
    main()
