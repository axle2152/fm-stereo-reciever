#!/usr/bin/env python3
"""
FM Radio UI
============
AC Delco-inspired interface for the FM Stereo Receiver.
Run this file, not fm_stereo.py directly.

Usage:
    python fm_radio_ui.py
    python fm_radio_ui.py --freq 90.1e6 --gain 40
"""

import argparse
import json
import os
import threading
import time
import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageTk

# Import the GNU Radio backend
from fm_stereo import FMStereoReceiver


# FM band limits (North America)
FM_MIN = 87.5e6
FM_MAX = 107.9e6
FM_STEP = 0.2e6   # 200 kHz channel spacing

# Directory containing led_0.png … led_9.png (same folder as this script)
_ASSET_DIR = os.path.dirname(os.path.abspath(__file__))

# Preset persistence file — lives next to the script
_PREFS_FILE = os.path.join(_ASSET_DIR, 'fm_presets.json')

# Seek/scan tuning
# Raw (unsmoothed) SNR threshold to declare a station found.
# Raise if seek stops on noise; lower if it skips weak-but-real stations.
SEEK_SNR_THRESHOLD = 1.5
# How long to wait after retuning before sampling SNR (RTL-SDR settle time)
SEEK_SETTLE_S      = 0.15
# How long scan dwells on a station before seeking again
SCAN_DWELL_S       = 10.0


# ---------------------------------------------------------------------------
# Preset persistence helpers
# ---------------------------------------------------------------------------

def load_presets(defaults):
    """Load presets from JSON file, falling back to defaults on any error."""
    try:
        with open(_PREFS_FILE, 'r') as f:
            data = json.load(f)
        presets = data.get('presets', defaults)
        # Validate — must be 4 numbers in FM band
        if (isinstance(presets, list) and len(presets) == 4
                and all(FM_MIN <= p <= FM_MAX for p in presets)):
            return presets
    except Exception:
        pass
    return list(defaults)


def save_presets(presets):
    """Persist presets to JSON file, silently ignoring errors."""
    try:
        with open(_PREFS_FILE, 'w') as f:
            json.dump({'presets': presets}, f)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# AC Delco-style LED digit display
# ---------------------------------------------------------------------------

class LedDisplay(tk.Canvas):
    """
    Image-based LED digit display using the hand-drawn led_N.png assets.

    Parameters
    ----------
    parent     : tk parent widget
    num_digits : number of digit slots
    scale      : upscale factor applied with nearest-neighbour resampling
    gap        : gap in pixels between digit cells
    dp_size    : diameter of the decimal-point dot (pixels)
    bg         : canvas / bezel background colour
    asset_dir  : directory containing led_0.png through led_9.png
    """

    _DIGITS = '0123456789'

    def __init__(self, parent, num_digits=4, scale=1.25, gap=3,
                 dp_size=4, bg='#0a0f0e', asset_dir=_ASSET_DIR, **kwargs):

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

        bg_rgba = (0, 0, 0, 255)
        self._tk_images = {}
        for d in self._DIGITS:
            raw    = Image.open(os.path.join(asset_dir, f'led_{d}.png')).convert('RGBA')
            scaled = raw.resize((sw, sh), Image.NEAREST)
            canvas = Image.new('RGBA', (sw, sh), bg_rgba)
            canvas.paste(scaled, mask=scaled.split()[3])
            self._tk_images[d] = ImageTk.PhotoImage(canvas)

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
        self._teal      = '#00e8cc'

        for i in range(num_digits):
            x = pad + i * cell_w
            y = pad

            iid = self.create_image(x, y, anchor='nw', image=self._tk_blank)
            self._digit_ids.append(iid)

            dpx = x + sw + gap - 2
            dpy = y + 8 + sh - dp_size * 3
            dp  = self.create_oval(dpx, dpy, dpx + dp_size, dpy + dp_size,
                                   fill=bg, outline='')
            self._dp_ids.append(dp)

        self.set_text(' ' * num_digits)

    def set_text(self, text):
        """
        Render a string such as '90.5' or '107.9'.
        A '.' immediately after a digit lights that digit's decimal point
        without consuming a slot.  Left-pads with spaces as needed.
        """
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
# Main application
# ---------------------------------------------------------------------------

class FMRadioApp:
    def __init__(self, root, freq=90.5e6, rf_gain=30, lmr_gain=1.0,
                 stereo_exp=0.5, treble_exp=0.7):
        self.root    = root
        self.root.title("FM Radio")
        self.root.resizable(False, False)

        # Tuner state
        self.freq    = freq
        self.rf_gain = rf_gain
        self.running = True
        self.tb      = None

        # Backend init args stored so reconnect can rebuild with same settings
        self._backend_args = dict(
            lmr_gain=lmr_gain,
            stereo_exp=stereo_exp,
            treble_exp=treble_exp,
        )

        # Presets — loaded from disk, fall back to defaults
        _default_presets = [90.1e6, 90.5e6, 94.5e6, 96.1e6]
        self.presets = load_presets(_default_presets)

        # SET mode: True while waiting for the user to pick a slot to overwrite
        self._set_mode = False

        # Dongle reconnect bookkeeping
        self._error_count  = 0
        self._reconnecting = False
        self._MAX_ERRORS   = 5

        # Seek / scan state
        # _seek_dir:  +1 = up, -1 = down, 0 = idle
        # _seek_stop: event that cancels an in-progress seek or scan
        # _scan_mode: True while scan (auto-advancing seek) is active
        self._seek_dir  = 0
        self._seek_stop = threading.Event()
        self._scan_mode = False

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
        disappears or throws a fatal error.  Retries with a 3 s back-off.
        """
        while self.running:
            self._reconnecting = False
            self._error_count  = 0
            self._set_status('Connecting...')

            try:
                self.tb = FMStereoReceiver(
                    freq=self.freq,
                    rf_gain=self.rf_gain,
                    **self._backend_args
                )
                self.tb.start()
                self._set_status('Ready')
                self._blend_loop()

            except Exception as e:
                self._set_status(f'Error: {e}')

            finally:
                tb, self.tb = self.tb, None
                if tb is not None:
                    try:
                        tb.stop()
                        tb.wait()
                    except Exception:
                        pass

            if not self.running:
                break

            self._reconnecting = True
            self._set_status('Dongle lost — retrying in 3 s...')
            for _ in range(30):
                if not self.running:
                    break
                time.sleep(0.1)

    def _blend_loop(self):
        """
        Runs update_blend() every 50 ms.  Returns when _MAX_ERRORS consecutive
        failures occur, signalling _run_backend_loop to reconnect.
        """
        while self.running:
            try:
                self.tb.update_blend()
                self._error_count = 0
            except Exception:
                self._error_count += 1
                if self._error_count >= self._MAX_ERRORS:
                    return
            time.sleep(0.05)

    def _set_status(self, msg):
        """Thread-safe status bar update."""
        try:
            self.root.after(0, lambda: self.status_var.set(msg))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Seek / Scan
    # ------------------------------------------------------------------

    def _is_station(self):
        """
        Return True if the current frequency looks like a real station.
        Uses raw (unsmoothed) SNR so we don't have to wait for the EMA
        to settle at each step.  Called after SEEK_SETTLE_S delay.
        """
        if not self.tb:
            return False
        try:
            return self.tb.raw_snr >= SEEK_SNR_THRESHOLD
        except Exception:
            return False

    def _seek_thread(self, direction):
        """
        Background thread for both SEEK and SCAN.

        direction : +1 (up) or -1 (down)

        SEEK  — steps through the band, stops on first station found.
        SCAN  — same as seek but after SCAN_DWELL_S seconds automatically
                seeks again in the same direction, looping until cancelled.
        """
        self._seek_stop.clear()

        while True:                         # outer loop for SCAN
            # ── single seek pass ──────────────────────────────────────
            start_freq = self.freq
            freq       = start_freq
            wrapped    = False
            steps      = 0   # count steps taken from start

            while not self._seek_stop.is_set():
                freq  += direction * FM_STEP
                steps += 1

                # Wrap around the band
                if freq > FM_MAX:
                    freq    = FM_MIN
                    wrapped = True
                elif freq < FM_MIN:
                    freq    = FM_MAX
                    wrapped = True

                # Avoid infinite loop — if we've lapped back to start
                if wrapped and abs(freq - start_freq) < FM_STEP / 2:
                    self._set_status('No stations found')
                    self._seek_stop.set()
                    break

                # Retune and let the RTL-SDR settle
                self._tune_to(freq)
                time.sleep(SEEK_SETTLE_S)

                if self._seek_stop.is_set():
                    break

                # Skip the SNR check for the first 2 steps so that a strong
                # station we just left can't immediately pull us back.
                # Its signal bleeds into adjacent channels and would otherwise
                # cause seek to detect it one step away and then step back onto it.
                if steps < 3:
                    continue

                if self._is_station():
                    # Step back one — the SNR threshold is crossed while
                    # approaching the carrier, so we're one channel past it.
                    freq = freq - direction * FM_STEP
                    freq = max(FM_MIN, min(FM_MAX, freq))
                    self._tune_to(freq)
                    time.sleep(SEEK_SETTLE_S)
                    label = 'Seek' if not self._scan_mode else 'Scan'
                    self._set_status(f'{label}: {freq / 1e6:.1f} MHz')
                    break

            # ── check whether scan should dwell then continue ─────────
            if not self._scan_mode or self._seek_stop.is_set():
                break

            # Dwell on the found station, then seek again
            # Check _seek_stop every 100 ms during the dwell
            self._set_status(
                f'Scan: {self.freq / 1e6:.1f} MHz — '
                f'next in {SCAN_DWELL_S:.0f} s'
            )
            dwell_end = time.monotonic() + SCAN_DWELL_S
            while time.monotonic() < dwell_end:
                if self._seek_stop.is_set():
                    break
                time.sleep(0.1)

            if self._seek_stop.is_set():
                break

        # ── clean up UI state ─────────────────────────────────────────
        self._seek_dir  = 0
        self._scan_mode = False
        self.root.after(0, self._update_seek_buttons)

    def _start_seek(self, direction):
        """
        Start a seek in the given direction.
        Cancels any in-progress seek/scan first.
        """
        self._cancel_seek()
        self._seek_dir  = direction
        self._scan_mode = False
        self._update_seek_buttons()
        threading.Thread(
            target=self._seek_thread, args=(direction,), daemon=True
        ).start()

    def _toggle_scan(self, direction):
        """
        Toggle scan mode.  If scan is already running (in any direction),
        pressing SCAN again cancels it.  Otherwise starts a new scan.
        """
        if self._scan_mode:
            self._cancel_seek()
            self._set_status('Scan stopped')
        else:
            self._cancel_seek()
            self._seek_dir  = direction
            self._scan_mode = True
            self._update_seek_buttons()
            threading.Thread(
                target=self._seek_thread, args=(direction,), daemon=True
            ).start()

    def _cancel_seek(self):
        """Signal any running seek/scan thread to stop and wait for it."""
        self._seek_stop.set()
        # Give the thread up to 1 s to notice and exit
        deadline = time.monotonic() + 1.0
        while self._seek_dir != 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self._seek_dir  = 0
        self._scan_mode = False

    def _update_seek_buttons(self):
        """Reflect seek/scan active state in button colours."""
        active_col = '#ff8800'
        idle_col   = '#00ff99'
        scan_col   = '#ff4400'

        seek_active = self._seek_dir != 0 and not self._scan_mode
        scan_active = self._scan_mode

        #self.seek_dn_btn.config(
        #    fg=active_col if (seek_active and self._seek_dir == -1) else idle_col)
        self.seek_up_btn.config(
            fg=active_col if (seek_active and self._seek_dir == +1) else idle_col)
        #self.scan_dn_btn.config(
        #    fg=scan_col   if (scan_active  and self._seek_dir == -1) else idle_col)
        self.scan_up_btn.config(
            fg=scan_col   if (scan_active  and self._seek_dir == +1) else idle_col)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = self.root
        root.configure(bg='#1a1a1a')

        # ── LED frequency display ──────────────────────────────────────
        seg_frame = tk.Frame(root, bg='#000000', padx=6, pady=6)
        seg_frame.pack(padx=6, pady=(10, 0))

        self.seg_display = LedDisplay(
            seg_frame, num_digits=4, scale=1.1, gap=4,
            dp_size=5, bg='#000000', asset_dir=_ASSET_DIR,
        )
        self.seg_display.pack(side=tk.LEFT)

        tk.Label(seg_frame, text='FM', font=('Eurostile', 10, 'bold'),
                 fg='#00e8cc', bg='#000000', width=2).pack(
            side=tk.LEFT, anchor='s', pady=(0, 3))

        self._update_seg_display(self.freq)

        # ── STEREO indicator ──────────────────────────────────────────
        self.stereo_var = tk.StringVar(value='')
        tk.Label(seg_frame, textvariable=self.stereo_var,
                 font=('Eurostile', 10, 'bold'),
                 fg='#00e8cc', bg='#000000', width=8).pack(
            side=tk.LEFT, anchor='s', padx=0, pady=(0, 3))

        # ── Signal / Blend / Volume meters ────────────────────────────
        self.sig_bar,   self.sig_val_var   = self._make_meter(root, 'SIG')
        self.blend_bar, self.blend_val_var = self._make_meter(root, 'ST ')
        # self.vol_bar,   self.vol_val_var   = self._make_meter(root, 'VOL')

        # ── Seek / Scan + Tune buttons ────────────────────────────────
        #
        #  Layout (left to right):
        #    SCAN◀  SEEK◀  ◀◀  ◀  ▶  ▶▶  SEEK▶  SCAN▶
        #
        tune_frame = tk.Frame(root, bg='#1a1a1a')
        tune_frame.pack(pady=12)

        # Seek/scan buttons share the same style as tune buttons but narrower
        seek_style = dict(
            font=('Eurostile', 9, 'bold'),
            fg='#00ff99', bg='#2a2a2a',
            activeforeground='#ffffff', activebackground='#004422',
            relief=tk.FLAT, width=5, pady=6
        )
        btn_style = dict(
            font=('Eurostile', 14, 'bold'),
            fg='#00ff99', bg='#2a2a2a',
            activeforeground='#ffffff', activebackground='#004422',
            relief=tk.FLAT, width=4, pady=6
        )

        self.scan_up_btn = tk.Button(
            tune_frame, text='SCAN', command=lambda: self._toggle_scan(+1),
            **seek_style)
        self.scan_up_btn.pack(side=tk.LEFT, padx=2)

        # self.scan_dn_btn = tk.Button(
        #    tune_frame, text='SCN◀', command=lambda: self._toggle_scan(-1),
        #    **seek_style)
        # self.scan_dn_btn.pack(side=tk.LEFT, padx=2)

        # self.seek_dn_btn = tk.Button(
        #    tune_frame, text='SEK◀', command=lambda: self._start_seek(-1),
        #    **seek_style)
        # self.seek_dn_btn.pack(side=tk.LEFT, padx=2)

        self.seek_up_btn = tk.Button(
            tune_frame, text='SEEK', command=lambda: self._start_seek(+1),
            **seek_style)
        self.seek_up_btn.pack(side=tk.LEFT, padx=2)

        # tk.Button(tune_frame, text='◀◀', command=self._tune_down,
        #          **btn_style).pack(side=tk.LEFT, padx=2)
        tk.Button(tune_frame, text='◀ TUNE',  command=self._tune_down,
                  **seek_style).pack(side=tk.LEFT, padx=2)
        tk.Button(tune_frame, text='TUNE ▶',  command=self._tune_up,
                  **seek_style).pack(side=tk.LEFT, padx=2)
        #tk.Button(tune_frame, text='▶▶', command=self._tune_up,
        #          **btn_style).pack(side=tk.LEFT, padx=2)

        

        
        # ── Preset buttons + SET ──────────────────────────────────────
        preset_frame = tk.Frame(root, bg='#1a1a1a')
        preset_frame.pack(pady=4)

        p_style = dict(font=('Eurostile', 9), fg='#888888', bg='#2a2a2a',
                       activeforeground='#00ff99', activebackground='#1a1a1a',
                       relief=tk.FLAT, width=7, pady=4)

        self.preset_btns = []
        for i in range(4):
            btn = tk.Button(preset_frame,
                            text=self._preset_label(i),
                            command=lambda idx=i: self._preset_press(idx),
                            **p_style)
            btn.pack(side=tk.LEFT, padx=2)
            self.preset_btns.append(btn)

        self.set_btn = tk.Button(
            preset_frame, text='SET',
            command=self._toggle_set_mode,
            font=('Eurostile', 9), fg='#888888', bg='#2a2a2a',
            activeforeground='#ffffff', activebackground='#442200',
            relief=tk.FLAT, width=4, pady=4)
        self.set_btn.pack(side=tk.LEFT, padx=(8, 2))

        # ── RF Gain slider ────────────────────────────────────────────
        gain_frame = tk.Frame(root, bg='#1a1a1a')
        gain_frame.pack(fill=tk.X, padx=16, pady=8)

        tk.Label(gain_frame, text='RF GAIN', font=('Eurostile', 9),
                 fg='#555555', bg='#1a1a1a').pack(side=tk.LEFT, padx=(0, 8))

        self.gain_var = tk.DoubleVar(value=self.rf_gain)
        tk.Scale(gain_frame, variable=self.gain_var,
                 from_=0, to=50, orient=tk.HORIZONTAL, length=150,
                 bg='#1a1a1a', fg='#555555', troughcolor='#2a2a2a',
                 highlightthickness=0,
                 command=self._on_gain_change).pack(side=tk.LEFT)

        self.gain_label = tk.Label(gain_frame, text=f'{self.rf_gain:.0f} dB',
                                   font=('Eurostile', 9), fg='#555555',
                                   bg='#1a1a1a', width=6)
        self.gain_label.pack(side=tk.LEFT, padx=(6, 0))

        # ── Status bar ────────────────────────────────────────────────
        self.status_var = tk.StringVar(value='Starting...')
        tk.Label(root, textvariable=self.status_var,
                 font=('Eurostile', 8), fg='#444444', bg='#111111',
                 anchor='w', padx=8).pack(fill=tk.X, side=tk.BOTTOM, ipady=3)

    def _make_meter(self, parent, label):
        """Helper: one labelled progress-bar row. Returns (bar, StringVar)."""
        frame = tk.Frame(parent, bg='#1a1a1a')
        frame.pack(fill=tk.X, padx=16, pady=2)
        tk.Label(frame, text=label, font=('Eurostile', 9),
                 fg='#555555', bg='#1a1a1a', width=4).pack(
            side=tk.LEFT, padx=(0, 6))
        bar = ttk.Progressbar(frame, orient='horizontal',
                              length=200, mode='determinate')
        bar.pack(side=tk.LEFT)
        bar['value'] = 0
        val_var = tk.StringVar(value='--')
        tk.Label(frame, textvariable=val_var, font=('Eurostile', 9),
                 fg='#555555', bg='#1a1a1a', width=8).pack(
            side=tk.LEFT, padx=(6, 0))
        return bar, val_var

    # ------------------------------------------------------------------
    # Preset logic
    # ------------------------------------------------------------------

    def _preset_label(self, idx):
        return f'P{idx + 1}\n{self.presets[idx] / 1e6:.1f}'

    def _toggle_set_mode(self):
        """Arm or disarm SET mode."""
        self._set_mode = not self._set_mode
        if self._set_mode:
            self.set_btn.config(fg='#ff8800', bg='#332200')
            for btn in self.preset_btns:
                btn.config(fg='#ff8800', bg='#332200')
            self._set_status(
                'SET: press a preset to save current frequency — '
                'press SET again to cancel')
        else:
            self._disarm_set_mode()
            self._set_status('Ready')

    def _disarm_set_mode(self):
        self._set_mode = False
        self.set_btn.config(fg='#888888', bg='#2a2a2a')
        for btn in self.preset_btns:
            btn.config(fg='#888888', bg='#2a2a2a')

    def _preset_press(self, idx):
        if self._set_mode:
            self.presets[idx] = self.freq
            self.preset_btns[idx].config(text=self._preset_label(idx))
            save_presets(self.presets)
            self._disarm_set_mode()
            self._set_status(f'Saved {self.freq / 1e6:.1f} MHz to P{idx + 1}')
        else:
            self._tune_to(self.presets[idx])

    # ------------------------------------------------------------------
    # Tuning
    # ------------------------------------------------------------------

    def _update_seg_display(self, freq):
        self.seg_display.set_text(f'{freq / 1e6:.1f}')

    def _tune_to(self, freq):
        freq = max(FM_MIN, min(FM_MAX, freq))
        self.freq = freq
        self._update_seg_display(freq)
        if self.tb:
            self.tb.set_freq(freq)
        if self._set_mode:
            self._disarm_set_mode()

    def _tune_up(self):
        self._cancel_seek()
        self._tune_to(self.freq + FM_STEP)

    def _tune_down(self):
        self._cancel_seek()
        self._tune_to(self.freq - FM_STEP)

    def _on_gain_change(self, val):
        gain = float(val)
        self.rf_gain = gain
        self.gain_label.config(text=f'{gain:.0f} dB')
        if self.tb:
            self.tb.set_gain(gain)

    # ------------------------------------------------------------------
    # UI update loop (~20 Hz)
    # ------------------------------------------------------------------

    def _schedule_update(self):
        self._update_ui()
        self.root.after(50, self._schedule_update)

    def _update_ui(self):
        if not self.tb:
            if self._reconnecting:
                self.stereo_var.set('')
                for bar, var in [(self.sig_bar,   self.sig_val_var),
                                 (self.blend_bar, self.blend_val_var)]:
                #for bar, var in [(self.sig_bar,   self.sig_val_var),
                #                 (self.blend_bar, self.blend_val_var),
                #                 (self.vol_bar,   self.vol_val_var)]:
                    bar['value'] = 0
                    var.set('--')
            return

        try:
            self.stereo_var.set('STEREO' if self.tb.is_stereo else '')

            blend_pct = self.tb.current_blend * 100
            self.blend_bar['value'] = blend_pct
            self.blend_val_var.set(f'{blend_pct:.0f}%')

            sig_pct = float(np.clip(
                (self.tb.sig_quality_db - 20) / 9 * 100, 0, 100))
            self.sig_bar['value'] = sig_pct
            self.sig_val_var.set(f'{self.tb.sig_quality_db:.0f}dB')

            #vol_pct = self.tb.current_vol * 100
            #self.vol_bar['value'] = vol_pct
            #self.vol_val_var.set(f'{vol_pct:.0f}%')

            self.status_var.set(
                f'SNR: {self.tb.pilot_snr:.2f}  '
                f'SigQ: {self.tb.sig_quality_db:.1f}dB'
            )

        except Exception:
            pass

    # ------------------------------------------------------------------
    # Window close
    # ------------------------------------------------------------------

    def _on_close(self):
        self._cancel_seek()
        self.running = False
        tb, self.tb = self.tb, None
        if tb is not None:
            try:
                tb.stop()
                tb.wait()
            except Exception:
                pass
        self.root.destroy()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='FM Radio UI')
    parser.add_argument('--freq',       type=float, default=90.5e6,
                        help='Initial frequency Hz (default: 90.5 MHz)')
    parser.add_argument('--gain',       type=float, default=30,
                        help='RF gain dB (default: 30)')
    parser.add_argument('--lmr-gain',   type=float, default=1.0)
    parser.add_argument('--stereo-exp', type=float, default=0.5)
    parser.add_argument('--treble-exp', type=float, default=0.7)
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
               lmr_gain=args.lmr_gain,
               stereo_exp=args.stereo_exp,
               treble_exp=args.treble_exp)

    root.mainloop()


if __name__ == '__main__':
    main()