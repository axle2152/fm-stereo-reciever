#!/usr/bin/env python3
"""
FM Radio UI - Simple functional interface
==========================================
Basic tkinter UI for the FM Stereo Receiver.
Version 1 - functional, unskinned.
Run this file, not fm_stereo.py directly.

Usage:
    python fm_radio_ui.py
    python fm_radio_ui.py --freq 90.1e6 --gain 40
"""

import argparse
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
FM_MIN = 87.9e6
FM_MAX = 107.9e6
FM_STEP = 0.2e6   # 200kHz channel spacing

# Directory containing led_0.png … led_9.png
# Defaults to the same folder as this script.
_ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '')


# ---------------------------------------------------------------------------
# AC Delco-style LED digit display
# ---------------------------------------------------------------------------
# Uses the original hand-drawn led_0..9 PNG images, scaled with nearest-
# neighbour so the pixel structure stays crisp.  A blank (all-black) image
# is used for the space character.
#
# The decimal point is a small canvas rectangle rendered between digit cells
# in the same teal colour as the lit segments.
# ---------------------------------------------------------------------------

class LedDisplay(tk.Canvas):
    """
    Image-based LED digit display using the hand-drawn led_N.png assets.

    Parameters
    ----------
    parent     : tk parent widget
    num_digits : number of digit slots
    scale      : integer or float upscale factor (nearest-neighbour).
                 2 = 2× pixel-perfect; 1.25 = 125% etc.
    gap        : gap in pixels between digit cells
    dp_size    : diameter of the decimal-point dot (pixels)
    bg         : canvas / bezel background colour
    """

    _DIGITS = '0123456789'

    def __init__(self, parent, num_digits=4, scale=1, gap=2,
                 dp_size=3, bg='#0a0f0e', asset_dir=_ASSET_DIR, **kwargs):

        self._num_digits = num_digits
        self._scale      = scale
        self._gap        = gap
        self._dp_size    = dp_size
        self._bg         = bg

        # ------------------------------------------------------------------
        # Load & scale all digit images.  We build:
        #   self._tk_images : dict  digit_char -> PhotoImage  (lit)
        #   self._tk_blank  : PhotoImage for ' ' (space / unlit digit)
        # ------------------------------------------------------------------
        src = Image.open(os.path.join(asset_dir, 'led_0.png')).convert('RGBA')
        sw = max(1, round(src.width  * scale))
        sh = max(1, round(src.height * scale))
        self._dw = sw   # scaled digit width
        self._dh = sh   # scaled digit height

        self._tk_images = {}
        for d in self._DIGITS:
            raw = Image.open(
                os.path.join(asset_dir, f'led_{d}.png')
            ).convert('RGBA')
            scaled = raw.resize((sw, sh), Image.NEAREST)
            # Flatten onto a black background so the bg colour shows correctly
            bg_img = Image.new('RGBA', (sw, sh), (10, 15, 14, 255))
            bg_img.paste(scaled, mask=scaled.split()[3])
            self._tk_images[d] = ImageTk.PhotoImage(bg_img)

        # Blank digit: solid background colour
        blank = Image.new('RGBA', (sw, sh), (10, 15, 14, 255))
        self._tk_blank = ImageTk.PhotoImage(blank)

        # ------------------------------------------------------------------
        # Canvas sizing:
        #   num_digits cells + gaps between them + dp slot after each cell
        #   dp_slot width = dp_size + gap
        # ------------------------------------------------------------------
        pad      = 8
        dp_slot  = dp_size + gap          # horizontal space reserved for DP
        cell_w   = sw + dp_slot           # each digit + its DP zone
        total_w  = num_digits * cell_w - gap + pad * 2   # last gap not needed
        total_h  = sh + pad * 2

        super().__init__(
            parent,
            width=total_w,
            height=total_h,
            bg=bg,
            highlightthickness=0,
            **kwargs
        )

        self._digit_ids = []   # canvas image item id per slot
        self._dp_ids    = []   # canvas rect item id (decimal point) per slot

        teal = '#00e8cc'
        for i in range(num_digits):
            x = pad + i * cell_w
            y = pad

            iid = self.create_image(x, y, anchor='nw', image=self._tk_blank)
            self._digit_ids.append(iid)

            # Decimal point dot, centred vertically at the bottom quarter,
            # placed in the dp_slot to the right of the digit cell.
            dpx  = x + sw + gap
            dpy  = y + sh - dp_size * 3
            dp   = self.create_oval(
                dpx, dpy,
                dpx + dp_size, dpy + dp_size,
                fill=bg, outline=''
            )
            self._dp_ids.append(dp)

        self._teal = teal
        self.set_text(' ' * num_digits)

    # ------------------------------------------------------------------
    def set_text(self, text):
        """
        Render a frequency string such as '90.5' or '107.9'.

        A '.' immediately after a digit lights that digit's decimal point
        without consuming a slot.  Pads with spaces on the left.
        """
        # Parse into (char, has_dp) pairs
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

        # Left-pad to num_digits
        while len(slots) < self._num_digits:
            slots.insert(0, (' ', False))
        slots = slots[-self._num_digits:]

        for idx, (ch, dp) in enumerate(slots):
            img = self._tk_images.get(ch, self._tk_blank)
            self.itemconfig(self._digit_ids[idx], image=img)
            self.itemconfig(
                self._dp_ids[idx],
                fill=self._teal if dp else self._bg
            )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class FMRadioApp:
    def __init__(self, root, freq=90.5e6, rf_gain=6, lmr_gain=1.0,
                 stereo_exp=0.05, treble_exp=0.03):
        self.root = root
        self.root.title("FM Radio")
        self.root.resizable(False, False)

        # Current state
        self.freq     = freq
        self.rf_gain  = rf_gain
        self.running  = True
        self.tb       = None

        # Build UI first so status label exists before backend starts
        self._build_ui()

        # Start GNU Radio backend in background thread
        self.backend_thread = threading.Thread(
            target=self._start_backend,
            args=(freq, rf_gain, lmr_gain, stereo_exp, treble_exp),
            daemon=True
        )
        self.backend_thread.start()

        # Start UI update loop
        self._schedule_update()

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _start_backend(self, freq, rf_gain, lmr_gain, stereo_exp, treble_exp):
        """Start GNU Radio flowgraph in background thread."""
        try:
            self.tb = FMStereoReceiver(
                freq=freq,
                rf_gain=rf_gain,
                lmr_gain=lmr_gain,
                stereo_exp=stereo_exp,
                treble_exp=treble_exp
            )
            self.tb.start()
            self._set_status("Ready")

            # Run blend updates in this thread
            while self.running:
                if self.tb:
                    try:
                        self.tb.update_blend()
                    except Exception:
                        pass
                time.sleep(0.05)

        except Exception as e:
            self._set_status(f"Error: {e}")

    def _set_status(self, msg):
        """Thread-safe status update."""
        try:
            self.root.after(0, lambda: self.status_var.set(msg))
        except Exception:
            pass

    def _build_ui(self):
        """Build the functional UI."""
        root = self.root
        root.configure(bg='#1a1a1a')

        ##################################################
        # 7-segment frequency display
        ##################################################
        seg_frame = tk.Frame(root, bg='#0a0f0e', padx=6, pady=6)
        seg_frame.pack(padx=16, pady=(16, 0))

        self.seg_display = LedDisplay(
            seg_frame,
            num_digits=4,
            scale=1,
            gap=2,
            dp_size=3,
            bg='#0a0f0e',
            asset_dir=_ASSET_DIR,
        )
        self.seg_display.pack(side=tk.LEFT, anchor='s')

        mhz_label = tk.Label(
            seg_frame,
            text='MHz',
            font=('Eurostile', 9),
            fg='#00e8cc',
            bg='#0a0f0e'
        )
        mhz_label.pack(side=tk.LEFT, anchor='s', pady=(0, 14))

        # Initialise display
        self._update_seg_display(self.freq)

        ##################################################
        # STEREO indicator
        ##################################################
        self.stereo_var = tk.StringVar(value='')
        stereo_label = tk.Label(
            seg_frame,
            textvariable=self.stereo_var,
            font=('Eurostile', 9, 'bold'),
            fg='#00e8cc',
            bg='#0a0f0e',
            width=8
        )
        stereo_label.pack(side=tk.LEFT, anchor='s', pady=(0,10))

        ##################################################
        # Signal quality bar
        ##################################################
        sig_frame = tk.Frame(root, bg='#1a1a1a')
        sig_frame.pack(fill=tk.X, padx=16, pady=4)

        tk.Label(
            sig_frame, text='SIG',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.sig_bar = ttk.Progressbar(
            sig_frame, orient='horizontal',
            length=200, mode='determinate'
        )
        self.sig_bar.pack(side=tk.LEFT)
        self.sig_bar['value'] = 0

        self.sig_val_var = tk.StringVar(value='--')
        tk.Label(
            sig_frame,
            textvariable=self.sig_val_var,
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=8
        ).pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Blend indicator (for tuning/development)
        ##################################################
        blend_frame = tk.Frame(root, bg='#1a1a1a')
        blend_frame.pack(fill=tk.X, padx=16, pady=2)

        tk.Label(
            blend_frame, text='ST ',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.blend_bar = ttk.Progressbar(
            blend_frame, orient='horizontal',
            length=200, mode='determinate'
        )
        self.blend_bar.pack(side=tk.LEFT)
        self.blend_bar['value'] = 0

        self.blend_val_var = tk.StringVar(value='--')
        tk.Label(
            blend_frame,
            textvariable=self.blend_val_var,
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=8
        ).pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Volume indicator row
        ##################################################
        vol_frame = tk.Frame(root, bg='#1a1a1a')
        vol_frame.pack(fill=tk.X, padx=16, pady=2)

        tk.Label(
            vol_frame, text='VOL',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.vol_bar = ttk.Progressbar(
            vol_frame, orient='horizontal',
            length=200, mode='determinate'
        )
        self.vol_bar.pack(side=tk.LEFT)
        self.vol_bar['value'] = 100

        self.vol_val_var = tk.StringVar(value='100%')
        tk.Label(
            vol_frame,
            textvariable=self.vol_val_var,
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=8
        ).pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Tune controls
        ##################################################
        tune_frame = tk.Frame(root, bg='#1a1a1a')
        tune_frame.pack(pady=12)

        btn_style = dict(
            font=('Helvetica', 14, 'bold'),
            fg='#00ff99',
            bg='#2a2a2a',
            activeforeground='#ffffff',
            activebackground='#004422',
            relief=tk.FLAT,
            width=4,
            pady=6
        )

        tk.Button(
            tune_frame, text='◀◀',
            command=self._tune_down,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='◀',
            command=self._tune_down,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='▶',
            command=self._tune_up,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='▶▶',
            command=self._tune_up,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        ##################################################
        # Preset buttons
        ##################################################
        preset_frame = tk.Frame(root, bg='#1a1a1a')
        preset_frame.pack(pady=4)

        self.presets = [90.1e6, 90.5e6, 94.5e6, 96.1e6, 101.5e6]
        self.preset_btns = []

        preset_style = dict(
            font=('Courier', 9),
            fg='#888888',
            bg='#2a2a2a',
            activeforeground='#00ff99',
            activebackground='#1a1a1a',
            relief=tk.FLAT,
            width=7,
            pady=4
        )

        for i, p in enumerate(self.presets):
            btn = tk.Button(
                preset_frame,
                text=f'P{i+1}\n{p/1e6:.1f}',
                command=lambda f=p: self._tune_to(f),
                **preset_style
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.preset_btns.append(btn)

        ##################################################
        # RF Gain slider
        ##################################################
        gain_frame = tk.Frame(root, bg='#1a1a1a')
        gain_frame.pack(fill=tk.X, padx=16, pady=8)

        tk.Label(
            gain_frame, text='RF GAIN',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.gain_var = tk.DoubleVar(value=self.rf_gain)
        gain_slider = tk.Scale(
            gain_frame,
            variable=self.gain_var,
            from_=0, to=50,
            orient=tk.HORIZONTAL,
            length=150,
            bg='#1a1a1a', fg='#555555',
            troughcolor='#2a2a2a',
            highlightthickness=0,
            command=self._on_gain_change
        )
        gain_slider.pack(side=tk.LEFT)

        self.gain_label = tk.Label(
            gain_frame,
            text=f'{self.rf_gain:.0f} dB',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=6
        )
        self.gain_label.pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Status bar
        ##################################################
        self.status_var = tk.StringVar(value='Starting...')
        status_label = tk.Label(
            root,
            textvariable=self.status_var,
            font=('Courier', 8),
            fg='#444444',
            bg='#111111',
            anchor='w',
            padx=8
        )
        status_label.pack(fill=tk.X, side=tk.BOTTOM, ipady=3)

    def _update_seg_display(self, freq):
        """Format freq (Hz) as XX.X or XXX.X and send to 7-seg display."""
        mhz = freq / 1e6
        # Always render as X.X or XX.X — pad to 4 digit slots
        # e.g. 90.5  -> "90.5"  (slots: '9','0.','5',' ')  no — need 4 chars
        # We render the decimal point as part of the preceding character.
        # SevenSegDisplay parses '.' as DP on the prior slot automatically.
        text = f'{mhz:.1f}'   # e.g. "90.5" or "107.9"
        self.seg_display.set_text(text)

    def _tune_to(self, freq):
        """Tune to specific frequency."""
        freq = max(FM_MIN, min(FM_MAX, freq))
        self.freq = freq
        self._update_seg_display(freq)
        if self.tb:
            self.tb.set_freq(freq)

    def _tune_up(self):
        self._tune_to(self.freq + FM_STEP)

    def _tune_down(self):
        self._tune_to(self.freq - FM_STEP)

    def _on_gain_change(self, val):
        gain = float(val)
        self.rf_gain = gain
        self.gain_label.config(text=f'{gain:.0f} dB')
        if self.tb:
            self.tb.set_gain(gain)

    def _schedule_update(self):
        """Schedule UI update loop at ~20Hz."""
        self._update_ui()
        self.root.after(50, self._schedule_update)

    def _update_ui(self):
        """Poll backend state and update display."""
        if not self.tb:
            return

        try:
            # Stereo indicator
            if self.tb.is_stereo:
                self.stereo_var.set('STEREO')
            else:
                self.stereo_var.set('')

            # Blend bar (0-100%)
            blend_pct = self.tb.current_blend * 100
            self.blend_bar['value'] = blend_pct
            self.blend_val_var.set(f'{blend_pct:.0f}%')

            # Signal quality bar
            sig_pct = np.clip(
                (self.tb.sig_quality_db - 20) / 9 * 100,
                0, 100
            )
            self.sig_bar['value'] = sig_pct
            self.sig_val_var.set(f'{self.tb.sig_quality_db:.0f}dB')

            # Volume bar
            vol_pct = self.tb.current_vol * 100
            self.vol_bar['value'] = vol_pct
            self.vol_val_var.set(f'{vol_pct:.0f}%')

            # SNR in status bar
            self.status_var.set(
                f'SNR: {self.tb.pilot_snr:.1f}  '
                f'Blend: {self.tb.current_blend:.2f}  '
                f'Vol: {self.tb.current_vol:.2f}  '
                f'SigQ: {self.tb.sig_quality_db:.1f}dB  '
                f'{self.freq/1e6:.1f} MHz'
            )

        except Exception:
            pass

    def _on_close(self):
        self.running = False
        if self.tb:
            try:
                self.tb.stop()
                self.tb.wait()
            except Exception:
                pass
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description='FM Radio UI')
    parser.add_argument('--freq', type=float, default=90.5e6,
                        help='Initial frequency Hz (default: 90.5MHz)')
    parser.add_argument('--gain', type=float, default=30,
                        help='RF gain dB (default: 30)')
    parser.add_argument('--lmr-gain', type=float, default=1.0,
                        help='L-R gain (default: 1.0)')
    parser.add_argument('--stereo-exp', type=float, default=0.5,
                        help='Stereo blend exponent (default: 0.5)')
    parser.add_argument('--treble-exp', type=float, default=0.7,
                        help='Treble blend exponent (default: 0.7)')
    args = parser.parse_args()

    root = tk.Tk()

    # Dark theme for ttk widgets
    style = ttk.Style(root)
    style.theme_use('default')
    style.configure(
        'Horizontal.TProgressbar',
        background='#00ff99',
        troughcolor='#2a2a2a',
        bordercolor='#1a1a1a',
        lightcolor='#00ff99',
        darkcolor='#00ff99'
    )

    app = FMRadioApp(
        root,
        freq=args.freq,
        rf_gain=args.gain,
        lmr_gain=args.lmr_gain,
        stereo_exp=args.stereo_exp,
        treble_exp=args.treble_exp
    )

    root.mainloop()


if __name__ == '__main__':
    main()
    def __init__(self, root, freq=90.5e6, rf_gain=6, lmr_gain=1.0,
                 stereo_exp=0.05, treble_exp=0.03):
        self.root = root
        self.root.title("FM Radio")
        self.root.resizable(False, False)

        # Current state
        self.freq     = freq
        self.rf_gain  = rf_gain
        self.running  = True
        self.tb       = None

        # Build UI first so status label exists before backend starts
        self._build_ui()

        # Start GNU Radio backend in background thread
        self.backend_thread = threading.Thread(
            target=self._start_backend,
            args=(freq, rf_gain, lmr_gain, stereo_exp, treble_exp),
            daemon=True
        )
        self.backend_thread.start()

        # Start UI update loop
        self._schedule_update()

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _start_backend(self, freq, rf_gain, lmr_gain, stereo_exp, treble_exp):
        """Start GNU Radio flowgraph in background thread."""
        try:
            self.tb = FMStereoReceiver(
                freq=freq,
                rf_gain=rf_gain,
                lmr_gain=lmr_gain,
                stereo_exp=stereo_exp,
                treble_exp=treble_exp
            )
            self.tb.start()
            self._set_status("Ready")

            # Run blend updates in this thread
            while self.running:
                if self.tb:
                    try:
                        self.tb.update_blend()
                    except Exception:
                        pass
                time.sleep(0.05)

        except Exception as e:
            self._set_status(f"Error: {e}")

    def _set_status(self, msg):
        """Thread-safe status update."""
        try:
            self.root.after(0, lambda: self.status_var.set(msg))
        except Exception:
            pass

    def _build_ui(self):
        """Build the functional UI."""
        root = self.root
        root.configure(bg='#1a1a1a')

        pad = dict(padx=8, pady=4)

        ##################################################
        # Frequency display
        ##################################################
        freq_frame = tk.Frame(root, bg='#1a1a1a')
        freq_frame.pack(fill=tk.X, padx=16, pady=(16, 4))

        self.freq_var = tk.StringVar(value=self._format_freq(self.freq))
        freq_label = tk.Label(
            freq_frame,
            textvariable=self.freq_var,
            font=('Courier', 48, 'bold'),
            fg='#00ff99',
            bg='#1a1a1a'
        )
        freq_label.pack(side=tk.LEFT)

        mhz_label = tk.Label(
            freq_frame,
            text='MHz',
            font=('Eurostile', 9),
            fg='#007744',
            bg='#1a1a1a'
        )
        mhz_label.pack(side=tk.LEFT, anchor='s', pady=(0, 10))

        ##################################################
        # STEREO indicator
        ##################################################
        self.stereo_var = tk.StringVar(value='')
        stereo_label = tk.Label(
            seg_frame,
            textvariable=self.stereo_var,
            font=('Eurostile', 9, 'bold'),
            fg='#00e8cc',
            bg='#0a0f0e',
            width=8
        )
        stereo_label.pack(side=tk.LEFT, anchor='s', pady=(0, 10))

        ##################################################
        # Signal quality bar
        ##################################################
        sig_frame = tk.Frame(root, bg='#1a1a1a')
        sig_frame.pack(fill=tk.X, padx=16, pady=4)

        tk.Label(
            sig_frame, text='SIG',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.sig_bar = ttk.Progressbar(
            sig_frame, orient='horizontal',
            length=200, mode='determinate'
        )
        self.sig_bar.pack(side=tk.LEFT)
        self.sig_bar['value'] = 0

        self.sig_val_var = tk.StringVar(value='--')
        tk.Label(
            sig_frame,
            textvariable=self.sig_val_var,
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=8
        ).pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Blend indicator (for tuning/development)
        ##################################################
        blend_frame = tk.Frame(root, bg='#1a1a1a')
        blend_frame.pack(fill=tk.X, padx=16, pady=2)

        tk.Label(
            blend_frame, text='ST ',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.blend_bar = ttk.Progressbar(
            blend_frame, orient='horizontal',
            length=200, mode='determinate'
        )
        self.blend_bar.pack(side=tk.LEFT)
        self.blend_bar['value'] = 0

        self.blend_val_var = tk.StringVar(value='--')
        tk.Label(
            blend_frame,
            textvariable=self.blend_val_var,
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=8
        ).pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Tune controls
        ##################################################
        tune_frame = tk.Frame(root, bg='#1a1a1a')
        tune_frame.pack(pady=12)

        btn_style = dict(
            font=('Helvetica', 14, 'bold'),
            fg='#00ff99',
            bg='#2a2a2a',
            activeforeground='#ffffff',
            activebackground='#004422',
            relief=tk.FLAT,
            width=4,
            pady=6
        )

        tk.Button(
            tune_frame, text='◀◀',
            command=self._tune_down,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='◀',
            command=self._tune_down,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='▶',
            command=self._tune_up,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        tk.Button(
            tune_frame, text='▶▶',
            command=self._tune_up,
            **btn_style
        ).pack(side=tk.LEFT, padx=4)

        ##################################################
        # Preset buttons
        ##################################################
        preset_frame = tk.Frame(root, bg='#1a1a1a')
        preset_frame.pack(pady=4)

        self.presets = [90.1e6, 90.5e6, 94.5e6, 96.1e6, 101.5e6]
        self.preset_btns = []

        preset_style = dict(
            font=('Courier', 9),
            fg='#888888',
            bg='#2a2a2a',
            activeforeground='#00ff99',
            activebackground='#1a1a1a',
            relief=tk.FLAT,
            width=7,
            pady=4
        )

        for i, p in enumerate(self.presets):
            btn = tk.Button(
                preset_frame,
                text=f'P{i+1}\n{p/1e6:.1f}',
                command=lambda f=p: self._tune_to(f),
                **preset_style
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.preset_btns.append(btn)

        ##################################################
        # RF Gain slider
        ##################################################
        gain_frame = tk.Frame(root, bg='#1a1a1a')
        gain_frame.pack(fill=tk.X, padx=16, pady=8)

        tk.Label(
            gain_frame, text='RF GAIN',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a'
        ).pack(side=tk.LEFT, padx=(0, 8))

        self.gain_var = tk.DoubleVar(value=self.rf_gain)
        gain_slider = tk.Scale(
            gain_frame,
            variable=self.gain_var,
            from_=0, to=50,
            orient=tk.HORIZONTAL,
            length=150,
            bg='#1a1a1a', fg='#555555',
            troughcolor='#2a2a2a',
            highlightthickness=0,
            command=self._on_gain_change
        )
        gain_slider.pack(side=tk.LEFT)

        self.gain_label = tk.Label(
            gain_frame,
            text=f'{self.rf_gain:.0f} dB',
            font=('Courier', 9), fg='#555555', bg='#1a1a1a',
            width=6
        )
        self.gain_label.pack(side=tk.LEFT, padx=(6, 0))

        ##################################################
        # Status bar
        ##################################################
        self.status_var = tk.StringVar(value='Starting...')
        status_label = tk.Label(
            root,
            textvariable=self.status_var,
            font=('Courier', 8),
            fg='#444444',
            bg='#111111',
            anchor='w',
            padx=8
        )
        status_label.pack(fill=tk.X, side=tk.BOTTOM, ipady=3)

    def _format_freq(self, freq):
        """Format frequency for display: 90.5"""
        return f'{freq/1e6:.1f}'

    def _tune_to(self, freq):
        """Tune to specific frequency."""
        freq = max(FM_MIN, min(FM_MAX, freq))
        self.freq = freq
        self.freq_var.set(self._format_freq(freq))
        if self.tb:
            self.tb.set_freq(freq)

    def _tune_up(self):
        self._tune_to(self.freq + FM_STEP)

    def _tune_down(self):
        self._tune_to(self.freq - FM_STEP)

    def _on_gain_change(self, val):
        gain = float(val)
        self.rf_gain = gain
        self.gain_label.config(text=f'{gain:.0f} dB')
        if self.tb:
            self.tb.set_gain(gain)

    def _schedule_update(self):
        """Schedule UI update loop at ~20Hz."""
        self._update_ui()
        self.root.after(50, self._schedule_update)

    def _update_ui(self):
        """Poll backend state and update display."""
        if not self.tb:
            return

        try:
            # Stereo indicator
            if self.tb.is_stereo:
                self.stereo_var.set('STEREO')
            else:
                self.stereo_var.set('')

            # Blend bar (0-100%)
            blend_pct = self.tb.current_blend * 100
            self.blend_bar['value'] = blend_pct
            self.blend_val_var.set(f'{blend_pct:.0f}%')

            # Signal quality bar
            # sig_quality_db is higher = better signal
            # Map roughly 20-70dB range to 0-100%
            sig_pct = np.clip(
                (self.tb.sig_quality_db - 20) / 9 * 100,
                0, 100
            )
            self.sig_bar['value'] = sig_pct
            self.sig_val_var.set(f'{self.tb.sig_quality_db:.0f}dB')

            # SNR in status bar
            self.status_var.set(
                f'SNR: {self.tb.pilot_snr:.1f}  '
                f'Blend: {self.tb.current_blend:.2f}  '
                f'SigQ: {self.tb.sig_quality_db:.1f}dB  '
                f'{self.freq/1e6:.1f} MHz'
            )

        except Exception as e:
            pass

    def _on_close(self):
        self.running = False
        if self.tb:
            try:
                self.tb.stop()
                self.tb.wait()
            except Exception:
                pass
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description='FM Radio UI')
    parser.add_argument('--freq', type=float, default=90.5e6,
                        help='Initial frequency Hz (default: 90.5MHz)')
    parser.add_argument('--gain', type=float, default=30,
                        help='RF gain dB (default: 30)')
    parser.add_argument('--lmr-gain', type=float, default=1.0,
                        help='L-R gain (default: 1.0)')
    parser.add_argument('--stereo-exp', type=float, default=0.5,
                        help='Stereo blend exponent (default: 0.5)')
    parser.add_argument('--treble-exp', type=float, default=0.7,
                        help='Treble blend exponent (default: 0.7)')
    args = parser.parse_args()

    root = tk.Tk()

    # Dark theme for ttk widgets
    style = ttk.Style(root)
    style.theme_use('default')
    style.configure(
        'Horizontal.TProgressbar',
        background='#00ff99',
        troughcolor='#2a2a2a',
        bordercolor='#1a1a1a',
        lightcolor='#00ff99',
        darkcolor='#00ff99'
    )

    app = FMRadioApp(
        root,
        freq=args.freq,
        rf_gain=args.gain,
        lmr_gain=args.lmr_gain,
        stereo_exp=args.stereo_exp,
        treble_exp=args.treble_exp
    )

    root.mainloop()


if __name__ == '__main__':
    main()