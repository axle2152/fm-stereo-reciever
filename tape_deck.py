#!/usr/bin/env python3
"""
tape_deck.py - make cassettes, then play them in a mid-80s GM/Delco auto-reverse deck
====================================================================================
A real cassette carries two generations of damage: what the recording deck and
the tape did once (frozen in), and what the playback deck does every time.
This module does the same, in two stages.

1. Recording  (record_tape)  side A / side B playlists -> two WAV files
     studio-grade wow & flutter, record level into tape saturation (pre-emphasis,
     soft clip, de-emphasis: loud passages lose top end), the oxide's own HF
     limit, tape hiss (it's the oxide's noise, so it is the same every play),
     record-time dropouts (oxide flaws), print-through (a reel revolution of
     pre/post echo, from storage), clear leaders (no oxide: silence), the gaps
     between songs, and songs cut off when the side runs out. Both sides are
     the same length, so flipping is just geometry.

2. Playback  (TapeDeck)  reads those WAVs straight from disk and adds
     the deck's 1% wow & flutter and +1% speed, wear dropouts (more near the
     tape ends, different every play), HF loss from wear, head bump, the
     playback-EQ mismatch for Type II/IV on this 120 us-only deck (brighter),
     azimuth loss and L/R skew from the mismatch between the recorded angle and
     this head (worse on side B: the auto-reverse head flips), a reverse ghost
     of the other side bleeding into the right channel, DNR, then the head
     unit's bass / treble, headroom and volume / balance.

A .tape file (JSON) ties it together: the playlists, the tape and recording
settings, the recorded azimuth, the tape's condition (a playback setting that
can be changed later), and relative paths to "<Name> - Side A.wav" / "Side B.wav".

Needs: numpy, scipy, miniaudio (decoding mp3/flac/wav/ogg), sounddevice (output).
"""

import json
import math
import os
import queue
import struct
import threading
import time
import wave

import numpy as np
from scipy.signal import bilinear, butter, lfilter

SR    = 48000
BLOCK = 1024

# ----------------------------------------------------------------------------
# Recording (the studio deck that made the tape)
# ----------------------------------------------------------------------------
REC_LEVEL        = 0.7      # how hot the tape is recorded (into the saturation) at 0 dB;
                               # the tape's record level setting (+/- dB) goes on top, once
REC_DROPS_MIN    = 1.5      # oxide-flaw dropouts per minute at dropout slider 50%
LEADER_S         = 6.0      # clear leader at each end: no oxide, so no hiss
GAP_S            = 2.5      # blank (hiss) between songs
WAV_SCALE        = 0.6      # tape level -> WAV level (room for every tape type's peaks);
                               # playback undoes it

# ----------------------------------------------------------------------------
# Playback (the deck in the dash)
# ----------------------------------------------------------------------------
DECK_SPEED       = 1.008     # runs a touch fast
DECK_WF_PCT      = 0.8      # wow & flutter, peak speed deviation in %
DECK_WOW_SHARE   = 0.7      # share that is slow wow (the rest is capstan flutter)
DECK_WIND_X      = 4.0      # fast forward / rewind speed
DECK_REVERSE_S   = 0.8      # mechanism pause when it reverses
DECK_SIDE_B_AZ   = 8.0      # extra azimuth error on side B (arc-min), head flip
DECK_EQ_US       = 120      # playback EQ; this unit has no CrO2/M switch
DECK_LF_HZ       = 60.0     # small heads: below ~60-80 Hz comes out weaker than the original
DECK_BUMP_HZ     = 100.0    # ...with a little head bump above that
DECK_BUMP_DB     = 1.0
TONE_SAFETY_DB   = 1.0      # tone make-up: attenuate only by the biggest boost plus this
METER_0DB        = 0.5      # tape level shown as 0 dB on the level meters
GHOST_BASE_DB    = -58.0    # reverse ghost of the other side with perfect alignment...
GHOST_DB_PER_ARC = 1.1      # ...rising this much per arc-minute of azimuth error
GHOST_MAX_DB     = -38.0
SEARCH_GAP_DB    = -45.0    # music search: below this the tape is "blank"
SEARCH_GAP_S     = 1.0      # blank this long counts as the gap between songs
DNR_MIN_HZ       = 2200.0   # DNR's lowest cutoff (about 10 dB of hiss reduction)

TAPE_SPEED       = 0.0476   # m/s (1 7/8 ips)
TRACK_WIDTH      = 0.61e-3  # m
TRACK_PITCH      = 0.90e-3  # m between the L and R tracks of a side

TONE_BASS_HZ, TONE_TREBLE_HZ, TONE_RANGE_DB = 120.0, 4000.0, 12.0

# Minutes per side. "Longest" = the longer playlist, rounded up, both sides equal.
TAPE_LENGTHS = {'Longest': None, 'C46': 23 * 60, 'C60': 30 * 60, 'C90': 45 * 60, 'C120': 60 * 60}
LONGEST_MAX_S = 60 * 60

TAPE_TYPES = {
    'I-': dict(name='Type I (bargain)', eq_us=120, hf_hz=10000, drive=2.2, hiss_db=-54, pt_db=-52, drops_x=2.5),
    'I':  dict(name='Type I (normal)', eq_us=120, hf_hz=12500, drive=1.8,  hiss_db=-58, pt_db=-56, drops_x=1.0),
    'II': dict(name='Type II (CrO2)',  eq_us=70,  hf_hz=15000, drive=1.35, hiss_db=-62, pt_db=-58, drops_x=1.0),
    'IV': dict(name='Type IV (metal)', eq_us=70,  hf_hz=16500, drive=1.1,  hiss_db=-63, pt_db=-60, drops_x=1.0),
}

# The deck the tape was recorded on: wow & flutter (peak %), speed (a deck that
# runs slow makes tapes that play back fast), bass / treble limits, extra
# distortion, its own hiss and motor rumble (dB re full scale). A toy recorder's
# low rumble is that "starship engine room" sound.
REC_DECKS = {
    'Toy':     dict(name='Toy recorder', wf=1.5,  speed=0.98,  hp_hz=200, lp_hz=5000,
                    drive_x=1.6, hiss_db=-50, rumble_db=-42),
    'Boombox': dict(name='Boombox',      wf=0.3,  speed=0.995, hp_hz=100, lp_hz=9000,
                    drive_x=1.25, hiss_db=-58, rumble_db=-60),
    'HiFi':    dict(name='HiFi deck',    wf=0.08, speed=1.0,   hp_hz=40,  lp_hz=14000,
                    drive_x=1.0, hiss_db=-74, rumble_db=-85),
    'Studio':  dict(name='Studio deck',  wf=0.05, speed=1.0,   hp_hz=25,  lp_hz=16000,
                    drive_x=0.9, hiss_db=-90, rumble_db=-100),
}

# Playback-time wear: name, HF limit (Hz, None = no extra loss), wear dropouts / min
CONDITIONS = [
    ('Like new', None,  0.2),
    ('Good',     17000, 0.8),
    ('Worn',     12500, 3.0),
    ('Worn out', 9000,  8.0),
]


def probe_duration(path):
    """Length of an audio file in seconds (None if unreadable)."""
    try:
        import miniaudio
        return float(miniaudio.get_file_info(path).duration)
    except Exception:
        return None


# ----------------------------------------------------------------------------
# The tape: what's on it, what it's made of, where its sides live
# ----------------------------------------------------------------------------
class TapeSpec:
    def __init__(self, side_a=None, side_b=None, length='C90', tape_type='I',
                 condition=1, dropout=0.5, azimuth=4.0, label='Mixtape',
                 wav_a=None, wav_b=None, side_s=None, path=None, deck='HiFi', rec_level=0.0):
        self.side_a, self.side_b = list(side_a or []), list(side_b or [])
        self.deck, self.rec_level = deck, float(rec_level)          # how it was recorded
        self.length, self.tape_type, self.condition = length, tape_type, int(condition)
        self.dropout, self.azimuth, self.label = float(dropout), float(azimuth), label
        self.wav_a, self.wav_b, self.side_s = wav_a, wav_b, side_s   # set once recorded
        self.path = path                                              # the .tape file, if saved

    @property
    def recorded(self):
        return bool(self.wav_a and self.wav_b and os.path.isfile(self.wav_a)
                    and os.path.isfile(self.wav_b))

    def to_dict(self, rel_to=None):
        def rel(p):
            if p and rel_to:
                try:
                    return os.path.relpath(p, rel_to)
                except ValueError:                 # other drive on Windows
                    return p
            return p
        return dict(label=self.label, side_a=self.side_a, side_b=self.side_b,
                    length=self.length, tape_type=self.tape_type, condition=self.condition,
                    dropout=self.dropout, azimuth=self.azimuth, side_seconds=self.side_s,
                    deck=self.deck, rec_level=self.rec_level,
                    wav_a=rel(self.wav_a), wav_b=rel(self.wav_b))

    @classmethod
    def from_dict(cls, d, base=None):
        d = d or {}
        def absp(p):
            if not isinstance(p, str) or not p:
                return None
            return os.path.normpath(os.path.join(base, p)) if base and not os.path.isabs(p) else p
        num = lambda k, dflt, lo, hi: min(max(float(d.get(k, dflt) if isinstance(d.get(k, dflt), (int, float)) else dflt), lo), hi)
        side_s = d.get('side_seconds')
        return cls(side_a=[p for p in d.get('side_a', []) if isinstance(p, str)],
                   side_b=[p for p in d.get('side_b', []) if isinstance(p, str)],
                   length=d.get('length') if d.get('length') in TAPE_LENGTHS else 'C90',
                   tape_type=d.get('tape_type') if d.get('tape_type') in TAPE_TYPES else 'I',
                   condition=int(num('condition', 1, 0, len(CONDITIONS) - 1)),
                   dropout=num('dropout', 0.5, 0.0, 1.0), azimuth=num('azimuth', 4.0, 0.0, 30.0),
                   label=str(d.get('label', 'Mixtape'))[:40],
                   wav_a=absp(d.get('wav_a')), wav_b=absp(d.get('wav_b')),
                   side_s=float(side_s) if isinstance(side_s, (int, float)) else None,
                   deck=d.get('deck') if d.get('deck') in REC_DECKS else 'HiFi',
                   rec_level=num('rec_level', 0.0, -12.0, 12.0))

    def save(self, path):
        self.path = path
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(rel_to=os.path.dirname(os.path.abspath(path))), f, indent=2)

    @classmethod
    def load(cls, path):
        """Open a .tape file, or a side WAV (its partner and .tape are found by name)."""
        path = os.path.abspath(path)
        if path.lower().endswith('.wav'):
            folder, base = os.path.split(path)
            stem = base[:-4]
            for suf in (' - Side A', ' - Side B'):
                if stem.endswith(suf):
                    stem = stem[:-len(suf)]
            tape = os.path.join(folder, stem + '.tape')
            if os.path.isfile(tape):
                return cls.load(tape)
            a = os.path.join(folder, stem + ' - Side A.wav')
            b = os.path.join(folder, stem + ' - Side B.wav')
            spec = cls(label=stem, wav_a=a if os.path.isfile(a) else path,
                       wav_b=b if os.path.isfile(b) else path)
            spec.side_s = max(0.0, WavReader(spec.wav_a).seconds - LEADER_S)
            return spec
        with open(path, 'r', encoding='utf-8') as f:
            spec = cls.from_dict(json.load(f), base=os.path.dirname(path))
        spec.path = path
        return spec


def plan_sides(spec, durations, speed=1.0):
    """Side length (s of oxide) and the song layout of both sides.
    Each layout entry: (start_s, end_s, path) in tape time; songs that run past
    the end of the side are cut off there, like a real mixtape."""
    def program(paths):
        t = 0.0
        for p in paths:
            d = durations.get(p)
            if d:
                t += d + GAP_S
        return max(t - GAP_S, 0.0)
    side_s = TAPE_LENGTHS.get(spec.length)
    if side_s is None:                                   # Longest: both sides equal
        longest = max(program(spec.side_a), program(spec.side_b))
        side_s = min(math.ceil(longest / 60.0) * 60.0, LONGEST_MAX_S) or 60.0

    def lay(paths):
        segs, t, end = [], LEADER_S, LEADER_S + side_s
        for p in paths:
            d = durations.get(p)
            d = d * speed if d else d                     # a slow recorder uses less tape
            if not d or t >= end:
                continue
            segs.append((t, min(t + d, end), p))
            t = min(t + d, end) + GAP_S
        return segs
    return side_s, lay(spec.side_a), lay(spec.side_b)


# ----------------------------------------------------------------------------
# DSP helpers
# ----------------------------------------------------------------------------
def _shelf(f_zero, f_pole):
    """First-order shelf (1 + s/wz) / (1 + s/wp), bilinear."""
    wz, wp = 2 * math.pi * f_zero, 2 * math.pi * f_pole
    return bilinear([1 / wz, 1], [1 / wp, 1], SR)


def _peaking(f0, gain_db, q):
    A, w0 = 10 ** (gain_db / 40), 2 * math.pi * f0 / SR
    al = math.sin(w0) / (2 * q)
    b = [1 + al * A, -2 * math.cos(w0), 1 - al * A]
    a = [1 + al / A, -2 * math.cos(w0), 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]


class _Filt:
    """A stereo IIR filter that keeps its state between blocks."""

    def __init__(self, ba):
        self.b, self.a = ba
        self.zi = np.zeros((2, max(len(self.a), len(self.b)) - 1))

    def __call__(self, x):
        y = np.empty_like(x)
        for c in range(2):
            y[:, c], self.zi[c] = lfilter(self.b, self.a, x[:, c], zi=self.zi[c])
        return y


class _OnePole:
    """Time-varying one-pole low-pass (coefficient per call, state kept, so a
    moving cutoff never clicks). a = 1 is an exact bypass."""

    def __init__(self):
        self.y = np.zeros(2)

    def __call__(self, x, a):
        y = np.empty_like(x)
        for c in range(2):
            ac = float(a[c])
            y[:, c], _ = lfilter([ac], [1.0, ac - 1.0], x[:, c], zi=[self.y[c] * (1.0 - ac)])
            self.y[c] = y[-1, c]
        return y


def _alpha(fc):
    return 1.0 - math.exp(-2 * math.pi * min(fc, SR * 0.45) / SR)


def _cubic(arr, pos):
    """4-point cubic (Catmull-Rom) read of arr (n, 2) at fractional positions."""
    n = len(arr)
    i = np.floor(pos).astype(np.int64)
    f = (pos - i)[:, None]
    g = lambda k: arr[np.clip(i + k, 0, n - 1)].astype(np.float32)
    p0, p1, p2, p3 = g(-1), g(0), g(1), g(2)
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))


class _WowFlutter:
    """Wow (slow, a little uneven) plus capstan flutter, peak = pct %."""

    def __init__(self, pct, wow_share, rng):
        self.pct, self.share, self.rng, self.t, self.walk = pct, wow_share, rng, 0.0, 0.0

    def __call__(self, n):
        t = self.t + np.arange(n) / SR
        self.t += n / SR
        self.walk += self.rng.standard_normal() * 0.15 * math.sqrt(n / BLOCK) - self.walk * 0.02 * (n / BLOCK)
        wow = np.sin(2 * np.pi * 0.55 * t) + 0.5 * np.sin(2 * np.pi * 1.3 * t + 1.1) + self.walk * 0.4
        flut = np.sin(2 * np.pi * 7.8 * t) + 0.6 * np.sin(2 * np.pi * 11.5 * t + 0.4)
        peak = self.pct / 100.0
        return (self.share * peak / 1.75) * wow + ((1 - self.share) * peak / 1.5) * flut


class _Dropouts:
    """Head-to-tape spacing loss: 54.6 dB x gap / wavelength, so the top end
    goes first (a muffled smear, not a volume dip). Events are drawn per block,
    the filter moves every 5 ms; one channel usually suffers less."""

    SUB = 240

    def __init__(self, rng):
        self.rng, self.events, self.filt, self.t = rng, [], _OnePole(), 0.0

    def spawn(self, rate_per_min, n, depth_scale):
        if self.rng.random() < rate_per_min / 60.0 * n / SR:
            dur = float(np.clip(self.rng.lognormal(math.log(0.07), 0.8), 0.012, 0.6))
            depth = float(np.clip(self.rng.lognormal(math.log(depth_scale), 0.6), 0.1, 5.0))
            ch = (1.0, float(self.rng.uniform(0.3, 1.0)))
            if self.rng.random() < 0.5:
                ch = ch[::-1]
            self.events.append((self.t, self.t + dur, depth, ch))

    def __call__(self, y):
        n = len(y)
        out = np.empty_like(y)
        for k in range(0, n, self.SUB):
            tk = self.t + k / SR
            d = np.zeros(2)
            for t0, t1, depth, ch in self.events:
                if t0 <= tk <= t1:
                    env = math.sin(math.pi * (tk - t0) / max(t1 - t0, 1e-6)) ** 0.7
                    d = np.maximum(d, depth * env * np.array(ch))
            a = np.array([1.0 if v < 0.02 else _alpha(3.0 / (1.147e-3 * v)) for v in d])
            out[k:k + self.SUB] = self.filt(y[k:k + self.SUB], a) * (10 ** (-0.4 * d / 20))[None, :]
        self.t += n / SR
        self.events = [e for e in self.events if e[1] > self.t]
        return out


# ----------------------------------------------------------------------------
# WAV access straight from disk
# ----------------------------------------------------------------------------
class WavReader:
    """16-bit stereo WAV, memory-mapped: random access without loading it."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            hdr = f.read(12)
            if hdr[:4] != b'RIFF' or hdr[8:12] != b'WAVE':
                raise ValueError(f'not a WAV file: {path}')
            fmt, data_off, data_len = None, None, None
            while True:
                ch = f.read(8)
                if len(ch) < 8:
                    break
                cid, size = ch[:4], struct.unpack('<I', ch[4:])[0]
                if cid == b'fmt ':
                    fmt = struct.unpack('<HHIIHH', f.read(16))
                    f.seek(size - 16 + (size & 1), 1)
                elif cid == b'data':
                    data_off, data_len = f.tell(), size
                    break
                else:
                    f.seek(size + (size & 1), 1)
        if not fmt or data_off is None or fmt[1] != 2 or fmt[5] != 16:
            raise ValueError(f'need a 16-bit stereo WAV: {path}')
        self.rate = fmt[2]
        frames = data_len // 4
        self.data = np.memmap(path, dtype='<i2', mode='r', offset=data_off, shape=(frames, 2))
        self.seconds = frames / self.rate

    def read(self, tpos):
        """Samples (float, ~-1..1) at times tpos (s); outside the file = silence."""
        idx = tpos * self.rate
        out = np.zeros((len(tpos), 2), np.float32)
        m = (idx >= 1) & (idx < len(self.data) - 3)
        if m.any():
            i = idx[m]
            lo, hi = int(i.min()) - 2, int(i.max()) + 4
            seg = np.asarray(self.data[max(lo, 0):hi])
            out[m] = _cubic(seg, i - max(lo, 0)) * (1.0 / 32768.0)
        return out

    def rms_db(self, t, span=0.05):
        a, b = int(t * self.rate), int((t + span) * self.rate)
        if a < 0 or b >= len(self.data):
            return -120.0
        x = np.asarray(self.data[a:b], dtype=np.float32) / 32768.0
        return 20 * math.log10(math.sqrt(float(np.mean(x * x))) + 1e-9)


# ----------------------------------------------------------------------------
# Stage 1: recording
# ----------------------------------------------------------------------------
def _decode(path):
    import miniaudio
    d = miniaudio.decode_file(path, output_format=miniaudio.SampleFormat.SIGNED16,
                              nchannels=2, sample_rate=SR)
    return np.frombuffer(d.samples, dtype=np.int16).reshape(-1, 2)


def record_tape(spec, folder, progress=None, cancel=None, seed=None):
    """Record the playlists onto a "tape": writes <label> - Side A.wav,
    <label> - Side B.wav and <label>.tape into folder. progress(frac, text,
    levels) is called as it goes (levels: record level L/R in meter dB);
    cancel() returning True stops it. Returns the spec."""
    rng = np.random.default_rng(seed)
    paths = list(dict.fromkeys(spec.side_a + spec.side_b))
    durs = {p: probe_duration(p) for p in paths}
    side_s, segs_a, segs_b = plan_sides(spec, durs, REC_DECKS[spec.deck]['speed'])
    spec.side_s = side_s
    name = ''.join(c for c in spec.label if c not in '\\/:*?"<>|').strip() or 'Mixtape'
    wavs = {'A': os.path.join(folder, f'{name} - Side A.wav'),
            'B': os.path.join(folder, f'{name} - Side B.wav')}
    total = 2 * (LEADER_S + side_s)
    done = 0.0
    for side, segs in (('A', segs_a), ('B', segs_b)):
        tmp = wavs[side] + '.part'
        _record_side(spec, segs, side_s, tmp, rng,
                     lambda t, lv: progress and progress((done + t) / total, f'Recording side {side}', lv),
                     cancel)
        if cancel and cancel():
            try:
                os.remove(tmp)
            except OSError:
                pass
            return None
        os.replace(tmp, wavs[side])
        done += LEADER_S + side_s
    spec.wav_a, spec.wav_b = wavs['A'], wavs['B']
    spec.save(os.path.join(folder, f'{name}.tape'))
    if progress:
        progress(1.0, 'Done', None)
    return spec


def _record_side(spec, segs, side_s, out_path, rng, progress, cancel):
    tt = TAPE_TYPES[spec.tape_type]
    dk = REC_DECKS[spec.deck]
    deck_hp = _Filt(butter(2, dk['hp_hz'], 'high', fs=SR))               # the recording deck's
    deck_lp = _Filt(butter(2, min(dk['lp_hz'], 20000), 'low', fs=SR))    # own bandwidth
    rumble = _Filt(butter(2, 120, 'low', fs=SR))
    deck_hiss, deck_rumble = 10 ** (dk['hiss_db'] / 20), 10 ** (dk['rumble_db'] / 20) * 6.0
    rec_gain = REC_LEVEL * 10 ** (spec.rec_level / 20)
    pre, de = _Filt(_shelf(2000, 8000)), _Filt(_shelf(8000, 2000))      # record EQ around the clip
    oxide = _Filt(butter(2, min(tt['hf_hz'], 20000), 'low', fs=SR))      # what the oxide can hold
    hiss_shape = _Filt(_shelf(3000, 9000))
    hiss_amp, drive, pt = 10 ** (tt['hiss_db'] / 20), tt['drive'] * dk['drive_x'], 10 ** (tt['pt_db'] / 20)
    wf = _WowFlutter(dk['wf'], 0.5, rng)
    wf_acc = 0.0                                                         # integrated speed error
    drops = _Dropouts(rng)
    cache = {}
    end = LEADER_S + side_s
    n_total = int(end * SR)
    step = 16384
    w = wave.open(out_path, 'wb')
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    try:
        written = 0
        while written < n_total:
            if cancel and cancel():
                return
            n = min(step, n_total - written)
            tau = (written + np.arange(n)) / SR                     # tape time
            # what was going into the deck as this bit of tape passed the head:
            # the studio deck's speed wobble shifts it by the integrated error
            dev = wf_acc + np.cumsum(wf(n)) / SR
            wf_acc = float(dev[-1])
            src_t = tau - dev
            sp = dk['speed']
            x = _program(segs, src_t, cache, sp)
            rev = 2 * math.pi * (0.011 + 0.011 * (tau[0] / end)) / TAPE_SPEED   # hub -> fuller reel
            x = x + pt * _program(segs, src_t + rev, cache, sp) + 0.7 * pt * _program(segs, src_t - rev, cache, sp)
            # the recording deck: its bandwidth, its hiss and motor rumble
            x = deck_lp(deck_hp(x))
            noise = deck_hiss * rng.standard_normal((n, 2)).astype(np.float32) \
                + deck_rumble * rumble(rng.standard_normal((n, 2)).astype(np.float32))
            x = x + noise * (tau >= LEADER_S)[:, None]
            y = pre(x * rec_gain)
            y = np.tanh(drive * y) / drive
            y = oxide(de(y) / REC_LEVEL)
            has_oxide = (tau >= LEADER_S).astype(np.float32)[:, None]
            hiss = hiss_shape(rng.standard_normal((n, 2)).astype(np.float32))
            y = y + hiss_amp * hiss * has_oxide
            drops.spawn(REC_DROPS_MIN * spec.dropout * 2.0 * tt['drops_x'] if tau[0] >= LEADER_S else 0.0,
                        n, 0.4 + 1.2 * spec.dropout)
            y = drops(y) * has_oxide
            w.writeframes((np.clip(y * WAV_SCALE, -1, 1) * 32767).astype('<i2').tobytes())
            written += n
            _evict(cache, segs, tau[-1])
            pk = np.max(np.abs(y), axis=0)
            progress(written / SR, tuple(20 * math.log10(max(float(v), 1e-6) / METER_0DB) for v in pk))
    finally:
        w.close()


def _program(segs, t, cache, speed=1.0):
    """Program audio at tape times t. Songs are laid out in tape time; a
    recorder running at `speed` moves through a song 1/speed s per s of tape."""
    out = np.zeros((len(t), 2), np.float32)
    for s0, s1, p in segs:
        m = (t >= s0) & (t < s1)
        if not m.any():
            continue
        if p not in cache:
            try:
                cache[p] = _decode(p)
            except Exception:
                cache[p] = np.zeros((SR, 2), np.int16)
        out[m] = _cubic(cache[p], (t[m] - s0) / speed * SR) * (1.0 / 32768.0)
    return out


def _evict(cache, segs, t):
    keep = {p for s0, s1, p in segs if s1 >= t - 120 and s0 <= t + 120}
    for p in list(cache):
        if p not in keep:
            del cache[p]


# ----------------------------------------------------------------------------
# Stage 2: playback
# ----------------------------------------------------------------------------
class TapeDeck:
    """The deck in the dash. UI calls: load, eject, play, stop, rewind,
    fast_forward, music_search, flip, set_power, set_output_gain, set_tone,
    set_dnr. status() says what to light."""

    def __init__(self, realtime=True, seed=None):
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self.realtime = realtime
        self.spec, self.loaded, self.mode, self.side, self.pos = None, False, 'stop', 'A', 0.0
        self.powered, self.dnr, self.msg = True, False, None
        self._gain = (1.0, 1.0)
        self._wav = {}
        self._stream, self._q, self._run = None, queue.Queue(maxsize=12), False
        self._t = 0.0
        self._reverse_until = 0.0
        self._search = None
        self.meter = (-120.0, -120.0)         # tape output level (meter dB), latest block
        self.set_tone(0, 0)

    # ------------------------------------------------------------ settings
    def set_tone(self, bass_db, treble_db):
        r = TONE_RANGE_DB
        gb = 10 ** (min(max(bass_db, -r), r) / 20)
        gt = 10 ** (min(max(treble_db, -r), r) / 20)
        fb = TONE_BASS_HZ / (gb if gb < 1 else 1.0)
        ft = TONE_TREBLE_HZ * (gt if gt < 1 else 1.0)
        att = max(0.0, min(bass_db, r), min(treble_db, r)) + TONE_SAFETY_DB   # make-up gain
        with self.lock:
            self._tone = (gb, gt, _alpha(fb), _alpha(ft), 10 ** (-att / 20))
            if not hasattr(self, '_tb_lp'):
                self._tb_lp, self._tt_lp = _OnePole(), _OnePole()

    def set_output_gain(self, left, right):
        self._gain = (float(left), float(right))

    def set_dnr(self, on):
        self.dnr = bool(on)

    def _init_chain(self):
        spec = self.spec
        tt = TAPE_TYPES[spec.tape_type]
        cond = CONDITIONS[spec.condition]
        self._wf = _WowFlutter(DECK_WF_PCT, DECK_WOW_SHARE, self.rng)
        self._drops = _Dropouts(self.rng)
        self._bump = _Filt(_peaking(DECK_BUMP_HZ, DECK_BUMP_DB, 1.0))
        self._hp = _Filt(butter(2, DECK_LF_HZ, 'high', fs=SR))
        self._wear = _Filt(butter(2, cond[1], 'low', fs=SR)) if cond[1] else None
        self._mismatch = None
        if tt['eq_us'] != DECK_EQ_US:                        # Type II/IV on a 120 us deck
            self._mismatch = _Filt(_shelf(1 / (2 * math.pi * DECK_EQ_US * 1e-6),
                                          1 / (2 * math.pi * tt['eq_us'] * 1e-6)))
        self._ghost_lp = _Filt(butter(1, 1500, 'low', fs=SR))
        self._dnr_hp = _Filt(butter(1, 5000, 'high', fs=SR))
        self._dnrf = _OnePole()
        self._dnr_env = 0.0
        # DNR's fixed threshold: this tape's hiss as the detector sees it
        hiss = 10 ** (tt['hiss_db'] / 20) * _Filt(_shelf(3000, 9000))(
            np.random.default_rng(0).standard_normal((SR // 2, 2)).astype(np.float32))
        hiss = _Filt(butter(2, min(tt['hf_hz'], 20000), 'low', fs=SR))(hiss)
        if self._mismatch is not None:
            hiss = _Filt((self._mismatch.b, self._mismatch.a))(hiss)
        self._dnr_ref = float(np.sqrt(np.mean(_Filt(butter(1, 5000, 'high', fs=SR))(hiss)[SR // 10:] ** 2)))
        self._set_azimuth()

    def _set_azimuth(self):
        az = self.spec.azimuth + (DECK_SIDE_B_AZ if self.side == 'B' else 0.0)
        th = math.radians(az / 60.0)
        self._az_lp = None
        if az > 0.3:
            f3 = 1.39 * TAPE_SPEED / (math.pi * TRACK_WIDTH * math.tan(th))
            self._az_lp = _Filt(butter(1, min(f3, 20000), 'low', fs=SR))
        self._skew = TRACK_PITCH * math.tan(th) / TAPE_SPEED * SR    # samples, R behind L
        self._skew_hist = np.zeros(8, np.float32)
        self._ghost = 10 ** (min(GHOST_BASE_DB + GHOST_DB_PER_ARC * az, GHOST_MAX_DB) / 20)

    # ----------------------------------------------------------- transport
    def load(self, spec, side='A', pos=0.0):
        """Insert a recorded tape and play (from side/pos if given)."""
        if not spec.recorded:
            raise ValueError('this tape has not been recorded yet')
        wav = {'A': WavReader(spec.wav_a), 'B': WavReader(spec.wav_b)}
        with self.lock:
            self.spec, self._wav = spec, wav
            self._len = min(wav['A'].seconds, wav['B'].seconds)
            self.loaded, self.side, self.mode = True, side, 'play'
            self.pos = min(max(pos, 0.0), self._len)
            self._init_chain()
            self.msg = f'SIDE {side}'
        try:
            self._start_audio()
        except Exception:                                   # no sound device etc.: no tape in
            with self.lock:
                self.loaded, self.mode, self.spec = False, 'stop', None
            self._stop_audio()
            raise

    def retune(self, condition=None, azimuth=None, dropout=None, tape_type=None):
        """Playback-time settings changed while the tape is in (no re-recording).
        A new tape type only changes how this deck plays it (the EQ mismatch);
        the hiss and saturation recorded onto the tape stay as they are."""
        with self.lock:
            if not self.loaded:
                return
            if tape_type in TAPE_TYPES:
                self.spec.tape_type = tape_type
            if condition is not None:
                self.spec.condition = int(condition)
            if azimuth is not None:
                self.spec.azimuth = float(azimuth)
            if dropout is not None:
                self.spec.dropout = float(dropout)
            self._init_chain()

    def eject(self):
        with self.lock:
            self.loaded, self.mode, self.spec, self._wav = False, 'stop', None, {}
        self._stop_audio()

    def play(self):
        with self.lock:
            if self.loaded:
                self.mode = 'play'

    def stop(self):
        with self.lock:
            if self.loaded:
                self.mode = 'stop'

    def rewind(self):
        with self.lock:
            if self.loaded:
                self.mode = 'play' if self.mode == 'rew' else 'rew'

    def fast_forward(self):
        with self.lock:
            if self.loaded:
                self.mode = 'play' if self.mode == 'ff' else 'ff'

    def music_search(self):
        """Wind forward until the blank gap before the next song, then play:
        like the real music sensor, it listens to the tape, no track list needed."""
        with self.lock:
            if self.loaded:
                self.mode, self._search = 'search', dict(gap=0.0, found=False)

    def flip(self):
        """Program change: play the other side from the same spot on the tape."""
        with self.lock:
            if not self.loaded:
                return
            self.side = 'B' if self.side == 'A' else 'A'
            self.pos = min(max(self._mirror(self.pos), 0.0), self._len)
            self._set_azimuth()
            self.msg = f'SIDE {self.side}'
            if self.mode in ('stop', 'reverse'):
                self.mode = 'play'

    def _mirror(self, pos):
        """Same physical spot, seen from the other side: tape = leader, oxide, leader."""
        return (2 * LEADER_S + self.spec.side_s) - pos if self.spec.side_s else self._len - pos

    def set_power(self, on):
        self.powered = bool(on)
        if self.loaded:
            self._start_audio() if on else self._stop_audio()

    def status(self):
        with self.lock:
            m, self.msg = self.msg, None
            return dict(loaded=self.loaded, mode=self.mode, side=self.side, pos=self.pos, msg=m)

    # -------------------------------------------------------- audio output
    def _start_audio(self):
        if not self.realtime or self._stream is not None or not self.powered:
            return
        import sounddevice as sd
        self._run = True
        threading.Thread(target=self._produce, daemon=True).start()
        self._stream = sd.OutputStream(samplerate=SR, channels=2, dtype='float32',
                                       blocksize=BLOCK, latency='high', callback=self._callback)
        self._stream.start()

    def _stop_audio(self):
        self._run = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        while not self._q.empty():
            self._q.get_nowait()

    def _produce(self):
        while self._run:
            if self._q.full():
                time.sleep(0.005)
                continue
            self._q.put(self.render(BLOCK))

    def _callback(self, out, frames, t, status):
        try:
            out[:] = self._q.get_nowait()
        except queue.Empty:
            out[:] = 0

    # ----------------------------------------------------------- rendering
    def render(self, n=BLOCK):
        silent = np.zeros((n, 2), np.float32)
        with self.lock:
            if not self.loaded or not self.powered or self.mode == 'stop':
                return silent
            self._t += n / SR
            if self.mode == 'reverse':                       # mechanism flipping over
                if self._t >= self._reverse_until:
                    self.mode = 'play'
                return silent
            if self.mode in ('ff', 'rew', 'search'):         # winding: muted
                self._wind(n)
                return silent

            # ---- playing ----
            speed = DECK_SPEED * (1.0 + self._wf(n))
            tpos = self.pos + np.cumsum(speed) / SR
            self.pos = float(tpos[-1])
            if self.pos >= self._len:
                self._auto_reverse()
                return silent
            spec = self.spec
            y = self._wav[self.side].read(tpos) * (1.0 / WAV_SCALE)

            # reverse ghost: the other side, backwards, bleeding into the right
            # channel (side A's R track sits next to side B's R track)
            other = self._wav['B' if self.side == 'A' else 'A']
            g = self._ghost_lp(other.read(self._mirror(tpos)) * (1.0 / WAV_SCALE))
            y[:, 1] += self._ghost * g[:, 1]

            # wear dropouts: more near the ends of the tape, different every play
            d_end = min(self.pos, self._len - self.pos)
            rate = CONDITIONS[spec.condition][2] * (1.0 + 5.0 * math.exp(-max(d_end - LEADER_S, 0) / 90.0))
            if self.pos > LEADER_S:
                self._drops.spawn(rate * spec.dropout * 2.0, n, 0.5 + 1.5 * spec.dropout)
            y = self._drops(y)

            # playback: head bump, low-end and wear roll-off, EQ mismatch, azimuth
            y = self._hp(self._bump(y))
            if self._wear is not None:
                y = self._wear(y)
            if self._mismatch is not None:
                y = self._mismatch(y)
            if self._az_lp is not None:
                y = self._az_lp(y)
            y = self._apply_skew(y)
            pk = np.max(np.abs(y), axis=0)                    # tape output level, for the meter
            self.meter = tuple(20 * math.log10(max(float(v), 1e-6) / METER_0DB) for v in pk)

            # DNR: dynamic low-pass driven by the program's own top end
            if self.dnr:
                hf = self._dnr_hp(y)
                out = np.empty_like(y)
                sub = 240
                for k in range(0, n, sub):
                    e = float(np.sqrt(np.mean(hf[k:k + sub] ** 2)) + 1e-12)
                    self._dnr_env = e if e > self._dnr_env else self._dnr_env * 0.97 + e * 0.03
                    ratio = self._dnr_env / (self._dnr_ref * 1.5 + 1e-12)
                    fc = float(np.clip(DNR_MIN_HZ * max(ratio, 1.0) ** 2.0, DNR_MIN_HZ, 20000.0))
                    out[k:k + sub] = self._dnrf(y[k:k + sub], np.array([_alpha(fc)] * 2))
                y = out
            return self._head_unit(y).astype(np.float32)

    def _wind(self, n):
        step = DECK_WIND_X * n / SR * (-1 if self.mode == 'rew' else 1)
        new = self.pos + step
        if self.mode == 'search':                          # listen for the blank gap
            st, wav = self._search, self._wav[self.side]
            quiet = wav.rms_db(new) < SEARCH_GAP_DB
            if quiet:
                st['gap'] += abs(step)
                if st['gap'] >= SEARCH_GAP_S:
                    st['found'] = True
            elif st['found']:                              # music is back: stop just before it
                self.pos, self.mode = max(new - 0.3, 0.0), 'play'
                return
            else:
                st['gap'] = 0.0
        if new <= 0:
            self.pos, self.mode = 0.0, 'play'
        elif new >= self._len:
            self._auto_reverse()
        else:
            self.pos = new

    def _apply_skew(self, y):
        """Delay the right channel by the azimuth skew (fractional samples)."""
        s = self._skew
        if s < 0.05:
            return y
        h = len(self._skew_hist)
        r = np.concatenate([self._skew_hist, y[:, 1]])
        idx = np.arange(len(y)) + h - s
        i0 = np.floor(idx).astype(np.int64)
        f = idx - i0
        y = y.copy()
        y[:, 1] = r[i0] * (1 - f) + r[np.minimum(i0 + 1, len(r) - 1)] * f
        self._skew_hist = r[-h:].astype(np.float32)
        return y

    def _head_unit(self, y):
        gb, gt, ab, at, hr = self._tone
        lb = self._tb_lp(y, np.array([ab, ab]))
        lt = self._tt_lp(y, np.array([at, at]))
        y = y + (gb - 1) * lb + (gt - 1) * (y - lt)
        return y * hr * np.array(self._gain)[None, :]

    def _auto_reverse(self):
        self.side = 'B' if self.side == 'A' else 'A'
        self.pos, self.mode = 0.0, 'reverse'
        self._reverse_until = self._t + DECK_REVERSE_S
        self._set_azimuth()
        self.msg = f'SIDE {self.side}'
