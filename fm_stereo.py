#!/usr/bin/env python3
"""
FM Stereo Receiver - GNU Radio 3.10
====================================
Full stereo blend system with multipath mitigation.
Phase offset tunable via --phase-offset (radians) for optimal stereo separation.

Usage:
    python fm_stereo.py --freq 90.1e6 --gain 40
    python fm_stereo.py --freq 90.1e6 --gain 40 --phase-offset 0.5
    python fm_stereo.py --freq 90.1e6 --gain 40 --sweep-phase   (auto find best phase)
    python fm_stereo.py --freq 90.1e6 --gain 40 --lmr-only
"""

import argparse
import threading
import time
import numpy as np
from gnuradio import gr, blocks, filter, analog, audio
from gnuradio.filter import firdes
import osmosdr


class FMStereoReceiver(gr.top_block):
    def __init__(self, freq=90.5e6, rf_gain=6, audio_rate=48000,
                 phase_flip=False, lmr_only=False, lmr_gain=1.0,
                 stereo_exp=0.05, treble_exp=0.03, phase_offset=0.0):
        gr.top_block.__init__(self, "FM Stereo Receiver")

        self.freq          = freq
        self.rf_gain       = rf_gain
        self.samp_rate     = 2400000
        self.audio_rate    = audio_rate
        self.fm_demod_rate = 240000
        self.mpx_rate      = 240000
        self.lmr_only      = lmr_only
        self.target_lmr    = lmr_gain
        self.stereo_exp    = stereo_exp
        self.treble_exp    = treble_exp
        self.phase_offset  = phase_offset

        # Blend state
        self.current_blend  = 0.0
        self.is_stereo      = False
        self.pilot_snr      = 0.0
        self.sig_quality_db = 0.0
        self.current_vol    = 1.0

        # Blend thresholds
        self.SNR_MONO      = 1.1
        self.SNR_STEREO    = 3.5
        self.SNR_TREBLE_LO = 1.0
        self.SNR_TREBLE_HI = 3

        # SNR smoothing (exponential moving average with asymmetric attack/release)
        # Attack: how quickly the smoothed SNR drops when signal deteriorates.
        # Release: how slowly it recovers — prevents rapid flutter on weak/mobile signals.
        # Both are per-update-cycle (50ms default).  Tune by ear like an RC time constant:
        #   alpha=0.20 ~ 250ms time constant, alpha=0.04 ~ 1.25s time constant.
        self.SNR_ATTACK     = 0.7   # fast drop  (~250ms)
        self.SNR_RELEASE    = 0.4   # slow rise  (~1.25s)
        self._smoothed_snr  = 0.0

        # PLL bandwidth ~50Hz
        self.pll_bw = 2 * np.pi * 50 / self.mpx_rate

        phase_const = -1.0 if phase_flip else 1.0

        ##################################################
        # RTL-SDR Source
        ##################################################
        self.rtlsdr_source = osmosdr.source(args="numchan=1 rtl=0")
        self.rtlsdr_source.set_sample_rate(self.samp_rate)
        self.rtlsdr_source.set_center_freq(self.freq)
        self.rtlsdr_source.set_freq_corr(0)
        self.rtlsdr_source.set_dc_offset_mode(0)
        self.rtlsdr_source.set_iq_balance_mode(0)
        self.rtlsdr_source.set_gain_mode(False)
        self.rtlsdr_source.set_gain(rf_gain)
        self.rtlsdr_source.set_if_gain(20)
        self.rtlsdr_source.set_bb_gain(20)
        self.rtlsdr_source.set_antenna("")
        self.rtlsdr_source.set_bandwidth(200000)

        ##################################################
        # Stage 1: RF filter 2.4MHz -> 240kHz
        ##################################################
        rf_taps = firdes.low_pass(
            gain=1.0,
            sampling_freq=self.samp_rate,
            cutoff_freq=100000,
            transition_width=20000,
            window=filter.window.WIN_HAMMING
        )
        self.rf_filter = filter.freq_xlating_fir_filter_ccc(
            decimation=10,
            taps=rf_taps,
            center_freq=0,
            sampling_freq=self.samp_rate
        )

        ##################################################
        # Stage 2: FM Demodulation -> MPX at 240kHz
        # Using quadrature demod instead of fm_demod_cf
        # fm_demod_cf has internal filtering that can damage MPX subcarrier
        # Quadrature demod is a pure phase discriminator - no hidden filtering
        # gain = sample_rate / (2 * pi * max_deviation)
        ##################################################
        fm_gain = self.fm_demod_rate / (2 * np.pi * 75000) * 1.0
        self.fm_demod = analog.quadrature_demod_cf(fm_gain)

        ##################################################
        # Stage 3: MPX paths
        ##################################################

        # Path A: L+R (0-15kHz)
        lpr_taps = firdes.low_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            cutoff_freq=15000,
            transition_width=2000,
            window=filter.window.WIN_HAMMING
        )
        self.lpr_filter = filter.fir_filter_fff(1, lpr_taps)

        # Delay compensation for L+R path
        # L-R path goes through lmr_bp_filter + lmr_lp_filter = 2x the delay of L+R
        # Must match delays before matrix or get partial cancellation (pseudo stereo)
        # lpr_filter delay = (N-1)/2 samples, lmr path = 2x that
        # So add lpr_filter delay worth of samples to L+R path
        lpr_taps_count = len(lpr_taps)
        lpr_group_delay = (lpr_taps_count - 1) // 2
        self.lpr_delay = blocks.delay(gr.sizeof_float, lpr_group_delay)

        # Path B: Pilot and PLL
        pilot_taps = firdes.band_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            low_cutoff_freq=18000,
            high_cutoff_freq=20000,
            transition_width=500,
            window=filter.window.WIN_HAMMING
        )
        self.pilot_filter = filter.fir_filter_fff(1, pilot_taps)

        # RMS probes
        self.pilot_rms   = blocks.rms_ff(0.0001)
        self.pilot_probe = blocks.probe_signal_f()
        self.lmr_rms     = blocks.rms_ff(0.0001)
        self.lmr_probe   = blocks.probe_signal_f()

        # Noise bands
        noise1_taps = firdes.band_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            low_cutoff_freq=20500,
            high_cutoff_freq=22000,
            transition_width=100,
            window=filter.window.WIN_BLACKMAN
        )
        self.noise1_filter = filter.fir_filter_fff(1, noise1_taps)
        self.noise1_rms    = blocks.rms_ff(0.0001)
        self.noise1_probe  = blocks.probe_signal_f()

        noise2_taps = firdes.band_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            low_cutoff_freq=59000,
            high_cutoff_freq=62000,
            transition_width=400,
            window=filter.window.WIN_BLACKMAN
        )
        self.noise2_filter = filter.fir_filter_fff(1, noise2_taps)
        self.noise2_rms    = blocks.rms_ff(0.0001)
        self.noise2_probe  = blocks.probe_signal_f()

        # float -> complex for PLL
        self.f2c         = blocks.float_to_complex(1)
        self.zero_source = analog.sig_source_f(
            self.mpx_rate, analog.GR_CONST_WAVE, 0, 0, 0)

        # PLL locked to 19kHz pilot
        self.pilot_pll = analog.pll_refout_cc(
            loop_bw=self.pll_bw,
            max_freq=2 * np.pi * 19500 / self.mpx_rate,
            min_freq=2 * np.pi * 18500 / self.mpx_rate
        )

        # Complex multiply PLL output by itself -> exact 38kHz
        self.freq_doubler = blocks.multiply_cc()

        # -------------------------------------------------------
        # Phase rotation on complex 38kHz reference
        # Rotates by a fixed complex phasor: e^(j*phase_offset)
        # This allows fine tuning of the demodulation reference phase
        # Use --phase-offset or --sweep-phase to find optimal value
        # -------------------------------------------------------
        pr = phase_offset * phase_const
        self.phasor_re = np.cos(pr)
        self.phasor_im = np.sin(pr)

        # Multiply 38kHz complex signal by fixed phasor
        self.phase_rotate = blocks.multiply_cc()

        # Constant complex phasor source
        self.phasor_src = analog.sig_source_c(
            self.mpx_rate,
            analog.GR_CONST_WAVE,
            0,                    # frequency = 0 (constant)
            1.0,                  # amplitude
            phase_offset          # initial phase = our offset
        )

        # Complex 38kHz (phase corrected) -> real reference
        self.ref_to_real = blocks.complex_to_real(1)

        # Path C: L-R subcarrier (23-53kHz)
        lmr_bp_taps = firdes.band_pass(
            gain=lmr_gain,
            sampling_freq=self.mpx_rate,
            low_cutoff_freq=23000,
            high_cutoff_freq=53000,
            transition_width=2000,
            window=filter.window.WIN_HAMMING
        )
        self.lmr_bp_filter = filter.fir_filter_fff(1, lmr_bp_taps)

        self.lmr_demod = blocks.multiply_ff()

        lmr_lp_taps = firdes.low_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            cutoff_freq=15000,
            transition_width=2000,
            window=filter.window.WIN_HAMMING
        )
        self.lmr_lp_filter = filter.fir_filter_fff(1, lmr_lp_taps)

        ##################################################
        # Stage 4: Stereo matrix with blend control
        ##################################################
        self.matrix_l  = blocks.add_ff()
        self.matrix_r  = blocks.sub_ff()
        self.scale_l   = blocks.multiply_const_ff(0.5)
        self.scale_r   = blocks.multiply_const_ff(0.5)
        self.lmr_blend_l = blocks.multiply_const_ff(1.0)
        self.lmr_blend_r = blocks.multiply_const_ff(1.0)

        ##################################################
        # Stage 5: Treble blend (parallel crossfade)
        # Only instantiated when not in lmr_only diagnostic mode
        ##################################################
        if not lmr_only:
            self.treble_full_l     = blocks.multiply_const_ff(1.0)
            self.treble_full_r     = blocks.multiply_const_ff(1.0)

            treble_lp_taps = firdes.low_pass(
                gain=1.0,
                sampling_freq=self.mpx_rate,
                cutoff_freq=6000,
                transition_width=5000,
                window=filter.window.WIN_HANN
            )
            self.treble_lp_l       = filter.fir_filter_fff(1, treble_lp_taps)
            self.treble_lp_r       = filter.fir_filter_fff(1, treble_lp_taps)
            self.treble_lp_scale_l = blocks.multiply_const_ff(0.0)
            self.treble_lp_scale_r = blocks.multiply_const_ff(0.0)
            self.treble_sum_l      = blocks.add_ff()
            self.treble_sum_r      = blocks.add_ff()

        ##################################################
        # Stage 6: De-emphasis post-matrix (75us)
        ##################################################
        tau = 75e-6
        w_c = 1.0 / tau
        fs  = float(self.mpx_rate)
        k   = 2.0 * fs
        b0  = w_c / (k + w_c)
        b1  = b0
        a1  = (w_c - k) / (w_c + k)
        self.deemph_l = filter.iir_filter_ffd([b0, b1], [1.0, a1], False)
        self.deemph_r = filter.iir_filter_ffd([b0, b1], [1.0, a1], False)

        ##################################################
        # Stage 7: Limiter + decimation + audio
        ##################################################
        self.limiter_l = analog.rail_ff(-0.95, 0.95)
        self.limiter_r = analog.rail_ff(-0.95, 0.95)

        # Volume attenuation for very weak signals (SNR < 1.0)
        # update_blend() drives these; initialized to full volume
        self.vol_gain_l = blocks.multiply_const_ff(1.0)
        self.vol_gain_r = blocks.multiply_const_ff(1.0)
        self.current_vol = 1.0

        audio_decim = self.mpx_rate // self.audio_rate
        audio_taps = firdes.low_pass(
            gain=1.0,
            sampling_freq=self.mpx_rate,
            cutoff_freq=16000,
            transition_width=2000,
            window=filter.window.WIN_HAMMING
        )
        self.audio_decim_l = filter.fir_filter_fff(audio_decim, audio_taps)
        self.audio_decim_r = filter.fir_filter_fff(audio_decim, audio_taps)
        self.audio_sink    = audio.sink(self.audio_rate, "", True)

        self._connect_flowgraph()

    def _connect_flowgraph(self):

        # RTL-SDR -> RF -> FM demod
        self.connect(self.rtlsdr_source, self.rf_filter, self.fm_demod)

        # Path A: L+R with delay compensation
        self.connect(self.fm_demod, self.lpr_filter, self.lpr_delay)

        # Path B: pilot -> probe -> PLL
        self.connect(self.fm_demod, self.pilot_filter)
        self.connect(self.pilot_filter, self.pilot_rms, self.pilot_probe)
        self.connect(self.pilot_filter, (self.f2c, 0))
        self.connect(self.zero_source,  (self.f2c, 1))
        self.connect(self.f2c, self.pilot_pll)

        # Complex multiply -> 38kHz
        self.connect(self.pilot_pll, (self.freq_doubler, 0))
        self.connect(self.pilot_pll, (self.freq_doubler, 1))

        # Phase rotation -> real reference
        self.connect(self.freq_doubler, (self.phase_rotate, 0))
        self.connect(self.phasor_src,   (self.phase_rotate, 1))
        self.connect(self.phase_rotate, self.ref_to_real)

        # Noise probes
        self.connect(self.fm_demod, self.noise1_filter, self.noise1_rms, self.noise1_probe)
        self.connect(self.fm_demod, self.noise2_filter, self.noise2_rms, self.noise2_probe)

        # Path C: L-R demodulation
        self.connect(self.fm_demod, self.lmr_bp_filter)
        self.connect(self.lmr_bp_filter, (self.lmr_demod, 0))
        self.connect(self.ref_to_real,   (self.lmr_demod, 1))
        self.connect(self.lmr_demod, self.lmr_lp_filter)
        self.connect(self.lmr_lp_filter, self.lmr_rms, self.lmr_probe)

        if self.lmr_only:
            print("*** DIAGNOSTIC MODE: L-R path only ***")
            print("    Panned content audible, centered content silent")
            # lpr_filter -> lpr_delay outputs must be connected even though unused
            lpr_null = blocks.null_sink(gr.sizeof_float)
            self.connect(self.lpr_delay, lpr_null)
            # Route L-R directly to audio
            self.connect(self.lmr_lp_filter, self.deemph_l, self.limiter_l, self.vol_gain_l, self.audio_decim_l)
            self.connect(self.lmr_lp_filter, self.deemph_r, self.limiter_r, self.vol_gain_r, self.audio_decim_r)
        else:
            # Blend L-R before matrix
            self.connect(self.lmr_lp_filter, self.lmr_blend_l)
            self.connect(self.lmr_lp_filter, self.lmr_blend_r)

            # Matrix - use delay-compensated L+R signal
            self.connect(self.lpr_delay,   (self.matrix_l, 0))
            self.connect(self.lmr_blend_l, (self.matrix_l, 1))
            self.connect(self.lpr_delay,   (self.matrix_r, 0))
            self.connect(self.lmr_blend_r, (self.matrix_r, 1))

            # Scale -> de-emphasis
            self.connect(self.matrix_l, self.scale_l, self.deemph_l)
            self.connect(self.matrix_r, self.scale_r, self.deemph_r)

            # Treble crossfade
            self.connect(self.deemph_l, self.treble_full_l)
            self.connect(self.deemph_l, self.treble_lp_l, self.treble_lp_scale_l)
            self.connect(self.treble_full_l,     (self.treble_sum_l, 0))
            self.connect(self.treble_lp_scale_l, (self.treble_sum_l, 1))

            self.connect(self.deemph_r, self.treble_full_r)
            self.connect(self.deemph_r, self.treble_lp_r, self.treble_lp_scale_r)
            self.connect(self.treble_full_r,     (self.treble_sum_r, 0))
            self.connect(self.treble_lp_scale_r, (self.treble_sum_r, 1))

            # Limiter -> vol gain -> decimate -> audio
            self.connect(self.treble_sum_l, self.limiter_l, self.vol_gain_l, self.audio_decim_l)
            self.connect(self.treble_sum_r, self.limiter_r, self.vol_gain_r, self.audio_decim_r)

        self.connect(self.audio_decim_l, (self.audio_sink, 0))
        self.connect(self.audio_decim_r, (self.audio_sink, 1))

    def set_phase_offset(self, offset):
        """
        Update 38kHz reference phase offset while running.
        offset in radians, typically -pi to pi.
        Used by sweep_phase() to find optimal separation.
        """
        self.phase_offset = offset
        self.phasor_src.set_phase(offset)

    def update_blend(self):
        """Called by blend thread at 50ms intervals."""
        pilot  = self.pilot_probe.level()
        noise1 = self.noise1_probe.level()
        noise2 = self.noise2_probe.level()

        raw_snr = pilot / max(noise2, 1e-12)

        # Asymmetric EMA: fast attack (signal drops), slow release (signal returns).
        # This smooths out the blend/treble flutter on weak or mobile signals
        # without making the response sluggish when tuning to a strong station.
        alpha = self.SNR_ATTACK if raw_snr < self._smoothed_snr else self.SNR_RELEASE
        self._smoothed_snr = alpha * raw_snr + (1.0 - alpha) * self._smoothed_snr
        snr = self._smoothed_snr

        # Expose both raw and smoothed for status display
        self.pilot_snr      = snr
        self.raw_snr        = raw_snr
        self.sig_quality_db = -20 * np.log10(max(noise2, 1e-12))

        blend_linear = np.clip(
            (snr - self.SNR_MONO) / (self.SNR_STEREO - self.SNR_MONO),
            0.0, 1.0
        )
        blend = blend_linear ** self.stereo_exp
        self.current_blend = blend
        self.is_stereo = snr > self.SNR_MONO

        effective_gain = self.target_lmr * blend
        self.lmr_blend_l.set_k(effective_gain)
        self.lmr_blend_r.set_k(effective_gain)

        treble_linear = np.clip(
            (snr - self.SNR_TREBLE_LO) / (self.SNR_TREBLE_HI - self.SNR_TREBLE_LO),
            0.0, 1.0
        )
        treble_blend = treble_linear ** self.treble_exp
        if not self.lmr_only:
            self.treble_full_l.set_k(treble_blend)
            self.treble_full_r.set_k(treble_blend)
            self.treble_lp_scale_l.set_k(1.0 - treble_blend)
            self.treble_lp_scale_r.set_k(1.0 - treble_blend)

        # Volume cut for very weak signals.
        # Linear ramp: SNR <= 0  -> 0.5 (50% volume)
        #              SNR >= 1  -> 1.0 (full volume)
        # No cut applied above SNR = 1.0.
        vol = np.clip(0.5 + 0.5 * snr, 0.5, 1.0)
        self.current_vol = vol
        self.vol_gain_l.set_k(vol)
        self.vol_gain_r.set_k(vol)

        return pilot, noise1, noise2, snr, blend, treble_blend

    def sweep_phase(self, steps=36, dwell=0.5):
        """
        Sweep phase offset from 0 to 2pi and find angle giving
        best stereo separation (maximum L-R RMS level).
        Temporarily sets lmr_blend to 1.0 during sweep.
        Returns best phase offset in radians.
        """
        print("\nSweeping phase offset for best stereo separation...")
        print(f"{'Offset':>10}  {'L-R RMS':>10}  {'Bar'}")
        print("-" * 50)

        best_offset = 0.0
        best_lmr    = 0.0
        results     = []

        # Set full stereo during sweep
        self.lmr_blend_l.set_k(self.target_lmr)
        self.lmr_blend_r.set_k(self.target_lmr)

        for i in range(steps):
            offset = (2 * np.pi * i) / steps
            self.set_phase_offset(offset)
            time.sleep(dwell)

            lmr = self.lmr_probe.level()
            results.append((offset, lmr))

            bar = '#' * int(lmr * 500)
            print(f"{offset:10.3f}  {lmr:10.5f}  {bar}")

            if lmr > best_lmr:
                best_lmr    = lmr
                best_offset = offset

        print(f"\nBest phase offset: {best_offset:.4f} rad ({np.degrees(best_offset):.1f} deg)")
        print(f"Best L-R RMS:      {best_lmr:.5f}")

        # Set best offset
        self.set_phase_offset(best_offset)
        return best_offset

    def set_freq(self, freq):
        self.freq = freq
        self.rtlsdr_source.set_center_freq(freq)

    def set_gain(self, gain):
        self.rf_gain = gain
        self.rtlsdr_source.set_gain(gain)


def blend_thread(tb, stop_event, verbose=True):
    while not stop_event.is_set():
        try:
            pilot, noise1, noise2, snr, blend, treble = tb.update_blend()
            if verbose:
                pilot_db  = 20 * np.log10(max(pilot,  1e-12))
                noise1_db = 20 * np.log10(max(noise1, 1e-12))
                noise2_db = 20 * np.log10(max(noise2, 1e-12))
                status = 'STEREO' if tb.is_stereo else 'MONO  '
                print(
                    f"\rPilot:{pilot_db:6.1f}dB  "
                    f"N1:{noise1_db:6.1f}dB  "
                    f"N2:{noise2_db:6.1f}dB  "
                    f"SNR:{tb.raw_snr:7.2f}  "
                    f"sSNR:{tb.pilot_snr:7.2f}  "
                    f"Blend:{tb.current_blend:.3f}  "
                    f"Treble:{treble:.3f}  "
                    f"Phase:{tb.phase_offset:.3f}rad  "
                    f"SigQ:{tb.sig_quality_db:5.1f}dB  "
                    f"[{status}]",
                    end='', flush=True
                )
        except Exception:
            pass
        time.sleep(0.007)


def main():
    parser = argparse.ArgumentParser(description='FM Stereo Receiver')
    parser.add_argument('--freq', type=float, default=90.5e6)
    parser.add_argument('--gain', type=float, default=30)
    parser.add_argument('--audio-rate', type=int, default=48000)
    parser.add_argument('--phase-flip', action='store_true')
    parser.add_argument('--phase-offset', type=float, default=0.0,
                        help='38kHz reference phase offset in radians (default: 0.0)')
    parser.add_argument('--sweep-phase', action='store_true',
                        help='Auto-sweep phase to find best stereo separation')
    parser.add_argument('--sweep-steps', type=int, default=36,
                        help='Number of phase steps in sweep (default: 36)')
    parser.add_argument('--sweep-dwell', type=float, default=1.0,
                        help='Seconds to dwell at each phase step (default: 1.0)')
    parser.add_argument('--lmr-only', action='store_true')
    parser.add_argument('--lmr-gain', type=float, default=1.0)
    parser.add_argument('--stereo-exp', type=float, default=0.5)
    parser.add_argument('--treble-exp', type=float, default=0.7)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    print(f"FM Stereo Receiver")
    print(f"Frequency:    {args.freq/1e6:.1f} MHz")
    print(f"RF Gain:      {args.gain} dB")
    print(f"Phase offset: {args.phase_offset:.3f} rad")
    print(f"Sweep phase:  {args.sweep_phase}")
    print(f"Starting...")

    tb = FMStereoReceiver(
        freq=args.freq,
        rf_gain=args.gain,
        audio_rate=args.audio_rate,
        phase_flip=args.phase_flip,
        lmr_only=args.lmr_only,
        lmr_gain=args.lmr_gain,
        stereo_exp=args.stereo_exp,
        treble_exp=args.treble_exp,
        phase_offset=args.phase_offset
    )

    tb.start()
    print("Running. Press Ctrl+C to stop.")

    stop_event = threading.Event()
    bt = threading.Thread(
        target=blend_thread,
        args=(tb, stop_event, not args.quiet and not args.sweep_phase),
        daemon=True
    )
    bt.start()

    # Auto phase sweep if requested
    if args.sweep_phase:
        time.sleep(2)  # Let PLL lock first
        best = tb.sweep_phase(steps=args.sweep_steps, dwell=args.sweep_dwell)
        print(f"\nRun again with: --phase-offset {best:.4f}")
        print("Continuing with best phase. Press Ctrl+C to stop.")
        # Resume blend thread output
        if not args.quiet:
            bt2 = threading.Thread(
                target=blend_thread,
                args=(tb, stop_event, True),
                daemon=True
            )
            bt2.start()

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass

    stop_event.set()
    tb.stop()
    tb.wait()
    print("\nStopped.")


if __name__ == "__main__":
    main()