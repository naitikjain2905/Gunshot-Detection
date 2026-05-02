"""
simulator.py
------------
Audio Simulator Module for Gunshot DOA System.
Generates synthetic gunshot-like signals for 6 microphones arranged
in a circular array, with configurable source direction.
"""

import numpy as np


# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
SAMPLE_RATE   = 44100        # Hz
DURATION      = 0.05         # seconds  (50 ms window)
SPEED_SOUND   = 343.0        # m/s
ARRAY_RADIUS  = 0.15         # metres  (15 cm array)
N_MICS        = 6


class CircularMicArray:
    """
    Six microphones evenly spaced on a circle of given radius.
    
    Mic positions (2-D):
        mic_k = (R·cos(60°·k), R·sin(60°·k))  for k = 0..5
    """

    def __init__(self, radius: float = ARRAY_RADIUS, n_mics: int = N_MICS):
        self.radius  = radius
        self.n_mics  = n_mics
        self.angles_rad = np.linspace(0, 2 * np.pi, n_mics, endpoint=False)
        # (n_mics, 2) array of (x, y) positions
        self.positions = radius * np.column_stack(
            (np.cos(self.angles_rad), np.sin(self.angles_rad))
        )

    def time_delays(self, source_angle_deg: float) -> np.ndarray:
        """
        Compute propagation delay (seconds) for each microphone
        relative to the array centre, given a far-field source.

        Negative delay means the signal arrives *earlier* than the centre.
        We normalise so that the minimum delay is 0 (first-arrival mic = t=0).

        Parameters
        ----------
        source_angle_deg : float  – direction from 0° to 360°

        Returns
        -------
        delays : np.ndarray shape (n_mics,)  in seconds
        """
        theta = np.radians(source_angle_deg)
        # Unit vector pointing from array centre toward source
        src_vec = np.array([np.cos(theta), np.sin(theta)])
        # Projection of each mic position onto the source direction
        projections = self.positions @ src_vec          # shape (n_mics,)
        # Extra distance a wave must travel to reach mic_k vs centre
        raw_delays = -projections / SPEED_SOUND         # negative → arrives early
        # Shift so minimum delay = 0
        delays = raw_delays - raw_delays.min()
        return delays


class GunShotSimulator:
    """
    Generates a realistic synthetic gunshot signal and creates
    per-microphone recordings with propagation delays and noise.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        duration: float  = DURATION,
    ):
        self.fs       = sample_rate
        self.duration = duration
        self.n_samples = int(sample_rate * duration)
        self.t = np.linspace(0, duration, self.n_samples, endpoint=False)
        self.mic_array = CircularMicArray()

    # ----------------------------------------------------------
    #  Signal generation helpers
    # ----------------------------------------------------------

    def _generate_gunshot(self) -> np.ndarray:
        """
        Synthetic gunshot: sharp exponential-decay transient plus
        band-limited noise burst characteristic of a muzzle blast.
        Energy concentrated in 2–6 kHz range.
        """
        t = self.t
        # Attack-decay envelope
        attack_time = 0.001          # 1 ms rise
        decay_time  = 0.015          # 15 ms decay

        envelope = np.where(
            t < attack_time,
            t / attack_time,                             # linear rise
            np.exp(-(t - attack_time) / decay_time)      # exponential decay
        )

        # Broadband noise shaped by the envelope
        rng = np.random.default_rng(seed=42)
        noise = rng.standard_normal(self.n_samples)

        # Tonal components to mimic muzzle crack harmonics
        f1, f2, f3 = 2500.0, 3500.0, 5000.0
        tonal = (
            0.6 * np.sin(2 * np.pi * f1 * t) +
            0.3 * np.sin(2 * np.pi * f2 * t) +
            0.1 * np.sin(2 * np.pi * f3 * t)
        )

        signal = envelope * (0.7 * tonal + 0.3 * noise)
        # Normalise to ±1
        signal /= np.max(np.abs(signal))
        return signal

    # ----------------------------------------------------------
    #  Public API
    # ----------------------------------------------------------

    def simulate(
        self,
        source_angle_deg: float,
        snr_db: float = 25.0,
    ) -> dict:
        """
        Simulate all microphone signals for a given source angle.

        Parameters
        ----------
        source_angle_deg : float  – true DOA (0°–360°)
        snr_db           : float  – signal-to-noise ratio in dB

        Returns
        -------
        dict with keys:
            't'            – time axis (np.ndarray)
            'source'       – clean source signal
            'mic_signals'  – list of 6 np.ndarrays (noisy, delayed)
            'true_delays'  – delays in seconds per mic
            'true_angle'   – echo of source_angle_deg
            'fs'           – sample rate
        """
        source  = self._generate_gunshot()
        delays  = self.mic_array.time_delays(source_angle_deg)

        rng = np.random.default_rng(seed=7)
        signal_power = np.mean(source ** 2)
        noise_power  = signal_power / (10 ** (snr_db / 10))

        mic_signals = []
        for delay in delays:
            delay_samples = int(round(delay * self.fs))
            # Integer-sample delay via array shifting
            delayed = np.zeros(self.n_samples)
            if delay_samples < self.n_samples:
                delayed[delay_samples:] = source[:self.n_samples - delay_samples]
            else:
                delayed[:] = 0.0                      # mic too far – no signal

            # Add AWGN
            noise = rng.standard_normal(self.n_samples) * np.sqrt(noise_power)
            mic_signals.append(delayed + noise)

        return {
            "t":           self.t,
            "source":      source,
            "mic_signals": mic_signals,
            "true_delays": delays,
            "true_angle":  source_angle_deg,
            "fs":          self.fs,
        }
