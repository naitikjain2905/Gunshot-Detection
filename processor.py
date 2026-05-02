"""
processor.py
------------
Signal Processing Module for Gunshot DOA System.
Applies bandpass filtering and gunshot detection
using an energy-threshold spike detector.
"""

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt


# ─────────────────────────────────────────────
#  Default filter parameters
# ─────────────────────────────────────────────
DEFAULT_LOW_HZ  = 2000.0     # bandpass lower edge (Hz)
DEFAULT_HIGH_HZ = 8000.0     # bandpass upper edge (Hz)
FILTER_ORDER    = 6          # Butterworth filter order


class BandpassFilter:
    """
    Zero-phase Butterworth bandpass filter.
    Processes each microphone signal to isolate gunshot frequencies.
    """

    def __init__(
        self,
        low_hz:  float = DEFAULT_LOW_HZ,
        high_hz: float = DEFAULT_HIGH_HZ,
        order:   int   = FILTER_ORDER,
        fs:      int   = 44100,
    ):
        self.low_hz  = low_hz
        self.high_hz = high_hz
        self.order   = order
        self.fs      = fs
        self._sos    = self._design_filter()

    def _design_filter(self) -> np.ndarray:
        """Design a Butterworth bandpass filter using second-order sections."""
        nyq = self.fs / 2.0
        low  = self.low_hz  / nyq
        high = self.high_hz / nyq
        # Clip to valid range
        low  = np.clip(low,  1e-4, 0.9999)
        high = np.clip(high, low + 1e-4, 0.9999)
        sos = butter(self.order, [low, high], btype="band", output="sos")
        return sos

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply zero-phase bandpass filter to a 1-D signal.

        Parameters
        ----------
        signal : np.ndarray – raw microphone recording

        Returns
        -------
        filtered : np.ndarray – filtered signal (same length)
        """
        if len(signal) < 3 * self.order:
            # Too short to filter properly – return as-is
            return signal.copy()
        return sosfiltfilt(self._sos, signal)


class GunShotDetector:
    """
    Energy-based spike detector.
    
    Strategy:
        1. Compute short-time energy (STE) of the filtered signal.
        2. Normalise STE to [0, 1].
        3. Flag as 'gunshot detected' if peak STE exceeds threshold.
        4. Return detection result and the sample index of peak energy.
    """

    def __init__(
        self,
        threshold:   float = 0.25,   # fraction of normalised peak energy
        window_ms:   float = 2.0,    # STE window length in milliseconds
        fs:          int   = 44100,
    ):
        self.threshold = threshold
        self.window_ms = window_ms
        self.fs        = fs
        self.window_samples = max(1, int(fs * window_ms / 1000))

    def short_time_energy(self, signal: np.ndarray) -> np.ndarray:
        """Compute squared-energy in a sliding window (via convolution)."""
        window = np.ones(self.window_samples) / self.window_samples
        ste = np.convolve(signal ** 2, window, mode="same")
        return ste

    def detect(self, filtered_signal: np.ndarray) -> dict:
        """
        Run gunshot detection on a filtered microphone signal.

        Returns
        -------
        dict with keys:
            'detected'       – bool
            'peak_sample'    – int (index of energy peak)
            'peak_energy'    – float (normalised peak energy)
            'ste'            – np.ndarray (full STE curve)
            'confidence'     – float 0..1
        """
        ste = self.short_time_energy(filtered_signal)
        max_ste = ste.max()

        if max_ste < 1e-12:
            return {
                "detected":    False,
                "peak_sample": 0,
                "peak_energy": 0.0,
                "ste":         ste,
                "confidence":  0.0,
            }

        norm_ste    = ste / max_ste
        peak_sample = int(np.argmax(norm_ste))
        peak_energy = float(norm_ste[peak_sample])
        detected    = peak_energy >= self.threshold
        confidence  = min(1.0, peak_energy / self.threshold) if detected else peak_energy

        return {
            "detected":    detected,
            "peak_sample": peak_sample,
            "peak_energy": peak_energy,
            "ste":         ste,
            "confidence":  confidence,
        }


class SignalProcessor:
    """
    High-level processor: filter + detect for all microphones.
    Returns filtered signals and per-mic detection results.
    """

    def __init__(self, fs: int = 44100):
        self.fs        = fs
        self.bp_filter = BandpassFilter(fs=fs)
        self.detector  = GunShotDetector(fs=fs)

    def process_all(self, mic_signals: list) -> dict:
        """
        Process all microphone signals.

        Parameters
        ----------
        mic_signals : list of np.ndarray

        Returns
        -------
        dict with keys:
            'filtered'    – list of filtered signals
            'detections'  – list of detection dicts (one per mic)
            'any_detected'– bool  (True if ≥ 1 mic triggered)
        """
        filtered   = []
        detections = []

        for sig in mic_signals:
            f   = self.bp_filter.apply(sig)
            det = self.detector.detect(f)
            filtered.append(f)
            detections.append(det)

        any_detected = any(d["detected"] for d in detections)

        return {
            "filtered":     filtered,
            "detections":   detections,
            "any_detected": any_detected,
        }
