"""
doa.py
------
Direction-of-Arrival (DOA) Estimation Module.
Uses GCC-PHAT cross-correlation between microphone pairs to
estimate inter-microphone time delays (TDOA) and then maps
those delays to a source angle estimate.
"""

import numpy as np
from itertools import combinations


# ─────────────────────────────────────────────
#  Constants mirrored from simulator
# ─────────────────────────────────────────────
SPEED_SOUND  = 343.0    # m/s
ARRAY_RADIUS = 0.15     # m
N_MICS       = 6


# ──────────────────────────────────────────────────────────────
#  Sector labels for human-readable output
# ──────────────────────────────────────────────────────────────
SECTOR_LABELS = {
    (0,   60):  "North-East",
    (60,  120): "East",
    (120, 180): "South-East",
    (180, 240): "South-West",
    (240, 300): "West",
    (300, 360): "North-West",
}


def angle_to_sector(angle_deg: float) -> str:
    """Return a human-readable sector name for a given angle."""
    a = angle_deg % 360
    for (lo, hi), label in SECTOR_LABELS.items():
        if lo <= a < hi:
            return label
    return "North-East"        # 360° wraps to 0°


# ──────────────────────────────────────────────────────────────
#  GCC-PHAT cross-correlator
# ──────────────────────────────────────────────────────────────

class GCCPhat:
    """
    Generalised Cross Correlation with Phase Transform (GCC-PHAT).
    More robust to noise and reverberation than plain cross-correlation.
    """

    def __init__(self, fs: int = 44100, max_delay_s: float = None):
        self.fs = fs
        # Maximum physically possible TDOA for this array
        self.max_delay_s = max_delay_s or (2 * ARRAY_RADIUS / SPEED_SOUND)
        self.max_delay_samples = int(np.ceil(self.max_delay_s * fs))

    def estimate_tdoa(
        self, sig_a: np.ndarray, sig_b: np.ndarray
    ) -> float:
        """
        Estimate the Time Difference of Arrival (TDOA) between two signals
        using GCC-PHAT.

        Returns
        -------
        tdoa : float – estimated delay in seconds
               positive  → sig_a arrives *before* sig_b
               negative  → sig_b arrives first
        """
        n   = len(sig_a) + len(sig_b) - 1
        nfft = int(2 ** np.ceil(np.log2(n)))

        Sa = np.fft.rfft(sig_a, n=nfft)
        Sb = np.fft.rfft(sig_b, n=nfft)

        cross = Sa * np.conj(Sb)

        # PHAT weighting: divide by magnitude
        denom = np.abs(cross)
        denom[denom < 1e-10] = 1e-10
        cross_phat = cross / denom

        gcc = np.fft.irfft(cross_phat, n=nfft)

        # Only search within physically meaningful delay range
        lim = self.max_delay_samples
        # GCC is circular – extract the relevant lags
        gcc_short = np.concatenate([gcc[-lim:], gcc[:lim + 1]])
        lags       = np.arange(-lim, lim + 1)

        peak_idx = int(np.argmax(gcc_short))
        tdoa_samples = lags[peak_idx]
        return float(tdoa_samples) / self.fs


# ──────────────────────────────────────────────────────────────
#  DOA Estimator
# ──────────────────────────────────────────────────────────────

class DOAEstimator:
    """
    Direction-of-Arrival estimator using TDOA measurements from
    all unique pairs of microphones in a circular array.

    Algorithm (SRP-style simplified):
        1. For each mic pair (i, j), estimate TDOA via GCC-PHAT.
        2. Build a candidate angle grid 0°..359° in 1° steps.
        3. For each candidate angle, compute expected TDOAs from
           geometry and score as the average GCC-PHAT alignment.
        4. The angle with the highest score is the DOA estimate.
    """

    def __init__(
        self,
        fs:          int   = 44100,
        n_mics:      int   = N_MICS,
        radius:      float = ARRAY_RADIUS,
        angle_step:  float = 1.0,         # degrees
    ):
        self.fs         = fs
        self.n_mics     = n_mics
        self.radius     = radius
        self.angle_step = angle_step
        self.gcc        = GCCPhat(fs=fs)

        # Precompute mic positions
        mic_angles = np.linspace(0, 2 * np.pi, n_mics, endpoint=False)
        self.mic_pos = radius * np.column_stack(
            (np.cos(mic_angles), np.sin(mic_angles))
        )

        # All unique pairs
        self.pairs = list(combinations(range(n_mics), 2))

        # Candidate angles
        self.candidates = np.arange(0, 360, angle_step)

    def _expected_tdoa(self, angle_deg: float, i: int, j: int) -> float:
        """
        Expected TDOA between mic i and mic j for a far-field source
        at the given angle (in seconds).
        """
        theta  = np.radians(angle_deg)
        src    = np.array([np.cos(theta), np.sin(theta)])
        proj_i = self.mic_pos[i] @ src
        proj_j = self.mic_pos[j] @ src
        return (proj_j - proj_i) / SPEED_SOUND

    def estimate(self, filtered_signals: list) -> dict:
        """
        Estimate the DOA from a list of 6 filtered microphone signals.

        Returns
        -------
        dict with keys:
            'estimated_angle'  – float degrees
            'sector'           – str sector label
            'tdoa_measured'    – dict {(i,j): measured_tdoa}
            'tdoa_expected'    – dict {(i,j): expected_tdoa at best angle}
            'scores'           – np.ndarray of SRP scores per candidate
            'candidates'       – np.ndarray of candidate angles
        """
        # ── Step 1: measure all pairwise TDOAs ──────────────────────
        measured = {}
        for (i, j) in self.pairs:
            tdoa = self.gcc.estimate_tdoa(filtered_signals[i], filtered_signals[j])
            measured[(i, j)] = tdoa

        # ── Step 2: score each candidate angle ──────────────────────
        scores = np.zeros(len(self.candidates))
        max_tdoa = 2 * self.radius / SPEED_SOUND   # physical upper bound

        for k, angle in enumerate(self.candidates):
            score = 0.0
            for (i, j) in self.pairs:
                expected  = self._expected_tdoa(angle, i, j)
                diff      = abs(measured[(i, j)] - expected)
                # Gaussian scoring: penalise mismatch
                score    += np.exp(-0.5 * (diff / (max_tdoa * 0.5)) ** 2)
            scores[k] = score

        # ── Step 3: pick best angle ──────────────────────────────────
        best_idx       = int(np.argmax(scores))
        estimated_angle = float(self.candidates[best_idx])

        # Expected TDOAs at the estimated angle
        tdoa_expected = {
            (i, j): self._expected_tdoa(estimated_angle, i, j)
            for (i, j) in self.pairs
        }

        return {
            "estimated_angle": estimated_angle,
            "sector":          angle_to_sector(estimated_angle),
            "tdoa_measured":   measured,
            "tdoa_expected":   tdoa_expected,
            "scores":          scores,
            "candidates":      self.candidates,
        }
