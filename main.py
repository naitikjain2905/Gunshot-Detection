"""
main.py
-------
Entry point for the Gunshot DOA Detection System.

Usage
-----
    python main.py            # launch GUI
    python main.py --cli      # run CLI batch tests (no GUI)
    python main.py --angle 90 # launch GUI with preset angle
"""

import argparse
import sys
import numpy as np

from simulator import GunShotSimulator
from processor import SignalProcessor
from doa       import DOAEstimator


# ─────────────────────────────────────────────
#  CLI batch tester
# ─────────────────────────────────────────────

def run_cli_tests():
    """Run multiple test cases and print results to stdout."""
    sim       = GunShotSimulator()
    processor = SignalProcessor()
    estimator = DOAEstimator()

    test_angles = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 45, 135, 225, 315]
    snr_levels  = [30, 20]        # dB

    header = f"{'True Angle':>12} {'SNR (dB)':>10} {'Est Angle':>12} {'Error':>8} {'Sector':<15} {'Detected'}"
    print("\n" + "=" * 75)
    print("  GUNSHOT DOA DETECTION — BATCH TEST RESULTS")
    print("=" * 75)
    print(header)
    print("-" * 75)

    errors = []
    for snr in snr_levels:
        for angle in test_angles:
            sim_data  = sim.simulate(angle, snr_db=snr)
            proc_data = processor.process_all(sim_data["mic_signals"])
            doa_data  = estimator.estimate(proc_data["filtered"])

            est    = doa_data["estimated_angle"]
            sector = doa_data["sector"]
            det    = "YES ⚠" if proc_data["any_detected"] else "no"
            err    = abs(angle - est)
            # Handle wrap-around (e.g., true=350°, est=5°)
            err    = min(err, 360 - err)
            errors.append(err)

            row = (f"{angle:>12}°  {snr:>8} dB  {est:>10.0f}°  "
                   f"{err:>6.1f}°  {sector:<15}  {det}")
            print(row)
        print("-" * 75)

    print(f"\n  Mean absolute error : {np.mean(errors):.2f}°")
    print(f"  Median abs error    : {np.median(errors):.2f}°")
    print(f"  Max error           : {np.max(errors):.2f}°")
    print("=" * 75 + "\n")


# ─────────────────────────────────────────────
#  Single-run helper (used by unit tests)
# ─────────────────────────────────────────────

def run_single(angle_deg: float, snr_db: float = 25.0, verbose: bool = True) -> dict:
    """
    Run the full pipeline for one angle and return results dict.
    
    Parameters
    ----------
    angle_deg : float  – true source direction (0°–360°)
    snr_db    : float  – signal-to-noise ratio in dB
    verbose   : bool   – print result to stdout

    Returns
    -------
    dict containing sim_data, proc_data, doa_data
    """
    sim       = GunShotSimulator()
    processor = SignalProcessor()
    estimator = DOAEstimator()

    sim_data  = sim.simulate(angle_deg, snr_db=snr_db)
    proc_data = processor.process_all(sim_data["mic_signals"])
    doa_data  = estimator.estimate(proc_data["filtered"])

    if verbose:
        est    = doa_data["estimated_angle"]
        sector = doa_data["sector"]
        det    = proc_data["any_detected"]
        err    = min(abs(angle_deg - est), 360 - abs(angle_deg - est))
        print(f"\n[RESULT]  Detected Direction: {est:.0f}°  ({sector})")
        print(f"          True Direction   : {angle_deg:.0f}°")
        print(f"          Angular Error    : {err:.1f}°")
        print(f"          Gunshot Detected : {'YES' if det else 'NO'}\n")

    return {"sim": sim_data, "proc": proc_data, "doa": doa_data}


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Gunshot Direction-of-Arrival Detection System"
    )
    parser.add_argument(
        "--cli", action="store_true",
        help="Run batch CLI tests instead of launching GUI"
    )
    parser.add_argument(
        "--angle", type=float, default=None,
        help="Preset source angle for the GUI (0–360)"
    )
    parser.add_argument(
        "--snr", type=float, default=25.0,
        help="Signal-to-noise ratio in dB (default 25)"
    )
    args = parser.parse_args()

    if args.cli:
        run_cli_tests()
        return

    if args.angle is not None:
        # Quick single-run before opening GUI
        run_single(args.angle, snr_db=args.snr)

    # Launch GUI
    try:
        from gui import launch
        if args.angle is not None:
            # Pre-set angle inside the GUI
            import tkinter as tk
            from gui import GunShotDOAApp
            root = tk.Tk()
            app  = GunShotDOAApp(root)
            app.angle_var.set(int(args.angle))
            app._on_slider()
            root.mainloop()
        else:
            launch()
    except Exception as exc:
        print(f"[ERROR] Could not launch GUI: {exc}")
        print("Falling back to CLI test…\n")
        run_cli_tests()


if __name__ == "__main__":
    main()
