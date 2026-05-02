"""
gui.py
------
Premium Dashboard GUI — Gunshot Direction-of-Arrival Detection System
Built with CustomTkinter + Matplotlib for a professional military-grade
real-time analysis dashboard.
"""

import tkinter as tk
import customtkinter as ctk
import threading
import math
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from simulator import GunShotSimulator
from processor import SignalProcessor
from doa       import DOAEstimator

# ── CustomTkinter global theme ─────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

# ── Colour palette — deep navy / electric teal / threat amber ──────
C = {
    "bg_root":    "#080c14",
    "bg_panel":   "#0d1220",
    "bg_card":    "#111827",
    "bg_card2":   "#0f1624",
    "border":     "#1e2d45",
    "border_hi":  "#1e4976",
    "teal":       "#00e5ff",
    "teal_dim":   "#0097a7",
    "teal_glow":  "#00bcd4",
    "amber":      "#ffab00",
    "red":        "#ff1744",
    "red_dim":    "#b71c1c",
    "green":      "#00e676",
    "fg_bright":  "#e8f4f8",
    "fg_mid":     "#8faec4",
    "fg_dim":     "#3d5a70",
}
MIC_COLORS = ["#00e5ff","#7986cb","#4db6ac","#ff8a65","#ce93d8","#a5d6a7"]


# ══════════════════════════════════════════════════════════════════════
#   Small reusable widgets
# ══════════════════════════════════════════════════════════════════════

class StatCard(ctk.CTkFrame):
    """Metric tile: label + big value + sub-text."""
    def __init__(self, master, label, value="—", sub="", accent="#00e5ff", **kw):
        super().__init__(master, fg_color=C["bg_card"], border_width=1,
                         border_color=C["border"], corner_radius=8, **kw)
        self._accent = accent
        ctk.CTkLabel(self, text=label, font=("Consolas", 9),
                     text_color=C["fg_dim"]).pack(pady=(10,0), padx=12, anchor="w")
        self._val_lbl = ctk.CTkLabel(self, text=value,
                                     font=("Consolas", 24, "bold"),
                                     text_color=accent)
        self._val_lbl.pack(pady=0, padx=12, anchor="w")
        self._sub_lbl = ctk.CTkLabel(self, text=sub,
                                     font=("Consolas", 9),
                                     text_color=C["fg_mid"])
        self._sub_lbl.pack(pady=(0,8), padx=12, anchor="w")

    def update(self, value, sub="", accent=None):
        self._val_lbl.configure(text=value,
                                text_color=accent if accent else self._accent)
        self._sub_lbl.configure(text=sub)


class SectionHeader(ctk.CTkLabel):
    def __init__(self, master, text, **kw):
        super().__init__(master, text=f"  {text}",
                         font=("Consolas", 9, "bold"),
                         text_color=C["teal_dim"],
                         fg_color=C["border"],
                         corner_radius=0, height=22, anchor="w", **kw)


class PulsingLED(tk.Canvas):
    """Pulsing circular LED indicator."""
    def __init__(self, master, color=C["green"], size=14, **kw):
        super().__init__(master, width=size, height=size,
                         bg=C["bg_card"], highlightthickness=0, **kw)
        self.color = color
        self.size  = size
        self._phase = 0.0
        self._oval  = self.create_oval(2, 2, size-2, size-2,
                                       fill=color, outline="")
        self._animate()

    def _animate(self):
        self._phase = (self._phase + 0.10) % (2 * math.pi)
        alpha = int(160 + 95 * math.sin(self._phase))
        try:
            r = int(self.color[1:3], 16)
            g = int(self.color[3:5], 16)
            b = int(self.color[5:7], 16)
            r2 = min(255, int(r * alpha / 255))
            g2 = min(255, int(g * alpha / 255))
            b2 = min(255, int(b * alpha / 255))
            self.itemconfig(self._oval, fill=f"#{r2:02x}{g2:02x}{b2:02x}")
        except Exception:
            pass
        self.after(55, self._animate)

    def set_color(self, color):
        self.color = color


# ══════════════════════════════════════════════════════════════════════
#   Main Application
# ══════════════════════════════════════════════════════════════════════

class GunShotDOAApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("ACOUSTIC DOA  ·  Gunshot Detection & Localisation System")
        self.geometry("1600x920")
        self.minsize(1280, 760)
        self.configure(fg_color=C["bg_root"])

        self.sim       = GunShotSimulator()
        self.processor = SignalProcessor()
        self.estimator = DOAEstimator()
        self._running  = False

        self._build_header()
        self._build_body()
        self._build_footer()

        self.after(300, self._threaded_run)

    # ─────────────────────────────────────────────────────────────────
    #  HEADER
    # ─────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = ctk.CTkFrame(self, fg_color=C["bg_panel"],
                           corner_radius=0, height=52)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        left = ctk.CTkFrame(hdr, fg_color="transparent")
        left.pack(side="left", padx=16, fill="y")
        ctk.CTkLabel(left, text="◈  ACOUSTIC DOA",
                     font=("Consolas", 16, "bold"),
                     text_color=C["teal"]).pack(side="left", pady=14)
        ctk.CTkLabel(left,
                     text="  //  6-Mic Circular Array  ·  Gunshot Detection & Direction-of-Arrival",
                     font=("Consolas", 9), text_color=C["fg_dim"]).pack(
            side="left", pady=18)

        right = ctk.CTkFrame(hdr, fg_color="transparent")
        right.pack(side="right", padx=16, fill="y")

        self._status_led = PulsingLED(right, color=C["green"], size=14)
        self._status_led.configure(bg=C["bg_panel"])
        self._status_led.pack(side="right", pady=19, padx=(4, 0))

        self._status_lbl = ctk.CTkLabel(right, text="READY",
                                         font=("Consolas", 10, "bold"),
                                         text_color=C["green"])
        self._status_lbl.pack(side="right", pady=16)
        ctk.CTkLabel(right, text="STATUS  ", font=("Consolas", 9),
                     text_color=C["fg_dim"]).pack(side="right", pady=16)

        ctk.CTkFrame(self, fg_color=C["teal_dim"],
                     corner_radius=0, height=1).pack(fill="x")

    # ─────────────────────────────────────────────────────────────────
    #  BODY
    # ─────────────────────────────────────────────────────────────────
    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)
        self._build_sidebar(body)
        ctk.CTkFrame(body, fg_color=C["border"],
                     corner_radius=0, width=1).pack(side="left", fill="y")
        self._build_plot_area(body)

    # ── SIDEBAR ──────────────────────────────────────────────────────
    def _build_sidebar(self, parent):
        sb = ctk.CTkScrollableFrame(parent, fg_color=C["bg_panel"],
                                    corner_radius=0, width=270,
                                    scrollbar_button_color=C["border"],
                                    scrollbar_button_hover_color=C["border_hi"])
        sb.pack(side="left", fill="y")

        # ── Controls ─────────────────────────────────────────────────
        SectionHeader(sb, "SIMULATION CONTROLS").pack(fill="x", pady=(14,8))

        # Angle display + slider
        ctk.CTkLabel(sb, text="SOURCE ANGLE", font=("Consolas", 9),
                     text_color=C["fg_dim"]).pack(anchor="w", padx=16)

        angle_top = ctk.CTkFrame(sb, fg_color="transparent")
        angle_top.pack(fill="x", padx=16, pady=(2,0))
        self.angle_var = ctk.IntVar(value=45)
        self._angle_disp = ctk.CTkLabel(angle_top, text="045°",
                                         font=("Consolas", 32, "bold"),
                                         text_color=C["teal"], width=90)
        self._angle_disp.pack(side="left")

        btn_col = ctk.CTkFrame(angle_top, fg_color="transparent")
        btn_col.pack(side="left", pady=4)
        ctk.CTkButton(btn_col, text="+10°", width=54, height=22,
                      fg_color=C["border_hi"], hover_color=C["teal_dim"],
                      font=("Consolas", 9, "bold"), corner_radius=4,
                      text_color=C["teal"],
                      command=lambda: self._nudge(+10)).pack()
        ctk.CTkButton(btn_col, text="-10°", width=54, height=22,
                      fg_color=C["border"], hover_color=C["teal_dim"],
                      font=("Consolas", 9, "bold"), corner_radius=4,
                      text_color=C["fg_mid"],
                      command=lambda: self._nudge(-10)).pack(pady=(3,0))

        self.angle_slider = ctk.CTkSlider(
            sb, from_=0, to=359, variable=self.angle_var,
            number_of_steps=359,
            button_color=C["teal"], button_hover_color=C["teal_glow"],
            progress_color=C["teal_dim"], fg_color=C["border"],
            command=self._on_angle)
        self.angle_slider.pack(fill="x", padx=16, pady=(4,12))

        # Preset angle buttons
        ctk.CTkLabel(sb, text="QUICK PRESETS", font=("Consolas", 9),
                     text_color=C["fg_dim"]).pack(anchor="w", padx=16)
        preset_grid = ctk.CTkFrame(sb, fg_color="transparent")
        preset_grid.pack(fill="x", padx=16, pady=(4,10))
        presets = [0, 45, 90, 135, 180, 225, 270, 315]
        for idx, deg in enumerate(presets):
            btn = ctk.CTkButton(preset_grid, text=f"{deg}°", width=48, height=26,
                                fg_color=C["bg_card"], hover_color=C["border_hi"],
                                font=("Consolas", 9), corner_radius=4,
                                text_color=C["fg_mid"],
                                border_width=1, border_color=C["border"],
                                command=lambda d=deg: self._set_angle(d))
            btn.grid(row=idx//4, column=idx%4, padx=2, pady=2)

        # SNR
        ctk.CTkLabel(sb, text="SIGNAL-TO-NOISE RATIO",
                     font=("Consolas", 9), text_color=C["fg_dim"]).pack(
            anchor="w", padx=16)
        snr_row = ctk.CTkFrame(sb, fg_color="transparent")
        snr_row.pack(fill="x", padx=16, pady=(2,0))
        self.snr_var = ctk.IntVar(value=25)
        self._snr_disp = ctk.CTkLabel(snr_row, text="25 dB",
                                       font=("Consolas", 20, "bold"),
                                       text_color=C["amber"])
        self._snr_disp.pack(side="left")
        self.snr_slider = ctk.CTkSlider(
            sb, from_=5, to=40, variable=self.snr_var, number_of_steps=35,
            button_color=C["amber"], button_hover_color="#ffc107",
            progress_color="#7a5000", fg_color=C["border"],
            command=self._on_snr)
        self.snr_slider.pack(fill="x", padx=16, pady=(4,12))

        # Options
        self.noise_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(sb, text="Add Ambient Noise",
                        variable=self.noise_var, font=("Consolas", 10),
                        text_color=C["fg_mid"], checkbox_width=16,
                        checkbox_height=16, border_color=C["border_hi"],
                        checkmark_color=C["teal"],
                        fg_color=C["teal_dim"]).pack(
            anchor="w", padx=16, pady=(0,6))

        # RUN button
        self.run_btn = ctk.CTkButton(
            sb, text="▶   RUN SIMULATION",
            font=("Consolas", 13, "bold"), height=46,
            fg_color=C["teal_dim"], hover_color=C["teal"],
            text_color=C["bg_root"], corner_radius=6,
            command=self._threaded_run)
        self.run_btn.pack(fill="x", padx=16, pady=(4,14))

        # ── Results ──────────────────────────────────────────────────
        SectionHeader(sb, "DETECTION RESULTS").pack(fill="x", pady=(4,8))

        self.card_est  = StatCard(sb, "ESTIMATED DIRECTION",
                                  accent=C["teal"])
        self.card_est.pack(fill="x", padx=10, pady=3)

        self.card_true = StatCard(sb, "TRUE DIRECTION",
                                  accent=C["fg_mid"])
        self.card_true.pack(fill="x", padx=10, pady=3)

        self.card_err  = StatCard(sb, "ANGULAR ERROR",
                                  accent=C["amber"])
        self.card_err.pack(fill="x", padx=10, pady=3)

        # Alert
        SectionHeader(sb, "ALERT STATUS").pack(fill="x", pady=(10,6))
        alert = ctk.CTkFrame(sb, fg_color=C["bg_card"], border_width=1,
                             border_color=C["border"], corner_radius=8)
        alert.pack(fill="x", padx=10, pady=(0,8))

        self._alert_led = PulsingLED(alert, color=C["fg_dim"], size=16)
        self._alert_led.configure(bg=C["bg_card"])
        self._alert_led.pack(side="left", padx=(12,6), pady=14)

        xt = ctk.CTkFrame(alert, fg_color="transparent")
        xt.pack(side="left", fill="y", pady=8)
        self._alert_title = ctk.CTkLabel(xt, text="NO SIGNAL",
                                          font=("Consolas", 12, "bold"),
                                          text_color=C["fg_dim"])
        self._alert_title.pack(anchor="w")
        self._alert_sub = ctk.CTkLabel(xt, text="Monitoring…",
                                        font=("Consolas", 8),
                                        text_color=C["fg_dim"])
        self._alert_sub.pack(anchor="w")

        # Array specs
        SectionHeader(sb, "ARRAY SPECIFICATIONS").pack(fill="x", pady=(8,6))
        spec_frame = ctk.CTkFrame(sb, fg_color=C["bg_card"], border_width=1,
                                  border_color=C["border"], corner_radius=8)
        spec_frame.pack(fill="x", padx=10, pady=(0,12))
        specs = [
            ("Microphones",  "6 × circular"),
            ("Array Radius", "15 cm"),
            ("Sample Rate",  "44 100 Hz"),
            ("DOA Method",   "GCC-PHAT / SRP"),
            ("Filter Band",  "2 – 8 kHz"),
            ("Angle Res.",   "1° steps"),
            ("Speed Sound",  "343 m/s"),
        ]
        for k, v in specs:
            row = ctk.CTkFrame(spec_frame, fg_color="transparent")
            row.pack(fill="x", padx=12, pady=2)
            ctk.CTkLabel(row, text=k, font=("Consolas", 9),
                         text_color=C["fg_dim"],
                         width=95, anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=v, font=("Consolas", 9, "bold"),
                         text_color=C["teal_glow"],
                         anchor="w").pack(side="left")

    # ── PLOT AREA ─────────────────────────────────────────────────────
    def _build_plot_area(self, parent):
        area = ctk.CTkFrame(parent, fg_color=C["bg_root"], corner_radius=0)
        area.pack(side="left", fill="both", expand=True)

        self.fig = Figure(facecolor=C["bg_root"])
        self.canvas = FigureCanvasTkAgg(self.fig, master=area)
        self.canvas.get_tk_widget().configure(bg=C["bg_root"])
        self.canvas.get_tk_widget().pack(fill="both", expand=True,
                                         padx=5, pady=5)

    # ─────────────────────────────────────────────────────────────────
    #  FOOTER
    # ─────────────────────────────────────────────────────────────────
    def _build_footer(self):
        ctk.CTkFrame(self, fg_color=C["border"],
                     corner_radius=0, height=1).pack(fill="x", side="bottom")
        foot = ctk.CTkFrame(self, fg_color=C["bg_panel"],
                            corner_radius=0, height=26)
        foot.pack(fill="x", side="bottom")
        foot.pack_propagate(False)
        self._footer_var = ctk.StringVar(value="System ready.")
        ctk.CTkLabel(foot, textvariable=self._footer_var,
                     font=("Consolas", 8), text_color=C["fg_dim"],
                     anchor="w").pack(side="left", padx=12, fill="y")
        ctk.CTkLabel(foot,
                     text="Shri Vaishnav Institute  ·  EG-Mic-Array  ·  Minor Project 2026",
                     font=("Consolas", 8), text_color=C["fg_dim"],
                     anchor="e").pack(side="right", padx=12, fill="y")

    # ─────────────────────────────────────────────────────────────────
    #  EVENT HANDLERS
    # ─────────────────────────────────────────────────────────────────
    def _on_angle(self, v):
        self._angle_disp.configure(text=f"{int(float(v)):03d}°")

    def _on_snr(self, v):
        self._snr_disp.configure(text=f"{int(float(v))} dB")

    def _nudge(self, delta):
        new = int((self.angle_var.get() + delta) % 360)
        self.angle_var.set(new)
        self._angle_disp.configure(text=f"{new:03d}°")

    def _set_angle(self, deg):
        self.angle_var.set(deg)
        self._angle_disp.configure(text=f"{deg:03d}°")

    def _set_status(self, text, color):
        self._status_lbl.configure(text=text, text_color=color)
        self._status_led.set_color(color)

    def _threaded_run(self):
        if self._running:
            return
        self._running = True
        self.run_btn.configure(state="disabled", text="⏳  PROCESSING…")
        self._set_status("RUNNING", C["amber"])
        threading.Thread(target=self._pipeline, daemon=True).start()

    # ─────────────────────────────────────────────────────────────────
    #  PIPELINE
    # ─────────────────────────────────────────────────────────────────
    def _pipeline(self):
        try:
            angle = self.angle_var.get()
            snr   = self.snr_var.get()

            self._footer_var.set(f"  Simulating {angle}° source at {snr} dB SNR…")
            sim_data  = self.sim.simulate(angle, snr_db=snr)

            self._footer_var.set("  Applying bandpass filter to all channels…")
            proc_data = self.processor.process_all(sim_data["mic_signals"])

            self._footer_var.set("  Running GCC-PHAT DOA estimation…")
            doa_data  = self.estimator.estimate(proc_data["filtered"])

            est    = doa_data["estimated_angle"]
            sector = doa_data["sector"]
            err    = abs(angle - est)
            err    = min(err, 360 - err)

            # Update sidebar cards
            self.card_est.update(f"{est:.0f}°", sub=sector, accent=C["teal"])
            self.card_true.update(f"{angle}°", sub="ground truth input")
            err_c = C["green"] if err <= 10 else (C["amber"] if err <= 25 else C["red"])
            self.card_err.update(f"{err:.1f}°",
                                  sub="angular deviation", accent=err_c)

            detected = proc_data["any_detected"]
            if detected:
                self._alert_title.configure(text="⚠  GUNSHOT DETECTED",
                                             text_color=C["red"])
                self._alert_sub.configure(
                    text=f"Est. direction: {est:.0f}° — {sector}",
                    text_color=C["amber"])
                self._alert_led.set_color(C["red"])
                self._set_status("THREAT DETECTED", C["red"])
            else:
                self._alert_title.configure(text="✓  NO THREAT",
                                             text_color=C["green"])
                self._alert_sub.configure(text="All clear — monitoring",
                                           text_color=C["fg_mid"])
                self._alert_led.set_color(C["green"])
                self._set_status("CLEAR", C["green"])

            self._footer_var.set(
                f"  ✓  Completed  ·  True: {angle}°  ·  Estimated: {est:.0f}°"
                f"  ·  Error: {err:.1f}°  ·  SNR: {snr} dB  ·  Sector: {sector}")

            print(f"[DOA]  Detected Direction: {est:.0f}°  ({sector})  |"
                  f"  Error: {err:.1f}°")

            self.after(0, lambda: self._draw(sim_data, proc_data, doa_data))

        except Exception as ex:
            import traceback
            traceback.print_exc()
            self._footer_var.set(f"  Error: {ex}")
            self._set_status("ERROR", C["red"])
        finally:
            self._running = False
            self.after(0, lambda: self.run_btn.configure(
                state="normal", text="▶   RUN SIMULATION"))

    # ─────────────────────────────────────────────────────────────────
    #  DRAWING
    # ─────────────────────────────────────────────────────────────────
    def _draw(self, sim_data, proc_data, doa_data):
        self.fig.clear()

        # Layout:
        #   Row 0-1, Col 0-2 → 6 waveform panels (2 rows × 3 cols)
        #   Row 0-1, Col 3   → polar compass (tall, 2 rows)
        #   Row 2,   Col 0-2 → SRP spectrum (wide)
        #   Row 2,   Col 3   → TDOA bar chart
        gs = gridspec.GridSpec(
            3, 4,
            figure=self.fig,
            hspace=0.60, wspace=0.40,
            left=0.05, right=0.97,
            top=0.93, bottom=0.07,
        )

        t_ms = sim_data["t"] * 1000
        mics = sim_data["mic_signals"]
        filt = proc_data["filtered"]
        dets = proc_data["detections"]

        # ── 6 Waveform panels ────────────────────────────────────────
        for i in range(6):
            r = i // 3
            c = i % 3
            ax = self.fig.add_subplot(gs[r, c])
            self._style_ax(ax)
            col = MIC_COLORS[i]

            ax.plot(t_ms, mics[i], color=col, lw=0.55, alpha=0.22)
            ax.plot(t_ms, filt[i], color=col, lw=1.1,  alpha=0.95)
            ax.fill_between(t_ms, filt[i], alpha=0.08, color=col)

            det = dets[i]
            if det["detected"] and det["peak_sample"] < len(t_ms):
                pk = t_ms[det["peak_sample"]]
                ax.axvline(pk, color=C["red"], lw=1.1, ls="--", alpha=0.9)
                ylim = ax.get_ylim()
                ax.text(pk + 0.2, ylim[1] * 0.72,
                        f"▲{det['confidence']:.2f}",
                        color=C["red"], fontsize=5.5, family="Consolas")

            ax.text(0.02, 0.88, f"MIC {i+1}",
                    transform=ax.transAxes,
                    color=col, fontsize=7, fontweight="bold",
                    family="Consolas",
                    bbox=dict(boxstyle="round,pad=0.2",
                              facecolor=C["bg_card"], edgecolor=col,
                              linewidth=0.8, alpha=0.92))
            ax.set_xlabel("Time (ms)", color=C["fg_dim"],
                          fontsize=5.5, labelpad=1)

        # ── Polar compass ─────────────────────────────────────────────
        ax_pol = self.fig.add_subplot(gs[0:2, 3], projection="polar")
        self._draw_polar(ax_pol, sim_data, doa_data)

        # ── SRP Spectrum ──────────────────────────────────────────────
        ax_srp = self.fig.add_subplot(gs[2, 0:3])
        self._draw_srp(ax_srp, sim_data, doa_data)

        # ── TDOA bar chart ────────────────────────────────────────────
        ax_td = self.fig.add_subplot(gs[2, 3])
        self._draw_tdoa(ax_td, doa_data)

        # Supertitle
        self.fig.suptitle(
            "MICROPHONE ARRAY  ·  GUNSHOT DIRECTION-OF-ARRIVAL ANALYSIS",
            color=C["fg_bright"], fontsize=10, fontweight="bold",
            fontfamily="Consolas", y=0.972)

        self.canvas.draw_idle()

    # ─────────────────────────────────────────────────────────────────
    #  AXES HELPERS
    # ─────────────────────────────────────────────────────────────────
    def _style_ax(self, ax):
        ax.set_facecolor(C["bg_card"])
        ax.grid(color=C["border"], linewidth=0.35, alpha=0.7)
        ax.tick_params(colors=C["fg_dim"], labelsize=5.5, length=2)
        for s in ax.spines.values():
            s.set_edgecolor(C["border"])
            s.set_linewidth(0.6)

    def _draw_polar(self, ax, sim_data, doa_data):
        ax.set_facecolor(C["bg_card2"])
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        # Mic sector shading
        for k in range(6):
            c_deg = k * 60
            theta = np.linspace(np.radians(c_deg - 30),
                                np.radians(c_deg + 30), 30)
            ax.fill_between(theta, 0.80, 0.96,
                            color=MIC_COLORS[k], alpha=0.12)

        # Mic dots
        mic_rad = np.linspace(0, 2*np.pi, 6, endpoint=False)
        for k, ma in enumerate(mic_rad):
            ax.plot(ma, 0.88, "o", color=MIC_COLORS[k],
                    ms=7, zorder=6, mew=1.0, mec=C["bg_card"])
            ax.text(ma, 1.08, f"M{k+1}",
                    ha="center", va="center",
                    fontsize=6, color=MIC_COLORS[k],
                    fontfamily="Consolas", fontweight="bold")

        true_r = np.radians(sim_data["true_angle"])
        est_r  = np.radians(doa_data["estimated_angle"])

        # True arrow (green)
        ax.annotate("", xy=(true_r, 0.70), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=C["green"],
                            lw=2.5, mutation_scale=14))
        # Estimated arrow (red dashed)
        ax.annotate("", xy=(est_r, 0.60), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=C["red"],
                            lw=2.2, mutation_scale=12,
                            linestyle="dashed"))

        ax.plot(0, 0, "o", color=C["teal"], ms=6, zorder=10)
        ax.set_ylim(0, 1.22)
        ax.set_rgrids([0.33, 0.66, 1.0], labels=[], angle=45)
        ax.tick_params(colors=C["fg_dim"], labelsize=5)
        ax.grid(color=C["border"], alpha=0.30, lw=0.5)
        for s in ax.spines.values():
            s.set_edgecolor(C["border_hi"]); s.set_linewidth(0.8)

        ax.set_title("DOA COMPASS", color=C["teal"],
                     fontsize=8, fontweight="bold",
                     fontfamily="Consolas", pad=14)

        handles = [
            mpatches.Patch(color=C["green"],
                           label=f"TRUE   {sim_data['true_angle']}°"),
            mpatches.Patch(color=C["red"],
                           label=f"EST    {doa_data['estimated_angle']:.0f}°"),
        ]
        ax.legend(handles=handles, loc="lower center",
                  bbox_to_anchor=(0.5, -0.20), ncol=2,
                  fontsize=6.5, facecolor=C["bg_card"],
                  labelcolor=C["fg_bright"],
                  edgecolor=C["border"], framealpha=0.95)

    def _draw_srp(self, ax, sim_data, doa_data):
        self._style_ax(ax)
        cands  = doa_data["candidates"]
        scores = doa_data["scores"]
        ns     = scores / (scores.max() + 1e-12)

        ax.fill_between(cands, ns, alpha=0.14, color=C["teal"])
        ax.fill_between(cands, ns, where=ns > 0.80,
                        alpha=0.28, color=C["teal"])
        ax.plot(cands, ns, color=C["teal"], lw=1.4, zorder=4)

        est_a  = doa_data["estimated_angle"]
        true_a = sim_data["true_angle"]

        ax.axvspan(true_a - 6, true_a + 6,
                   color=C["green"], alpha=0.10, zorder=2)
        ax.axvline(true_a, color=C["green"], lw=1.8, ls=":",
                   zorder=5, label=f"True   {true_a}°")
        ax.axvline(est_a,  color=C["red"],   lw=1.8, ls="--",
                   zorder=5, label=f"Est    {est_a:.0f}°")

        pk_i = int(np.argmax(ns))
        ax.annotate(
            f"  {cands[pk_i]:.0f}°",
            xy=(cands[pk_i], ns[pk_i]),
            xytext=(cands[pk_i] + 15, ns[pk_i] - 0.07),
            fontsize=6.5, color=C["teal"], fontfamily="Consolas",
            arrowprops=dict(arrowstyle="->", color=C["teal_dim"], lw=0.8))

        for deg, lbl in [(0,"N"),(90,"E"),(180,"S"),(270,"W")]:
            ax.axvline(deg, color=C["fg_dim"], lw=0.4,
                       ls=":", alpha=0.45)
            ax.text(deg, 1.04, lbl, ha="center", fontsize=6,
                    color=C["fg_dim"], fontfamily="Consolas")

        ax.set_xlim(0, 359); ax.set_ylim(0, 1.14)
        ax.set_title("SRP-PHAT SPATIAL SPECTRUM  (0° – 359°)",
                     color=C["teal"], fontsize=8, fontweight="bold",
                     fontfamily="Consolas", pad=4)
        ax.set_xlabel("Candidate Angle (°)", color=C["fg_dim"],
                      fontsize=7, labelpad=2)
        ax.set_ylabel("Normalised Score", color=C["fg_dim"],
                      fontsize=7, labelpad=2)
        ax.legend(fontsize=7, facecolor=C["bg_card"],
                  labelcolor=C["fg_bright"], edgecolor=C["border"],
                  framealpha=0.95, loc="upper left")

    def _draw_tdoa(self, ax, doa_data):
        self._style_ax(ax)
        measured = doa_data["tdoa_measured"]
        expected = doa_data["tdoa_expected"]

        labels = [f"{i+1}-{j+1}" for (i, j) in measured]
        meas_v = [v * 1e6 for v in measured.values()]
        exp_v  = [v * 1e6 for v in expected.values()]

        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, meas_v, w, color=C["teal"],
               alpha=0.82, label="Measured", zorder=3)
        ax.bar(x + w/2, exp_v,  w, color=C["amber"],
               alpha=0.75, label="Expected", zorder=3)

        ax.axhline(0, color=C["border"], lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.5,
                           color=C["fg_mid"], fontfamily="Consolas",
                           rotation=45)
        ax.yaxis.grid(True, color=C["border"], lw=0.35, alpha=0.6)
        ax.set_title("TDOA  (µs)  per Pair",
                     color=C["teal"], fontsize=8, fontweight="bold",
                     fontfamily="Consolas", pad=4)
        ax.set_xlabel("Mic Pair", color=C["fg_dim"],
                      fontsize=6, labelpad=2)
        ax.set_ylabel("µs", color=C["fg_dim"],
                      fontsize=6, labelpad=2)
        ax.legend(fontsize=6, facecolor=C["bg_card"],
                  labelcolor=C["fg_bright"], edgecolor=C["border"],
                  framealpha=0.90)


# ══════════════════════════════════════════════════════════════════════
#   Entry point
# ══════════════════════════════════════════════════════════════════════

def launch():
    app = GunShotDOAApp()
    app.mainloop()


if __name__ == "__main__":
    launch()
