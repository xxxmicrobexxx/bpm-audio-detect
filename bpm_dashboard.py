"""
BPM & Tempo Dashboard from VJPanda.au

Tap tempo, audio beat detection, visual feedback, OSC output

Dependencies: pip install python-osc sounddevice numpy

No changed settings are saved, this will always revert to defaults unless you change them in this code

Let's talk about  vibe coding with AI, because some will sneer.   I don't particularly like AI paintings and the like (is it even "painting"?), though some of the installations and wild videos are quite impressive.  AI music? LOL.

I don't even like vibe coded visualiser apps generally as most them don't do anything new...so why bother. (Check out Ghost Arcade for one that actually does something new and interesting)

But I don't know how to write Python code and I am too old to bother learning a new coding language.  

If you think we shouldn't use the latest tech to do a job, I hope you are not really using Resolume and have gone back to 100% analogue.   Oh, and the EDM you might be listening to? The E could be a problem for you.

It isn't perfect, there is some weird calibration error that is compensated for.  But that doesn't matter, it is close enough for me.  Perhaps it is useful for you.

"""

import tkinter as tk
from tkinter import ttk, font as tkfont
import threading
import time
import colorsys
import numpy as np
import sounddevice as sd
from pythonosc import udp_client
from collections import deque
import queue

VERSION = "1.0.0"

# ── Colours ──────────────────────────────────────────────────────────────────
BG        = "#0d0d0f"
PANEL     = "#16161a"
BORDER    = "#2a2a32"
ACCENT    = "#00e5ff"       # cyan beat pulse
ACCENT2   = "#ff3cac"       # magenta tap
MUTED     = "#a1a1a1"  
TEXT      = "#e8e8f0"
TEXT_DIM  = "#6666888"
SUCCESS   = "#00ff88"
WARNING   = "#ffaa00"

# ── Constants ─────────────────────────────────────────────────────────────────
TAP_WINDOW      = 8          # keep last N tap intervals
TAP_TIMEOUT     = 3.0        # seconds before tap resets
AUDIO_CHUNK     = 1024
AUDIO_SR        = 44100
ONSET_HISTORY   = 60         # frames for onset averaging (increased for stability)
BPM_SMOOTH      = 0.06       # EMA weight — gentle chase
BPM_LOCK_THRESH = 1.5        # BPM must differ by this much to update when uncertain
BPM_CONF_CHASE  = 0.60       # confidence needed to chase aggressively
BPM_CONF_LOCK   = 0.30       # below this, stay locked on current BPM

# Spectral bands (Hz)
KICK_LO_HZ      = 40         # kick drum fundamental focus
KICK_HI_HZ      = 200        # top of kick fundamental range
BROAD_LO_HZ     = 200        # broadband starts above kick
BROAD_HI_HZ     = 5000       # includes snare, hi-hat region

# Kick weighting: kick onsets count more toward BPM than snare/broadband onsets
KICK_WEIGHT     = 2.0        # multiplier for kick-band onset votes
BROAD_WEIGHT    = 1.0        # multiplier for broadband onset votes

# IOI history for tempo voting
IOI_HISTORY     = 24         # onset intervals to keep (increased for robustness)
MIN_BPM         = 60.0
MAX_BPM         = 200.0

# Sensitivity default (1.0 = normal; lower = more sensitive to quiet beats)
SENSITIVITY_DEFAULT = 1.0


class BPMDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("BPM detector")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(640, 780)

        # ── State ──────────────────────────────────────────────────────────
        self.bpm           = tk.DoubleVar(value=120.0)
        self.osc_host      = tk.StringVar(value="127.0.0.1")
        self.osc_port      = tk.IntVar(value=7000)
        self.osc_address   = tk.StringVar(value="/composition/tempocontroller/tempo")
        self.osc_enabled   = tk.BooleanVar(value=False)
        self.audio_enabled = tk.BooleanVar(value=True)
        self.audio_device  = tk.StringVar(value="")
        self.subdivision   = tk.StringVar(value="1/4")
        self.sensitivity   = tk.DoubleVar(value=SENSITIVITY_DEFAULT)

        self._tap_times:list      = []
        self._last_tap:float      = 0.0
        self._beat_phase:float    = 0.0
        self._last_beat:float     = time.time()
        self._osc_client          = None
        self._osc_status          = ""
        self._audio_stream        = None
        self._audio_bpm_raw:float = 120.0
        self._onset_buf           = deque(maxlen=ONSET_HISTORY)
        self._flux_kick_history:deque  = deque(maxlen=ONSET_HISTORY)
        self._flux_broad_history:deque = deque(maxlen=ONSET_HISTORY)

        # Separate IOI queues for kick vs broadband — kick is more reliable
        self._kick_ioi:deque      = deque(maxlen=IOI_HISTORY)
        self._broad_ioi:deque     = deque(maxlen=IOI_HISTORY)
        self._last_kick_onset:float  = 0.0
        self._last_broad_onset:float = 0.0

        self._audio_confidence:float = 0.0
        self._audio_q:queue.Queue = queue.Queue()
        self._prev_mag:np.ndarray = np.zeros(AUDIO_CHUNK // 2 + 1)
        self._prev_kick_flux:float  = 0.0
        self._prev_broad_flux:float = 0.0

        # Tempo histogram for voting across recent candidates
        self._bpm_vote_buf:deque  = deque(maxlen=32)   # recent candidate BPMs

        self._pulse_active  = False
        self._tap_flash     = False
        self._last_sent_bpm: float = -1.0
        self._last_audio_energy: float = 0.0
        self._audio_active: bool = False

        self._build_ui()
        self._refresh_devices()
        self._start_audio()
        self._tick()

    # ── UI Build ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        pad = dict(padx=16, pady=8)

        # ── Header ────────────────────────────────────────────────────────
        hdr = tk.Frame(self, bg=BG)
        hdr.pack(fill="x", padx=20, pady=(20, 0))
        #tk.Label(hdr, text="BPM", bg=BG, fg=MUTED,
                 #font=("Courier New", 11, "bold")).pack(anchor="w")
        tk.Label(hdr, text="BPM -> OSC", bg=BG, fg=TEXT,
                 font=("Courier New", 40, "bold")).pack(anchor="w")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=(10, 0))

        # ── BPM Display ───────────────────────────────────────────────────
        self._bpm_frame = tk.Frame(self, bg=BG)
        self._bpm_frame.pack(fill="x", padx=20, pady=(16, 0))

        self._beat_canvas = tk.Canvas(self._bpm_frame, width=28, height=28,
                                      bg=BG, highlightthickness=0)
        self._beat_canvas.pack(side="left", padx=(0, 12), pady=4)
        self._beat_dot = self._beat_canvas.create_oval(4, 4, 24, 24,
                                                        fill=MUTED, outline="")

        self._bpm_label = tk.Label(self._bpm_frame, textvariable=self.bpm,
                                   bg=BG, fg=ACCENT,
                                   font=("Courier New", 72, "bold"))
        # format to 1dp
        self._bpm_trace_id = self.bpm.trace_add("write", self._format_bpm_label)
        self._bpm_disp = tk.StringVar(value="120.0")
        self._bpm_label.config(textvariable=self._bpm_disp)
        self._bpm_label.pack(side="left")

        tk.Label(self._bpm_frame, text="BPM", bg=BG, fg=MUTED,
                 font=("Courier New", 16, "bold")).pack(side="left", anchor="s", pady=16)

        # nudge buttons
        nudge_f = tk.Frame(self._bpm_frame, bg=BG)
        nudge_f.pack(side="right", anchor="center")
        for label, delta in [("▲ +1", 1), ("▲ +0.1", 0.1),
                              ("▼ −0.1", -0.1), ("▼ −1", -1)]:
            tk.Button(nudge_f, text=label, bg=PANEL, fg=TEXT,
                      activebackground=BORDER, activeforeground=ACCENT,
                      relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
                      font=("Courier New", 9),
                      command=lambda d=delta: self._nudge(d)).pack(fill="x", pady=1)

        # ── Multiplier buttons ────────────────────────────────────────────
        mult_f = tk.Frame(self, bg=BG)
        mult_f.pack(fill="x", padx=20, pady=(8, 0))
        for label, fn in [("½ Half", lambda: self._multiply(0.5)),
                           ("×2 Double", lambda: self._multiply(2.0)),
                           ("⟳ Reset Phase", self._reset_phase)]:
            tk.Button(mult_f, text=label, bg=PANEL, fg=TEXT,
                      activebackground=BORDER, activeforeground=ACCENT,
                      relief="flat", bd=0, padx=18, pady=10, cursor="hand2",
                      font=("Courier New", 10),
                      command=fn).pack(side="left", padx=(0, 6))

        # subdivision selector
        tk.Label(mult_f, text="SUB:", bg=BG, fg=MUTED,
                 font=("Courier New", 9)).pack(side="right", padx=(0, 4))
        for sub in ["1/4", "1/8", "1/16"]:
            tk.Radiobutton(mult_f, text=sub, variable=self.subdivision, value=sub,
                           bg=BG, fg=TEXT, selectcolor=BG,
                           activebackground=BG, activeforeground=ACCENT,
                           font=("Courier New", 9)).pack(side="right", padx=2)

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=(12, 0))

        # ── Tap Tempo ─────────────────────────────────────────────────────
        tap_f = tk.Frame(self, bg=BG)
        tap_f.pack(fill="x", padx=20, pady=(14, 0))
        tk.Label(tap_f, text="TAP TEMPO", bg=BG, fg=MUTED,
                 font=("Courier New", 9, "bold")).pack(anchor="w")
        self._tap_btn = tk.Button(tap_f, text="TAP",
                                  bg=PANEL, fg=ACCENT2, activebackground=ACCENT2,
                                  activeforeground=BG, relief="flat", bd=0,
                                  font=("Courier New", 26, "bold"),
                                  height=2, cursor="hand2",
                                  command=self._tap)
        self._tap_btn.pack(fill="x", pady=(6, 0))
        self.bind("<space>", lambda e: self._tap())

        self._tap_status = tk.Label(tap_f, text="Press TAP or SPACE to start",
                                    bg=BG, fg=MUTED, font=("Courier New", 9))
        self._tap_status.pack(anchor="w", pady=(4, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=(12, 0))

        # ── Audio Input ───────────────────────────────────────────────────
        audio_f = tk.Frame(self, bg=BG)
        audio_f.pack(fill="x", padx=20, pady=(14, 0))

        ah = tk.Frame(audio_f, bg=BG)
        ah.pack(fill="x")
        tk.Label(ah, text="AUDIO BEAT DETECTION", bg=BG, fg=MUTED,
                 font=("Courier New", 9, "bold")).pack(side="left")
        self._audio_activity_canvas = tk.Canvas(ah, width=12, height=12,
                                                 bg=BG, highlightthickness=0)
        self._audio_activity_canvas.pack(side="left", padx=(6, 0), pady=2)
        self._audio_activity_dot = self._audio_activity_canvas.create_oval(
            1, 1, 11, 11, fill=MUTED, outline="")
        tk.Checkbutton(ah, text="Enable", variable=self.audio_enabled,
                       bg=BG, fg=TEXT, selectcolor=BG,
                       activebackground=BG, activeforeground=ACCENT,
                       font=("Courier New", 9),
                       command=self._toggle_audio).pack(side="right")

        dev_f = tk.Frame(audio_f, bg=BG)
        dev_f.pack(fill="x", pady=(6, 0))
        tk.Label(dev_f, text="Input:", bg=BG, fg=MUTED,
                 font=("Courier New", 9)).pack(side="left")
        self._dev_combo = ttk.Combobox(dev_f, textvariable=self.audio_device,
                                       state="readonly", width=42,
                                       font=("Courier New", 9))
        self._dev_combo.pack(side="left", padx=(6, 0))
        tk.Button(dev_f, text="↺", bg=PANEL, fg=TEXT, relief="flat", bd=0,
                  cursor="hand2", font=("Courier New", 10),
                  command=self._refresh_devices).pack(side="left", padx=4)

        # ── Sensitivity knob ──────────────────────────────────────────────
        sens_f = tk.Frame(audio_f, bg=BG)
        sens_f.pack(fill="x", pady=(10, 0))
        tk.Label(sens_f, text="Sensitivity", bg=BG, fg=MUTED,
                 font=("Courier New", 9)).pack(side="left")
        self._sens_lbl = tk.Label(sens_f, text=f"{SENSITIVITY_DEFAULT:.2f}",
                                   bg=BG, fg=ACCENT, font=("Courier New", 9), width=5)
        self._sens_lbl.pack(side="right")

        # Preset buttons
        for name, val in [("Low", 0.5), ("Med", 1.0), ("High", 1.8)]:
            tk.Button(sens_f, text=name, bg=PANEL, fg=TEXT,
                      activebackground=BORDER, activeforeground=ACCENT,
                      relief="flat", bd=0, padx=8, pady=2, cursor="hand2",
                      font=("Courier New", 8),
                      command=lambda v=val: self._set_sensitivity(v)
                      ).pack(side="right", padx=2)

        tk.Label(sens_f, text="Preset:", bg=BG, fg=MUTED,
                 font=("Courier New", 8)).pack(side="right", padx=(6, 2))

        self._sens_scale = tk.Scale(
            audio_f, variable=self.sensitivity,
            from_=0.2, to=3.0, resolution=0.05,
            orient="horizontal", bg=BG, fg=TEXT,
            troughcolor=PANEL, activebackground=ACCENT,
            highlightthickness=0, sliderlength=18,
            showvalue=False, bd=0,
            command=self._on_sensitivity_change)
        self._sens_scale.pack(fill="x", pady=(4, 0))

        sens_hint_f = tk.Frame(audio_f, bg=BG)
        sens_hint_f.pack(fill="x")
        tk.Label(sens_hint_f, text="← more sensitive", bg=BG, fg=MUTED,
                 font=("Courier New", 7)).pack(side="left")
        tk.Label(sens_hint_f, text="less sensitive →", bg=BG, fg=MUTED,
                 font=("Courier New", 7)).pack(side="right")

        # confidence bar
        conf_f = tk.Frame(audio_f, bg=BG)
        conf_f.pack(fill="x", pady=(8, 0))
        tk.Label(conf_f, text="Confidence", bg=BG, fg=MUTED,
                 font=("Courier New", 9)).pack(side="left")
        self._conf_canvas = tk.Canvas(conf_f, height=12, bg=PANEL,
                                      highlightthickness=1,
                                      highlightbackground=BORDER)
        self._conf_canvas.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self._conf_bar = self._conf_canvas.create_rectangle(0, 0, 0, 12,
                                                             fill=ACCENT, outline="")
        self._audio_bpm_lbl = tk.Label(conf_f, text="-- BPM", bg=BG, fg=MUTED,
                                       font=("Courier New", 9), width=8)
        self._audio_bpm_lbl.pack(side="right", padx=(6, 0))

        # Kick activity indicator
        kick_f = tk.Frame(audio_f, bg=BG)
        kick_f.pack(fill="x", pady=(4, 0))
        tk.Label(kick_f, text="Kick", bg=BG, fg=MUTED,
                 font=("Courier New", 8)).pack(side="left")
        self._kick_canvas = tk.Canvas(kick_f, width=10, height=10,
                                       bg=BG, highlightthickness=0)
        self._kick_canvas.pack(side="left", padx=(4, 12))
        self._kick_dot = self._kick_canvas.create_oval(1, 1, 9, 9, fill=MUTED, outline="")
        tk.Label(kick_f, text="Snare/Broad", bg=BG, fg=MUTED,
                 font=("Courier New", 8)).pack(side="left")
        self._snare_canvas = tk.Canvas(kick_f, width=10, height=10,
                                        bg=BG, highlightthickness=0)
        self._snare_canvas.pack(side="left", padx=(4, 0))
        self._snare_dot = self._snare_canvas.create_oval(1, 1, 9, 9, fill=MUTED, outline="")
        tk.Label(kick_f, text="(snare stabs filtered)", bg=BG, fg=MUTED,
                 font=("Courier New", 7)).pack(side="right")

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=(12, 0))

        # ── OSC Output ────────────────────────────────────────────────────
        osc_f = tk.Frame(self, bg=BG)
        osc_f.pack(fill="x", padx=20, pady=(14, 0))

        oh = tk.Frame(osc_f, bg=BG)
        oh.pack(fill="x")
        tk.Label(oh, text="OSC OUTPUT", bg=BG, fg=MUTED,
                 font=("Courier New", 9, "bold")).pack(side="left")
        tk.Checkbutton(oh, text="Auto-send", variable=self.osc_enabled,
                       bg=BG, fg=TEXT, selectcolor=BG,
                       activebackground=BG, activeforeground=ACCENT,
                       font=("Courier New", 9),
                       command=self._reconnect_osc).pack(side="right")

        def row(parent, label, widget_fn):
            f = tk.Frame(parent, bg=BG)
            f.pack(fill="x", pady=2)
            tk.Label(f, text=label, bg=BG, fg=MUTED,
                     font=("Courier New", 9), width=10, anchor="w").pack(side="left")
            widget_fn(f)

        row(osc_f, "Host:", lambda f: tk.Entry(
            f, textvariable=self.osc_host, bg=PANEL, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=4,
            font=("Courier New", 10)).pack(side="left", fill="x", expand=True))

        row(osc_f, "Port:", lambda f: tk.Entry(
            f, textvariable=self.osc_port, bg=PANEL, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=4,
            font=("Courier New", 10), width=8).pack(side="left"))

        row(osc_f, "Address:", lambda f: tk.Entry(
            f, textvariable=self.osc_address, bg=PANEL, fg=TEXT,
            insertbackground=TEXT, relief="flat", bd=4,
            font=("Courier New", 10)).pack(side="left", fill="x", expand=True))

        btn_row = tk.Frame(osc_f, bg=BG)
        btn_row.pack(fill="x", pady=(6, 0))
        tk.Button(btn_row, text="Send Now", bg=PANEL, fg=ACCENT,
                  activebackground=ACCENT, activeforeground=BG,
                  relief="flat", bd=0, padx=14, pady=8, cursor="hand2",
                  font=("Courier New", 10, "bold"),
                  command=self._send_osc).pack(side="left")
        tk.Button(btn_row, text="Apply & Reconnect", bg=PANEL, fg=TEXT,
                  activebackground=BORDER, activeforeground=ACCENT,
                  relief="flat", bd=0, padx=14, pady=8, cursor="hand2",
                  font=("Courier New", 10),
                  command=self._reconnect_osc).pack(side="left", padx=(6, 0))

        self._osc_status_lbl = tk.Label(btn_row, text="Not connected",
                                        bg=BG, fg=MUTED, font=("Courier New", 9))
        self._osc_status_lbl.pack(side="right")

        # ── Footer ────────────────────────────────────────────────────────
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=20, pady=(14, 0))
        foot = tk.Label(self,
                        text=f"SPACE = tap  •  built for Resolume Arena by VJ Panda using Claude   •  v{VERSION}",
                        bg=BG, fg=TEXT, font=("Courier New", 8))
        foot.pack(pady=(6, 14))

        self._style_ttk()

    def _style_ttk(self):
        s = ttk.Style()
        s.theme_use("default")
        s.configure("TCombobox", fieldbackground=PANEL, background=PANEL,
                    foreground=TEXT, bordercolor=BORDER, arrowcolor=TEXT,
                    selectbackground=BORDER, selectforeground=TEXT)

    # ── Sensitivity ───────────────────────────────────────────────────────────
    def _on_sensitivity_change(self, val):
        self._sens_lbl.config(text=f"{float(val):.2f}")

    def _set_sensitivity(self, val):
        self.sensitivity.set(val)
        self._sens_lbl.config(text=f"{val:.2f}")

    # ── BPM formatting ────────────────────────────────────────────────────────
    def _format_bpm_label(self, *_):
        val = self.bpm.get()
        self._bpm_disp.set(f"{val:.1f}")

    # ── Tap Tempo ─────────────────────────────────────────────────────────────
    def _tap(self):
        now = time.time()
        if now - self._last_tap > TAP_TIMEOUT:
            self._tap_times.clear()
        self._tap_times.append(now)
        self._last_tap = now

        if len(self._tap_times) > TAP_WINDOW + 1:
            self._tap_times = self._tap_times[-(TAP_WINDOW + 1):]

        if len(self._tap_times) >= 2:
            intervals = [self._tap_times[i+1] - self._tap_times[i]
                         for i in range(len(self._tap_times) - 1)]
            avg = np.mean(intervals)
            bpm = 60.0 / avg
            bpm = max(20.0, min(300.0, bpm))
            self.bpm.set(round(bpm, 1))
            self._reset_phase()
            n = len(self._tap_times) - 1
            self._tap_status.config(
                text=f"{n} tap{'s' if n>1 else ''} — {bpm:.1f} BPM",
                fg=ACCENT2)
        else:
            self._tap_status.config(text="Keep tapping…", fg=MUTED)

        # flash tap button
        self._tap_btn.config(bg=ACCENT2, fg=BG)
        self.after(80, lambda: self._tap_btn.config(bg=PANEL, fg=ACCENT2))

    # ── Beat phase / pulse ────────────────────────────────────────────────────
    def _reset_phase(self):
        self._last_beat = time.time()

    def _dim_activity_dot(self):
        self._audio_activity_canvas.itemconfig(
            self._audio_activity_dot, fill=MUTED)

    def _pulse(self):
        self._beat_canvas.itemconfig(self._beat_dot, fill=ACCENT)
        self.after(60, lambda: self._beat_canvas.itemconfig(
            self._beat_dot, fill=MUTED))

    # ── Nudge / multiply ──────────────────────────────────────────────────────
    def _nudge(self, delta):
        new = max(20.0, min(300.0, round(self.bpm.get() + delta, 1)))
        self.bpm.set(new)

    def _multiply(self, factor):
        new = max(20.0, min(300.0, round(self.bpm.get() * factor, 1)))
        self.bpm.set(new)

    # ── Audio ─────────────────────────────────────────────────────────────────
    def _refresh_devices(self):
        try:
            devices = sd.query_devices()
            inputs = [f"{i}: {d['name']}"
                      for i, d in enumerate(devices)
                      if d['max_input_channels'] > 0]
            self._dev_combo['values'] = inputs
            if inputs:
                default_idx = sd.default.device[0]
                match = next((s for s in inputs
                              if s.startswith(f"{default_idx}:")), inputs[0])
                self.audio_device.set(match)
        except Exception as e:
            self._dev_combo['values'] = [f"Error: {e}"]

    def _toggle_audio(self):
        if self.audio_enabled.get():
            self._start_audio()
        else:
            self._stop_audio()

    def _start_audio(self):
        self._stop_audio()
        try:
            dev_str = self.audio_device.get()
            dev_idx = int(dev_str.split(":")[0]) if dev_str else None
            self._prev_energy = 0.0
            self._onset_buf.clear()
            self._kick_ioi.clear()
            self._broad_ioi.clear()
            self._bpm_vote_buf.clear()
            self._flux_kick_history.clear()
            self._flux_broad_history.clear()

            # Pre-compute band bin indices
            freqs = np.fft.rfftfreq(AUDIO_CHUNK, d=1.0 / AUDIO_SR)
            kick_mask  = (freqs >= KICK_LO_HZ)  & (freqs <= KICK_HI_HZ)
            broad_mask = (freqs >= BROAD_LO_HZ) & (freqs <= BROAD_HI_HZ)

            def callback(indata, frames, time_info, status):
                mono = indata[:, 0] if indata.ndim > 1 else indata.flatten()
                sens = float(self.sensitivity.get())

                mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
                prev_mag = self._prev_mag if len(self._prev_mag) == len(mag) else mag
                self._prev_mag = mag

                # ── Kick band flux (40–200 Hz) ────────────────────────────
                kick_mag  = mag[kick_mask]
                prev_kick = prev_mag[kick_mask]
                kick_flux = float(np.sum(np.maximum(kick_mag - prev_kick, 0)))

                # ── Broadband flux (200–5000 Hz) — includes snare ─────────
                broad_mag  = mag[broad_mask]
                prev_broad = prev_mag[broad_mask]
                broad_flux = float(np.sum(np.maximum(broad_mag - prev_broad, 0)))

                self._flux_kick_history.append(kick_flux)
                self._flux_broad_history.append(broad_flux)

                energy = float(np.sum(mono ** 2) / max(len(mono), 1))

                now = time.time()
                min_ioi = 60.0 / MAX_BPM
                max_ioi = 60.0 / MIN_BPM

                kick_onset  = False
                broad_onset = False

                # ── Kick onset detection (adaptive threshold) ─────────────
                if len(self._flux_kick_history) >= 8:
                    k_mean = np.mean(self._flux_kick_history)
                    k_std  = np.std(self._flux_kick_history)
                    # sens < 1 lowers threshold (more sensitive), > 1 raises it
                    k_thresh = k_mean + sens * 1.2 * k_std
                    if kick_flux > k_thresh and kick_flux > self._prev_kick_flux:
                        kick_onset = True
                        ioi = now - self._last_kick_onset
                        if min_ioi < ioi < max_ioi:
                            self._kick_ioi.append(ioi)
                        self._last_kick_onset = now
                self._prev_kick_flux = kick_flux

                # ── Broadband onset detection (snare stab handling) ───────
                if len(self._flux_broad_history) >= 8:
                    b_mean = np.mean(self._flux_broad_history)
                    b_std  = np.std(self._flux_broad_history)
                    # Broaden threshold slightly more so isolated snare stabs
                    # need to be relatively large to register as onsets
                    b_thresh = b_mean + sens * 1.6 * b_std
                    if broad_flux > b_thresh and broad_flux > self._prev_broad_flux:
                        # Extra filter: only accept broadband onset if it occurs
                        # at a plausible musical interval from the last kick
                        # OR if there's been no kick for a while (breakdown etc)
                        time_since_kick = now - self._last_kick_onset
                        # Accept if: lined up with likely beat grid, or very long gap
                        if time_since_kick > 0.12:  # ignore sub-120ms follow-on bleed
                            broad_onset = True
                            ioi = now - self._last_broad_onset
                            if min_ioi < ioi < max_ioi:
                                self._broad_ioi.append(ioi)
                            self._last_broad_onset = now
                self._prev_broad_flux = broad_flux

                # ── BPM via weighted tempo histogram ──────────────────────
                # Combine kick (weight 2x) and broad (weight 1x) IOIs
                kick_iois  = list(self._kick_ioi)
                broad_iois = list(self._broad_ioi)

                # Build a weighted pool of IOIs for analysis
                weighted_iois = kick_iois * int(KICK_WEIGHT) + broad_iois * int(BROAD_WEIGHT)

                if len(weighted_iois) < 4:
                    self._audio_q.put((0.0, 0.0, energy, kick_onset, broad_onset))
                    return

                # ── Outlier rejection: remove IOIs far from the median ────
                arr = np.array(weighted_iois)
                med = np.median(arr)
                # Allow ±25% deviation from median; reject snare-stab IOIs that
                # are clearly half-time confusion (they'd be ~2x or 0.5x off)
                inliers = arr[np.abs(arr - med) / (med + 1e-6) < 0.25]
                if len(inliers) < 3:
                    inliers = arr   # fallback if too many filtered

                # ── Candidate period search (0.5x, 1x, 2x of median) ─────
                candidates = []
                for mult in [0.5, 1.0, 2.0]:
                    cand_ioi = med * mult
                    if 60.0 / MAX_BPM <= cand_ioi <= 60.0 / MIN_BPM:
                        score = 0
                        for ioi_val in inliers:
                            ratio = ioi_val / cand_ioi
                            nearest = round(ratio)
                            if nearest >= 1 and abs(ratio - nearest) < 0.10:
                                score += 1
                        candidates.append((score, cand_ioi))

                if not candidates:
                    self._audio_q.put((0.0, 0.0, energy, kick_onset, broad_onset))
                    return

                best_score, best_ioi = max(candidates, key=lambda x: x[0])
                detected_bpm = round(60.0 / best_ioi, 1)

                # ── Add to vote buffer; use mode of recent candidates ─────
                self._bpm_vote_buf.append(detected_bpm)
                votes = list(self._bpm_vote_buf)
                # Cluster votes within ±2 BPM and pick the biggest cluster
                best_cluster_bpm = detected_bpm
                best_cluster_size = 0
                for v in set(votes):
                    cluster = [x for x in votes if abs(x - v) <= 2.0]
                    if len(cluster) > best_cluster_size:
                        best_cluster_size = len(cluster)
                        best_cluster_bpm  = round(np.mean(cluster), 1)

                voted_bpm = best_cluster_bpm

                # ── Confidence: inlier fit + IOI consistency ──────────────
                std_ioi     = np.std(inliers) if len(inliers) > 1 else med
                consistency = float(np.clip(1.0 - (std_ioi / (med + 1e-6)) * 2, 0, 1))
                fit_ratio   = best_score / max(len(inliers), 1)
                vote_conf   = best_cluster_size / max(len(votes), 1)
                conf = float(np.clip(
                    consistency * 0.35 + fit_ratio * 0.35 + vote_conf * 0.30, 0, 1))

                self._audio_q.put((voted_bpm, conf, energy, kick_onset, broad_onset))

            self._audio_stream = sd.InputStream(
                device=dev_idx,
                channels=1,
                samplerate=AUDIO_SR,
                blocksize=AUDIO_CHUNK,
                callback=callback)
            self._audio_stream.start()
        except Exception as e:
            self.audio_enabled.set(False)
            self._audio_bpm_lbl.config(text=f"Error: {e}", fg=WARNING)

    def _stop_audio(self):
        if self._audio_stream:
            try:
                self._audio_stream.stop()
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None
        self._audio_confidence = 0.0
        self._conf_canvas.coords(self._conf_bar, 0, 0, 0, 12)
        self._audio_bpm_lbl.config(text="-- BPM", fg=MUTED)

    # ── Main tick ─────────────────────────────────────────────────────────────
    def _tick(self):
        now = time.time()
        bpm = max(20.0, self.bpm.get())

        sub_map = {"1/4": 1, "1/8": 2, "1/16": 4}
        subdivisions = sub_map.get(self.subdivision.get(), 1)
        beat_interval = 60.0 / (bpm * subdivisions)

        elapsed = now - self._last_beat
        if elapsed >= beat_interval:
            self._last_beat = now - (elapsed % beat_interval)
            self._pulse()

        # drain audio queue
        try:
            while True:
                audio_bpm, conf, energy, kick_onset, broad_onset = self._audio_q.get_nowait()
                self._audio_confidence = conf

                # activity dot
                if energy > 0.0001:
                    dot_color = SUCCESS if energy > 0.001 else ACCENT
                    self._audio_activity_canvas.itemconfig(
                        self._audio_activity_dot, fill=dot_color)
                    self._audio_active = True
                    self.after(120, self._dim_activity_dot)

                # kick / snare indicator dots
                if kick_onset:
                    self._kick_canvas.itemconfig(self._kick_dot, fill=SUCCESS)
                    self.after(80, lambda: self._kick_canvas.itemconfig(
                        self._kick_dot, fill=MUTED))
                if broad_onset:
                    self._snare_canvas.itemconfig(self._snare_dot, fill=WARNING)
                    self.after(80, lambda: self._snare_canvas.itemconfig(
                        self._snare_dot, fill=MUTED))

                if audio_bpm > 0 and conf >= BPM_CONF_LOCK:
                    current = self.bpm.get()
                    diff = abs(audio_bpm - current)
                    if conf >= BPM_CONF_CHASE:
                        weight = BPM_SMOOTH * 2.0
                    elif diff >= BPM_LOCK_THRESH:
                        weight = BPM_SMOOTH
                    else:
                        weight = 0.0
                    if weight > 0:
                        blended = current + weight * (audio_bpm - current)
                        self.bpm.set(round(blended, 1))

                self._audio_bpm_lbl.config(
                    text=f"{audio_bpm:.1f} BPM" if conf > 0.1 else "-- BPM",
                    fg=ACCENT if conf > 0.35 else MUTED)
                w = self._conf_canvas.winfo_width()
                self._conf_canvas.coords(self._conf_bar, 0, 0,
                                         int(w * min(conf, 1.0)), 12)
                color = SUCCESS if conf > 0.6 else (WARNING if conf > 0.35 else ACCENT)
                self._conf_canvas.itemconfig(self._conf_bar, fill=color)
        except queue.Empty:
            pass

        # send OSC whenever BPM has changed
        current_bpm = round(self.bpm.get(), 1)
        if current_bpm != self._last_sent_bpm:
            self._last_sent_bpm = current_bpm
            self._send_osc()

        self.after(16, self._tick)   # ~60 fps

    # ── OSC ───────────────────────────────────────────────────────────────────
    def _reconnect_osc(self):
        self._osc_client = None
        if self.osc_enabled.get():
            try:
                host = self.osc_host.get()
                port = self.osc_port.get()
                self._osc_client = udp_client.SimpleUDPClient(host, port)
                self._osc_status_lbl.config(
                    text=f"→ {host}:{port}", fg=SUCCESS)
            except Exception as e:
                self._osc_status_lbl.config(text=f"Error: {e}", fg=WARNING)
        else:
            self._osc_status_lbl.config(text="Auto-send off", fg=MUTED)

    def _send_osc(self):
        try:
            if self._osc_client is None:
                host = self.osc_host.get()
                port = self.osc_port.get()
                self._osc_client = udp_client.SimpleUDPClient(host, port)
            addr = self.osc_address.get()
            bpm_val = round(self.bpm.get(), 2)

            # Resolume's tempo controller is non-linearly offset from raw BPM.
            # Calibration table: values we send → BPM Resolume shows.
            # Add more points in your working range to improve accuracy.
            if "tempocontroller/tempo" in addr:
                _CAL_SEND  = [60.0, 100.0, 110.0, 120.0, 200.0]
                _CAL_RESOL = [70.6, 116.0, 125.0, 135.2, 212.0]
                # Invert: given target BPM, find the send value that produces it
                send_bpm  = float(np.interp(bpm_val, _CAL_RESOL, _CAL_SEND))
                osc_value = float(np.clip(send_bpm / 500.0, 0.0, 1.0))
            else:
                osc_value = float(bpm_val)

            self._osc_client.send_message(addr, osc_value)
            self._osc_status_lbl.config(
                text=f"Sent {bpm_val} BPM → {self.osc_host.get()}:{self.osc_port.get()}",
                fg=SUCCESS)
        except Exception as e:
            self._osc_status_lbl.config(text=f"Send failed: {e}", fg=WARNING)
            self._osc_client = None

    def on_close(self):
        self._stop_audio()
        self.destroy()


if __name__ == "__main__":
    app = BPMDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
