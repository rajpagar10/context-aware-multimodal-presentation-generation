"""Simple Tkinter UI for the multimodal ingestion pipeline (Reviews 1 & 2)."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT = Path(__file__).parent


# ── helpers ──────────────────────────────────────────────────────────────────

def _browse_file(var: tk.StringVar) -> None:
    path = filedialog.askopenfilename(
        title="Select input file",
        filetypes=[("Supported files", "*.pptx *.pdf *.docx *.txt *.wav *.mp3 *.mp4 *.mov *.mkv"),
                   ("All files", "*.*")],
    )
    if path:
        var.set(path)


def _browse_dir(var: tk.StringVar) -> None:
    path = filedialog.askdirectory(title="Select output directory")
    if path:
        var.set(path)


# ── main window ──────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Multimodal Presentation Ingestion Pipeline")
        self.resizable(True, True)
        self.minsize(780, 580)
        self._build()
        self._log_queue: queue.Queue[str | None] = queue.Queue()
        self._proc: subprocess.Popen | None = None

    # ── layout ───────────────────────────────────────────────────────────────

    def _build(self) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        self._run_tab(nb)
        self._json_tab(nb)

    def _run_tab(self, nb: ttk.Notebook) -> None:
        frame = ttk.Frame(nb, padding=10)
        nb.add(frame, text="  Run Pipeline  ")

        # ── input file ───────────────────────────────────────────────────────
        self._input_var = tk.StringVar()
        self._output_var = tk.StringVar(value=str(ROOT / "outputs" / "ui_run"))

        row = ttk.LabelFrame(frame, text="Input", padding=6)
        row.pack(fill="x", pady=(0, 6))
        ttk.Entry(row, textvariable=self._input_var, width=60).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse…", command=lambda: _browse_file(self._input_var)).pack(side="left", padx=(4, 0))

        # ── output dir ───────────────────────────────────────────────────────
        row2 = ttk.LabelFrame(frame, text="Output directory", padding=6)
        row2.pack(fill="x", pady=(0, 6))
        ttk.Entry(row2, textvariable=self._output_var, width=60).pack(side="left", fill="x", expand=True)
        ttk.Button(row2, text="Browse…", command=lambda: _browse_dir(self._output_var)).pack(side="left", padx=(4, 0))

        # ── options ──────────────────────────────────────────────────────────
        opts = ttk.LabelFrame(frame, text="Options", padding=6)
        opts.pack(fill="x", pady=(0, 6))

        # row 1
        r1 = ttk.Frame(opts)
        r1.pack(fill="x", pady=2)
        self._narration_var = tk.BooleanVar()
        ttk.Checkbutton(r1, text="Generate narration", variable=self._narration_var).pack(side="left")
        self._rewrite_var = tk.BooleanVar()
        ttk.Checkbutton(r1, text="Rewrite existing speech", variable=self._rewrite_var).pack(side="left", padx=16)
        self._speech_var = tk.BooleanVar()
        ttk.Checkbutton(r1, text="Enable speech analysis (Task 2)", variable=self._speech_var).pack(side="left", padx=16)

        # row 2 — narration / instruction mode
        r2 = ttk.Frame(opts)
        r2.pack(fill="x", pady=2)
        ttk.Label(r2, text="Narration mode:").pack(side="left")
        self._narr_mode = tk.StringVar(value="template")
        ttk.Combobox(r2, textvariable=self._narr_mode, values=["template", "api"], width=10, state="readonly").pack(side="left", padx=(4, 16))
        ttk.Label(r2, text="Instruction mode:").pack(side="left")
        self._instr_mode = tk.StringVar(value="rule")
        ttk.Combobox(r2, textvariable=self._instr_mode, values=["rule", "api"], width=10, state="readonly").pack(side="left", padx=(4, 0))

        # row 3 — ASR
        r3 = ttk.Frame(opts)
        r3.pack(fill="x", pady=2)
        ttk.Label(r3, text="ASR model:").pack(side="left")
        self._asr_model = tk.StringVar(value="base")
        ttk.Combobox(r3, textvariable=self._asr_model, values=["tiny", "base", "small", "medium", "large-v2"], width=10, state="readonly").pack(side="left", padx=(4, 16))
        ttk.Label(r3, text="Device:").pack(side="left")
        self._asr_device = tk.StringVar(value="cpu")
        ttk.Combobox(r3, textvariable=self._asr_device, values=["auto", "cpu", "cuda"], width=8, state="readonly").pack(side="left", padx=(4, 16))
        ttk.Label(r3, text="Compute type:").pack(side="left")
        self._asr_compute = tk.StringVar(value="int8")
        ttk.Combobox(r3, textvariable=self._asr_compute, values=["int8", "float16", "float32"], width=10, state="readonly").pack(side="left", padx=(4, 0))

        # row 4 — instruction text
        r4 = ttk.Frame(opts)
        r4.pack(fill="x", pady=2)
        ttk.Label(r4, text="Instruction:").pack(side="left")
        self._instruction_var = tk.StringVar()
        ttk.Entry(r4, textvariable=self._instruction_var, width=60).pack(side="left", padx=(4, 0), fill="x", expand=True)

        # ── run / stop ───────────────────────────────────────────────────────
        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=(4, 6))
        self._run_btn = ttk.Button(btn_row, text="▶  Run", command=self._run)
        self._run_btn.pack(side="left")
        self._stop_btn = ttk.Button(btn_row, text="■  Stop", command=self._stop, state="disabled")
        self._stop_btn.pack(side="left", padx=8)
        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(btn_row, textvariable=self._status_var, foreground="gray").pack(side="left", padx=8)

        # ── log ──────────────────────────────────────────────────────────────
        log_frame = ttk.LabelFrame(frame, text="Log", padding=4)
        log_frame.pack(fill="both", expand=True)
        self._log = scrolledtext.ScrolledText(log_frame, height=12, state="disabled",
                                              font=("Consolas", 9), wrap="word")
        self._log.pack(fill="both", expand=True)
        self._log.tag_config("err", foreground="#c0392b")
        self._log.tag_config("ok",  foreground="#27ae60")

    def _json_tab(self, nb: ttk.Notebook) -> None:
        frame = ttk.Frame(nb, padding=10)
        nb.add(frame, text="  JSON Output  ")
        self._nb = nb  # keep ref to switch tabs

        top = ttk.Frame(frame)
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="Load normalized.json…", command=self._load_json).pack(side="left")
        ttk.Button(top, text="Load from last run", command=self._load_last_json).pack(side="left", padx=8)

        self._json_view = scrolledtext.ScrolledText(frame, state="disabled",
                                                    font=("Consolas", 9), wrap="none")
        self._json_view.pack(fill="both", expand=True)

    # ── pipeline execution ───────────────────────────────────────────────────

    def _build_cmd(self) -> list[str]:
        cmd = [sys.executable, str(ROOT / "main.py"),
               "--input", self._input_var.get(),
               "--output-dir", self._output_var.get(),
               "--narration-mode", self._narr_mode.get(),
               "--instruction-mode", self._instr_mode.get(),
               "--asr-model", self._asr_model.get(),
               "--asr-device", self._asr_device.get(),
               "--asr-compute-type", self._asr_compute.get(),
               "--verbose"]
        if self._narration_var.get():
            cmd.append("--generate-narration")
        if self._rewrite_var.get():
            cmd.append("--rewrite-existing-speech")
        if self._speech_var.get():
            cmd.append("--enable-speech-analysis")
        instr = self._instruction_var.get().strip()
        if instr:
            cmd += ["--instruction", instr]
        return cmd

    def _run(self) -> None:
        if not self._input_var.get().strip():
            messagebox.showwarning("No input", "Please select an input file.")
            return
        self._clear_log()
        self._run_btn.config(state="disabled")
        self._stop_btn.config(state="normal")
        self._status_var.set("Running…")
        cmd = self._build_cmd()
        self._append_log("$ " + " ".join(cmd) + "\n", tag="ok")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1, cwd=str(ROOT))
        threading.Thread(target=self._stream, daemon=True).start()
        self.after(100, self._poll_log)

    def _stream(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self._log_queue.put(line)
        self._proc.wait()
        self._log_queue.put(None)  # sentinel

    def _poll_log(self) -> None:
        try:
            while True:
                line = self._log_queue.get_nowait()
                if line is None:
                    self._on_done()
                    return
                tag = "err" if "ERROR" in line or "error" in line.lower() else None
                self._append_log(line, tag=tag)
        except queue.Empty:
            pass
        self.after(100, self._poll_log)

    def _on_done(self) -> None:
        rc = self._proc.returncode if self._proc else -1
        self._run_btn.config(state="normal")
        self._stop_btn.config(state="disabled")
        if rc == 0:
            self._status_var.set("✓ Done")
            self._append_log("\n✓ Pipeline completed successfully.\n", tag="ok")
            self._load_last_json()
            self._nb.select(1)  # switch to JSON tab
        else:
            self._status_var.set(f"✗ Failed (exit {rc})")
            self._append_log(f"\n✗ Pipeline exited with code {rc}.\n", tag="err")

    def _stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._status_var.set("Stopped")
        self._run_btn.config(state="normal")
        self._stop_btn.config(state="disabled")

    # ── log helpers ──────────────────────────────────────────────────────────

    def _append_log(self, text: str, *, tag: str | None = None) -> None:
        self._log.config(state="normal")
        self._log.insert("end", text, tag or "")
        self._log.see("end")
        self._log.config(state="disabled")

    def _clear_log(self) -> None:
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    # ── JSON viewer ──────────────────────────────────────────────────────────

    def _load_last_json(self) -> None:
        path = Path(self._output_var.get()) / "normalized.json"
        if path.exists():
            self._show_json(path)
        else:
            self._append_log(f"normalized.json not found at {path}\n", tag="err")

    def _load_json(self) -> None:
        path = filedialog.askopenfilename(title="Open normalized.json",
                                          filetypes=[("JSON", "*.json"), ("All", "*.*")])
        if path:
            self._show_json(Path(path))

    def _show_json(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            text = json.dumps(data, indent=2, ensure_ascii=False)
        except Exception as exc:
            messagebox.showerror("Load error", str(exc))
            return
        self._json_view.config(state="normal")
        self._json_view.delete("1.0", "end")
        self._json_view.insert("1.0", text)
        self._json_view.config(state="disabled")


# ── entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = App()
    app.mainloop()
