import os
import random
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import torch
from PIL import Image, ImageTk
import threading
import queue

try:
    from pynput.mouse import Listener as MouseListener
    HAS_PYNPUT_MOUSE = True
except ImportError:
    HAS_PYNPUT_MOUSE = False

from funcs import (
    log, to_vae_size, KEY_CHOICES,
    SpatialVAE, ResConvFlowModel, LoadedGame, FlowDataset,
    euler_solver, heun_solver, midpoint_solver,
)

# ---------- Add Dataset Dialog ----------
class AddDatasetDialog(tk.Toplevel):
    def __init__(self, parent, img_size, on_add):
        super().__init__(parent)
        self.title("Add Dataset")
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)
        self.on_add = on_add
        self.img_size = img_size

        self.source_type = tk.StringVar(value="folder_json")
        self.source_path = tk.StringVar()
        self.meta_path = tk.StringVar()
        self.img_key = tk.StringVar(value="image")
        self.mdx_key = tk.StringVar(value="mouse_dx")
        self.mdy_key = tk.StringVar(value="mouse_dy")
        self.keys_key = tk.StringVar(value="keys")
        self.start_frame = tk.IntVar(value=0)
        self.end_frame = tk.StringVar(value="")
        self.stride = tk.IntVar(value=1)

        f = ttk.Frame(self, padding=12)
        f.pack(fill=tk.BOTH, expand=True)

        ttk.Label(f, text="Source Type:", font=("", 10, "bold")).grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        ttk.Radiobutton(f, text="Folder + JSON", variable=self.source_type, value="folder_json", command=self._on_type_change).grid(row=1, column=0, sticky=tk.W)
        ttk.Radiobutton(f, text="Folder + CSV", variable=self.source_type, value="folder_csv", command=self._on_type_change).grid(row=2, column=0, sticky=tk.W)
        ttk.Radiobutton(f, text="Video + CSV", variable=self.source_type, value="video", command=self._on_type_change).grid(row=3, column=0, sticky=tk.W)

        ttk.Label(f, text="Video / Image Folder:").grid(row=4, column=0, sticky=tk.W, pady=(10, 2))
        ttk.Entry(f, textvariable=self.source_path, width=40).grid(row=4, column=1, sticky=tk.W)
        ttk.Button(f, text="Browse...", command=self._browse_source).grid(row=4, column=2, padx=5)

        ttk.Label(f, text="Metadata File:").grid(row=5, column=0, sticky=tk.W, pady=2)
        ttk.Entry(f, textvariable=self.meta_path, width=40).grid(row=5, column=1, sticky=tk.W)
        ttk.Button(f, text="Browse...", command=self._browse_meta).grid(row=5, column=2, padx=5)

        self.keys_frame = ttk.LabelFrame(f, text="Field Names (JSON keys / CSV columns — any order)")
        self.keys_frame.grid(row=6, column=0, columnspan=3, sticky=tk.EW, pady=(10, 0))
        ttk.Label(self.keys_frame, text="Image name:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(self.keys_frame, textvariable=self.img_key, width=15).grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Label(self.keys_frame, text="Mouse DX (or single 'dx,dy' col):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(self.keys_frame, textvariable=self.mdx_key, width=15).grid(row=1, column=1, sticky=tk.W, padx=5)
        ttk.Label(self.keys_frame, text="Mouse DY:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(self.keys_frame, textvariable=self.mdy_key, width=15).grid(row=2, column=1, sticky=tk.W, padx=5)
        ttk.Label(self.keys_frame, text="Keys pressed:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(self.keys_frame, textvariable=self.keys_key, width=15).grid(row=3, column=1, sticky=tk.W, padx=5)
        ttk.Label(self.keys_frame, text="(blank a field if unused)", foreground="gray").grid(row=3, column=2, sticky=tk.W, padx=5)

        range_frame = ttk.LabelFrame(f, text="Frame Range & Stride")
        range_frame.grid(row=7, column=0, columnspan=3, sticky=tk.EW, pady=(10, 0))
        ttk.Label(range_frame, text="Start frame:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Spinbox(range_frame, from_=0, to=999999, textvariable=self.start_frame, width=10).grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Label(range_frame, text="End frame (blank=last):").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Entry(range_frame, textvariable=self.end_frame, width=12).grid(row=1, column=1, sticky=tk.W, padx=5)
        ttk.Label(range_frame, text="Frame stride:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        ttk.Spinbox(range_frame, from_=1, to=100, textvariable=self.stride, width=10).grid(row=2, column=1, sticky=tk.W, padx=5)

        btns = ttk.Frame(f)
        btns.grid(row=8, column=0, columnspan=3, pady=(15, 0), sticky=tk.E)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btns, text="Add", command=self._add).pack(side=tk.RIGHT, padx=4)
        self._on_type_change()

    def _on_type_change(self):
        state = "disabled" if self.source_type.get() == "video" else "normal"
        for child in self.keys_frame.winfo_children():
            if isinstance(child, ttk.Entry):
                child.config(state=state)

    def _browse_source(self):
        if self.source_type.get() == "video":
            path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.webm *.gif")])
        else:
            path = filedialog.askdirectory(title="Select Image Folder")
        if path: self.source_path.set(path)

    def _browse_meta(self):
        ft = [("JSON files", "*.json")] if self.source_type.get() == "folder_json" else [("CSV files", "*.csv")]
        path = filedialog.askopenfilename(filetypes=ft)
        if path: self.meta_path.set(path)

    def _add(self):
        src = self.source_path.get().strip()
        meta = self.meta_path.get().strip()
        if not src or not meta:
            messagebox.showerror("Error", "Please select source and metadata paths.")
            return
        try: start = int(self.start_frame.get())
        except ValueError: start = 0
        end_str = self.end_frame.get().strip()
        end = int(end_str) if end_str else None
        try: stride = int(self.stride.get())
        except ValueError: stride = 1
        stype = self.source_type.get()
        if stype == "video":
            img_k = mdx_k = mdy_k = keys_k = None
        else:
            img_k = self.img_key.get().strip() or None
            mdx_k = self.mdx_key.get().strip() or None
            mdy_k = self.mdy_key.get().strip() or None
            keys_k = self.keys_key.get().strip() or None
        self.on_add(src, meta, stype, img_k, mdx_k, mdy_k, keys_k, start, end, stride)
        self.destroy()

# ---------- Edit Dataset Dialog ----------
class EditDatasetDialog(tk.Toplevel):
    def __init__(self, parent, game, on_save):
        super().__init__(parent)
        self.title(f"Edit Dataset — {game.name}")
        self.game = game
        self.on_save = on_save
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)
        n = game.total_raw_frames

        f = ttk.Frame(self, padding=12)
        f.pack(fill=tk.BOTH, expand=True)
        ttk.Label(f, text=f"Dataset: {game.name}", font=("", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(f, text=f"Raw frames: {n} | Mouse: {game.has_mouse} | Buttons: {len(game.button_names)}",
                  foreground="gray").grid(row=1, column=0, columnspan=2, sticky=tk.W, pady=(0, 10))
        ttk.Label(f, text="Start frame:").grid(row=2, column=0, sticky=tk.W, pady=3)
        self.start_var = tk.IntVar(value=int(game.start_frame))
        ttk.Spinbox(f, from_=0, to=max(0, n - 1), width=12, textvariable=self.start_var).grid(row=2, column=1, sticky=tk.W)
        ttk.Label(f, text="End frame (exclusive):").grid(row=3, column=0, sticky=tk.W, pady=3)
        self.end_var = tk.StringVar(value="" if game.end_frame is None else str(game.end_frame))
        ttk.Entry(f, textvariable=self.end_var, width=14).grid(row=3, column=1, sticky=tk.W)
        ttk.Label(f, text="Frame stride:").grid(row=4, column=0, sticky=tk.W, pady=3)
        self.stride_var = tk.IntVar(value=int(game.stride))
        ttk.Spinbox(f, from_=1, to=100, width=12, textvariable=self.stride_var).grid(row=4, column=1, sticky=tk.W)

        btns = ttk.Frame(f)
        btns.grid(row=5, column=0, columnspan=2, pady=(12, 0), sticky=tk.E)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=4)
        ttk.Button(btns, text="Apply", command=self.apply).pack(side=tk.RIGHT, padx=4)

    def apply(self):
        try: start = int(self.start_var.get())
        except (tk.TclError, ValueError): start = 0
        end_str = self.end_var.get().strip()
        if end_str:
            try: end = int(end_str)
            except ValueError:
                messagebox.showerror("Invalid end frame", "Must be a number or blank.", parent=self)
                return
        else: end = None
        try: stride = int(self.stride_var.get())
        except (tk.TclError, ValueError): stride = 1
        self.game.set_range(start, end, stride)
        self.on_save()
        self.destroy()

# ---------- Main App ----------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Dream — Spatial VAE + Diffusion Forcing World Model")
        root.geometry("1250x1000")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        log(f"Starting app on device: {self.device}")

        self.img_size = 64
        self.games = []
        self.current_game_idx = -1
        self.current_game = None
        self.button_to_key = {}
        self.keys = {}
        self.vae = None
        self.wm = None
        self.z_context_buffer = None
        self.inference_running = False
        self.advance_one_frame = False
        self._playback_running = False
        self.vae_stop_event = None
        self.wm_stop_event = None
        self.vae_queue = None
        self.wm_queue = None
        self.record_photo = None
        self.inference_photo = None
        self.vae_photo = None
        self.wm_photo = None
        
        # Mouse inference tracking
        self.mouse_listener = None
        self.mouse_inference_dx = 0.0
        self.mouse_inference_dy = 0.0
        self.last_mouse_x = None
        self.last_mouse_y = None
        self.mouse_inference_active = False

        self.setup_ui()
        root.bind('<KeyPress>', self.on_key_press)
        root.bind('<KeyRelease>', self.on_key_release)
        self._render_record_view()
        self._update_dataset_info()

    def setup_ui(self):
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True)
        for name, builder in [("Dataset", self.setup_dataset_tab),
                              ("Train VAE", self.setup_vae_tab),
                              ("Train World Model", self.setup_wm_tab),
                              ("Settings", self.setup_settings_tab),
                              ("Inference", self.setup_inference_tab)]:
            tab = ttk.Frame(notebook)
            notebook.add(tab, text=name)
            builder(tab)

    def setup_dataset_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.record_canvas = tk.Canvas(frame, width=512, height=512, bg='black')
        self.record_canvas.pack(side=tk.LEFT, padx=10)
        self.record_canvas.bind('<Button-1>', lambda e: self.record_canvas.focus_set())

        panel = ttk.Frame(frame); panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10)
        ttk.Label(panel, text="Loaded Datasets", font=("", 10, "bold")).pack(anchor=tk.W)
        tree_frame = ttk.Frame(panel); tree_frame.pack(fill=tk.BOTH, expand=True, pady=(4, 6))
        cols = ("name", "type", "range", "stride", "frames", "mouse", "buttons")
        heads = (("name", "Name", 150), ("type", "Type", 90), ("range", "Range", 110),
                 ("stride", "Stride", 50), ("frames", "Frames", 60), ("mouse", "Mouse", 50),
                 ("buttons", "Buttons", 150))
        self.game_tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=12, selectmode="browse")
        for c, t, w in heads:
            self.game_tree.heading(c, text=t)
            self.game_tree.column(c, width=w, anchor="w" if c in ("name", "type", "range", "buttons") else "center", stretch=False)
        vs = ttk.Scrollbar(tree_frame, orient="vertical", command=self.game_tree.yview)
        self.game_tree.configure(yscrollcommand=vs.set)
        self.game_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vs.pack(side=tk.RIGHT, fill=tk.Y)
        self.game_tree.bind("<<TreeviewSelect>>", self._on_game_tree_select)
        self.game_tree.bind("<Double-1>", lambda e: self.edit_selected_game())

        row = ttk.Frame(panel); row.pack(fill=tk.X, pady=2)
        ttk.Button(row, text="Add Dataset...", command=self.add_dataset).pack(side=tk.LEFT)
        ttk.Button(row, text="Edit Selected", command=self.edit_selected_game).pack(side=tk.LEFT, padx=6)
        ttk.Button(row, text="Remove Selected", command=self.remove_selected_game).pack(side=tk.LEFT)
        ttk.Button(row, text="Clear All", command=self.clear_all_games).pack(side=tk.LEFT, padx=6)

        ttk.Separator(panel, orient='horizontal').pack(fill=tk.X, pady=8)
        playback = ttk.LabelFrame(panel, text="Playback")
        playback.pack(fill=tk.X, pady=4)
        prow = ttk.Frame(playback); prow.pack(fill=tk.X, padx=6, pady=4)
        ttk.Button(prow, text="Play / Pause", command=self.toggle_playback).pack(side=tk.LEFT)
        ttk.Button(prow, text="Reset to Start", command=self.reset_playback).pack(side=tk.LEFT, padx=6)
        
        ttk.Label(prow, text="Speed:").pack(side=tk.LEFT, padx=(20, 5))
        self.playback_speed_var = tk.DoubleVar(value=1.0)
        speed_combo = ttk.Combobox(prow, textvariable=self.playback_speed_var, 
                                   values=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0], 
                                   state='readonly', width=5)
        speed_combo.pack(side=tk.LEFT)
        
        self.playback_status = ttk.Label(playback, text="(no dataset)", foreground="#333",
                                         wraplength=460, justify=tk.LEFT)
        self.playback_status.pack(anchor=tk.W, padx=6, pady=(0, 4))

        ttk.Separator(panel, orient='horizontal').pack(fill=tk.X, pady=8)
        dataset_frame = ttk.LabelFrame(panel, text="Training Dataset Summary")
        dataset_frame.pack(fill=tk.X)
        self.dataset_info = ttk.Label(dataset_frame, text="(no datasets loaded)",
                                      wraplength=460, justify=tk.LEFT)
        self.dataset_info.pack(anchor=tk.W, padx=6, pady=6)

    def setup_vae_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.vae_canvas = tk.Canvas(frame, width=512, height=256, bg='black')
        self.vae_canvas.pack(pady=10)
        self.vae_progress = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=400, mode='determinate')
        self.vae_progress.pack(pady=5)
        self.vae_status = ttk.Label(frame, text="Not initialized"); self.vae_status.pack(pady=5)
        self.vae_config_label = ttk.Label(frame, text="", foreground="gray"); self.vae_config_label.pack(pady=2)
        btns = ttk.Frame(frame); btns.pack(pady=5)
        ttk.Button(btns, text="Initialize Weights", command=self.init_vae).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Start Training", command=self.start_vae_training).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Stop Training", command=self.stop_vae_training).pack(side=tk.LEFT, padx=3)
        btns2 = ttk.Frame(frame); btns2.pack(pady=2)
        ttk.Button(btns2, text="Save VAE (.pt)", command=self.save_vae).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns2, text="Load VAE (.pt)", command=self.load_vae).pack(side=tk.LEFT, padx=3)

    def setup_wm_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.wm_canvas = tk.Canvas(frame, width=512, height=256, bg='black')
        self.wm_canvas.pack(pady=10)
        self.wm_progress = ttk.Progressbar(frame, orient=tk.HORIZONTAL, length=400, mode='determinate')
        self.wm_progress.pack(pady=5)
        self.wm_status = ttk.Label(frame, text="Not initialized"); self.wm_status.pack(pady=5)
        self.wm_config_label = ttk.Label(frame, text="", foreground="gray"); self.wm_config_label.pack(pady=2)
        btns = ttk.Frame(frame); btns.pack(pady=5)
        ttk.Button(btns, text="Initialize Weights", command=self.init_wm).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Start Training", command=self.start_wm_training).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Stop Training", command=self.stop_wm_training).pack(side=tk.LEFT, padx=3)
        btns2 = ttk.Frame(frame); btns2.pack(pady=2)
        ttk.Button(btns2, text="Save WM (.pt)", command=self.save_wm).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns2, text="Load WM (.pt)", command=self.load_wm).pack(side=tk.LEFT, padx=3)

    def setup_settings_tab(self, parent):
        # Scrollable container
        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        def _on_linux_mousewheel(event):
            if event.num == 4: canvas.yview_scroll(-1, "units")
            elif event.num == 5: canvas.yview_scroll(1, "units")
        
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_linux_mousewheel)
        canvas.bind_all("<Button-5>", _on_linux_mousewheel)

        frame = ttk.Frame(scrollable_frame)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        vae_frame = ttk.LabelFrame(frame, text="Spatial VAE Settings"); vae_frame.pack(fill=tk.X, pady=5)
        ttk.Label(vae_frame, text="Image size:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.img_size_var = tk.IntVar(value=self.img_size)
        ttk.Combobox(vae_frame, textvariable=self.img_size_var, values=[32, 64, 128], state='readonly').grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="(reload datasets after changing)", foreground="gray").grid(row=0, column=2, sticky=tk.W, padx=5)
        
        ttk.Label(vae_frame, text="Base channels:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_base_var = tk.IntVar(value=32)
        ttk.Combobox(vae_frame, textvariable=self.vae_base_var, values=[16, 32, 64, 128]).grid(row=1, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="Latent channels:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_latent_ch_var = tk.IntVar(value=4)
        ttk.Combobox(vae_frame, textvariable=self.vae_latent_ch_var, values=[1, 2, 4, 8, 16]).grid(row=2, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="Latent size:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_latent_size_var = tk.IntVar(value=8)
        ttk.Combobox(vae_frame, textvariable=self.vae_latent_size_var, values=[2, 4, 8, 16]).grid(row=3, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="KL weight (β):").grid(row=4, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_kl_var = tk.DoubleVar(value=1e-4)
        ttk.Entry(vae_frame, textvariable=self.vae_kl_var).grid(row=4, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="CoordConv:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_coordconv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(vae_frame, variable=self.vae_coordconv_var).grid(row=5, column=1, sticky=tk.W, padx=5, pady=2)
        ttk.Label(vae_frame, text="Epochs:").grid(row=6, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_epochs_var = tk.IntVar(value=50)
        ttk.Entry(vae_frame, textvariable=self.vae_epochs_var).grid(row=6, column=1, padx=5, pady=2)
        ttk.Label(vae_frame, text="Learning rate:").grid(row=7, column=0, sticky=tk.W, padx=5, pady=2)
        self.vae_lr_var = tk.DoubleVar(value=1e-3)
        ttk.Entry(vae_frame, textvariable=self.vae_lr_var).grid(row=7, column=1, padx=5, pady=2)

        wm_frame = ttk.LabelFrame(frame, text="Diffusion Forcing World Model"); wm_frame.pack(fill=tk.X, pady=5)
        ttk.Label(wm_frame, text="Context frames:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.num_context_var = tk.IntVar(value=4)
        ttk.Combobox(wm_frame, textvariable=self.num_context_var, values=[2, 4, 8, 16], state='readonly').grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(wm_frame, text="Hidden channels:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_hidden_var = tk.IntVar(value=64)
        ttk.Combobox(wm_frame, textvariable=self.wm_hidden_var, values=[32, 64, 128, 256]).grid(row=1, column=1, padx=5, pady=2)
        ttk.Label(wm_frame, text="Num blocks:").grid(row=2, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_blocks_var = tk.IntVar(value=6)
        ttk.Combobox(wm_frame, textvariable=self.wm_blocks_var, values=[4, 6, 8, 12]).grid(row=2, column=1, padx=5, pady=2)
        ttk.Label(wm_frame, text="CFG dropout:").grid(row=3, column=0, sticky=tk.W, padx=5, pady=2)
        self.cfg_dropout_var = tk.DoubleVar(value=0.1)
        ttk.Combobox(wm_frame, textvariable=self.cfg_dropout_var, values=[0.0, 0.1, 0.2, 0.3]).grid(row=3, column=1, padx=5, pady=2)
        ttk.Label(wm_frame, text="CoordConv:").grid(row=4, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_coordconv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(wm_frame, variable=self.wm_coordconv_var).grid(row=4, column=1, sticky=tk.W, padx=5, pady=2)
        ttk.Label(wm_frame, text="Epochs:").grid(row=5, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_epochs_var = tk.IntVar(value=50)
        ttk.Entry(wm_frame, textvariable=self.wm_epochs_var).grid(row=5, column=1, padx=5, pady=2)
        ttk.Label(wm_frame, text="Learning rate:").grid(row=6, column=0, sticky=tk.W, padx=5, pady=2)
        self.wm_lr_var = tk.DoubleVar(value=1e-4)
        ttk.Entry(wm_frame, textvariable=self.wm_lr_var).grid(row=6, column=1, padx=5, pady=2)

        df_frame = ttk.LabelFrame(frame, text="Diffusion Forcing Training"); df_frame.pack(fill=tk.X, pady=5)
        ttk.Label(df_frame, text="Noise prob:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.df_noise_prob_var = tk.DoubleVar(value=0.5)
        ttk.Scale(df_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL, variable=self.df_noise_prob_var).grid(row=0, column=1, padx=5, pady=2, sticky=tk.W)
        ttk.Label(df_frame, text="Noise range:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.df_noise_min_var = tk.DoubleVar(value=0.05)
        ttk.Entry(df_frame, textvariable=self.df_noise_min_var, width=8).grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        self.df_noise_max_var = tk.DoubleVar(value=0.3)
        ttk.Entry(df_frame, textvariable=self.df_noise_max_var, width=8).grid(row=1, column=2, sticky=tk.W, padx=5, pady=2)

        key_frame = ttk.LabelFrame(frame, text="Button → Key Mapping (only mapped buttons are used for training)")
        key_frame.pack(fill=tk.X, pady=5)
        self.key_map_frame = ttk.Frame(key_frame)
        self.key_map_frame.pack(fill=tk.X, padx=5, pady=5)
        self._rebuild_key_mapping_ui()

    def setup_inference_tab(self, parent):
        frame = ttk.Frame(parent); frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.inference_canvas = tk.Canvas(frame, width=512, height=512, bg='black')
        self.inference_canvas.pack(side=tk.LEFT, padx=10)
        self.inference_canvas.bind('<Button-1>', lambda e: self.inference_canvas.focus_set())

        panel = ttk.Frame(frame); panel.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        self.inference_status = ttk.Label(panel, text="Ready"); self.inference_status.pack(anchor=tk.W, pady=5)

        # --- Mouse Control Section ---
        mouse_frame = ttk.LabelFrame(panel, text="Physical Mouse Control"); mouse_frame.pack(fill=tk.X, pady=5)
        self.use_mouse_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(mouse_frame, text="Use Physical Mouse (requires pynput)", 
                        variable=self.use_mouse_var).pack(anchor=tk.W, padx=5, pady=2)
        
        ttk.Label(mouse_frame, text="Sensitivity:").pack(anchor=tk.W, padx=5, pady=(5, 0))
        self.mouse_sens_var = tk.DoubleVar(value=1.0)
        sens_label = ttk.Label(mouse_frame, text="1.00x")
        sens_label.pack(anchor=tk.W, padx=5)
        def on_sens_change(val): sens_label.config(text=f"{float(val):.2f}x")
        ttk.Scale(mouse_frame, from_=0.1, to=5.0, orient=tk.HORIZONTAL, 
                  variable=self.mouse_sens_var, command=on_sens_change).pack(fill=tk.X, padx=5, pady=2)
        if not HAS_PYNPUT_MOUSE:
            ttk.Label(mouse_frame, text="(pynput not installed)", foreground="red").pack(anchor=tk.W, padx=5)
            self.use_mouse_var.set(False)
        # ---------------------------

        wait_frame = ttk.LabelFrame(panel, text="Frame Control"); wait_frame.pack(fill=tk.X, pady=5)
        self.frame_wait_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(wait_frame, text="Frame wait (step per input)", variable=self.frame_wait_var).pack(anchor=tk.W, padx=5, pady=2)
        ttk.Button(wait_frame, text="Step (0 action)", command=self.step_one_frame).pack(fill=tk.X, padx=5, pady=2)

        solver_frame = ttk.LabelFrame(panel, text="ODE Solver"); solver_frame.pack(fill=tk.X, pady=5)
        self.solver_var = tk.StringVar(value="Euler")
        for name in ("Euler", "Heun", "Midpoint"):
            ttk.Radiobutton(solver_frame, text=name, variable=self.solver_var, value=name).pack(anchor=tk.W, padx=5, pady=2)

        steps_frame = ttk.LabelFrame(panel, text="Inference Steps"); steps_frame.pack(fill=tk.X, pady=5)
        self.num_steps_var = tk.IntVar(value=10)
        steps_label = ttk.Label(steps_frame, text="Steps = 10"); steps_label.pack(anchor=tk.W, padx=5)
        def on_steps_change(val): steps_label.config(text=f"Steps = {int(float(val))}")
        ttk.Scale(steps_frame, from_=1, to=50, orient=tk.HORIZONTAL, variable=self.num_steps_var, command=on_steps_change).pack(fill=tk.X, padx=5, pady=2)

        cfg_frame = ttk.LabelFrame(panel, text="Classifier-Free Guidance"); cfg_frame.pack(fill=tk.X, pady=5)
        self.cfg_scale_var = tk.DoubleVar(value=1.0)
        cfg_label = ttk.Label(cfg_frame, text="CFG = 1.00"); cfg_label.pack(anchor=tk.W, padx=5)
        def on_cfg_change(val): cfg_label.config(text=f"CFG = {float(val):.2f}")
        ttk.Scale(cfg_frame, from_=1.0, to=5.0, orient=tk.HORIZONTAL, variable=self.cfg_scale_var, command=on_cfg_change).pack(fill=tk.X, padx=5, pady=2)

        df_frame = ttk.LabelFrame(panel, text="Diffusion Forcing (Inference)"); df_frame.pack(fill=tk.X, pady=5)
        self.context_noise_var = tk.DoubleVar(value=0.1)
        noise_label = ttk.Label(df_frame, text="Context noise = 0.10"); noise_label.pack(anchor=tk.W, padx=5)
        def on_noise_change(val): noise_label.config(text=f"Context noise = {float(val):.2f}")
        ttk.Scale(df_frame, from_=0.0, to=1.0, orient=tk.HORIZONTAL, variable=self.context_noise_var, command=on_noise_change).pack(fill=tk.X, padx=5, pady=2)

        ttk.Button(panel, text="Start Dream", command=self.start_inference).pack(fill=tk.X, pady=2)
        ttk.Button(panel, text="Stop Dream", command=self.stop_inference).pack(fill=tk.X, pady=2)
        ttk.Button(panel, text="Reset Dream", command=self.reset_inference).pack(fill=tk.X, pady=2)
        self._render_inference_blank()

    def _render_inference_blank(self):
        blank = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.display_frame(blank, self.inference_canvas, 'inference_photo')

    # ---------- Key mapping ----------
    def _rebuild_key_mapping_ui(self):
        for w in self.key_map_frame.winfo_children(): w.destroy()
        all_names = self._global_all_names()
        if not all_names:
            ttk.Label(self.key_map_frame, text="(No buttons yet — add a dataset first.)", foreground="gray").pack(anchor=tk.W)
            return
        header = ttk.Frame(self.key_map_frame); header.pack(fill=tk.X, pady=(0, 2))
        ttk.Label(header, text="Button", width=22).pack(side=tk.LEFT)
        ttk.Label(header, text="Key").pack(side=tk.LEFT, padx=6)
        for name in all_names:
            row = ttk.Frame(self.key_map_frame); row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=name, width=22).pack(side=tk.LEFT)
            var = tk.StringVar(value=self.button_to_key.get(name, ""))
            combo = ttk.Combobox(row, textvariable=var, values=KEY_CHOICES, state='readonly', width=16)
            combo.pack(side=tk.LEFT, padx=6)
            combo.bind('<<ComboboxSelected>>', lambda e, n=name, v=var: self._set_button_key(n, v.get()))

    def _set_button_key(self, name, key):
        self.button_to_key[name] = key

    # ---------- Global action layout ----------
    def _global_unfiltered_button_names(self):
        names = set()
        for g in self.games: names |= set(g.button_names)
        return sorted(names)

    def _global_real_button_names(self):
        # Only include buttons that have a key mapped to them
        all_names = self._global_unfiltered_button_names()
        return sorted([n for n in all_names if self.button_to_key.get(n, "")])

    def _global_has_mouse(self):
        return any(g.has_mouse for g in self.games)

    def _global_all_names(self):
        # For UI: show all buttons so user can map them
        names = self._global_unfiltered_button_names()
        if self._global_has_mouse():
            names = names + ['Mouse Up', 'Mouse Down', 'Mouse Left', 'Mouse Right']
        return names

    def _global_action_dim(self):
        return (2 if self._global_has_mouse() else 0) + max(1, len(self._global_real_button_names()))

    def _sync_button_keys(self):
        new_map = {name: self.button_to_key.get(name, "") for name in self._global_all_names()}
        self.button_to_key = new_map
        self._rebuild_key_mapping_ui()

    # ---------- Game management ----------
    def _refresh_game_tree(self):
        self.game_tree.delete(*self.game_tree.get_children())
        for i, g in enumerate(self.games):
            end = "end" if g.end_frame is None else str(g.end_frame)
            self.game_tree.insert("", "end", iid=str(i), values=(
                g.name, g.source_type.replace('_', ' ').title(),
                f"{g.start_frame}–{end}", g.stride, len(g.frames_data),
                "Yes" if g.has_mouse else "No",
                ", ".join(g.button_names) if g.button_names else "(none)"))
        if 0 <= self.current_game_idx < len(self.games):
            iid = str(self.current_game_idx)
            if self.game_tree.exists(iid):
                self.game_tree.selection_set(iid)
                self.game_tree.focus(iid)

    def _on_game_tree_select(self, _event=None):
        sel = self.game_tree.selection()
        if not sel: return
        idx = int(sel[0])
        if 0 <= idx < len(self.games): self._set_current_game(idx)

    def _set_current_game(self, idx):
        self.current_game_idx = idx
        self.current_game = self.games[idx]
        self._playback_running = False
        self._render_record_view()
        self.playback_status.config(text=self.current_game.status_text())

    def selected_game_index(self):
        sel = self.game_tree.selection()
        if not sel: return None
        try: return int(sel[0])
        except ValueError: return None

    def add_dataset(self):
        def on_add(src, meta, stype, img_k, mdx_k, mdy_k, keys_k, start, end, stride):
            log(f"Loading dataset: type={stype} src={src} meta={meta} "
                f"keys=(img={img_k}, mdx={mdx_k}, mdy={mdy_k}, keys={keys_k}) "
                f"range={start}–{end} stride={stride}")
            try:
                g = LoadedGame(src, meta, stype, self.img_size, img_k, mdx_k, mdy_k, keys_k, start, end, stride)
            except Exception as e:
                log(f"Load FAILED: {e}")
                messagebox.showerror("Load failed", str(e))
                return
            self.games.append(g)
            log(f"Dataset '{g.name}' added successfully ({len(g.frames_data)} frames).")
            self._sync_button_keys()
            self._refresh_game_tree()
            self._set_current_game(len(self.games) - 1)
            self._update_dataset_info()
        AddDatasetDialog(self.root, self.img_size, on_add)

    def edit_selected_game(self):
        idx = self.selected_game_index()
        if idx is None:
            messagebox.showinfo("Select a dataset", "Pick a dataset in the list first.")
            return
        EditDatasetDialog(self.root, self.games[idx], on_save=self._on_game_edited)

    def _on_game_edited(self):
        self._refresh_game_tree()
        self._update_dataset_info()
        if 0 <= self.current_game_idx < len(self.games):
            self._render_record_view()
            self.playback_status.config(text=self.games[self.current_game_idx].status_text())

    def remove_selected_game(self):
        idx = self.selected_game_index()
        if idx is None: return
        log(f"Removing dataset '{self.games[idx].name}'")
        del self.games[idx]
        if self.current_game_idx >= len(self.games): self.current_game_idx = len(self.games) - 1
        self._sync_button_keys()
        self._refresh_game_tree()
        self._update_dataset_info()
        if 0 <= self.current_game_idx < len(self.games):
            self._set_current_game(self.current_game_idx)
        else:
            self.current_game = None
            self.playback_status.config(text="(no dataset)")
            self._render_record_view()

    def clear_all_games(self):
        if not self.games: return
        if not messagebox.askyesno("Clear all", "Remove all loaded datasets?"): return
        log("Clearing all datasets")
        self.games = []
        self.current_game_idx = -1
        self.current_game = None
        self.button_to_key = {}
        self._rebuild_key_mapping_ui()
        self._refresh_game_tree()
        self._update_dataset_info()
        self.playback_status.config(text="(no dataset)")
        self._render_record_view()

    # ---------- Playback ----------
    def toggle_playback(self):
        if self.current_game is None or not self.current_game.frames_data:
            messagebox.showinfo("No dataset", "Select a dataset first.")
            return
        self._playback_running = not self._playback_running
        if self._playback_running: self._playback_tick()

    def reset_playback(self):
        if self.current_game is None: return
        self._playback_running = False
        self.current_game.reset()
        self._render_record_view()
        self.playback_status.config(text=self.current_game.status_text())

    def _playback_tick(self):
        if not self._playback_running: return
        if self.current_game is None or not self.current_game.frames_data:
            self._playback_running = False; return
        self.display_frame(self.current_game.render(), self.record_canvas, 'record_photo')
        self.playback_status.config(text=self.current_game.status_text())
        self.current_game.current_idx = (self.current_game.current_idx + 1) % len(self.current_game.frames_data)
        
        base_interval = 40
        try:
            speed = float(self.playback_speed_var.get())
            if speed <= 0: speed = 1.0
        except:
            speed = 1.0
        interval = max(10, int(base_interval / speed))
        self.root.after(interval, self._playback_tick)

    # ---------- Dataset info / concat ----------
    def _update_dataset_info(self):
        if not self.games:
            self.dataset_info.config(text="(no datasets loaded)")
            return
        total = sum(len(g.frames_data) for g in self.games)
        names = self._global_real_button_names()
        has_mouse = self._global_has_mouse()
        self.dataset_info.config(text="\n".join([
            f"Total processed frames: {total}",
            f"Action dim (global): {self._global_action_dim()}",
            f"Mouse control: {'Yes' if has_mouse else 'No'}",
            f"Buttons (mapped): {', '.join(names) if names else '(none)'}"]))

    def _build_concat_data(self):
        names = self._global_real_button_names()
        has_mouse = self._global_has_mouse()
        action_dim = (2 if has_mouse else 0) + max(1, len(names))
        name_to_idx = {n: i for i, n in enumerate(names)}
        frames_all, actions_all, segment_starts = [], [], []
        for g in self.games:
            if not g.frames_data: continue
            segment_starts.append(len(frames_all))
            g_off = 2 if g.has_mouse else 0
            for frame, act in zip(g.frames_data, g.actions_data):
                new_act = np.zeros(action_dim, dtype=np.float32)
                offset = 2 if has_mouse else 0
                if has_mouse and g.has_mouse:
                    new_act[0], new_act[1] = act[0], act[1]
                for j, name in enumerate(g.button_names):
                    if act[g_off + j] > 0.5 and name in name_to_idx:
                        new_act[offset + name_to_idx[name]] = 1.0
                frames_all.append(frame)
                actions_all.append(new_act)
        if not frames_all:
            return [], np.zeros((0, action_dim), dtype=np.float32), [], names
        return frames_all, np.stack(actions_all), segment_starts, names

    # ---------- Mouse Listener for Inference ----------
    def _on_mouse_move_inference(self, x, y):
        if not self.mouse_inference_active:
            return
        if self.last_mouse_x is not None and self.last_mouse_y is not None:
            dx = x - self.last_mouse_x
            dy = y - self.last_mouse_y
            self.mouse_inference_dx += dx
            self.mouse_inference_dy += dy
        self.last_mouse_x = x
        self.last_mouse_y = y

    def _start_mouse_listener(self):
        if not HAS_PYNPUT_MOUSE or not self.use_mouse_var.get():
            return
        self.mouse_inference_active = True
        self.mouse_inference_dx = 0.0
        self.mouse_inference_dy = 0.0
        self.last_mouse_x = None
        self.last_mouse_y = None
        try:
            self.mouse_listener = MouseListener(on_move=self._on_mouse_move_inference)
            self.mouse_listener.daemon = True
            self.mouse_listener.start()
            log("[Inference] Physical mouse listener started")
        except Exception as e:
            log(f"[Inference] Failed to start mouse listener: {e}")
            self.use_mouse_var.set(False)

    def _stop_mouse_listener(self):
        if self.mouse_listener is not None:
            self.mouse_listener.stop()
            self.mouse_listener = None
        self.mouse_inference_active = False
        self.last_mouse_x = None
        self.last_mouse_y = None

    # ---------- Key input ----------
    def on_key_press(self, event):
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox)): return
        ks = event.keysym
        if len(ks) == 1 and ks.isalpha(): ks = ks.lower()
        self.keys[ks] = True
        if ks in ('Up', 'Down', 'Left', 'Right', 'space'): return "break"

    def on_key_release(self, event):
        focused = self.root.focus_get()
        if isinstance(focused, (tk.Entry, ttk.Entry, ttk.Combobox)): return
        ks = event.keysym
        if len(ks) == 1 and ks.isalpha(): ks = ks.lower()
        self.keys[ks] = False
        if ks in ('Up', 'Down', 'Left', 'Right', 'space'): return "break"

    def _read_global_action(self):
        real_names = self._global_real_button_names()
        has_mouse = self._global_has_mouse()
        action_dim = (2 if has_mouse else 0) + max(1, len(real_names))
        action = np.zeros(action_dim, dtype=np.float32)
        
        offset = 0
        if has_mouse:
            if self.mouse_inference_active and self.use_mouse_var.get():
                sens = float(self.mouse_sens_var.get())
                action[0] = self.mouse_inference_dx * sens
                action[1] = self.mouse_inference_dy * sens
                self.mouse_inference_dx = 0.0
                self.mouse_inference_dy = 0.0
            else:
                if self.keys.get(self.button_to_key.get('Mouse Up', '')): action[1] -= 10.0
                if self.keys.get(self.button_to_key.get('Mouse Down', '')): action[1] += 10.0
                if self.keys.get(self.button_to_key.get('Mouse Left', '')): action[0] -= 10.0
                if self.keys.get(self.button_to_key.get('Mouse Right', '')): action[0] += 10.0
            offset = 2
            
        for i, name in enumerate(real_names):
            key = self.button_to_key.get(name)
            if key and self.keys.get(key):
                action[offset + i] = 1.0
        return action

    def _global_zero_action(self):
        return np.zeros(self._global_action_dim(), dtype=np.float32)

    # ---------- Rendering ----------
    def _render_record_view(self):
        if self.current_game is not None: frame = self.current_game.render()
        else: frame = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        self.display_frame(frame, self.record_canvas, 'record_photo')

    def display_frame(self, frame, canvas, photo_attr, size=512):
        img = Image.fromarray(frame).resize((size, size), Image.NEAREST)
        photo = ImageTk.PhotoImage(img)
        setattr(self, photo_attr, photo)
        canvas.delete("frame")
        canvas.create_image(0, 0, anchor=tk.NW, image=photo, tags="frame")

    def _make_compare_grid(self, left_t, right_t, size=128):
        left = left_t.detach().cpu().permute(0, 2, 3, 1).numpy()
        right = right_t.detach().cpu().permute(0, 2, 3, 1).numpy()
        n = left.shape[0]
        grid = np.zeros((n * size, 2 * size, 3), dtype=np.uint8)
        for i in range(n):
            l = (left[i] * 255).clip(0, 255).astype(np.uint8)
            r = (right[i] * 255).clip(0, 255).astype(np.uint8)
            grid[i * size:(i + 1) * size, :size] = np.array(Image.fromarray(l).resize((size, size), Image.NEAREST))
            grid[i * size:(i + 1) * size, size:] = np.array(Image.fromarray(r).resize((size, size), Image.NEAREST))
        return Image.fromarray(grid)

    def _preview_schedule(self, epochs):
        freq = 5 if epochs >= 5 else 1
        return lambda epoch: epoch == 0 or (epoch + 1) % freq == 0 or epoch == epochs - 1

    # ---------- VAE ----------
    def init_vae(self):
        base_ch = self.vae_base_var.get()
        latent_ch = self.vae_latent_ch_var.get()
        latent_size = self.vae_latent_size_var.get()
        img_size = int(self.img_size_var.get())
        use_coordconv = self.vae_coordconv_var.get()
        if img_size % latent_size != 0:
            messagebox.showerror("Error", f"img_size {img_size} must be divisible by latent_size {latent_size}.")
            return
        self.img_size = img_size
        self.vae = SpatialVAE(in_channels=3, base_channels=base_ch, latent_channels=latent_ch,
                              latent_size=latent_size, img_size=img_size, use_coordconv=use_coordconv).to(self.device)
        n_params = sum(p.numel() for p in self.vae.parameters())
        log(f"VAE initialized: latent={latent_ch}x{latent_size}x{latent_size}, img={img_size}, params={n_params:,}")
        self.vae_status.config(text=f"VAE initialized (latent={latent_ch}x{latent_size}x{latent_size}, size={img_size})")
        self.vae_config_label.config(text=f"params={n_params:,}")
        if self.wm is not None and (self.wm.latent_channels != latent_ch or self.wm.latent_size != latent_size):
            self.wm = None
            self.wm_status.config(text="Not initialized (reinit WM)")

    def start_vae_training(self):
        if self.vae is None:
            messagebox.showerror("Error", "Initialize VAE weights first.")
            return
        frames_list = []
        for g in self.games: frames_list.extend(g.frames_data)
        if len(frames_list) < 20:
            messagebox.showerror("Error", "Need at least 20 frames across all datasets.")
            return
        if self.vae_stop_event is not None: self.vae_stop_event.set()
        epochs = self.vae_epochs_var.get()
        lr = self.vae_lr_var.get()
        kl_weight = float(self.vae_kl_var.get())
        size = self.vae.img_size
        log(f"VAE training start: {len(frames_list)} frames, epochs={epochs}, lr={lr}, kl={kl_weight}")
        frames_np = np.stack([to_vae_size(f, size) for f in frames_list]).astype(np.float32) / 255.0
        frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous()
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(frames_t), batch_size=32, shuffle=True)
        preview_rng = np.random.RandomState(42)
        preview_idx = preview_rng.choice(len(frames_t), min(4, len(frames_t)), replace=False)
        preview_frames_cpu = frames_t[preview_idx]
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=lr)
        stop_event = threading.Event()
        self.vae_stop_event = stop_event
        q = queue.Queue(); self.vae_queue = q
        vae = self.vae
        should_preview = self._preview_schedule(epochs)

        def train():
            vae.train()
            for epoch in range(epochs):
                if stop_event.is_set(): q.put(('done', True)); return
                total_loss = 0
                for batch in loader:
                    x = batch[0].to(self.device)
                    recon, z = vae(x)
                    recon_loss = torch.nn.functional.mse_loss(recon, x)
                    kl_loss = 0.5 * torch.mean(z.pow(2)) if kl_weight > 0 else 0
                    loss = recon_loss + kl_weight * kl_loss
                    optimizer.zero_grad(); loss.backward(); optimizer.step()
                    total_loss += loss.item()
                avg_loss = total_loss / len(loader)
                log(f"[VAE] epoch {epoch + 1}/{epochs} loss={avg_loss:.4f}")
                q.put(('progress', epoch + 1, epochs, avg_loss))
                if should_preview(epoch):
                    vae.eval()
                    pv = preview_frames_cpu.to(self.device)
                    with torch.no_grad(): recon_pv, _ = vae(pv)
                    q.put(('preview', self._make_compare_grid(pv, recon_pv)))
                    vae.train()
            vae.eval(); q.put(('done', False))

        threading.Thread(target=train, daemon=True).start()
        self.poll_vae_queue()

    def stop_vae_training(self):
        if self.vae_stop_event is not None: self.vae_stop_event.set()

    def poll_vae_queue(self):
        q = self.vae_queue
        if q is None: return
        try:
            while True:
                msg = q.get_nowait()
                if msg[0] == 'progress':
                    _, epoch, total, loss = msg
                    self.vae_progress['value'] = epoch / total * 100
                    self.vae_status.config(text=f"Epoch {epoch}/{total}  Loss: {loss:.4f}")
                elif msg[0] == 'preview':
                    img = msg[1]
                    self.vae_photo = ImageTk.PhotoImage(img)
                    self.vae_canvas.delete("all")
                    self.vae_canvas.config(width=img.width, height=img.height)
                    self.vae_canvas.create_image(0, 0, anchor=tk.NW, image=self.vae_photo)
                elif msg[0] == 'done':
                    if msg[1]: self.vae_status.config(text="Stopped")
                    else:
                        self.vae_progress['value'] = 100
                        self.vae_status.config(text="Training complete!")
                    return
        except queue.Empty: pass
        self.root.after(100, self.poll_vae_queue)

    def save_vae(self):
        if self.vae is None:
            messagebox.showinfo("Info", "No VAE to save. Initialize first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pt", filetypes=[("PyTorch", "*.pt")])
        if not path: return
        torch.save({'config': self.vae.get_config(), 'state_dict': self.vae.state_dict()}, path)
        log(f"[VAE] saved to {path}")
        messagebox.showinfo("Saved", f"VAE saved to {path}")

    def load_vae(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path: return
        try:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            self.vae = SpatialVAE(**ck['config']).to(self.device)
            self.vae.load_state_dict(ck['state_dict'])
            self.vae.eval()
            cfg = ck['config']
            log(f"[VAE] loaded from {path}")
            self.vae_status.config(text=f"VAE loaded (latent={cfg['latent_channels']}x{cfg['latent_size']}x{cfg['latent_size']})")
            if self.wm is not None and (self.wm.latent_channels != cfg['latent_channels'] or self.wm.latent_size != cfg['latent_size']):
                self.wm = None
                self.wm_status.config(text="Not initialized (reinit WM)")
        except Exception as e:
            log(f"[VAE] load FAILED: {e}")
            messagebox.showerror("Error", f"Failed to load VAE: {e}")

    # ---------- WM ----------
    def init_wm(self):
        if self.vae is None:
            messagebox.showerror("Error", "Initialize VAE first.")
            return
        num_context = self.num_context_var.get()
        hidden_ch = self.wm_hidden_var.get()
        num_blocks = self.wm_blocks_var.get()
        cfg_dropout = float(self.cfg_dropout_var.get())
        action_dim = self._global_action_dim()
        use_coordconv = self.wm_coordconv_var.get()
        self.wm = ResConvFlowModel(
            latent_channels=self.vae.latent_channels, latent_size=self.vae.latent_size,
            action_dim=action_dim, num_context=num_context, hidden_channels=hidden_ch,
            num_blocks=num_blocks, cfg_dropout=cfg_dropout, use_coordconv=use_coordconv).to(self.device)
        n_params = sum(p.numel() for p in self.wm.parameters() if p.requires_grad)
        log(f"[WM] initialized: context={num_context} hidden={hidden_ch} blocks={num_blocks} act_dim={action_dim} params={n_params:,}")
        self.wm_status.config(text=f"WM initialized (context={num_context}, act={action_dim})")
        self.wm_config_label.config(
            text=f"context={num_context} hidden={hidden_ch} blocks={num_blocks} act_dim={action_dim} params={n_params:,}")

    def start_wm_training(self):
        if self.vae is None or self.wm is None:
            messagebox.showerror("Error", "Initialize VAE and WM first.")
            return
        if self.wm.action_dim != self._global_action_dim():
            messagebox.showerror("Error",
                f"WM action_dim={self.wm.action_dim} ≠ dataset action_dim={self._global_action_dim()}. Reinitialize WM.")
            return
        frames_list, actions_arr, segment_starts, button_names = self._build_concat_data()
        if len(frames_list) < 20:
            messagebox.showerror("Error", "Need at least 20 transitions across all datasets.")
            return
        epochs = self.wm_epochs_var.get()
        lr = self.wm_lr_var.get()
        num_context = self.wm.num_context
        if self.wm_stop_event is not None: self.wm_stop_event.set()
        log(f"[WM] training start: {len(frames_list)} frames, {len(self.games)} segments, "
            f"context={num_context}, epochs={epochs}, lr={lr}")
        self.vae.eval()
        size = self.vae.img_size
        frames_np = np.stack([to_vae_size(f, size) for f in frames_list]).astype(np.float32) / 255.0
        frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous()
        latents = []
        with torch.no_grad():
            for i in range(0, len(frames_t), 64):
                latents.append(self.vae.encode(frames_t[i:i + 64].to(self.device)).cpu())
        latents = torch.cat(latents)
        actions_t = torch.from_numpy(actions_arr.astype(np.float32))
        dataset = FlowDataset(latents, actions_t, num_context=num_context, segment_starts=segment_starts)
        if len(dataset) == 0:
            messagebox.showerror("Error", "No valid windows — datasets too short for context length.")
            return
        log(f"[WM] encoded latents {tuple(latents.shape)}, {len(dataset)} training windows")
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
        boundaries = list(segment_starts) + [len(frames_t)]
        valid_transitions = []
        for i in range(len(boundaries) - 1):
            for s in range(boundaries[i] + num_context, boundaries[i + 1]):
                valid_transitions.append(s)
        if not valid_transitions: valid_transitions = [num_context]
        preview_rng = np.random.RandomState(42)
        preview_idx = preview_rng.choice(valid_transitions, min(4, len(valid_transitions)), replace=False)
        preview_context_cpu, preview_action_cpu, preview_target_cpu, preview_next_raw_cpu = [], [], [], []
        for idx in preview_idx:
            preview_context_cpu.append(latents[idx - num_context:idx])
            preview_action_cpu.append(actions_t[idx - 1])
            preview_target_cpu.append(latents[idx])
            preview_next_raw_cpu.append(frames_t[idx])
        preview_context_cpu = torch.stack(preview_context_cpu)
        preview_action_cpu = torch.stack(preview_action_cpu)
        preview_target_cpu = torch.stack(preview_target_cpu)
        preview_next_raw_cpu = torch.stack(preview_next_raw_cpu)
        optimizer = torch.optim.Adam(self.wm.parameters(), lr=lr)
        stop_event = threading.Event()
        self.wm_stop_event = stop_event
        q = queue.Queue(); self.wm_queue = q
        wm = self.wm; vae = self.vae
        should_preview = self._preview_schedule(epochs)
        df_noise_prob = float(self.df_noise_prob_var.get())
        df_noise_min = float(self.df_noise_min_var.get())
        df_noise_max = float(self.df_noise_max_var.get())

        def train():
            wm.train()
            for epoch in range(epochs):
                if stop_event.is_set(): q.put(('done', True)); return
                total_loss = 0
                for batch in loader:
                    z_context, action, z_target = [b.to(self.device) for b in batch]
                    B = z_target.shape[0]
                    t = torch.rand(B, device=self.device)
                    noise = torch.randn_like(z_target)
                    z_noisy = (1 - t.view(-1, 1, 1, 1)) * z_target + t.view(-1, 1, 1, 1) * noise
                    v_target = noise - z_target
                    context_noise = random.uniform(df_noise_min, df_noise_max) if random.random() < df_noise_prob else 0.0
                    v_pred = wm(z_noisy, t, z_context, action, context_noise_level=context_noise)
                    loss = torch.nn.functional.mse_loss(v_pred, v_target)
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                    optimizer.step(); total_loss += loss.item()
                avg_loss = total_loss / len(loader)
                log(f"[WM] epoch {epoch + 1}/{epochs} loss={avg_loss:.4f}")
                q.put(('progress', epoch + 1, epochs, avg_loss))
                if should_preview(epoch):
                    wm.eval()
                    pc = preview_context_cpu.to(self.device)
                    pa = preview_action_cpu.to(self.device)
                    pnext = preview_next_raw_cpu.to(self.device)
                    z_init = torch.randn_like(preview_target_cpu).to(self.device)
                    with torch.no_grad():
                        z_pred = euler_solver(wm, z_init, pc, pa, 10, 1.0, self.device, context_noise=0.0)
                        pred_frames = vae.decode(z_pred)
                    q.put(('preview', self._make_compare_grid(pnext, pred_frames)))
                    wm.train()
            wm.eval(); q.put(('done', False))

        threading.Thread(target=train, daemon=True).start()
        self.poll_wm_queue()

    def stop_wm_training(self):
        if self.wm_stop_event is not None: self.wm_stop_event.set()

    def poll_wm_queue(self):
        q = self.wm_queue
        if q is None: return
        try:
            while True:
                msg = q.get_nowait()
                if msg[0] == 'progress':
                    _, epoch, total, loss = msg
                    self.wm_progress['value'] = epoch / total * 100
                    self.wm_status.config(text=f"Epoch {epoch}/{total}  Loss: {loss:.4f}")
                elif msg[0] == 'preview':
                    img = msg[1]
                    self.wm_photo = ImageTk.PhotoImage(img)
                    self.wm_canvas.delete("all")
                    self.wm_canvas.config(width=img.width, height=img.height)
                    self.wm_canvas.create_image(0, 0, anchor=tk.NW, image=self.wm_photo)
                elif msg[0] == 'done':
                    if msg[1]: self.wm_status.config(text="Stopped")
                    else:
                        self.wm_progress['value'] = 100
                        self.wm_status.config(text="Training complete!")
                    return
        except queue.Empty: pass
        self.root.after(100, self.poll_wm_queue)

    def save_wm(self):
        if self.wm is None:
            messagebox.showinfo("Info", "No WM to save. Initialize first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".pt", filetypes=[("PyTorch", "*.pt")])
        if not path: return
        torch.save({'config': self.wm.get_config(), 'state_dict': self.wm.state_dict()}, path)
        log(f"[WM] saved to {path}")
        messagebox.showinfo("Saved", f"WM saved to {path}")

    def load_wm(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pt")])
        if not path: return
        try:
            ck = torch.load(path, map_location=self.device, weights_only=False)
            cfg = ck['config']
            current_dim = self._global_action_dim()
            if cfg['action_dim'] != current_dim:
                messagebox.showerror("Action mismatch",
                    f"WM trained with action_dim={cfg['action_dim']} but current datasets need {current_dim}.")
                return
            self.wm = ResConvFlowModel(**cfg).to(self.device)
            self.wm.load_state_dict(ck['state_dict'])
            self.wm.eval()
            log(f"[WM] loaded from {path}")
            self.wm_status.config(text=f"WM loaded (context={cfg['num_context']}, act={cfg['action_dim']})")
        except Exception as e:
            log(f"[WM] load FAILED: {e}")
            messagebox.showerror("Error", f"Failed to load WM: {e}")

    # ---------- Inference ----------
    def _encode_frame_to_z(self):
        if self.current_game is None: return False
        size = self.vae.img_size
        frame = to_vae_size(self.current_game.render(), size)
        frame_t = (torch.from_numpy(frame.astype(np.float32) / 255.0)
                   .permute(2, 0, 1).contiguous().unsqueeze(0).to(self.device))
        with torch.no_grad():
            return self.vae.encode(frame_t).squeeze(0)

    def start_inference(self):
        if self.vae is None or self.wm is None:
            messagebox.showerror("Error", "Load/init VAE and WM first.")
            return
        if self.current_game is None:
            messagebox.showerror("Error", "Select a dataset first (Dataset tab).")
            return
        if self.inference_running: return
        if self.wm.action_dim != self._global_action_dim():
            messagebox.showerror("Error",
                f"WM action_dim={self.wm.action_dim} ≠ dataset action_dim={self._global_action_dim()}.")
            return
        self._playback_running = False
        self.vae.eval(); self.wm.eval()
        self.advance_one_frame = False
        num_context = self.wm.num_context
        self.z_context_buffer = []
        orig_idx = self.current_game.current_idx
        for i in range(num_context):
            self.current_game.current_idx = max(0, orig_idx - num_context + i)
            z = self._encode_frame_to_z()
            if z is not False: self.z_context_buffer.append(z)
        self.current_game.current_idx = orig_idx
        if len(self.z_context_buffer) < num_context:
            messagebox.showerror("Error", f"Need at least {num_context} frames for context.")
            return
            
        self._start_mouse_listener()
        
        self.inference_running = True
        solver = self.solver_var.get()
        num_steps = int(self.num_steps_var.get())
        cfg_scale = float(self.cfg_scale_var.get())
        context_noise = float(self.context_noise_var.get())
        log(f"[Inference] dream started: solver={solver} steps={num_steps} cfg={cfg_scale:.2f} ctx_noise={context_noise:.2f} mouse={self.use_mouse_var.get()}")
        self.inference_status.config(
            text=f"Dreaming ({solver}, {num_steps} steps, CFG={cfg_scale:.2f}, noise={context_noise:.2f})")
        self.inference_tick()

    def stop_inference(self):
        if self.inference_running: log("[Inference] dream stopped")
        self.inference_running = False
        self._stop_mouse_listener()
        self.inference_status.config(text="Stopped")

    def reset_inference(self):
        if self.vae is None or self.wm is None or self.current_game is None: return
        self.vae.eval(); self.wm.eval()
        self.z_context_buffer = None
        self._stop_mouse_listener()
        log("[Inference] dream reset")
        self.inference_status.config(text="Dream reset")

    def step_one_frame(self):
        self.advance_one_frame = True

    def inference_tick(self):
        if not self.inference_running: return
        if self.frame_wait_var.get():
            action = self._read_global_action()
            if not action.any() and not self.advance_one_frame:
                self.root.after(30, self.inference_tick)
                return
            if self.advance_one_frame:
                action = self._global_zero_action()
                self.advance_one_frame = False
        else:
            action = self._read_global_action()
        a_t = torch.from_numpy(np.asarray(action, dtype=np.float32)).unsqueeze(0).to(self.device)
        num_context = self.wm.num_context
        z_context = torch.stack(self.z_context_buffer[-num_context:]).unsqueeze(0).to(self.device)
        solver = self.solver_var.get()
        num_steps = int(self.num_steps_var.get())
        cfg_scale = float(self.cfg_scale_var.get())
        context_noise = float(self.context_noise_var.get())
        z_init = torch.randn(1, self.vae.latent_channels, self.vae.latent_size, self.vae.latent_size, device=self.device)
        with torch.no_grad():
            if solver == "Heun":
                z_pred = heun_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            elif solver == "Midpoint":
                z_pred = midpoint_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            else:
                z_pred = euler_solver(self.wm, z_init, z_context, a_t, num_steps, cfg_scale, self.device, context_noise=context_noise)
            recon = self.vae.decode(z_pred)
        self.z_context_buffer.append(z_pred.squeeze(0).cpu())
        if len(self.z_context_buffer) > num_context * 2:
            self.z_context_buffer = self.z_context_buffer[-num_context:]
        frame = (recon.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        self.display_frame(frame, self.inference_canvas, 'inference_photo')
        self.root.after(50, self.inference_tick)

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
