import tkinter as tk
from tkinter import ttk, filedialog
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image, ImageTk
import os
import threading
import queue
import numpy as np
import multiprocessing
import time
import math
import traceback

# ==================== Neural Network Components ====================
class ConvGRUCell(nn.Module):
    """Lightweight 1D Convolutional GRU for spatial memory"""
    def __init__(self, input_channels, hidden_channels, kernel_size=(1, 3)):
        super().__init__()
        self.hidden_channels = hidden_channels
        padding = (0, kernel_size[1] // 2)
        self.gates = nn.Conv2d(input_channels + hidden_channels, hidden_channels * 2, kernel_size=kernel_size, padding=padding)
        self.out = nn.Conv2d(input_channels + hidden_channels, hidden_channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(x.shape[0], self.hidden_channels, x.shape[2], x.shape[3], device=x.device)
        combined = torch.cat([x, h], dim=1)
        gates = torch.sigmoid(self.gates(combined))
        reset_gate, update_gate = torch.chunk(gates, 2, dim=1)
        combined_out = torch.tanh(self.out(torch.cat([x, reset_gate * h], dim=1)))
        return (1 - update_gate) * h + update_gate * combined_out

class SinusoidalPositionalEncoding(nn.Module):
    """Multi-frequency sinusoidal positional encoding for 2D spatial coordinates"""
    def __init__(self, image_size, pe_channels=4):
        super().__init__()
        self.image_size = image_size
        self.pe_channels = pe_channels
        
        half_c = pe_channels // 2
        freqs = torch.logspace(0, math.log10(max(1, image_size/2)), steps=half_c)
        
        y = torch.arange(image_size).float()
        x = torch.arange(image_size).float()
        
        y_emb = y.unsqueeze(-1) * freqs.unsqueeze(0)
        x_emb = x.unsqueeze(-1) * freqs.unsqueeze(0)
        
        y_pe = torch.stack([torch.sin(y_emb), torch.cos(y_emb)], dim=-1).view(image_size, pe_channels)
        x_pe = torch.stack([torch.sin(x_emb), torch.cos(x_emb)], dim=-1).view(image_size, pe_channels)
        
        y_map = y_pe.unsqueeze(1).expand(-1, image_size, -1)
        x_map = x_pe.unsqueeze(0).expand(image_size, -1, -1)
        
        # Note: Concatenating Y and X maps results in 2 * pe_channels total channels
        pe = torch.cat([y_map, x_map], dim=-1).permute(2, 0, 1) 
        self.register_buffer('pe', pe)
        
    def forward(self, row_idx, batch_size):
        pe_row = self.pe[:, row_idx:row_idx+1, :]
        return pe_row.unsqueeze(0).expand(batch_size, -1, -1, -1)

class NoiseEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        
    def forward(self, sigma):
        if not isinstance(sigma, torch.Tensor):
            sigma = torch.tensor([sigma], device=next(self.parameters()).device)
        if sigma.dim() == 0: sigma = sigma.unsqueeze(0)
        sigma = sigma.unsqueeze(-1).float()
        emb = self.mlp(sigma)
        return emb.unsqueeze(-1).unsqueeze(-1)

def get_num_groups(channels):
    for g in range(8, 0, -1):
        if channels % g == 0: return g
    return 1

class DiffusionForcingRowPredictor(nn.Module):
    def __init__(self, image_size=32, channels=3, hidden_dim=128, num_layers=3, context_rows=3, pe_channels=4, use_recurrent=False):
        super().__init__()
        self.image_size = image_size
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.context_rows = context_rows
        self.use_recurrent = use_recurrent
        self.pe_channels = pe_channels
        
        # FIX: Sinusoidal PE outputs 2 * pe_channels (sin/cos for both X and Y)
        pos_channels = pe_channels * 2
        input_dim = (channels * context_rows) + pos_channels  
        
        self.initial_conv = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)
        self.noise_emb = NoiseEmbedding(hidden_dim)
        
        if use_recurrent:
            self.conv_grus = nn.ModuleList()
            in_ch = hidden_dim
            for _ in range(num_layers):
                self.conv_grus.append(ConvGRUCell(in_ch, hidden_dim))
                in_ch = hidden_dim
            self.blocks = None
        else:
            self.conv_grus = None
            self.blocks = nn.ModuleList()
            for _ in range(num_layers):
                self.blocks.append(nn.Sequential(
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 3), padding=(0, 1)),
                    nn.GroupNorm(get_num_groups(hidden_dim), hidden_dim), nn.SiLU(),
                    nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 3), padding=(0, 1)),
                    nn.GroupNorm(get_num_groups(hidden_dim), hidden_dim), nn.SiLU()
                ))
            
        self.out_conv = nn.Conv2d(hidden_dim, channels, kernel_size=1)
        
    def forward(self, context, pos, noise_sigma, h_list=None):
        x = torch.cat([context, pos], dim=1)
        h = self.initial_conv(x)
        h = h + self.noise_emb(noise_sigma)
        
        if self.use_recurrent:
            if h_list is None:
                h_list = [None] * len(self.conv_grus)
            new_h_list = []
            for i, gru in enumerate(self.conv_grus):
                h = gru(h, h_list[i])
                new_h_list.append(h)
            return torch.tanh(self.out_conv(h)), new_h_list
        else:
            for block in self.blocks:
                h = h + block(h)
            return torch.tanh(self.out_conv(h)), None

# ==================== Dataset ====================
class SimpleImageDataset(Dataset):
    def __init__(self, image_paths, image_size=32):
        self.image_paths = image_paths
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            return self.transform(img)
        except Exception:
            return torch.zeros(3, self.image_size, self.image_size)

# ==================== GUI Application ====================
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Diffusion Forcing Row Predictor")
        self.root.geometry("1200x850")
        
        self.image_paths = []
        self.training = False
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.message_queue = queue.Queue()
        self.preview_queue = queue.Queue()
        
        self.completion_tensor = None
        
        torch.set_num_threads(min(4, multiprocessing.cpu_count()))
        
        self.settings = {
            'image_size': tk.IntVar(value=32),
            'hidden_dim': tk.IntVar(value=128),
            'num_layers': tk.IntVar(value=3),
            'use_recurrent': tk.BooleanVar(value=False), # RESTORED
            'context_rows': tk.IntVar(value=3),
            'tbptt_length': tk.IntVar(value=8),
            'max_train_noise': tk.DoubleVar(value=0.5),
            'gen_context_noise': tk.DoubleVar(value=0.1),
            'batch_size': tk.IntVar(value=16),
            'learning_rate': tk.DoubleVar(value=0.0003),
            'temperature': tk.DoubleVar(value=0.1),
            'generate_interval': tk.IntVar(value=5),
            'num_workers': tk.IntVar(value=0),
            'completion_occ': tk.DoubleVar(value=50.0)
        }
        
        self.setup_gui()
        self.root.after(100, self.process_queues)
        
    def setup_gui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        tabs = ['Dataset', 'Settings', 'Training', 'Inference', 'Completion']
        self.tabs = {name: ttk.Frame(self.notebook) for name in tabs}
        for name, frame in self.tabs.items():
            self.notebook.add(frame, text=name)
            
        self.setup_dataset_tab()
        self.setup_settings_tab()
        self.setup_training_tab()
        self.setup_inference_tab()
        self.setup_completion_tab()

    def setup_dataset_tab(self):
        frame = ttk.Frame(self.tabs['Dataset'], padding=20)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Training Images", font=("Arial", 14, "bold")).pack(pady=(0, 20))
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(fill=tk.X, pady=10)
        ttk.Button(btn_frame, text="Add Images", command=self.add_images).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Clear All", command=self.clear_images).pack(side=tk.LEFT, padx=5)
        
        list_frame = ttk.Frame(frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.image_listbox = tk.Listbox(list_frame, font=("Courier", 10))
        self.image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.image_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.image_listbox.config(yscrollcommand=scrollbar.set)

    def setup_settings_tab(self):
        canvas = tk.Canvas(self.tabs['Settings'])
        scrollbar = ttk.Scrollbar(self.tabs['Settings'], orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        arch_frame = ttk.LabelFrame(scrollable_frame, text="Architecture", padding=15)
        arch_frame.pack(fill=tk.X, pady=10)
        self.add_scale(arch_frame, "Image Size (Requires Re-init):", 'image_size', 16, 128, res=8)
        self.add_scale(arch_frame, "Hidden Dim / Filters:", 'hidden_dim', 32, 256)
        self.add_scale(arch_frame, "Num Layers (Depth):", 'num_layers', 1, 6)
        self.add_scale(arch_frame, "Context Rows (Memory):", 'context_rows', 1, 8)
        # RESTORED TICKBOX
        ttk.Checkbutton(arch_frame, text="Use Recurrent Memory (ConvGRU)", variable=self.settings['use_recurrent']).pack(anchor=tk.W, pady=5)
        
        dyn_frame = ttk.LabelFrame(scrollable_frame, text="Training Dynamics", padding=15)
        dyn_frame.pack(fill=tk.X, pady=10)
        self.add_scale(dyn_frame, "TBPTT Length:", 'tbptt_length', 1, 32)
        self.add_scale(dyn_frame, "Max Training Noise (σ):", 'max_train_noise', 0.0, 1.0, res=0.05)
        self.add_scale(dyn_frame, "Learning Rate:", 'learning_rate', 0.0001, 0.001, res=0.0001)
        self.add_scale(dyn_frame, "Batch Size:", 'batch_size', 1, 32)
        self.add_scale(dyn_frame, "Generate Interval (Epochs):", 'generate_interval', 1, 20)
        
        gen_frame = ttk.LabelFrame(scrollable_frame, text="Generation Stabilization", padding=15)
        gen_frame.pack(fill=tk.X, pady=10)
        ttk.Label(gen_frame, text="Context noise stabilizes long rollouts (Diffusion Forcing trick)", foreground="gray").pack(anchor=tk.W)
        self.add_scale(gen_frame, "Gen Context Noise (Stabilization):", 'gen_context_noise', 0.0, 0.5, res=0.01)
        
        util_frame = ttk.Frame(scrollable_frame)
        util_frame.pack(fill=tk.X, pady=20)
        ttk.Button(util_frame, text="Print Network Parameters", command=self.print_params).pack(pady=5)

    def setup_training_tab(self):
        frame = ttk.Frame(self.tabs['Training'], padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        left = ttk.Frame(frame)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Button(left, text="Initialize Model", command=self.initialize_model).pack(fill=tk.X, pady=5)
        ttk.Button(left, text="Start Training", command=self.start_training).pack(fill=tk.X, pady=5)
        ttk.Button(left, text="Stop Training", command=self.stop_training).pack(fill=tk.X, pady=5)
        
        save_load_frame = ttk.Frame(left)
        save_load_frame.pack(fill=tk.X, pady=5)
        ttk.Button(save_load_frame, text="Save Model", command=self.save_model).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(save_load_frame, text="Load Model", command=self.load_model).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        
        ttk.Label(left, text="Epochs:").pack(pady=(20, 0))
        self.epoch_var = tk.StringVar(value="100")
        ttk.Entry(left, textvariable=self.epoch_var).pack(fill=tk.X, pady=5)
        
        self.train_preview_label = ttk.Label(left, text="No preview", background="gray", width=40)
        self.train_preview_label.pack(pady=20)
        
        right = ttk.Frame(frame)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(right, font=("Courier", 9), state=tk.NORMAL)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def setup_inference_tab(self):
        frame = ttk.Frame(self.tabs['Inference'], padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        left = ttk.Frame(frame)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Label(left, text="Generation Settings", font=("Arial", 11, "bold")).pack(pady=(10, 5))
        self.add_scale(left, "Temperature:", 'temperature', 0.0, 1.0, res=0.01)
        
        ttk.Label(left, text="Images to Generate:").pack(pady=(20, 0))
        self.num_gen_var = tk.IntVar(value=9)
        tk.Scale(left, from_=1, to=36, variable=self.num_gen_var, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        
        ttk.Button(left, text="Generate Grid", command=self.generate_grid).pack(fill=tk.X, pady=10)
        ttk.Button(left, text="Real-Time Autoregressive Preview", command=self.generate_autoregressive_preview).pack(fill=tk.X, pady=5)
        
        right = ttk.Frame(frame)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.preview_label = ttk.Label(right, text="Real-time generation will appear here", background="gray")
        self.preview_label.pack(fill=tk.X, pady=(0, 10))
        
        self.gen_display_frame = ttk.LabelFrame(right, text="Generated Grid (Scrollable)")
        self.gen_display_frame.pack(fill=tk.BOTH, expand=True)
        
        self.gen_canvas = tk.Canvas(self.gen_display_frame, bg="#f0f0f0")
        self.gen_scrollbar = ttk.Scrollbar(self.gen_display_frame, orient="vertical", command=self.gen_canvas.yview)
        self.gen_scrollable_frame = ttk.Frame(self.gen_canvas)
        
        self.gen_scrollable_frame.bind("<Configure>", lambda e: self.gen_canvas.configure(scrollregion=self.gen_canvas.bbox("all")))
        self.gen_canvas.create_window((0, 0), window=self.gen_scrollable_frame, anchor="nw")
        self.gen_canvas.configure(yscrollcommand=self.gen_scrollbar.set)
        
        self.gen_canvas.pack(side="left", fill="both", expand=True)
        self.gen_scrollbar.pack(side="right", fill="y")
        
        self.gen_canvas.bind_all("<MouseWheel>", lambda e: self.gen_canvas.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.gen_canvas.bind_all("<Button-4>", lambda e: self.gen_canvas.yview_scroll(-1, "units"))
        self.gen_canvas.bind_all("<Button-5>", lambda e: self.gen_canvas.yview_scroll(1, "units"))

    def setup_completion_tab(self):
        frame = ttk.Frame(self.tabs['Completion'], padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        left = ttk.Frame(frame)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Label(left, text="Image Completion", font=("Arial", 11, "bold")).pack(pady=(10, 5))
        ttk.Button(left, text="Load Base Image", command=self.load_completion_image).pack(fill=tk.X, pady=10)
        
        ttk.Label(left, text="Occlude Bottom %:").pack(pady=(20, 0))
        self.add_scale(left, "", 'completion_occ', 0.0, 90.0, res=5.0)
        
        ttk.Button(left, text="Complete Image", command=self.run_completion).pack(fill=tk.X, pady=20)
        
        right = ttk.Frame(frame)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.completion_preview_label = ttk.Label(right, text="Load an image and click Complete", background="gray")
        self.completion_preview_label.pack(fill=tk.BOTH, expand=True)

    def add_scale(self, parent, text, var_name, min_val, max_val, res=1):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=5)
        if text:
            ttk.Label(frame, text=text, width=30).pack(side=tk.LEFT)
        tk.Scale(frame, from_=min_val, to=max_val, variable=self.settings[var_name], orient=tk.HORIZONTAL, resolution=res).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Label(frame, textvariable=self.settings[var_name], width=6).pack(side=tk.RIGHT)

    # ==================== Core Logic ====================
    def log_message(self, msg): self.message_queue.put(msg)
    def log_error(self, e, context=""):
        err_msg = f"{context} Error: {str(e)}\n{traceback.format_exc()}"
        self.log_message(err_msg); print(err_msg)

    def process_queues(self):
        try:
            while not self.message_queue.empty():
                msg = self.message_queue.get_nowait()
                self.log_text.insert(tk.END, f"{time.strftime('%H:%M:%S')} - {msg}\n")
                self.log_text.see(tk.END)
            while not self.preview_queue.empty():
                img, target_label = self.preview_queue.get_nowait()
                img_display = img.resize((256, 256), Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(img_display)
                target_label.config(image=photo, text="")
                target_label.image = photo
        except Exception: pass
        self.root.after(100, self.process_queues)

    def add_images(self):
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        for f in files:
            if f not in self.image_paths:
                self.image_paths.append(f)
                self.image_listbox.insert(tk.END, os.path.basename(f))
        self.log_message(f"Added {len(files)} images")

    def clear_images(self):
        self.image_paths = []
        self.image_listbox.delete(0, tk.END)

    def initialize_model(self):
        try:
            img_size = self.settings['image_size'].get()
            self.model = DiffusionForcingRowPredictor(
                image_size=img_size, channels=3,
                hidden_dim=self.settings['hidden_dim'].get(),
                num_layers=self.settings['num_layers'].get(),
                context_rows=self.settings['context_rows'].get(),
                pe_channels=4,
                use_recurrent=self.settings['use_recurrent'].get()
            ).to(self.device)
            
            self.model.optimizer = optim.Adam(self.model.parameters(), lr=self.settings['learning_rate'].get())
            self.model.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.model.optimizer, mode='min', factor=0.5, patience=10)
            self.model.pos_encoding = SinusoidalPositionalEncoding(img_size, pe_channels=4).to(self.device)
            
            mode = "Recurrent (ConvGRU)" if self.settings['use_recurrent'].get() else "Feed-Forward CNN"
            self.log_message(f"Model initialized (Size: {img_size}x{img_size}, {mode})")
            self.print_params()
        except Exception as e: self.log_error(e, "Init")

    def print_params(self):
        if not self.model: return
        total = sum(p.numel() for p in self.model.parameters())
        self.log_message(f"Params -> Total: {total:,}")

    def start_training(self):
        if not self.image_paths or not self.model:
            self.log_message("Add images and initialize model first!"); return
        if self.training: return
        self.training = True
        threading.Thread(target=self.train_model, daemon=True).start()

    def stop_training(self):
        self.training = False
        self.log_message("Stopping training...")

    def train_model(self):
        try:
            img_size = self.settings['image_size'].get()
            dataset = SimpleImageDataset(self.image_paths, img_size)
            loader = DataLoader(dataset, batch_size=self.settings['batch_size'].get(), shuffle=True, num_workers=0)
            optimizer = self.model.optimizer
            tbptt = self.settings['tbptt_length'].get()
            epochs = int(self.epoch_var.get())
            H = img_size
            context_rows = self.settings['context_rows'].get()
            gen_interval = self.settings['generate_interval'].get()
            max_train_noise = self.settings['max_train_noise'].get()
            
            for epoch in range(epochs):
                if not self.training: break
                self.model.train()
                epoch_loss = 0
                
                for images in loader:
                    if not self.training: break
                    images = images.to(self.device)
                    B, C, _, W = images.shape
                    optimizer.zero_grad()
                    
                    h_list = None # Hidden state for Recurrent mode
                    step_loss = 0
                    running_loss = 0
                    
                    for row_idx in range(1, H):
                        start_row = max(0, row_idx - context_rows)
                        ctx = images[:, :, start_row:row_idx, :]
                        ctx_len = ctx.shape[2]
                        context_clean = ctx.permute(0, 2, 1, 3).reshape(B, -1, 1, W)
                        if ctx_len < context_rows:
                            pad = torch.zeros(B, (context_rows - ctx_len) * C, 1, W, device=self.device)
                            context_clean = torch.cat([pad, context_clean], dim=1)
                            
                        target = images[:, :, row_idx:row_idx+1, :]
                        noise_sigma = torch.rand(B, device=self.device) * max_train_noise
                        noise = torch.randn_like(context_clean) * noise_sigma.view(B, 1, 1, 1)
                        context_noisy = context_clean + noise
                            
                        pos = self.model.pos_encoding(row_idx, B)
                        pred, h_list = self.model(context_noisy, pos, noise_sigma, h_list)
                        loss = F.mse_loss(pred, target)
                        
                        running_loss += loss.item()
                        step_loss += loss
                        
                        if row_idx % tbptt == 0:
                            step_loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                            optimizer.step()
                            optimizer.zero_grad()
                            # Detach hidden states for TBPTT
                            if h_list is not None:
                                h_list = [hi.detach() if hi is not None else None for hi in h_list]
                            step_loss = 0
                            
                    if step_loss > 0:
                        step_loss.backward()
                        optimizer.step()
                        
                    epoch_loss += running_loss
                    
                avg_loss = epoch_loss / (len(loader) * (H - 1))
                self.log_message(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
                self.model.scheduler.step(avg_loss)
                if (epoch + 1) % gen_interval == 0: self.generate_training_sample()
            self.log_message("Training completed!")
        except Exception as e: self.log_error(e, "Training")
        finally: self.training = False

    def generate_training_sample(self):
        if not self.model: return
        try:
            self.model.eval()
            with torch.no_grad():
                img = self._generate_full(1, self.settings['temperature'].get())[0]
                pil_img = self.tensor_to_pil(img.cpu()).resize((200, 200), Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(pil_img)
                self.train_preview_label.config(image=photo, text="")
                self.train_preview_label.image = photo
            self.model.train()
        except Exception as e: self.log_error(e, "Sample gen")

    def _generate_full(self, B, temp, init_image=None, start_row=0):
        H = W = self.settings['image_size'].get()
        context_rows = self.settings['context_rows'].get()
        gen_noise = self.settings['gen_context_noise'].get()
        
        if init_image is not None:
            generated = init_image.clone()
        else:
            generated = torch.zeros(B, 3, H, W, device=self.device)
            
        h_list = None
        for row_idx in range(start_row, H):
            start_ctx = max(0, row_idx - context_rows)
            ctx = generated[:, :, start_ctx:row_idx, :]
            ctx_len = ctx.shape[2]
            context_clean = ctx.permute(0, 2, 1, 3).reshape(B, -1, 1, W)
            if ctx_len < context_rows:
                pad = torch.zeros(B, (context_rows - ctx_len) * 3, 1, W, device=self.device)
                context_clean = torch.cat([pad, context_clean], dim=1)
                
            if gen_noise > 0:
                context_noisy = context_clean + torch.randn_like(context_clean) * gen_noise
            else:
                context_noisy = context_clean
                
            noise_sigma = torch.full((B,), gen_noise, device=self.device)
            pos = self.model.pos_encoding(row_idx, B)
            next_row, h_list = self.model(context_noisy, pos, noise_sigma, h_list)
            
            if temp > 0:
                next_row = next_row + torch.randn_like(next_row) * temp
                next_row = torch.clamp(next_row, -1, 1)
            generated[:, :, row_idx:row_idx+1, :] = next_row
        return generated

    def generate_autoregressive_preview(self):
        if not self.model: self.log_message("Initialize model first"); return
        def worker():
            try:
                self.model.eval()
                H = W = self.settings['image_size'].get()
                temp = self.settings['temperature'].get()
                context_rows = self.settings['context_rows'].get()
                gen_noise = self.settings['gen_context_noise'].get()
                
                generated = torch.zeros(1, 3, H, W, device=self.device)
                h_list = None
                
                with torch.no_grad():
                    for row_idx in range(H):
                        start_ctx = max(0, row_idx - context_rows)
                        ctx = generated[:, :, start_ctx:row_idx, :]
                        ctx_len = ctx.shape[2]
                        context_clean = ctx.permute(0, 2, 1, 3).reshape(1, -1, 1, W)
                        if ctx_len < context_rows:
                            pad = torch.zeros(1, (context_rows - ctx_len) * 3, 1, W, device=self.device)
                            context_clean = torch.cat([pad, context_clean], dim=1)
                            
                        context_noisy = context_clean + (torch.randn_like(context_clean) * gen_noise if gen_noise > 0 else 0)
                        pos = self.model.pos_encoding(row_idx, 1)
                        next_row, h_list = self.model(context_noisy, pos, torch.full((1,), gen_noise, device=self.device), h_list)
                        
                        if temp > 0: next_row = torch.clamp(next_row + torch.randn_like(next_row)*temp, -1, 1)
                        generated[:, :, row_idx:row_idx+1, :] = next_row
                        
                        pil_img = self.tensor_to_pil(generated[0].cpu())
                        self.preview_queue.put((pil_img, self.preview_label))
                        time.sleep(0.03)
            except Exception as e: self.log_error(e, "Preview")
        threading.Thread(target=worker, daemon=True).start()

    def generate_grid(self):
        if not self.model: return
        try:
            num = self.num_gen_var.get()
            self.model.eval()
            with torch.no_grad():
                generated = self._generate_full(num, self.settings['temperature'].get())
                
            for w in self.gen_scrollable_frame.winfo_children(): w.destroy()
            
            cols = int(math.ceil(math.sqrt(num)))
            for i in range(num):
                r = i // cols
                c = i % cols
                img = self.tensor_to_pil(generated[i].cpu()).resize((128, 128), Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(img)
                lbl = ttk.Label(self.gen_scrollable_frame, image=photo)
                lbl.image = photo
                lbl.grid(row=r, column=c, padx=5, pady=5)
            self.log_message(f"Generated {num} images in {cols}x{math.ceil(num/cols)} grid")
        except Exception as e: self.log_error(e, "Grid")

    def load_completion_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.png *.jpeg")])
        if path:
            try:
                img_size = self.settings['image_size'].get()
                img = Image.open(path).convert('RGB').resize((img_size, img_size))
                tensor = transforms.ToTensor()(img)
                tensor = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(tensor)
                self.completion_tensor = tensor.unsqueeze(0).to(self.device)
                
                pil_img = self.tensor_to_pil(tensor)
                pil_img = pil_img.resize((300, 300), Image.Resampling.NEAREST)
                photo = ImageTk.PhotoImage(pil_img)
                self.completion_preview_label.config(image=photo, text="")
                self.completion_preview_label.image = photo
                self.log_message("Base image loaded for completion.")
            except Exception as e: self.log_error(e, "Load Completion Image")

    def run_completion(self):
        if self.completion_tensor is None or not self.model:
            self.log_message("Load an image and initialize model first."); return
        try:
            self.model.eval()
            occ_pct = self.settings['completion_occ'].get() / 100.0
            H = self.settings['image_size'].get()
            occ_row = int(H * occ_pct)
            
            masked = self.completion_tensor.clone()
            if occ_row < H:
                masked[:, :, occ_row:, :] = 0.0 
                
            with torch.no_grad():
                completed = self._generate_full(1, self.settings['temperature'].get(), init_image=masked, start_row=occ_row)
                
            pil_img = self.tensor_to_pil(completed[0].cpu()).resize((300, 300), Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(pil_img)
            self.completion_preview_label.config(image=photo, text="")
            self.completion_preview_label.image = photo
            self.log_message(f"Completed image (Occluded bottom {int(occ_pct*100)}%)")
            self.model.train()
        except Exception as e: self.log_error(e, "Completion")

    def save_model(self):
        if not self.model: return
        path = filedialog.asksaveasfilename(defaultextension=".pth")
        if path:
            try:
                torch.save(self.model.state_dict(), path)
                self.log_message(f"Saved to {path}")
            except Exception as e: self.log_error(e, "Save")

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch", "*.pth")])
        if path and self.model:
            try:
                self.model.load_state_dict(torch.load(path, map_location=self.device))
                self.log_message(f"Loaded from {path}")
            except Exception as e: self.log_error(e, "Load")

    def tensor_to_pil(self, tensor):
        img = (tensor + 1) / 2
        return transforms.ToPILImage()(img.clamp(0, 1))

if __name__ == "__main__":
    try: multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError: pass
    root = tk.Tk()
    app = App(root)
    root.mainloop()