import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading
import queue

# ==========================================
# Custom Dataset for Flat Folders
# ==========================================
class FlatImageDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.folder_path = folder_path
        self.transform = transform
        self.image_files = [
            f for f in os.listdir(folder_path) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
        ]
        
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        img_name = os.path.join(self.folder_path, self.image_files[idx])
        image = Image.open(img_name).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, 0

# ==========================================
# Sinusoidal Positional Embeddings
# ==========================================
def get_sinusoidal_embedding(n_positions, d_model):
    pe = torch.zeros(n_positions, d_model)
    position = torch.arange(0, n_positions, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# ==========================================
# ViTCAE Loss Functions (MMD & Recon)
# ==========================================
def imq_kernel(x, y, C=1.0):
    x = x.unsqueeze(1)
    y = y.unsqueeze(0)
    dist = torch.sum((x - y) ** 2, dim=2)
    return C / (C + dist)

def mmd_loss(z, C=1.0):
    z_prior = torch.randn_like(z)
    k_xx = imq_kernel(z, z, C).mean()
    k_yy = imq_kernel(z_prior, z_prior, C).mean()
    k_xy = imq_kernel(z, z_prior, C).mean()
    return k_xx + k_yy - 2 * k_xy

# ==========================================
# Model Definition (ViTCAE inspired)
# ==========================================
class ViTCAE(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128, 
                 depth=4, num_heads=4, latent_dim=128, use_conv_stem=False):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        
        self.patch_size = patch_size
        self.img_size = img_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        
        if use_conv_stem:
            self.patch_embed = nn.Sequential(
                nn.Conv2d(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1),
                nn.GELU()
            )
        else:
            self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
            
        pos_embed = get_sinusoidal_embedding(self.num_patches, embed_dim)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        self.fc_mu = nn.Linear(embed_dim, latent_dim)
        self.fc_logvar = nn.Linear(embed_dim, latent_dim)
        
        self.decoder_proj = nn.Linear(latent_dim, self.num_patches * embed_dim)
        decoder_pos_embed = get_sinusoidal_embedding(self.num_patches, embed_dim)
        self.register_buffer('decoder_pos_embed', decoder_pos_embed.unsqueeze(0))
        
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim*4, batch_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=depth)
        
        self.to_pixels = nn.Linear(embed_dim, in_chans * patch_size * patch_size)

    def encode(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed                
        x = self.encoder(x)                   
        x = x.mean(dim=1)
        mu = self.fc_mu(x)                    
        logvar = self.fc_logvar(x)            
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        x = self.decoder_proj(z)              
        x = x.view(-1, self.num_patches, self.embed_dim) 
        x = x + self.decoder_pos_embed        
        x = self.decoder(x)                   
        x = self.to_pixels(x)
        
        x = x.view(-1, self.grid_size, self.grid_size, 3, self.patch_size, self.patch_size) 
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()              
        x = x.view(-1, 3, self.img_size, self.img_size)                                 
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar, z

# ==========================================
# GUI Application
# ==========================================
class ViTCAEApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ViT-CAE Trainer & Explorer")
        self.root.geometry("1000x700")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.dataloader = None
        self.is_training = False
        self.msg_queue = queue.Queue()
        
        self.setup_ui()

    def setup_ui(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.tab_dataset = ttk.Frame(self.notebook)
        self.tab_settings = ttk.Frame(self.notebook)
        self.tab_training = ttk.Frame(self.notebook)
        self.tab_inference = ttk.Frame(self.notebook)
        self.tab_interpolation = ttk.Frame(self.notebook)
        self.tab_explorer = ttk.Frame(self.notebook)
        
        self.notebook.add(self.tab_dataset, text="Dataset")
        self.notebook.add(self.tab_settings, text="Settings")
        self.notebook.add(self.tab_training, text="Training")
        self.notebook.add(self.tab_inference, text="Inference")
        self.notebook.add(self.tab_interpolation, text="Latent Interpolation")
        self.notebook.add(self.tab_explorer, text="Latent Explorer")
        
        self.build_dataset_tab()
        self.build_settings_tab()
        self.build_training_tab()
        self.build_inference_tab()
        self.build_interpolation_tab()
        self.build_explorer_tab()
        
        self.poll_queue()

    def poll_queue(self):
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg['type'] == 'log':
                    self.log_text.insert(tk.END, msg['data'] + "\n")
                    self.log_text.see(tk.END)
                elif msg['type'] == 'plot':
                    self.update_plot(msg['data'])
                elif msg['type'] == 'done':
                    self.btn_start.config(state=tk.NORMAL)
                    self.btn_stop.config(state=tk.DISABLED)
                    self.is_training = False
        except queue.Empty:
            pass
        self.root.after(100, self.poll_queue)

    # --- Dataset Tab ---
    def build_dataset_tab(self):
        ttk.Label(self.tab_dataset, text="Dataset Path (Single folder of images, no subfolders):").pack(pady=5)
        self.dataset_path = tk.StringVar()
        ttk.Entry(self.tab_dataset, textvariable=self.dataset_path, width=60).pack()
        ttk.Button(self.tab_dataset, text="Browse", command=self.browse_dataset).pack()
        
        ttk.Label(self.tab_dataset, text="Batch Size:").pack(pady=5)
        self.batch_size = tk.IntVar(value=32)
        ttk.Spinbox(self.tab_dataset, from_=8, to=256, textvariable=self.batch_size, width=10).pack()
        
        ttk.Button(self.tab_dataset, text="Load Dataset", command=self.load_dataset).pack(pady=20)
        self.lbl_dataset_status = ttk.Label(self.tab_dataset, text="Status: Not loaded")
        self.lbl_dataset_status.pack()

    def browse_dataset(self):
        path = filedialog.askdirectory()
        if path:
            self.dataset_path.set(path)

    def load_dataset(self):
        path = self.dataset_path.get()
        if not os.path.exists(path) or not os.path.isdir(path):
            messagebox.showerror("Error", "Invalid dataset path")
            return
            
        img_size = self.img_size.get() if hasattr(self, 'img_size') else 32
        transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
        
        try:
            dataset = FlatImageDataset(path, transform=transform)
            if len(dataset) == 0:
                messagebox.showwarning("Warning", "No valid image files found in the selected folder.")
                return
                
            self.dataloader = DataLoader(dataset, batch_size=self.batch_size.get(), shuffle=True, num_workers=0)
            self.lbl_dataset_status.config(text=f"Status: Loaded {len(dataset)} images")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load dataset: {str(e)}")

    # --- Settings Tab (FIXED) ---
    def build_settings_tab(self):
        frame = ttk.Frame(self.tab_settings, padding=20)
        frame.pack()
        
        self.img_size = tk.IntVar(value=32)
        self.patch_size = tk.IntVar(value=4)
        self.embed_dim = tk.IntVar(value=128)
        self.num_layers = tk.IntVar(value=4)
        self.num_heads = tk.IntVar(value=4)
        self.latent_dim = tk.IntVar(value=128)
        
        # Re-added Learning Rate and Epochs
        self.lr = tk.DoubleVar(value=1e-3)
        self.epochs = tk.IntVar(value=20)
        
        # ViTCAE specific settings
        self.kl_weight = tk.DoubleVar(value=1.0)
        self.use_conv_stem = tk.BooleanVar(value=True)
        self.use_mmd = tk.BooleanVar(value=True)
        self.recon_loss_type = tk.StringVar(value="L1+L2")
        
        settings = [
            ("Image Size:", self.img_size, [32, 64, 128]),
            ("Patch Size:", self.patch_size, [2, 4, 8]),
            ("Embed Dim:", self.embed_dim, [64, 128, 256]),
            ("Num Layers:", self.num_layers, [1, 2, 4, 6, 8]),
            ("Num Heads:", self.num_heads, [1, 2, 4, 8]),
            ("Latent Dim:", self.latent_dim, [16, 32, 64, 128, 256]),
            ("Learning Rate:", self.lr, 1e-5, 1e-2),       # <-- ADDED BACK
            ("Epochs:", self.epochs, 1, 100),               # <-- ADDED BACK
            ("KL Weight (Beta):", self.kl_weight, 1e-4, 10.0),
            ("Recon Loss:", self.recon_loss_type, ["MSE", "L1", "L1+L2"]),
        ]
        
        for i, item in enumerate(settings):
            label = item[0]
            var = item[1]
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=5)
            
            if isinstance(var, tk.DoubleVar):
                ttk.Entry(frame, textvariable=var, width=15).grid(row=i, column=1, padx=5)
            elif isinstance(var, tk.StringVar):
                ttk.Combobox(frame, textvariable=var, values=item[2], width=12, state="readonly").grid(row=i, column=1, padx=5)
            elif isinstance(item[2], list):
                ttk.Combobox(frame, textvariable=var, values=item[2], width=12, state="readonly").grid(row=i, column=1, padx=5)
            else:
                ttk.Spinbox(frame, from_=item[2], to=item[3], textvariable=var, width=12).grid(row=i, column=1, padx=5)
                
        row_idx = len(settings)
        ttk.Checkbutton(frame, text="Use Conv Stem (Better patchify)", variable=self.use_conv_stem).grid(row=row_idx, column=0, columnspan=2, sticky=tk.W, pady=5)
        ttk.Checkbutton(frame, text="Use MMD Loss (ViTCAE style)", variable=self.use_mmd).grid(row=row_idx+1, column=0, columnspan=2, sticky=tk.W, pady=5)
                
        ttk.Label(frame, text=f"Device: {self.device}").grid(row=row_idx+2, column=0, columnspan=2, pady=20)
        ttk.Button(frame, text="Initialize Model", command=self.init_model).grid(row=row_idx+3, column=0, columnspan=2)

    def init_model(self):
        img_size = self.img_size.get()
        patch_size = self.patch_size.get()
        if img_size % patch_size != 0:
            messagebox.showerror("Error", "Image size must be divisible by patch size!")
            return

        self.model = ViTCAE(
            img_size=img_size, 
            patch_size=patch_size, 
            embed_dim=self.embed_dim.get(),
            depth=self.num_layers.get(),
            num_heads=self.num_heads.get(),
            latent_dim=self.latent_dim.get(),
            use_conv_stem=self.use_conv_stem.get()
        ).to(self.device)
        
        param_count = sum(p.numel() for p in self.model.parameters()) / 1e6
        messagebox.showinfo("Model Initialized", f"ViT-CAE initialized.\nParameters: {param_count:.2f}M")
        self.build_explorer_sliders()

    # --- Training Tab ---
    def build_training_tab(self):
        btn_frame = ttk.Frame(self.tab_training)
        btn_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.btn_start = ttk.Button(btn_frame, text="Start Training", command=self.start_training)
        self.btn_start.pack(side=tk.LEFT, padx=5)
        self.btn_stop = ttk.Button(btn_frame, text="Stop", command=self.stop_training, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)
        
        self.log_text = tk.Text(self.tab_training, height=10)
        self.log_text.pack(fill=tk.X, padx=10, pady=5)
        
        self.fig = Figure(figsize=(5, 3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, self.tab_training)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.loss_history = []

    def start_training(self):
        if not self.dataloader:
            messagebox.showwarning("Warning", "Please load a dataset first.")
            return
        if not self.model:
            messagebox.showwarning("Warning", "Please initialize the model in Settings.")
            return
            
        self.is_training = True
        self.btn_start.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.loss_history = []
        
        thread = threading.Thread(target=self.train_loop, daemon=True)
        thread.start()

    def stop_training(self):
        self.is_training = False

    def train_loop(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr.get())
        beta = self.kl_weight.get()
        use_mmd = self.use_mmd.get()
        recon_type = self.recon_loss_type.get()
        
        for epoch in range(self.epochs.get()):
            if not self.is_training: break
            
            epoch_loss = 0
            for batch_idx, (data, _) in enumerate(self.dataloader):
                if not self.is_training: break
                
                data = data.to(self.device)
                optimizer.zero_grad()
                
                recon_batch, mu, logvar, z = self.model(data)
                
                if recon_type == "MSE":
                    recon_loss = F.mse_loss(recon_batch, data, reduction='sum') / data.size(0)
                elif recon_type == "L1":
                    recon_loss = F.l1_loss(recon_batch, data, reduction='sum') / data.size(0)
                else: 
                    l1 = F.l1_loss(recon_batch, data, reduction='sum') / data.size(0)
                    l2 = F.mse_loss(recon_batch, data, reduction='sum') / data.size(0)
                    recon_loss = 0.1 * l1 + 0.9 * l2
                
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / data.size(0)
                mmd = mmd_loss(z) if use_mmd else 0.0
                
                loss = recon_loss + (beta * kl_loss) + mmd
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                
            avg_loss = epoch_loss / len(self.dataloader.dataset)
            self.loss_history.append(avg_loss)
            self.msg_queue.put({'type': 'log', 'data': f"Epoch {epoch+1}/{self.epochs.get()} - Loss: {avg_loss:.4f} (Recon: {recon_loss:.3f}, KL: {kl_loss:.3f}, MMD: {mmd:.3f})"})
            self.msg_queue.put({'type': 'plot', 'data': self.loss_history})
            
        self.msg_queue.put({'type': 'done', 'data': None})

    def update_plot(self, history):
        self.ax.clear()
        self.ax.plot(history, label='Total Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.ax.legend()
        self.canvas.draw()

    # --- Inference Tab ---
    def build_inference_tab(self):
        frame = ttk.Frame(self.tab_inference, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(frame, text="Load Image", command=self.load_inference_image).pack(pady=5)
        
        img_frame = ttk.Frame(frame)
        img_frame.pack(fill=tk.BOTH, expand=True)
        
        self.lbl_orig = ttk.Label(img_frame, text="Original")
        self.lbl_orig.grid(row=0, column=0, padx=20)
        self.lbl_recon = ttk.Label(img_frame, text="Reconstructed")
        self.lbl_recon.grid(row=0, column=1, padx=20)
        
        self.img_orig = tk.Label(img_frame, bg="gray")
        self.img_orig.grid(row=1, column=0, padx=20, pady=10)
        self.img_recon = tk.Label(img_frame, bg="gray")
        self.img_recon.grid(row=1, column=1, padx=20, pady=10)

    def load_inference_image(self):
        if not self.model:
            messagebox.showwarning("Warning", "Initialize model first.")
            return
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if not path: return
        
        img_size = self.img_size.get() if hasattr(self, 'img_size') else 32
        img = Image.open(path).convert('RGB').resize((img_size, img_size))
        self.show_pil_image(img, self.img_orig)
        
        transform = transforms.ToTensor()
        tensor = transform(img).unsqueeze(0).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            recon, _, _, _ = self.model(tensor)
            
        recon_img = transforms.ToPILImage()(recon.squeeze(0).cpu())
        self.show_pil_image(recon_img, self.img_recon)

    def show_pil_image(self, pil_img, label_widget):
        display_size = 256
        pil_img = pil_img.resize((display_size, display_size), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        label_widget.config(image=tk_img, text="")
        label_widget.image = tk_img

    # --- Latent Interpolation Tab ---
    def build_interpolation_tab(self):
        frame = ttk.Frame(self.tab_interpolation, padding=10)
        frame.pack(fill=tk.BOTH, expand=True)
        
        btn_frame = ttk.Frame(frame)
        btn_frame.pack()
        ttk.Button(btn_frame, text="Load Image 1", command=lambda: self.load_interp_image(1)).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="Load Image 2", command=lambda: self.load_interp_image(2)).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(frame, text="Interpolation Steps:").pack(pady=5)
        self.interp_steps = tk.IntVar(value=8)
        ttk.Spinbox(frame, from_=4, to=20, textvariable=self.interp_steps, width=10).pack()
        
        ttk.Button(frame, text="Interpolate", command=self.run_interpolation).pack(pady=10)
        
        canvas_frame = ttk.Frame(frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.interp_canvas = tk.Canvas(canvas_frame, bg="white")
        h_scroll = ttk.Scrollbar(canvas_frame, orient="horizontal", command=self.interp_canvas.xview)
        self.interp_canvas.configure(xscrollcommand=h_scroll.set)
        
        self.interp_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.interp_img1 = None
        self.interp_img2 = None
        self.interp_images = []

    def load_interp_image(self, idx):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if not path: return
        img_size = self.img_size.get() if hasattr(self, 'img_size') else 32
        img = Image.open(path).convert('RGB').resize((img_size, img_size))
        if idx == 1: self.interp_img1 = img
        else: self.interp_img2 = img

    def run_interpolation(self):
        if not self.model or self.interp_img1 is None or self.interp_img2 is None:
            messagebox.showwarning("Warning", "Load model and both images first.")
            return
            
        transform = transforms.ToTensor()
        t1 = transform(self.interp_img1).unsqueeze(0).to(self.device)
        t2 = transform(self.interp_img2).unsqueeze(0).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            mu1, _ = self.model.encode(t1)
            mu2, _ = self.model.encode(t2)
            
        steps = self.interp_steps.get()
        display_size = 200
        total_width = steps * display_size
        
        self.interp_canvas.configure(scrollregion=(0, 0, total_width, display_size))
        self.interp_canvas.delete("all")
        self.interp_images = []
        
        for i in range(steps):
            alpha = i / (steps - 1)
            z = mu1 * (1 - alpha) + mu2 * alpha
            with torch.no_grad():
                recon = self.model.decode(z)
            img = transforms.ToPILImage()(recon.squeeze(0).cpu()).resize((display_size, display_size), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(img)
            self.interp_images.append(tk_img)
            self.interp_canvas.create_image(i * display_size + display_size//2, display_size//2, image=tk_img)

    # --- Latent Explorer Tab ---
    def build_explorer_tab(self):
        canvas = tk.Canvas(self.tab_explorer)
        scrollbar = ttk.Scrollbar(self.tab_explorer, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar.pack(side="right", fill="y")
        
        self.latent_sliders = []
        
        btn_frame = ttk.Frame(self.tab_explorer)
        btn_frame.pack(side="right", fill="y", padx=5, pady=5)
        
        ttk.Button(btn_frame, text="Generate", command=self.generate_explorer).pack(pady=5)
        self.explorer_img_label = tk.Label(btn_frame, bg="gray")
        self.explorer_img_label.pack(pady=10)
        
        self.build_explorer_sliders()

    def build_explorer_sliders(self):
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        self.latent_sliders = []
        
        latent_dim = self.latent_dim.get() if hasattr(self, 'latent_dim') else 128
        
        for i in range(latent_dim):
            frame = ttk.Frame(self.scrollable_frame)
            frame.pack(fill=tk.X, padx=5, pady=1)
            
            ttk.Label(frame, text=f"Dim {i:03d}:", width=8).pack(side=tk.LEFT)
            var = tk.DoubleVar(value=0.0)
            scale = ttk.Scale(frame, from_=-3.0, to=3.0, variable=var, orient=tk.HORIZONTAL)
            scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self.latent_sliders.append(var)

    def generate_explorer(self):
        if not self.model:
            messagebox.showwarning("Warning", "Initialize model first.")
            return
            
        z = torch.tensor([[var.get() for var in self.latent_sliders]], dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            recon = self.model.decode(z)
        img = transforms.ToPILImage()(recon.squeeze(0).cpu()).resize((256, 256), Image.LANCZOS)
        self.show_pil_image(img, self.explorer_img_label)

if __name__ == "__main__":
    root = tk.Tk()
    app = ViTCAEApp(root)
    root.mainloop()