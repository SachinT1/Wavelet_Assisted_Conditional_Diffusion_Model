import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pywt 
from functools import partial
from inspect import isfunction

# --- UTILS ---
def exists(x): return x is not None
def default(val, d): return val if exists(val) else (d() if isfunction(d) else d)

def extract_into_tensor(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 0, 0.999)

def exponential_beta_schedule(timesteps, start=0.0001, end=0.02, decay=2.0):
    t = np.linspace(1, timesteps, timesteps) / timesteps
    betas = start + (end - start) * (1 - np.exp(-decay * t))
    return np.clip(betas, 0, 0.999)

def noise_like(shape, device, repeat=False):
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device)
    return repeat_noise() if repeat else noise()

# --- NORMALIZATION ---
class WindowNormalize(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer('mean', torch.tensor(0.0))
        self.register_buffer('stdev', torch.tensor(1.0))

    def _get_statistics(self, x):
        self.mean = x.mean(dim=2, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=2, keepdim=True, unbiased=False) + self.eps).detach()

    def forward(self, x):
        self._get_statistics(x)
        return (x - self.mean) / self.stdev, self.mean, self.stdev

    def denormalize(self, x_norm, mean, std):
        return x_norm * std + mean

# --- WAVELET ENGINE ---
class WaveletTransform:
    def __init__(self, level, wavelet, device):
        self.level = level
        self.wavelet = wavelet
        self.device = device

    def decompose(self, x):
        """ Input: [B, C, L] -> Output: List of [B, C, L] coefficients """
        x_np = x.detach().cpu().numpy()
        B, C, L = x_np.shape
        x_flat = x_np.reshape(B*C, L)
        
        coeffs = pywt.swt(x_flat, self.wavelet, level=self.level)
        
        flat_coeffs = []
        
        # 1. Approx (Level J) - From the first tuple
        cA_J_np = coeffs[0][0]
        cA_J = torch.from_numpy(cA_J_np).float().to(self.device)
        flat_coeffs.append(cA_J.reshape(B, C, L)) 
        
        for i in range(len(coeffs)):
            cD_np = coeffs[i][1]
            cD = torch.from_numpy(cD_np).float().to(self.device)
            flat_coeffs.append(cD.reshape(B, C, L))
            
        return flat_coeffs

    def partial_reconstruct(self, avail_coeffs, total_len):
        """ Input: List of [B, C, L]. Output: [B, C, L] """
        if not avail_coeffs: return None
        
        ref = avail_coeffs[0]
        B, C, L = ref.shape
        device = ref.device
        
        np_coeffs = [c.detach().cpu().numpy().reshape(B*C, L) for c in avail_coeffs]
        
        approx = np_coeffs[0]
        
        # Prepare SWT tuples
        detail_n = np_coeffs[1] if len(np_coeffs) > 1 else np.zeros_like(approx)
        swt_tuples = [(approx, detail_n)]
        
        for i in range(1, self.level):
            list_idx = i + 1
            d = np_coeffs[list_idx] if list_idx < len(np_coeffs) else np.zeros_like(approx)
            swt_tuples.append( (np.zeros_like(approx), d) )
            
        rec = pywt.iswt(swt_tuples, self.wavelet)
        rec_t = torch.from_numpy(rec).float().to(device)
        
        return rec_t.reshape(B, C, L)

# --- LAYERS ---
class Conv1dWithInit(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.conv1d = nn.Conv1d(**kwargs)
        nn.init.orthogonal_(self.conv1d.weight.data, gain=1)
    def forward(self, x): return self.conv1d(x)

class InputConvNetwork(nn.Module):
    def __init__(self, inp_c, out_c, num_layers=3, hidden_c=128):
        super().__init__()
        self.net = nn.ModuleList()
        if num_layers == 1:
            self.net.append(Conv1dWithInit(in_channels=inp_c, out_channels=out_c, kernel_size=3, padding=1))
        else:
            for i in range(num_layers-1):
                c_in = inp_c if i == 0 else hidden_c
                self.net.append(Conv1dWithInit(in_channels=c_in, out_channels=hidden_c, kernel_size=3, padding=1))
                self.net.append(nn.BatchNorm1d(hidden_c))
                self.net.append(nn.LeakyReLU(0.1))
                self.net.append(nn.Dropout(0.1))
            self.net.append(Conv1dWithInit(in_channels=hidden_c, out_channels=out_c, kernel_size=3, padding=1))

    def forward(self, x):
        for m in self.net: x = m(x)
        return x

class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128):
        super().__init__()
        self.register_buffer("embedding", self._build_embedding(num_steps, embedding_dim // 2), persistent=False)
        self.proj1 = nn.Linear(embedding_dim, embedding_dim)
        self.proj2 = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, step):
        x = self.embedding[step]
        x = F.silu(self.proj1(x))
        return F.silu(self.proj2(x))

    def _build_embedding(self, num_steps, dim):
        steps = torch.arange(num_steps).unsqueeze(1)
        freqs = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * freqs
        return torch.cat([torch.sin(table), torch.cos(table)], dim=1)

# --- DIFFUSION CORE ---
class DenoiseNetwork(nn.Module):
    def __init__(self, args, num_vars, seq_len, pred_len, net_id):
        super().__init__()
        self.args = args
        self.net_id = net_id
        self.hist_map = nn.Linear(seq_len, pred_len) if not args.individual else \
                        nn.ModuleList([nn.Linear(seq_len, pred_len) for _ in range(num_vars)])
        
        self.time_mlp = DiffusionEmbedding(args.diff_steps, args.ddpm_dim_diff_steps)
        
        # Inputs to Conv layers are [B, C, L]
        self.inp_conv = InputConvNetwork(num_vars, args.ddpm_inp_embed, num_layers=args.ddpm_layers_inp, hidden_c=args.ddpm_channels_conv)
        
        enc_in = args.ddpm_inp_embed + args.ddpm_dim_diff_steps
        self.enc_conv = InputConvNetwork(enc_in, args.ddpm_channels_fusion_I, num_layers=args.ddpm_layers_I, hidden_c=args.ddpm_channels_conv)
        
        dec_in = args.ddpm_channels_fusion_I + num_vars 
        if net_id > 0: dec_in += num_vars 
        if args.use_ar_init: dec_in += num_vars
        
        self.decoder = InputConvNetwork(dec_in, num_vars, num_layers=args.ddpm_layers_II, hidden_c=args.dec_channel_nums)

    def forward(self, x, t, cond_hist, ar_init=None, context=None, future_gt=None):
        # x: [B, C, L]
        t_emb = self.time_mlp(t).unsqueeze(-1).repeat(1, 1, x.shape[-1]) # [B, Embed, L]
        
        h = self.inp_conv(x) # [B, Embed, L]
        h = self.enc_conv(torch.cat([t_emb, h], dim=1))
        
        if self.args.individual:
            hist_proj = torch.zeros_like(x)
            for i, layer in enumerate(self.hist_map):
                # cond_hist[:, i, :] is [B, L]
                hist_proj[:, i, :] = layer(cond_hist[:, i, :])
        else:
            # [B, C, L] -> [B, L, C] -> Linear -> [B, L_pred, C] -> [B, C, L_pred]
            hist_proj = self.hist_map(cond_hist.permute(0,2,1)).permute(0,2,1)
            
        if self.training and self.args.use_future_mixup and future_gt is not None:
            mask = torch.rand_like(future_gt)
            hist_proj = mask * hist_proj + (1-mask) * future_gt
            
        feats = [h, hist_proj]
        if self.args.use_ar_init: feats.append(ar_init)
        if self.net_id > 0: feats.append(context)
            
        out = self.decoder(torch.cat(feats, dim=1))
        if self.args.use_residual: out = out + hist_proj
        return out

class DiffusionWorker(nn.Module):
    def __init__(self, args, model):
        super().__init__()
        self.args = args
        self.model = model
        self.steps = args.diff_steps
        self.scale = args.our_ddpm_clip
        self.set_schedule(args.beta_start, args.beta_end, args.beta_decay)

    def set_schedule(self, start, end, decay):
        if self.args.beta_schedule == "exponential":
            betas = exponential_beta_schedule(self.steps, start, end, decay)
        elif self.args.beta_schedule == "cosine":
            betas = cosine_beta_schedule(self.steps)
        elif self.args.beta_schedule == "linear":
            betas = np.linspace(start, end, self.steps)
        else:
            raise NotImplementedError(f"Schedule {self.args.beta_schedule} unknown")

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.num_timesteps = int(betas.shape[0])
        
        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1.-alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))
        self.register_buffer('posterior_mean_c1', to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_c2', to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_var', to_torch((1. - alphas_cumprod_prev) / (1. - alphas_cumprod) * betas))

    def q_sample(self, x0, t):
        noise = torch.randn_like(x0)
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x0.shape) * x0 +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise), noise

    def train_loss(self, x0, cond, ar=None, ctx=None, current_weight=1.0):
        B = x0.shape[0]
        t = torch.randint(0, self.steps, (B,), device=x0.device).long()
        xt, noise = self.q_sample(x0, t)
        
        pred = self.model(xt, t, cond, ar, ctx, future_gt=x0)
        
        if self.args.parameterization == 'x_start':
            loss = F.mse_loss(pred, x0, reduction='none')
        else:
            loss = F.mse_loss(pred, noise, reduction='none')
            
        # Apply weighting
        return loss.mean() * current_weight


    @torch.no_grad()
    def sample(self, shape, cond, ar=None, ctx=None):
        b = shape[0]
        img = torch.randn(shape, device=self.args.device)
        
        for i in reversed(range(0, self.steps)):
            t = torch.full((b,), i, device=self.args.device, dtype=torch.long)
            pred = self.model(img, t, cond, ar, ctx)
            
            if self.args.parameterization == 'noise':
                pred = (img - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, img.shape) * pred) / \
                       extract_into_tensor(self.sqrt_alphas_cumprod, t, img.shape)
                
            pred.clamp_(-self.scale, self.scale)
            
            mean = extract_into_tensor(self.posterior_mean_c1, t, img.shape)*pred + \
                   extract_into_tensor(self.posterior_mean_c2, t, img.shape)*img
                   
            if i > 0:
                noise = torch.randn_like(img)
                var = extract_into_tensor(self.posterior_var, t, img.shape)
                img = mean + torch.sqrt(var) * noise
            else:
                img = mean
        return img

    def predict_start_from_noise(self, x_t, t, noise):
        return (x_t - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * noise) / \
               extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape)

# --- MAIN MODEL ---
class MRDiff(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.device = args.device
        self.wavelet_name = args.wavelet_name
        self.level = args.wavelet_level
        self.num_bridges = self.level + 1
        
        # Check if normalization is enabled
        self.norm = WindowNormalize(eps=1e-5).to(args.device) if args.use_window_normalization else None
        
        self.wavelet = WaveletTransform(self.level, self.wavelet_name, args.device)
        
        self.ar_net = nn.Linear(args.seq_len, args.pred_len) 
        if args.individual:
            self.ar_net = nn.ModuleList([nn.Linear(args.seq_len, args.pred_len) for _ in range(args.c_out)])
        
        self.denoisers = nn.ModuleList([
            DenoiseNetwork(args, args.c_out, args.seq_len, args.pred_len, i)
            for i in range(self.num_bridges)
        ])
        self.workers = nn.ModuleList([DiffusionWorker(args, net) for net in self.denoisers])

    def get_ar(self, x):
        # Input x: [B, C, L]
        if self.args.individual:
            out = torch.zeros(x.shape[0], self.args.c_out, self.args.pred_len, device=x.device)
            for i in range(self.args.c_out): 
                out[:,i,:] = self.ar_net[i](x[:,i,:])
            return out
        return self.ar_net(x)

    def forward_train(self, x_hist, x_future):
        # x_hist: [B, L, C], x_future: [B, L, C]
        
        # 1. Permute immediately to [B, C, L] for internal processing
        x_hist = x_hist.permute(0, 2, 1) 
        x_future = x_future.permute(0, 2, 1)
        
        # 2. Window Normalization/Denormalization (Conditional)
        if self.norm:
            x_hist_norm, m, s = self.norm(x_hist)
            x_fut_norm = (x_future - m) / s
        else:
            x_hist_norm = x_hist
            x_fut_norm = x_future
        
        # 3. Decompose (Expects [B, C, L], Returns List of [B, C, L])
        coeffs = self.wavelet.decompose(x_fut_norm) 
        
        loss = 0
        clean_coeffs_acc = []
        cond_hist = x_hist_norm # [B, C, L]
        
        current_weight = 0.0 # Will be set inside the loop

        for i in range(self.num_bridges):
            target = coeffs[i] # [B, C, L]
            
            # Determine Weight: i=0 is Approximation, i>0 are Details
            current_weight = self.args.detail_weight if i > 0 else 1.0

            # AR: Input [B, C, L] -> Output [B, C, L]
            ar = self.get_ar(cond_hist)
            
            ctx = self.wavelet.partial_reconstruct(clean_coeffs_acc, self.args.pred_len) if i > 0 else None
            
            loss += self.workers[i].train_loss(target, cond_hist, ar, ctx, current_weight=current_weight)
            
            clean_coeffs_acc.append(target)
            
        return loss / self.num_bridges

    @torch.no_grad()
    def forward_test(self, x_hist):
        # Input [B, L, C]
        x_hist = x_hist.permute(0, 2, 1) # [B, C, L]
        
        # 2. Window Normalization/Denormalization (Conditional)
        if self.norm:
            x_hist_norm, m, s = self.norm(x_hist)
        else:
            x_hist_norm = x_hist
            m = None; s = None
        
        cond_hist = x_hist_norm # [B, C, L]
        ar = self.get_ar(cond_hist) # [B, C, L]
        
        gen_coeffs = []
        for i in range(self.num_bridges):
            ctx = self.wavelet.partial_reconstruct(gen_coeffs, self.args.pred_len) if i > 0 else None
            
            shape = (x_hist.shape[0], self.args.c_out, self.args.pred_len)
            sample = self.workers[i].sample(shape, cond_hist, ar, ctx)
            gen_coeffs.append(sample)
            
        recon = self.wavelet.partial_reconstruct(gen_coeffs, self.args.pred_len)
        
        if self.norm:
            output = self.norm.denormalize(recon, m, s).permute(0,2,1)
        else:
            output = recon.permute(0,2,1)

        return output

class Model(MRDiff):
    
    def train_forward(self, x, xm, y, ym, **kwargs): 
        return self.forward_train(x, y)
        
    def test_forward(self, x, xm, y, ym, **kwargs): 
        return self.forward_test(x)