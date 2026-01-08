# File: mr_diff_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from functools import partial
from inspect import isfunction

# --- AUXILIARY FUNCTIONS & CLASSES ---

# --- Utility Functions ---
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) or isfunction(d.__call__) else d

def extract_into_tensor(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def cosine_beta_schedule(timesteps, s=0.008):
    """ cosine schedule """
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 0, 0.999)

def noise_like(shape, device, repeat=False):
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device)
    return repeat_noise() if repeat else noise()

# --- Normalization (RevIN-like, non-affine) ---
class WindowNormalize(nn.Module):
    """ Instance Normalization / Window Normalization (non-affine, subtract mean) """
    def __init__(self, eps=1e-5):
        super(WindowNormalize, self).__init__()
        self.eps = eps
        self.register_buffer('mean', torch.tensor(0.0))
        self.register_buffer('stdev', torch.tensor(1.0))

    def _get_statistics(self, x):
        # x: [Batch, Channel, Length]. Calculate stats across Length dimension (L)
        self.mean = x.mean(dim=2, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=2, keepdim=True, unbiased=False) + self.eps).detach()

    def forward(self, x):
        self._get_statistics(x)
        x_norm = (x - self.mean) / self.stdev
        return x_norm, self.mean, self.stdev

    def denormalize(self, x_norm, mean, std):
        return x_norm * std + mean

# --- Trend Extraction (Moving Average Decomposition) ---
class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: (B, L, N)
        padding_val = (self.kernel_size - 1) // 2
        
        # Replication padding
        front = x[:, 0:1, :].repeat(1, padding_val, 1)
        end = x[:, -1:, :].repeat(1, padding_val, 1)
        x_padded = torch.cat([front, x, end], dim=1) 
        
        x_padded = x_padded.permute(0, 2, 1) # (B, N, L_padded)
        x = self.avg(x_padded)
        x = x.permute(0, 2, 1) # (B, L, N)
        return x

class series_decomp(nn.Module):
    """ Moving Average Trend Extraction used by authors """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.kernel_size = kernel_size
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        # x: (B, L, N)
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean # Seasonal/Residual, Trend (Moving Mean)

# --- Denoise Network Blocks (Standard CNN) ---
class Conv1dWithInitialization(nn.Module):
    def __init__(self, **kwargs):
        super(Conv1dWithInitialization, self).__init__()
        self.conv1d = torch.nn.Conv1d(**kwargs)
        torch.nn.init.orthogonal_(self.conv1d.weight.data, gain=1) 

    def forward(self, x):
        return self.conv1d(x)

class InputConvNetwork(nn.Module):
    """ Standard CNN Block (Used in Input, Encoder, and Decoder of DenoiseNet) """
    def __init__(self, args, inp_num_channel, out_num_channel, num_layers=3, ddpm_channels_conv=None):
        super(InputConvNetwork, self).__init__()

        self.args = args
        self.channels = args.ddpm_channels_conv if ddpm_channels_conv is None else args.ddpm_channels_conv
        self.num_layers = num_layers
        kernel_size = 3
        padding = 1
        self.net = nn.ModuleList()

        if num_layers == 1:
            self.net.append(Conv1dWithInitialization(
                                            in_channels=inp_num_channel,
                                            out_channels=out_num_channel,
                                            kernel_size=kernel_size,
                                            stride=1,
                                            padding=padding, bias=True
                                        ))
        else:
            for i in range(self.num_layers-1):
                dim_inp = inp_num_channel if i == 0 else self.channels
                
                self.net.append(Conv1dWithInitialization(
                                            in_channels=dim_inp,
                                            out_channels=self.channels,
                                            kernel_size=kernel_size,
                                            stride=1,
                                            padding=padding, bias=True
                                        ))
                self.net.append(torch.nn.BatchNorm1d(self.channels))
                self.net.append(torch.nn.LeakyReLU(0.1))
                self.net.append(torch.nn.Dropout(0.1))

            self.net.append(Conv1dWithInitialization(
                                            in_channels=self.channels,
                                            out_channels=out_num_channel,
                                            kernel_size=kernel_size,
                                            stride=1,
                                            padding=padding, bias=True
                                        ))

    def forward(self, x):
        out = x
        for m in self.net:
            out = m(out)
        return out

class DiffusionEmbedding(nn.Module):
    """ Time step embedding using SiLU """
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x) # SiLU activation
        x = self.projection2(x)
        x = F.silu(x) # SiLU activation
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * frequencies
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table

# --- Diffusion Worker (Core Diffusion Logic) ---
class Diffusion_Worker(nn.Module):
    
    def __init__(self, args, u_net=None):
        super(Diffusion_Worker, self).__init__()

        self.args = args
        self.device = args.device
        
        self.parameterization = args.parameterization
        self.net = u_net
        self.diff_train_steps = args.diff_steps

        self.beta_start = args.beta_start
        self.beta_end = args.beta_end
        self.beta_schedule = args.beta_schedule

        self.v_posterior = 0.0
        self.original_elbo_weight = 0.0
        self.l_simple_weight = 1
        self.loss_type = "l2"

        self.set_new_noise_schedule(None, self.beta_schedule, self.diff_train_steps, self.beta_start, self.beta_end)
        self.clip_denoised = True
        self.nn = u_net

    def set_new_noise_schedule(self, given_betas=None, beta_schedule="linear", diff_steps=1000, beta_start=1e-4, beta_end=2e-2):  
        if exists(given_betas):
            betas = given_betas
        else:
            if beta_schedule == "linear":
                betas = np.linspace(beta_start, beta_end, diff_steps)
            elif beta_schedule == "cosine":
                betas = cosine_beta_schedule(diff_steps)
            else:
                raise NotImplementedError(beta_schedule)

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.num_timesteps = int(betas.shape[0])

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas', to_torch(alphas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))
        
        # Calculations for posterior (used in p_mean_variance and q_posterior)
        posterior_variance = (1 - self.v_posterior) * betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod) + self.v_posterior * betas
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        self.register_buffer('posterior_mean_coef1', to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch((1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        return loss  

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: noise_like(x_start.shape, x_start.device))
        return (extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def train_forward(self, x0, condition=None, ar_init=None, future_gt=None, prev_scale_out=None, return_mean=True):
        
        x = x0 # Y_s^0 [B, C, L_pred]
        cond_hist = condition # X_0 [B, C, L_hist]
        
        B = np.shape(x)[0]
        t = torch.randint(0, self.num_timesteps, size=[(B+1)//2,]).long().to(self.device)
        t = torch.cat([t, self.num_timesteps-1-t], dim=0)
        t = t[:B]

        noise = torch.randn_like(x)
        x_k = self.q_sample(x_start=x, t=t, noise=noise) # Y_s^k
       
        # Call Denoising Network
        model_out = self.net.forward_fixed(
            xt=x_k, 
            timesteps=t, 
            cond=cond_hist, 
            ar_init=ar_init,
            future_gt=future_gt, 
            prev_scale_out=prev_scale_out
        )
        
        if self.parameterization == "noise":
            target = noise 
        elif self.parameterization == "x_start":
            target = x
        
        model_out = model_out.permute(0,2,1) # [B, L, C]
        target = target.permute(0,2,1) # [B, L, C]

        loss = self.get_loss(model_out, target, mean=False).mean(dim=2).mean(dim=1)
        loss_simple = loss.mean() * self.l_simple_weight
        loss = loss_simple 
        
        return loss
    
    @torch.no_grad()
    def p_sample(self, x, t, cond=None, ar_init=None, prev_scale_out=None, clip_denoised=True):
        
        b, *_, device = *x.shape, x.device
        
        model_mean, _, model_log_variance = self.p_mean_variance(
            x=x, 
            t=t, 
            cond_ts=cond, 
            ar_init=ar_init, 
            prev_scale_out=prev_scale_out, 
            clip_denoised=clip_denoised
        )

        noise = noise_like(x.shape, device, repeat=False)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def ddpm_sampling(self, x1=None, cond=None, ar_init=None, prev_scale_out=None):
        
        x = x1 # Initial noise
        b = np.shape(x1)[0]
        
        for i in reversed(range(0, self.num_timesteps)):
            t = torch.full((b,), i, device=self.device, dtype=torch.long)
            x = self.p_sample(
                x, t, 
                cond=cond, 
                ar_init=ar_init, 
                prev_scale_out=prev_scale_out,
                clip_denoised=self.clip_denoised
            )

        return x
    
    # Required helper functions for p_mean_variance
    def predict_start_from_noise(self, x_t, t, noise):
        return (
                extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )
    
    def q_posterior(self, x_start, x_t, t):
        posterior_mean = (
                extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start +
                extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = torch.log(torch.maximum(posterior_variance, torch.tensor(1e-20, device=x_t.device)))
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, cond_ts, ar_init, prev_scale_out, clip_denoised: bool):

        model_out = self.nn.forward_fixed(
            xt=x, 
            timesteps=t, 
            cond=cond_ts, 
            ar_init=ar_init, 
            future_gt=None, 
            prev_scale_out=prev_scale_out
        )
        
        if self.parameterization == "noise":
            x_recon = self.predict_start_from_noise(x, t=t, noise=model_out)
        else:
            x_recon = model_out

        if clip_denoised:
            x_recon.clamp_(-self.args.our_ddpm_clip, self.args.our_ddpm_clip)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_variance, posterior_log_variance

# --- Denoising Network (The U-Net Core) ---
class DenoiseNetwork(nn.Module):
    """ The Denoising Network (based on My_DiffusionUnet_v0). """
    def __init__(self, args, num_vars, seq_len, pred_len, net_id=0):
        super(DenoiseNetwork, self).__init__()

        self.args = args
        self.num_vars = num_vars
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.device = args.device

        self.net_id = net_id
        self.num_bridges = len(args.smoothed_factors) + 1 

        self.dim_diff_step = args.ddpm_dim_diff_steps 
        self.diffusion_embedding = DiffusionEmbedding(num_steps=args.diff_steps, embedding_dim=self.dim_diff_step)
        self.act = lambda x: x * torch.sigmoid(x) 

        self.channels = args.ddpm_inp_embed 
        self.dim_intermediate_enc = args.ddpm_channels_fusion_I 
        
        # 1. Input Projection: Y_s^k -> Embedding
        self.input_projection = InputConvNetwork(args, self.num_vars, self.channels, num_layers=args.ddpm_layers_inp)
        
        # 2. Encoder: Process Embedding + Time
        self.enc_conv = InputConvNetwork(args, self.channels + self.dim_diff_step, self.dim_intermediate_enc, num_layers=args.ddpm_layers_I)
        
        # 3. History Projection (Linear Mapping -> Z_history)
        if self.args.individual:
            self.cond_projections = nn.ModuleList([nn.Linear(self.seq_len, self.pred_len) for _ in range(self.num_vars)])
        else:
            self.cond_projection = nn.Linear(self.seq_len, self.pred_len)

        # 4. Decoder (Combine Conv) - Input Channels calculation for concatenation
        decoder_input_channels = self.dim_intermediate_enc + self.num_vars # Enc_Out + Z_mix
        
        if self.net_id < self.num_bridges - 1:
            decoder_input_channels += self.num_vars # + Coarser_Trend_Estimate
        if args.use_ar_init:
            decoder_input_channels += self.num_vars # + AR_Init
        
        self.combine_conv = InputConvNetwork(args, decoder_input_channels, self.num_vars, num_layers=args.ddpm_layers_II, ddpm_channels_conv=args.dec_channel_nums)
        
    def forward_fixed(self, xt, timesteps, cond=None, ar_init=None, future_gt=None, prev_scale_out=None):
        """ The corrected forward pass matching authors' flow (Late Concatenation) """
        
        cond_hist = cond # X_0 or X_s [B, C, L_hist]

        # 1. Time Embedding
        diffusion_emb = self.diffusion_embedding(timesteps.long())
        diffusion_emb = self.act(diffusion_emb)
        diffusion_emb = diffusion_emb.unsqueeze(-1).repeat(1, 1, xt.shape[-1])

        # 2. Input Projection (Noisy Sample Y_s^k) + 3. Encoder
        out = self.input_projection(xt) 
        out = self.enc_conv(torch.cat([diffusion_emb, out], dim=1)) 

        # 4. History Projection (Linear Mapping -> Z_history)
        if self.args.individual:
            pred_out = torch.zeros([xt.size(0), self.num_vars, self.pred_len], dtype=xt.dtype).to(xt.device)
            for i in range(self.num_vars):
                pred_out[:, i, :] = self.cond_projections[i](cond_hist[:, i, :])
        else:
            pred_out = self.cond_projection(cond_hist.permute(0, 2, 1)).permute(0, 2, 1)
        
        # 5. Future Mixup (Training only)
        if self.training and self.args.use_future_mixup and future_gt is not None:
            rand_for_mask = torch.rand_like(future_gt).to(self.device)
            pred_out = rand_for_mask * pred_out + (1 - rand_for_mask) * future_gt # Z_mix

        # 6. Final Concatenation [Enc_Out, Z_mix, (AR_Init), (Coarser_Trend)]
        concatenation_list = [out, pred_out]
        
        if self.args.use_ar_init:
            concatenation_list.append(ar_init)
            
        if self.net_id < self.num_bridges - 1:
            concatenation_list.append(prev_scale_out)

        out = self.combine_conv(torch.cat(concatenation_list, dim=1))
        
        # Residual Connection
        if self.args.use_residual:
            out = out + pred_out

        return out

# --- Main Architecture ---

class BaseMapping(nn.Module):
    """ Linear Baseline for AR Init (from DDPM.py) """
    def __init__(self, args, seq_len=None, pred_len=None):
        super(BaseMapping, self).__init__()

        self.args = args
        self.seq_len = args.seq_len if seq_len is None else seq_len
        self.pred_len = args.pred_len if pred_len is None else pred_len
        
        # CRITICAL FIX: BaseMapping must use C_OUT (1 for univariate)
        self.channels = args.c_out 
        self.individual = args.individual
        
        if self.individual:
            # ModuleList size is determined by the number of channels (1 for univariate)
            self.Linear_Trend = nn.ModuleList([nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)])
        else:
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)

    def test_forward(self, x_enc): 
        # x_enc: [B, L_enc, C]
        trend_init = x_enc.permute(0, 2, 1) # [B, C, L_enc]
        
        if self.individual:
            trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.pred_len], dtype=trend_init.dtype).to(trend_init.device)
            
            # This loop iterates self.channels times. If C=1, it runs for i=0 only.
            for i in range(self.channels):
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            trend_output = self.Linear_Trend(trend_init)
        
        return trend_output.permute(0, 2, 1) # [B, L_pred, C]


class MRDiff(nn.Module):
    """ The main cascaded diffusion model. """
    def __init__(self, args):
        super(MRDiff, self).__init__()

        self.args = args
        self.device = args.device

        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.num_vars = args.c_out 
        self.smoothed_factors = args.kernel_sizes
        
        self.num_bridges = len(self.smoothed_factors) + 1 

        self.rev_norm = WindowNormalize(eps=1e-5).to(args.device) if args.use_window_normalization else None
        
        self.decompsitions = nn.ModuleList([series_decomp(i) for i in self.smoothed_factors])
        
        self.base_models = nn.ModuleList([BaseMapping(args, seq_len=self.seq_len, pred_len=self.pred_len) for i in range(self.num_bridges)])

        self.u_nets = nn.ModuleList([DenoiseNetwork(args, self.num_vars, self.seq_len, self.pred_len, net_id=i) for i in range(self.num_bridges)])
        self.diffusion_workers = nn.ModuleList([Diffusion_Worker(args, self.u_nets[i]) for i in range(self.num_bridges)])

    def _normalize_window(self, x_enc, x_dec):
        """ Apply RevIN-like normalization using lookback stats. """
        if self.args.use_window_normalization:
            x_enc_perm = x_enc.permute(0, 2, 1) # [B, C, L_hist]
            x_enc_i, mean_h, std_h = self.rev_norm(x_enc_perm)
            
            x_dec_perm = x_dec.permute(0, 2, 1) # [B, C, L_pred]
            x_dec_i = (x_dec_perm - mean_h) / std_h
            
            return x_enc_i.permute(0, 2, 1), x_dec_i.permute(0, 2, 1), mean_h, std_h
        else:
            B, L, C = x_enc.shape
            mean_h = torch.zeros(B, C, 1, device=self.device)
            std_h = torch.ones(B, C, 1, device=self.device)
            return x_enc, x_dec, mean_h, std_h

    def obatin_multi_trends(self, batch_x):
        """ Decompose using Moving Average. batch_x: (B, L, N) -> [Trend_1, Trend_2, ..., Trend_{S-1}] """
        batch_x_trends = []
        batch_x_trend_0 = batch_x
        for i in range(self.num_bridges - 1):
            _, batch_x_trend = self.decompsitions[i](batch_x_trend_0)
            batch_x_trends.append(batch_x_trend)
            batch_x_trend_0 = batch_x_trend
        return batch_x_trends

    def train_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, return_mean=True, meta_weights=None, train_val=False):
        
        x_past, x_future, mean_h, std_h = self._normalize_window(x_enc, x_dec[:, -self.pred_len:, :])

        future_trends = self.obatin_multi_trends(x_future) 
        past_trends = self.obatin_multi_trends(x_past)     
        future_trends = [x_future] + future_trends
        
        ar_init_trends = []
        for i in range(self.num_bridges):
            past_trend_input = x_past if i == 0 else past_trends[i-1] 
            past_trend_denorm = self.rev_norm.denormalize(past_trend_input.permute(0, 2, 1), mean_h, std_h).permute(0, 2, 1)
            
            linear_guess = self.base_models[i].test_forward(past_trend_denorm[:, -self.seq_len:, :]).detach()
            
            linear_guess_norm = (linear_guess.permute(0, 2, 1) - mean_h) / std_h
            ar_init_trends.append(linear_guess_norm.permute(0, 2, 1))

        total_loss = []
        
        for i in range(self.num_bridges):
            
            X0 = future_trends[i].permute(0, 2, 1) # Y_s^0 [B, C, L_pred]
            cond_hist = x_past.permute(0, 2, 1) # X_0 [B, C, L_hist]
            ar_init = ar_init_trends[i].permute(0, 2, 1) 
            
            coarser_trend = future_trends[i+1].permute(0, 2, 1) if i < self.num_bridges - 1 else None
            
            loss_i = self.diffusion_workers[i].train_forward(
                x0=X0, 
                condition=cond_hist, 
                ar_init=ar_init,
                future_gt=X0,
                prev_scale_out=coarser_trend
            )
            total_loss.append(loss_i)

        return torch.stack(total_loss).mean()

    @torch.no_grad()
    def test_forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        
        x_past, x_future, mean_h, std_h = self._normalize_window(x_enc, x_dec[:, -self.pred_len:, :])
        past_trends = self.obatin_multi_trends(x_past)
        
        ar_init_trends = []
        for i in range(self.num_bridges):
            past_trend_input = x_past if i == 0 else past_trends[i-1] 
            past_trend_denorm = self.rev_norm.denormalize(past_trend_input.permute(0, 2, 1), mean_h, std_h).permute(0, 2, 1)
            linear_guess = self.base_models[i].test_forward(past_trend_denorm[:, -self.seq_len:, :]).detach()
            linear_guess_norm = (linear_guess.permute(0, 2, 1) - mean_h) / std_h
            ar_init_trends.append(linear_guess_norm.permute(0, 2, 1))

        B, C, L_pred = x_past.shape[0], self.num_vars, self.pred_len
        X_T_coarse = torch.randn(B, C, L_pred, device=self.device)
        
        all_outs = []
        for i in range(self.args.sample_times):
            
            X1 = X_T_coarse 
            
            # Coarse-to-Fine Sampling
            for j in reversed(range(0, self.num_bridges)): 
                
                cond_hist = x_past.permute(0, 2, 1) 
                
                ar_init = ar_init_trends[j].permute(0, 2, 1) 
                coarser_trend_estimate = X1
                
                # Perform DDPM Sampling (K steps)
                X1 = self.diffusion_workers[j].ddpm_sampling(
                    x1=X1, 
                    cond=cond_hist, 
                    ar_init=ar_init, 
                    prev_scale_out=coarser_trend_estimate
                )

                if j == 0:
                    res_out = X1 

            outs_i = res_out.permute(0, 2, 1).to(self.device) 

            # Denormalize (Global Inverse Scaling)
            outs_i_denorm = outs_i * std_h.permute(0, 2, 1) + mean_h.permute(0, 2, 1)
            
            all_outs.append(outs_i_denorm)
            
        all_outs = torch.stack(all_outs, dim=0) 
        outputs = all_outs.mean(0) 

        return outputs[:, -self.args.pred_len:, :]

# Alias for compatibility with Exp_Main
class Model(MRDiff):
    pass