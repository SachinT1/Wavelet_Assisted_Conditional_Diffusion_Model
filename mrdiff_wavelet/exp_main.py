import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from datetime import datetime

from data_loader import get_dataloader 
from mr_diff_model import Model as MRDiffModel 
from utils_metrics import metric

class Exp_Main(object):
    def __init__(self, args):
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            if self.args.use_multi_gpu:
                device = torch.device('cuda:{}'.format(self.args.gpu))
                print('Use Multi-GPU: cuda:{}'.format(self.args.devices))
            else:
                device = torch.device('cuda:{}'.format(self.args.gpu))
                print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _build_model(self):
        self.args.device = self.device
        model = MRDiffModel(self.args).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=[int(id_) for id_ in self.args.devices.split(',')])
            
        return model
    
    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate, weight_decay=self.args.weight_decay)
        return model_optim

    def _get_data(self, flag):
        dataset, loader = get_dataloader(self.args, flag)
        return dataset, loader
    
    def vali(self, vali_data, vali_loader):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                # ensures we get loss without backprop
                loss = self.model.train_forward(batch_x, None, batch_y, None) 
                total_loss.append(loss.detach().cpu().item())

        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss
    
    def train(self, setting):
        train_data, train_loader = self._get_data(flag = 'train')
        vali_data, vali_loader = self._get_data(flag='val')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        patience_count = 0
        best_val_loss = float('inf')
        
        model_optim = self._select_optimizer()
        
        for epoch in range(self.args.train_epochs):
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y) in enumerate(train_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                model_optim.zero_grad()
                loss = self.model.train_forward(batch_x, None, batch_y, None)
                train_loss.append(loss.item())

                loss.backward()
                model_optim.step()

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))

            print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader)

            print("Epoch: {0} | Train Loss: {1:.7f} | Vali Loss: {2:.7f}".format(
                epoch + 1, train_loss, vali_loss))
            
            if vali_loss < best_val_loss:
                best_val_loss = vali_loss
                patience_count = 0
                # Unwrap DataParallel if present for saving
                state_dict = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) else self.model.state_dict()
                torch.save(state_dict, os.path.join(path, 'checkpoint.pth'))
                print("Model saved.")
            else:
                patience_count += 1
                if patience_count >= self.args.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        best_model_path = os.path.join(path, 'checkpoint.pth')
        state_dict = torch.load(best_model_path)
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(state_dict)
        else:
            self.model.load_state_dict(state_dict)

        return self.model

    def test(self, setting):
        test_data, test_loader = self._get_data(flag='test')
        
        print('Loading best model for testing...')
        path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
        state_dict = torch.load(path)
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(state_dict)
        else:
            self.model.load_state_dict(state_dict)

        preds_scaled = []
        trues_scaled = [] 
        preds_orig = []
        trues_orig = []
        inputs_orig = [] 

        folder_path = os.path.join(self.args.checkpoints, setting, 'visuals')
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                # Returns scaled prediction
                outputs_scaled = self.model.test_forward(batch_x, None, batch_y, None) 
                
                outputs_scaled_np = outputs_scaled.detach().cpu().numpy()
                batch_y_scaled_np = batch_y[:, -self.args.pred_len:, :].detach().cpu().numpy()
                
                preds_scaled.append(outputs_scaled_np)
                trues_scaled.append(batch_y_scaled_np)

                # Inverse Transform
                if test_data.scale:
                    outputs_orig = self._inverse_transform(outputs_scaled_np, test_data)
                    batch_y_orig = self._inverse_transform(batch_y_scaled_np, test_data)
                    input_x_orig = self._inverse_transform(batch_x.detach().cpu().numpy(), test_data)
                else:
                    outputs_orig = outputs_scaled_np
                    batch_y_orig = batch_y_scaled_np
                    input_x_orig = batch_x.detach().cpu().numpy()

                preds_orig.append(outputs_orig)
                trues_orig.append(batch_y_orig)
                inputs_orig.append(input_x_orig)
        
        preds_scaled = np.concatenate(preds_scaled, axis=0)
        trues_scaled = np.concatenate(trues_scaled, axis=0)
        preds_orig = np.concatenate(preds_orig, axis=0)
        trues_orig = np.concatenate(trues_orig, axis=0)
        inputs_orig = np.concatenate(inputs_orig, axis=0)
        
        # Metrics
        mae_s, mse_s, rmse_s, mape_s, mspe_s, _, _, _ = metric(preds_scaled, trues_scaled)
        mae_o, mse_o, rmse_o, mape_o, mspe_o, _, _, _ = metric(preds_orig, trues_orig)
        
        print(f'\n--- Test Metrics (Normalized) ---')
        print(f'MAE: {mae_s:.4f}, MSE: {mse_s:.4f}, RMSE: {rmse_s:.4f}')
        print(f'--- Test Metrics (Original Scale) ---')
        print(f'MAE: {mae_o:.4f}, MSE: {mse_o:.4f}, RMSE: {rmse_o:.4f}')

        # Logging - FIXED LINE: Use wavelet_level instead of kernel_sizes
        log_file = "result_summary.txt"
        with open(log_file, 'a') as f:
            f.write(f"\n{'---' * 10}\n")
            f.write(f"Setting: {setting} | Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            # Corrected line below:
            f.write(f"Parameters: PRED={self.args.pred_len}, SEQ={self.args.seq_len}, STAGES={self.args.wavelet_level + 1}\n")
            f.write(f"Model: {self.args.model} | Features: {self.args.features} | Wavelet: {self.args.wavelet_name}\n")
            f.write(f"--- RESULTS ---\n")
            
            f.write(f"Normalized Scale (Paper Benchmark):\n")
            f.write(f"  MAE: {mae_s:.4f}, MSE: {mse_s:.4f}, RMSE: {rmse_s:.4f}, MAPE: {mape_s:.4f}\n")
            
            if test_data.scale:
                f.write(f"Original Scale (Denormalized):\n")
                f.write(f"  MAE: {mae_o:.4f}, MSE: {mse_o:.4f}, RMSE: {rmse_o:.4f}, MAPE: {mape_o:.4f}\n")
            f.write(f"{'---' * 10}\n")
        
        # Visualizations
        total_samples = preds_orig.shape[0]
        num_vis_samples = 20
        indices = np.linspace(0, total_samples - 1, num_vis_samples, dtype=int)
        
        print(f"Saving {num_vis_samples} visualizations...")
        for idx in indices:
            self.visualize(idx, inputs_orig[idx], trues_orig[idx], preds_orig[idx], folder_path)
            
        return mae_o, mse_o, rmse_o, mape_o, mspe_o, 0, 0, 0

    def _inverse_transform(self, data, dataset):
        shape = data.shape
        data_flat = data.reshape(-1, shape[-1])
        data_inv = dataset.scaler.inverse_transform(data_flat)
        return data_inv.reshape(shape)

    def visualize(self, index, input, true, pred, folder_path):
        channel_idx = -1 
        plt.figure(figsize=(10, 6))
        
        x_in = input[:, channel_idx]
        x_true = true[:, channel_idx]
        x_pred = pred[:, channel_idx]
        
        history_range = range(len(x_in))
        future_range = range(len(x_in), len(x_in)+len(x_true))
        
        plt.plot(history_range, x_in, label='History', color='blue')
        plt.plot(future_range, x_true, label='GroundTruth', color='green')
        plt.plot(future_range, x_pred, label='Prediction', color='red', linestyle='--')
        
        plt.title(f'Test Sample {index} (Original Scale)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(folder_path, f'vis_{index}.png'))
        plt.close()