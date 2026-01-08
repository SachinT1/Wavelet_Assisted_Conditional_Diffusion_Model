# File: exp_main.py
import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Imports necessary for running the experiment
from data_loader import get_dataloader 
from mr_diff_model import Model as MRDiffModel 
from utils_metrics import metric

class Exp_Main(object):
    """ Consolidated Experiment class including Exp_Basic functionality. """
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
                
                loss = self.model.train_forward(batch_x, None, batch_y, None, train_val=True) 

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

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))

                loss.backward()
                model_optim.step()

            print(f"Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")
            train_loss = np.average(train_loss)

            vali_loss = self.vali(vali_data, vali_loader)

            print("Epoch: {0} | Train Loss: {1:.7f} | Vali Loss: {2:.7f}".format(
                epoch + 1, train_loss, vali_loss))
            
            # Early Stopping Logic 
            if vali_loss < best_val_loss:
                best_val_loss = vali_loss
                patience_count = 0
                torch.save(self.model.state_dict(), os.path.join(path, 'checkpoint.pth'))
                print("Model saved.")
            else:
                patience_count += 1
                if patience_count >= self.args.patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        best_model_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model


    def test(self, setting):

        test_data, test_loader = self._get_data(flag='test')
        
        print('Loading best model for testing...')
        path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(path))

        preds = []
        trues = []
        
        # Lists for visualization (Original Scale)
        vis_preds = []
        vis_trues = []
        vis_inputs = []

        folder_path = os.path.join(self.args.checkpoints, setting, 'visuals')
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                
                outputs = self.model.test_forward(batch_x, None, batch_y, None) # [B, L_pred, C]
                
                # --- Metrics Calculation on SCALED (Normalized) Data ---
                outputs_np = outputs.detach().cpu().numpy()
                batch_y_np = batch_y.detach().cpu().numpy()
                input_x_np = batch_x.detach().cpu().numpy()

                preds.append(outputs_np)
                trues.append(batch_y_np)

                # --- Inverse Transform for Visualization Only ---
                if test_data.scale:
                    outputs_inv = self._inverse_transform(outputs_np, test_data)
                    batch_y_inv = self._inverse_transform(batch_y_np, test_data)
                    input_x_inv = self._inverse_transform(input_x_np, test_data)
                else:
                    outputs_inv = outputs_np
                    batch_y_inv = batch_y_np
                    input_x_inv = input_x_np
                
                # Save first 5 batches for visualization loop
                if i < 20:
                    self.visualize(i, input_x_inv[0], batch_y_inv[0], outputs_inv[0], folder_path)
                
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        
        # Calculate metrics on the NORMALIZED scale (to match expected ~0.2 MAE)
        mae, mse, rmse, mape, mspe, rse, corr, nrmse = metric(preds, trues)
        
        print(f'\n--- Final Test Metrics (Normalized Scale) ---')
        print(f'MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}')

        # Save results
        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write(f'MAE: {mae:.4f}, MSE: {mse:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}\n')
        f.write('\n')
        f.close()
        
        return mae, mse, rmse, mape, mspe, rse, corr, nrmse

    def _inverse_transform(self, data, dataset):
        """ Transforms 3D data (Batch, Seq_Len, Channels) back to original scale. """
        shape = data.shape
        data_flat = data.reshape(-1, shape[-1])
        data_inv = dataset.scaler.inverse_transform(data_flat)
        return data_inv.reshape(shape)

    def visualize(self, index, input, true, pred, folder_path):
        """ Saves plots of History + Forecast vs Actual (Original Scale) """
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