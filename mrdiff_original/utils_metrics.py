# File: utils_metrics.py
import numpy as np

def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def MSE(pred, true):
    return np.mean((pred - true) ** 2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    # Avoid division by zero/near-zero by clamping true values
    true_safe = np.where(np.abs(true) < 1e-6, 1.0, true) 
    return np.mean(np.abs((pred - true) / true_safe))

def MSPE(pred, true):
    # Avoid division by zero/near-zero by clamping true values
    true_safe = np.where(np.abs(true) < 1e-6, 1.0, true) 
    return np.mean(np.square((pred - true) / true_safe))

def metric(pred, true):
    """ Calculates relevant metrics """
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    
    # We return dummy zeros for RSE, CORR, NRMSE for compatibility with Exp_Main logging
    return mae, mse, rmse, mape, mspe, 0.0, 0.0, 0.0