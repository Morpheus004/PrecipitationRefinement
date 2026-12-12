"""Train one refinement model on JJAS (June-September) GenCast forecasts against IMERG.

This is the entry point used on the cluster (see model_training.sh). It shows a
single run; other models are trained by changing the model, scaling type and
hyperparameters below (see models.csv for the values used for each checkpoint).
The paper's models were trained on the 2013-2023 ensemble mean, i.e. a
ConcatDataset of JJASDatasetMean passed to jjas_main via `dataset=`.

Models available (from Models/):
    RefinementModel(input_channels=1, hidden_channels=[32,64,32], kernel_size=k)   # ConvLSTM
    TrajGRU(1, hidden_channels=[256,512], kernel_size=k, L=L)                        # TrajGRU
    UNet(...)                                                                         # U-Net
Scaling types (cust_types.ScalingType): 'NoScaling', 'GlobalMax', 'BoxCox', 'GridwiseAnomaly'.

Data paths are set inside Versions/jjas.py (jjas_main). Results are tracked with MLflow.
"""
import gc

import torch

from cust_types import ScalingType
from logger_config import setup_logger
from Models import TrajGRU
from Versions import jjas

if __name__ == '__main__':
    batch_size = 128
    hidden_channels = [256, 512]
    kernel_size = 3
    L = 10
    scaling_type: ScalingType = 'NoScaling'

    model = TrajGRU(1, hidden_channels, kernel_size, L)
    hc = '_'.join(map(str, hidden_channels))
    run_name = f"1_Traj_run_b{batch_size}_h{hc}_L{L}_k{kernel_size}"
    experiment_name = f"Traj_JJAS_{scaling_type}_h{hc}"
    description = (f"Run with kernel size {kernel_size} and batch size {batch_size} "
                   f"with hidden channels as {hc} and L as {L}")

    logger = setup_logger('traj_noscale')
    log_file = "/scratch/IITB/monsoon_lab/24d1236/pratham/Model/model_training.log"
    jjas.jjas_main(logger=logger,
                   model=model,
                   batch_size=batch_size,
                   experiment_name=experiment_name,
                   run_name=run_name,
                   description=description,
                   hidden_channels=hidden_channels,
                   scaling_type=scaling_type,
                   kernel_size=kernel_size,
                   log_file=log_file
                   )
    del model
    gc.collect()
    torch.cuda.empty_cache()
