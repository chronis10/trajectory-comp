import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class AISDataset(Dataset):
    def __init__(self, csv_path, window_size=64, min_traj_len=100):
        self.window_size = window_size
        self.trajectories = []
        
        df = pd.read_csv(csv_path)
        df = df.sort_values(['MMSI', 'BaseDateTime'])
        
        for mmsi, group in df.groupby('MMSI'):
            if len(group) < min_traj_len:
                continue
                
            lon = group['LON'].values
            lat = group['LAT'].values
            traj = np.stack([lon, lat], axis=1)
            
            for i in range(0, len(traj) - window_size, window_size // 2):
                window = traj[i:i + window_size]
                if len(window) == window_size:
                    self.trajectories.append(window)
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        traj = self.trajectories[idx]
        traj = traj - traj[0]  # center
        return torch.tensor(traj, dtype=torch.float32)