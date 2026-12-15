import torch
import torch.nn as nn
import lightning.pytorch as pl
import torch.nn.functional as F

class FusionNetwork(pl.LightningModule):
    def __init__(self, input_dim=3, hidden_dim=16, learning_rate=1e-4):
        """
        Simple MLP to fuse predictions.
        Input Dim: 3 (TFT Prediction, CatBoost Prediction, Grid Position)
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, 1)
        
        self.dropout = nn.Dropout(0.1)
        self.learning_rate = learning_rate
        
    def forward(self, x):
        # Use Tanh activation for stability (bounded between -1 and 1)
        x = torch.tanh(self.layer1(x))
        x = self.dropout(x)
        
        x = torch.tanh(self.layer2(x))
        
        x = self.output_layer(x)
        return x
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.l1_loss(y_hat, y.unsqueeze(1)) # MAE Loss
        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.l1_loss(y_hat, y.unsqueeze(1))
        self.log("val_loss", loss)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
