import torch
import numpy as np

from KEYS import MNIST_KEY
from architectures import UNet2D, MLP

def rbf_kernel(x1, x2, bandwidth):
    """ 
    Radial Basis Function (Gaussian) kernel.
    """
    return torch.exp(- (torch.cdist(x1, x2) ** 2) / (2 * bandwidth ** 2))


def compute_density_and_data(x_grid, x_context, y_context, bandwidth, epsilon, device):
    """
    Interpolate scalar data from x_context/y_context onto x_grid using RBF.
    
    Args:
        x_grid: [B, H, W, 2] - grid points
        x_context: [B, Nc, 2] - context points
        y_context: [B, Nc, 1] - context values
        bandwidth: float - bandwidth for Gaussian kernel
        epsilon: float - small value to avoid division by zero        
    Returns:
        density_grid: [B, H, W] - density values on the grid
        data_grid: [B, H, W] - interpolated values on the grid
    """
    
    B, H, W, _ = x_grid.shape

    x_grid_flat = x_grid.view(B, H * W, 2) # [B, H * W, 2]

    rbf_values = rbf_kernel(x_grid_flat, x_context, bandwidth)  # [B, H * W, Nc]
    density = torch.sum(rbf_values, dim=2, keepdim=False)  # [B, H * W]
    density_grid = density.view(B, H, W) # [B, H, W]
    
    density_normalized = rbf_values / (density.unsqueeze(-1) + epsilon) # [B, H * W, Nc] / [B, H * W, 1] = [B, H * W, Nc]
    data = torch.bmm(density_normalized, y_context) # [B, H * W, Nc] x [B, Nc, 1] = [B, H * W, 1]    
    data_grid = data.view(B, H, W) # [B, H, W]
    
    density_grid = density_grid.unsqueeze(-1) # [B, H, W, 1]
    data_grid = data_grid.unsqueeze(-1) # [B, H, W, 1]

    return density_grid, data_grid




class Encoder(torch.nn.Module):
    def __init__(self, encoder_bandwidth, epsilon, device, dataset, name='Encoder'):
        super(Encoder, self).__init__()
        
        self.encoder_bandwidth = encoder_bandwidth
        self.epsilon = epsilon
        
        self.device = device
        self.name = name
        self.dataset = dataset
        self.activation = torch.nn.Sigmoid()
        self.sigma_fn = torch.exp
        self.bandwidth = torch.nn.Parameter(np.log(self.encoder_bandwidth) * torch.ones(1), requires_grad=False) # can be also learnable


    def forward(self, x_grid, x_context, y_context):
        density_grid, data_grid = compute_density_and_data(x_grid, x_context, y_context, bandwidth=self.sigma_fn(self.bandwidth), epsilon=self.epsilon, device=self.device) # density_grid: [B, H, W, 1], data_grid: [B, H, W, 1]
        if self.dataset == MNIST_KEY:
            density_grid = self.activation(density_grid)

        y_out = torch.cat([density_grid, data_grid], dim=-1)
        return y_out # y_out: [B, H, W, 2]



class Decoder(torch.nn.Module):
    def __init__(self, decoder_bandwidth, epsilon, device, name='Decoder'):
        super(Decoder, self).__init__()
        
        self.device = device
        self.name = name
        self.epsilon = epsilon
        
        self.bandwidth = torch.nn.Parameter(np.log(decoder_bandwidth) * torch.ones(1), requires_grad=False) # can be also learnable
        self.sigma_fn = torch.exp
        
    def forward(self, x_grid, x_target, feature_map):
        B, H, W, C = feature_map.shape

        x_grid_flat = x_grid.view(B, H * W, 2)   # [B, H * W, 2]
        h_flat = feature_map.view(B, H * W, C)   # [B, H * W, 16]
        
        rbf_values = rbf_kernel(x_target, x_grid_flat, self.sigma_fn(self.bandwidth)) # rbf_values: [B, Nt, H * W]
        y_out = torch.bmm(rbf_values, h_flat) / (rbf_values.sum(dim=2, keepdim=True) + self.epsilon)  # [B, Nt, 16] / [B, Nt, 1] = [B, Nt, 16]

        return y_out



class Component(torch.nn.Module):
    def __init__(self, in_channels, out_channels, device, name):
        super(Component, self).__init__()
        self.device = device
        self.name = name
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.g = self.build_weight_model()


    def build_weight_model(self):        
        model = MLP(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            hidden_dim=64,
            num_layers=6,     # total number of layers (including output)
            activation=torch.nn.ReLU
        )
        return model


    def forward(self, y_interpolated): 
        y_out = self.g(y_interpolated) # y_out: [B, Nt, 1]
        return y_out


class ConvCNP(torch.nn.Module):
    def __init__(self, args, config):
        super(ConvCNP, self).__init__()
        
        self.device = args.device
        self.K = args.K
        self.dataset = args.dataset

        self.H = config["internal_grid"]["H"]
        self.W = config["internal_grid"]["W"]
        self.epsilon = config["epsilon"]
        self.encoder_bandwidth = config["encoder_bandwidth"]
        self.decoder_bandwidth = config["decoder_bandwidth"]
        
        self.MARGIN = 0.1 # margin added to min and max of x_target to define x_grid range
        self.SIGMA_MAX = 10.0 # max sigma value after softplus
        self.SIGMA_MIN = 1e-3  # min sigma value after softplus
        
        self.softplus_fn = torch.nn.Softplus()
        
        self.encoder = Encoder(encoder_bandwidth=self.encoder_bandwidth,
                                epsilon=self.epsilon,
                                device=self.device,
                                dataset=self.dataset)
        
        self.unet_inchannels = 2 # density + data
        self.unet = UNet2D(in_channels=self.unet_inchannels, out_channels=2, base_channels=64)
        
        self.decoder = Decoder(decoder_bandwidth=self.decoder_bandwidth,
                                epsilon=self.epsilon,
                                device=self.device)
        
        self.out_channels = 3 # mu, sigma, pi
        self.components = torch.nn.ModuleList([
            Component(
                in_channels=self.unet.out_channels,
                out_channels=self.out_channels,
                device=self.device,
                name=f'component_{k}'
            ) for k in range(self.K)
        ])
        
        self.to(self.device)
        
        print(f'ConvCNP model with K={self.K} components is initialized on device {self.device}.')
        
    
    def forward(self, x_context, y_context, x_target):        
        B = x_context.shape[0] # batch size
        
        x_min = torch.amin(x_target, dim=(0, 1)) - self.MARGIN # min across batch_size and Nt points
        x_max = torch.amax(x_target, dim=(0, 1)) +  self.MARGIN # max across batch_size and Nt points
        
        x_min = x_min.cpu().numpy() if isinstance(x_min, torch.Tensor) else x_min
        x_max = x_max.cpu().numpy() if isinstance(x_max, torch.Tensor) else x_max
        
        # longitude resolution
        x0_grid = torch.linspace(x_min[0], x_max[0], self.H).to(self.device) # end inclusive
        
        # latitude resolution
        x1_grid = torch.linspace(x_min[1], x_max[1], self.W).to(self.device) # end inclusive
        
        X0, X1 = torch.meshgrid(x0_grid, x1_grid, indexing='ij')
        x_grid = torch.stack((X0, X1), dim=-1)  # x_grid:[H, W, 2]
        x_grid = x_grid.unsqueeze(0).repeat(B, 1, 1, 1) # x_grid:[B, H, W, 2]
        
        h = self.encoder(x_grid, x_context, y_context) # h:[B, H, W, 1]
            
        feature_map = self.unet(h) # input: h:[B, H, W, 1], output: h:[B, H, W, 16]
        
        y_interpolated = self.decoder(x_grid, x_target, feature_map)
        y_interpolated = y_interpolated.to(self.device)
        
        mu_list, sigma_list, logit_pi_list = zip(*[
            self._process_component(component, y_interpolated)
            for component in self.components
        ])
        
        mu = torch.cat(mu_list, dim=-1)          # [B, Nt, K]
        sigma = torch.cat(sigma_list, dim=-1)    # [B, Nt, K]
        logits = torch.cat(logit_pi_list, dim=-1)# [B, Nt, K]
        log_pi = torch.log_softmax(logits, dim=-1)   # [B, Nt, K]
        
        return mu, sigma, log_pi # [B, Nt, K], [B, Nt, K], [B, Nt, K]
    
    
    def _process_component(self, component, y):
        dist_params = component(y)  # [B, Nt, 3]
        mu, sigma, logit_pi = torch.chunk(dist_params, 3, dim=2)
        sigma = torch.clamp(self.softplus_fn(sigma), min=self.SIGMA_MIN, max=self.SIGMA_MAX)
        return mu, sigma, logit_pi

