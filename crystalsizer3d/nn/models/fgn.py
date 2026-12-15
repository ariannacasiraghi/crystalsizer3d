import torch.nn as nn
import torch.nn.functional as F
from timm.layers.norm_act import BatchNormAct2d


class CondBatchNormAct2d(BatchNormAct2d):
    """
    BatchNormAct2d with scale (gamma) and shift (beta) perturbed by a noise embedding e:
        gamma(e) = gamma* + W_gamma e,   beta(e) = beta* + W_beta e
        W_gamma and W_beta are two learnt matrices of shape (C, cond_dim), where cond_dim is the noise conditioning dimension
        gamma* and beta* are initialized from the pretrained RegNetZ BN values (i.e., the "mean" values of the model), then trained

    """

    def __init__(self, bn: BatchNormAct2d, cond_dim: int):
        # Build a fresh BN layer of the same size as the original BN layer,
        # then copy the original BN layer's parameters, running stats, dropout, and activation into it
        super().__init__(
            bn.num_features, 
            eps=bn.eps, # 1e-5 in RegNetZ
            momentum=bn.momentum, # 0.1 in RegNetZ 
            affine=bn.affine,  
            track_running_stats=bn.track_running_stats, 
        )
        self.load_state_dict(bn.state_dict())
        self.drop = bn.drop 
        self.act = bn.act 

        # The new learnt matrices W_gamma and W_beta, each of shape (C, cond_dim), initialised to zero
        self.to_dgamma = nn.Linear(cond_dim, bn.num_features, bias=False)
        self.to_dbeta = nn.Linear(cond_dim, bn.num_features, bias=False)
        nn.init.zeros_(self.to_dgamma.weight)
        nn.init.zeros_(self.to_dbeta.weight)

        # Noise embedding e, of shape (B, cond_dim); set from outside before each forward pass
        self.e = None

    # New forward pass that separates normalisation from affine steps
    def forward(self, x):
        # If no noise is given, the layer behaves like the original layer
        if self.e is None:
            return super().forward(x)

        # Step 1: Normalise only, no affine (weight=None, bias=None), while still updating the running-stats during training
        if self.training and self.track_running_stats:
            self.num_batches_tracked.add_(1)
        bn_training = self.training or (self.running_mean is None and self.running_var is None)
        x_hat = F.batch_norm(
            x,
            self.running_mean if not self.training or self.track_running_stats else None,
            self.running_var if not self.training or self.track_running_stats else None,
            None, None, #weight (gamma) and bias (beta)
            bn_training, self.momentum, self.eps,
        )

        # Step 2: Per-sample affine: (C,) + (B, C) -> (B, C), then broadcast over (h, w)
        B, C = x.shape[:2]
        gamma = self.weight + self.to_dgamma(self.e)
        beta = self.bias + self.to_dbeta(self.e)
        x = x_hat * gamma.view(B, C, 1, 1) + beta.view(B, C, 1, 1)

        # Same dropout and activation as the original BN layer
        x = self.drop(x)
        x = self.act(x)
        return x


def convert_to_cond_bn(module: nn.Module, cond_dim: int) -> int:
    """
    Replace every BatchNormAct2d inside module (at any depth) with a CondBatchNormAct2d
    that starts as an exact copy of it. Returns the number of layers replaced.
    """
    n_replaced = 0
    
    for name, child in module.named_children():
        if isinstance(child, BatchNormAct2d) and not isinstance(child, CondBatchNormAct2d):
            setattr(module, name, CondBatchNormAct2d(child, cond_dim))
            n_replaced += 1
        else:
            n_replaced += convert_to_cond_bn(child, cond_dim) # Recursive step
    return n_replaced


def set_noise_embedding(module: nn.Module, e):
    """
    Give the noise embedding e (or None) to every CondBatchNormAct2d inside module.
    """
    for m in module.modules():
        if isinstance(m, CondBatchNormAct2d):
            m.e = e