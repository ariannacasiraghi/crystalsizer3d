"""
FGN evaluation: compute probabilistic metrics on the predicted vertices, given K draws per test image.
"""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict

import torch
from scipy.stats import spearmanr
from torch import Tensor

from crystalsizer3d import USE_CUDA, logger
from crystalsizer3d.nn.manager import Manager


def pairwise_draw_distances(v: Tensor, nv: Tensor) -> Tensor:
    """
    Compute distances between the K draws of each image.
    v: (B, K, V, 3) padded vertices, nv: (B, K) number of valid vertices.
    Returns d_pp: (B, K, K), which is symmetric and with diagonal elements = zero.
    """
    B, K = nv.shape
    d_pp = torch.zeros(B, K, K, device=v.device)
    for i in range(K):
        for j in range(i + 1, K):
            d = Manager._nn_vertex_distance(v[:, i], nv[:, i], v[:, j], nv[:, j])
            d_pp[:, i, j] = d
            d_pp[:, j, i] = d
    return d_pp


def per_image_metrics(d_vt: Tensor, d_pp: Tensor) -> Dict[str, Tensor]:
    """
    d_vt: (B, K) distance from each draw to the target.
    d_pp: (B, K, K) distances between draws.
    Returns a dict with one tensor of shape (B,) per metric.
    """
    B, K = d_vt.shape
    err_draw = d_vt.mean(dim=1)  # mean error of one random draw: E d(X, y)
    err_best = d_vt.amin(dim=1)  # min error of the best among the K draws (oracle: needs the target y)
    k_med = d_pp.sum(dim=2).argmin(dim=1)  # medoid: the draw that is the closest on average to the other draws
    err_medoid = d_vt.gather(1, k_med[:, None]).squeeze(1)  # error of the point estimate: d(medoid, y)
    if K > 1:
        spread = d_pp.sum(dim=(1, 2)) / (K * (K - 1))  # mean over all pairs k != k': E d(X, X')
    else:
        spread = torch.zeros_like(err_draw)
    es = err_draw - 0.5 * spread  # fair energy score
    return {
        'err_draw': err_draw,
        'err_medoid': err_medoid,
        'err_best': err_best,
        'spread': spread,
        'es': es,
    }


def summarise(m: Dict[str, Tensor]) -> Dict[str, float]:
    """
    Reduce each per-image metric to a scalar for the whole test set.
    m: output of per_image_metrics, with the batches already joined, so each tensor has shape (n_images,).
    Returns the mean of each metric over the N images, plus:
        1. spread_skill_ratio: mean spread / mean err_draw
        2. spread_error_corr: Spearman correlation between spread and err_medoid across images
    """
    out = {k: v.mean().item() for k, v in m.items()}
    out['spread_skill_ratio'] = out['spread'] / out['err_draw']  # ~1 if calibrated, < 1 overconfident
    s = m['spread'].cpu().numpy()
    if s.std() > 0:
        e = m['err_medoid'].cpu().numpy()  # error of the point estimate, not of a random draw
        out['spread_error_corr'] = float(spearmanr(s, e)[0])  # Spearman rank correlation
    else:
        out['spread_error_corr'] = float('nan')  # no spread (e.g. deterministic model)
    return out


def get_args() -> Namespace:
    """
    Parse command line arguments.
    """
    parser = ArgumentParser(description='Evaluate a trained predictor (FGN or deterministic) on the synthetic test set.')
    parser.add_argument('--model-path', type=Path, required=True,
                        help='Run file <id>_<created>.json, in the folder that also contains <id>/snapshots/.')
    parser.add_argument('--dataset-path', type=Path, default=None,
                        help='Dataset folder, if different from the one stored in the run file.')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Test images per batch. Incomplete last batches are dropped, so use a divisor of 20000.')
    parser.add_argument('--n-workers', type=int, default=4,
                        help='Data loader workers (0 for quick local checks).')
    parser.add_argument('--seed', type=int, default=0,
                        help='Fixes the test-set order and the noise draws.')
    return parser.parse_args()


def load_manager(args: Namespace) -> Manager:
    """
    Load a trained run from its JSON file and put the predictor in evaluation mode.
    """
    args_changes = {
        'runtime_args': {
            'use_gpu': USE_CUDA,
            'batch_size': args.batch_size,
            'n_dataloader_workers': args.n_workers,
            'seed': args.seed,
        },
    }
    
    if args.dataset_path is not None:
        args_changes['dataset_args'] = {'dataset_path': args.dataset_path}

    manager = Manager.load(
        model_path=args.model_path,
        args_changes=args_changes,
        save_dir=args.model_path.parent,
        print_networks=False,
    )
    manager.predictor.eval()  # The first access builds the network, loads the weights of the latest snapshot, and sets eval mode
    return manager

def main():
    args = get_args()
    manager = load_manager(args)
    fgn_noise_dim = manager.network_args.hyperparameters.get('fgn_noise_dim', 0)
    logger.info(f'Loaded {args.model_path.name}: epoch {manager.checkpoint.epoch}, fgn_noise_dim = {fgn_noise_dim}.')
    logger.info(f'Test set: {len(manager.test_loader.dataset)} images, {len(manager.test_loader)} batches.')


if __name__ == '__main__':
    main()