"""
FGN evaluation: load a trained predictor (FGN or deterministic), draw K samples per test image,
and compute probabilistic metrics on the predicted vertices.
"""
import json
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import Tensor

from crystalsizer3d import USE_CUDA, logger
from crystalsizer3d.nn.manager import Manager
from crystalsizer3d.util.geometry import sphere_directions, support_distance, support_function
from crystalsizer3d.util.polyhedron import calculate_polyhedral_vertices


def pairwise_draw_distances(h: Tensor) -> Tensor:
    """
    Compute distances between the K draws of each image.
    h: (B, K, M) support functions of the draws.
    Returns d_pp: (B, K, K), which is symmetric and with diagonal elements = zero.
    """
    B, K, _ = h.shape
    d_pp = torch.zeros(B, K, K, device=h.device)
    for i in range(K):
        for j in range(i + 1, K):
            d = support_distance(h[:, i], h[:, j])
            d_pp[:, i, j] = d
            d_pp[:, j, i] = d
    return d_pp


def per_image_metrics(d_vt: Tensor, d_pp: Tensor, d_vt_nn: Tensor) -> Dict[str, Tensor]:
    """
    d_vt: (B, K) support-function distance from each draw to the target.
    d_pp: (B, K, K) support-function distances between draws.
    d_vt_nn: (B, K) nearest-neighbour vertex distance from each draw to the target (the paper's L_v).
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
        # Old vertex error (_nn), only for the comparison with the baseline runs and the paper
        'err_draw_nn': d_vt_nn.mean(dim=1),
        'err_medoid_nn': d_vt_nn.gather(1, k_med[:, None]).squeeze(1),  # same medoid as above
    }


def summarise(m: Dict[str, Tensor]) -> Dict[str, float]:
    """
    Reduce each per-image metric to a scalar for the whole test set.
    m: output of per_image_metrics, with the batches already joined, so each tensor has shape (n_images,).
    Returns the mean of each metric over the n_images images, plus:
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


def pad_vertex_sets(vs: List[Tensor]) -> Tuple[Tensor, Tensor]:
    """
    Stack vertex sets of different sizes into one zero-padded tensor.
    vs: list of n tensors of shape (V_i, 3). Returns v: (n, V_max, 3) and nv: (n,) number of valid vertices.
    """
    nv = torch.tensor([len(v) for v in vs], device=vs[0].device)
    v_max = int(nv.max())
    v = torch.stack([F.pad(vi, (0, 0, 0, v_max - len(vi))) for vi in vs])
    return v, nv


def predicted_vertices(manager: Manager, Y_pred: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
    """
    Turn predicted parameters into padded 3D vertices.
    Same computation as at the start of Manager._calculate_3d_losses. If changes are needed, change them both.
    Returns v: (B, V, 3) and nv: (B,).
    """
    distances = manager.ds.prep_distances(
        distance_vals=Y_pred['distances'],
        switches=Y_pred['distance_switches'] if 'distance_switches' in Y_pred else None,
        normalise=manager.dataset_args.train_scale
    )
    origin = Y_pred['transformation'][:, :3]
    if manager.dataset_args.train_scale:
        scale = Y_pred['transformation'][:, 3]
        rotation = Y_pred['transformation'][:, 4:]
    else:
        scale = torch.ones(len(origin), device=manager.device)
        rotation = Y_pred['transformation'][:, 3:]
    v, _, nv, _ = calculate_polyhedral_vertices(
        distances=distances,
        origin=origin,
        scale=scale,
        rotation=rotation,
        symmetry_idx=manager.crystal.symmetry_idx if manager.ds.dataset_args.asymmetry is None else None,
        plane_normals=manager.crystal.N,
    )
    return v, nv


@torch.no_grad()
def evaluate(manager: Manager, n_samples: int, max_batches: Optional[int] = None) -> Tuple[Dict[str, Tensor], List[str]]:
    """
    Draw n_samples (K) predictions per test image and compute the per-image metrics.
    Returns a dict with one tensor of shape (n_images,) per metric, and the image file names in the same order.
    """
    n_batches = len(manager.test_loader) if max_batches is None else min(max_batches, len(manager.test_loader))
    u = sphere_directions(manager.fgn_n_directions, device=manager.device)  # (M, 3), same directions as in training
    per_batch = []
    image_names = []
    for i, data in enumerate(manager.test_loader):
        if i >= n_batches:
            break
        items, _, X_aug, _, X_clean_aug, Y_target = data
        image_names.extend(Path(item['image']).name for item in items)  # identifies each image (the loader shuffles)
        X = X_clean_aug if manager.dataset_args.use_clean_images else X_aug  # as in _process_batch_predictor
        X = X.to(manager.device)

        # Target vertices, padded: (B, V_t, 3) and (B,)
        v_t, nv_t = pad_vertex_sets([v.to(manager.device) for v in Y_target['vertices']])

        # K draws: each forward pass gives every image a new noise vector (identical draws if FGN is off)
        v_draws, nv_draws = [], []
        for _ in range(n_samples):
            v_k, nv_k = predicted_vertices(manager, manager.predict(X))
            v_draws.append(v_k)
            nv_draws.append(nv_k)

        # Pad all draws to the same number of vertices: v (B, K, V, 3), nv (B, K)
        v_max = max(v_k.shape[1] for v_k in v_draws)
        v = torch.stack([F.pad(v_k, (0, 0, 0, v_max - v_k.shape[1])) for v_k in v_draws], dim=1)
        nv = torch.stack(nv_draws, dim=1)

        # Support functions: one vector of M numbers per crystal
        h_t = support_function(v_t, nv_t, u)  # (B, M)
        h = torch.stack([support_function(v[:, k], nv[:, k], u) for k in range(n_samples)], dim=1)  # (B, K, M)

        # Distances: draw to target (B, K) and draw to draw (B, K, K)
        d_vt = torch.stack([support_distance(h[:, k], h_t) for k in range(n_samples)], dim=1)
        d_pp = pairwise_draw_distances(h)

        # Old vertex error, draw to target only (B, K)
        d_vt_nn = torch.stack([
            Manager._nn_vertex_distance(v[:, k], nv[:, k], v_t, nv_t) for k in range(n_samples)
        ], dim=1)
        per_batch.append(per_image_metrics(d_vt, d_pp, d_vt_nn))

        if (i + 1) % 50 == 0 or i + 1 == n_batches:
            logger.info(f'Batch {i + 1}/{n_batches}')

    # Join the batches: one tensor of shape (n_images,) per metric
    metrics = {k: torch.cat([m[k] for m in per_batch]).cpu() for k in per_batch[0]}
    return metrics, image_names


def save_results(
        args: Namespace,
        metrics: Dict[str, Tensor],
        image_names: List[str],
        summary: Dict[str, float]
):
    """
    Save the test-set summary (JSON) and the per-image metrics (NPZ) to args.out_dir.
    File names start with the run file name and K, so results of different runs and K do not overwrite each other.
    """
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{args.model_path.stem}_K{args.n_samples}_seed{args.seed}'
    if args.max_batches is not None:
        stem += f'_maxb{args.max_batches}'  # quick checks get their own files

    record = {
        'created': time.strftime('%Y%m%d%H%M'),
        'model_path': str(args.model_path),
        'n_samples': args.n_samples,
        'seed': args.seed,
        'batch_size': args.batch_size,
        'max_batches': args.max_batches,
        'n_images': len(image_names),
        'summary': summary,
    }
    with open(args.out_dir / f'{stem}_summary.json', 'w') as f:
        json.dump(record, f, indent=4)

    np.savez(
        args.out_dir / f'{stem}_per_image.npz',
        image_names=np.array(image_names),
        **{k: v.numpy() for k, v in metrics.items()}
    )
    logger.info(f'Saved results to {args.out_dir / stem}_*.')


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
    parser.add_argument('--n-samples', type=int, default=32,
                        help='K: number of draws per test image.')
    parser.add_argument('--max-batches', type=int, default=None,
                        help='Evaluate only the first batches (quick checks). Default: the whole test set.')
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='Folder for the results (outside the repo). Default: results are only printed.')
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
    logger.info(f'Drawing K = {args.n_samples} samples per test image.')

    metrics, image_names = evaluate(manager, n_samples=args.n_samples, max_batches=args.max_batches)
    summary = summarise(metrics)
    logger.info(f'Evaluated {len(image_names)} images.')
    for k, v in summary.items():
        logger.info(f'{k}: {v:.6f}')

    if args.out_dir is not None:
        save_results(args, metrics, image_names, summary)


if __name__ == '__main__':
    main()