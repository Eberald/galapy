"""
Neural networks + SVGP (fix 37): a small ensemble of neural networks predicts the mean of a family, the SVGP of the family
learns what the networks leave and gives the sigma.

    y_k(x) = R_k(x) + f_k(x),     R = mean of the K networks,     f_k ~ SVGP trained on y_k - R_k(x)

Everything is in the space of the GP targets (standardized log targets, line ratios, whitened PCA scores), so the
preprocessing, the decoding, the regime experts, the constraints and the validation do not change: the networks only
add their mean to the mean of the GP (svgp.fast_predict).

Training (train_nn_ensemble):
1) the training clouds are split in K folds (all the models of a cloud in the same fold);
2) network k is trained on the clouds outside fold k, with early stopping on the calibration clouds (never in the
   training, never in the holdout);
3) every training model gets the prediction of the network that has not seen it (out-of-fold): the residuals the GP
   is trained on are honest. On its own training rows a network errs about half as much as on new models, and a GP
   trained on in-sample residuals would give a sigma that is too small;
4) the K networks are kept: their mean is the prediction (better than any single network), their spread is an
   estimate of the uncertainty of the networks (acquisition of the active learning).

Shared by the HII and PDR trainings.
"""
import copy

import numpy as np
import torch

import galapy.internal.emulators as EMUL


def build_mlp(d_in, d_out, width, depth):
    """
    Multilayer perceptron: depth hidden layers of `width` units with SiLU activation (smooth, so the emulated
    response stays differentiable along every input), linear output layer.

    Parameters:
    d_in (int): number of inputs (standardized GP inputs).
    d_out (int): number of outputs (targets of the family).
    width (int): units per hidden layer.
    depth (int): number of hidden layers.

    Returns:
    torch.nn.Sequential: Linear and SiLU modules; the linear layer l is the module 2 l.
    """
    layers, w = [], d_in
    for _ in range(depth):
        layers += [torch.nn.Linear(w, width), torch.nn.SiLU()]
        w = width
    layers.append(torch.nn.Linear(w, d_out))
    return torch.nn.Sequential(*layers)


def cloud_folds(groups, k, seed):
    """
    Fold of every model: the clouds are permuted at random (fixed seed) and dealt in k folds, so all the models of a
    cloud are in the same fold (as the cross-validation of sigma(x), validate_emulator._sigma_x_cv).

    Parameters:
    groups (array-like): cloud of every model.
    k (int): number of folds.
    seed (int): seed of the permutation.

    Returns:
    numpy.ndarray: fold index (0..k-1) of every model.
    """
    _, gi = np.unique(np.asarray(groups), return_inverse=True)
    return (np.random.default_rng(seed).permutation(gi.max() + 1) % k)[gi]


def _fit_one(Xt, Yt, Xv, Yv, width, depth, epochs, lr, batch, weight_decay, seed):
    """
    One network: AdamW with a one-cycle learning rate, mean squared error on all the outputs (whitened targets, so
    every output has unit variance). The weights kept are those of the epoch with the smallest error on the
    validation set (Xv, Yv), or of the last epoch without it.

    Returns:
    (torch.nn.Module, float): the network in eval mode and its best validation mean squared error (nan without it).
    """
    torch.manual_seed(seed)
    net = build_mlp(Xt.shape[1], Yt.shape[1], width, depth).to(Xt.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * int(np.ceil(len(Xt) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                final_div_factor=100)
    gen = torch.Generator().manual_seed(seed)
    best, best_state = float('nan'), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen).to(Xt.device)
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = torch.mean((net(Xt[idx]) - Yt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                v = float(torch.mean((net(Xv) - Yv) ** 2))
            if not best <= v:                       # also true at the first epoch (best is nan)
                best, best_state = v, copy.deepcopy(net.state_dict())
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, best


def train_nn_ensemble(Xz, Yz, groups, folds=None, width=None, depth=None, epochs=None, lr=None, batch=None,
                      weight_decay=None, device='cpu', seed=42, select=None):
    """
    K networks on folds of clouds, with the out-of-fold prediction of every training model (see the module
    docstring). Defaults from EMUL.NN_*.

    Parameters:
    Xz (array): (n, D) standardized GP inputs of the training models.
    Yz (array): (n, d) GP targets of the training models.
    groups (array): (n,) cloud of every training model.
    folds, width, depth, epochs, lr, batch, weight_decay: ensemble settings (default EMUL.NN_*).
    device (str): torch device of the training.
    seed (int): seed of the folds and of the networks (network k uses seed + k).
    select (tuple or None): (Xz, Yz) of the calibration clouds, for the early stopping.

    Returns:
    dict: {'states': K state dicts on the CPU, 'config': settings and the best calibration error of every network,
           'oof': (n, d) out-of-fold prediction of every training model (float64)}.
    """
    cfg = {'d_in': int(np.shape(Xz)[1]), 'd_out': int(np.shape(Yz)[1]),
           'width': int(width or EMUL.NN_WIDTH), 'depth': int(depth or EMUL.NN_DEPTH),
           'epochs': int(epochs or EMUL.NN_EPOCHS), 'lr': float(lr or EMUL.NN_LR),
           'batch': int(batch or EMUL.NN_BATCH),
           'weight_decay': float(EMUL.NN_WEIGHT_DECAY if weight_decay is None else weight_decay), 'seed': int(seed)}
    n_groups = len(np.unique(np.asarray(groups)))
    k = int(min(folds or EMUL.NN_FOLDS, n_groups))
    if k < 2:
        raise ValueError(f"[neural] at least 2 clouds are needed for out-of-fold residuals, got {n_groups}")
    cfg['folds'] = k
    fold = cloud_folds(groups, k, seed)
    X = torch.as_tensor(np.asarray(Xz), dtype=torch.float32, device=device)
    Y = torch.as_tensor(np.asarray(Yz), dtype=torch.float32, device=device)
    Xv = Yv = None
    if select is not None and len(select[0]):
        Xv = torch.as_tensor(np.asarray(select[0]), dtype=torch.float32, device=device)
        Yv = torch.as_tensor(np.asarray(select[1]), dtype=torch.float32, device=device)
    oof = np.zeros(np.shape(Yz), dtype=np.float64)
    states, best = [], []
    for j in range(k):
        inside = torch.as_tensor(fold != j, device=device)
        net, b = _fit_one(X[inside], Y[inside], Xv, Yv, cfg['width'], cfg['depth'], cfg['epochs'], cfg['lr'],
                          cfg['batch'], cfg['weight_decay'], seed + j)
        with torch.no_grad():
            oof[fold == j] = net(X[~inside]).cpu().numpy()
        states.append({n: t.detach().cpu().clone() for n, t in net.state_dict().items()})
        best.append(b)
    cfg['calib_mse'] = best
    return {'states': states, 'config': cfg, 'oof': oof}


def nn_select_outputs(nn, keep):
    """
    The same ensemble restricted to the outputs `keep` (PCs removed after the training): rows of the last linear
    layer of every network. Returns a new dict, `nn` is not modified.
    """
    keep = np.asarray(keep)
    last = f"{2 * nn['config']['depth']}"
    states = []
    for s in nn['states']:
        s = dict(s)
        s[f'{last}.weight'] = s[f'{last}.weight'][keep].clone()
        s[f'{last}.bias'] = s[f'{last}.bias'][keep].clone()
        states.append(s)
    out = {**nn, 'states': states, 'config': {**nn['config'], 'd_out': int(len(keep))}}
    if 'oof' in nn:
        out['oof'] = nn['oof'][:, keep]
    return out


def nn_cache(nn, device='cpu'):
    """
    The K networks stacked for a batched evaluation: for every linear layer W (K, in, out) and b (K, 1, out).

    Parameters:
    nn (dict): {'states', 'config'} of the artifact.
    device: torch device.

    Returns:
    dict: {'W': [...], 'b': [...]} float32 tensors on the device.
    """
    n_lin = int(nn['config']['depth']) + 1
    W = [torch.stack([s[f'{2 * l}.weight'].T for s in nn['states']]).to(device=device, dtype=torch.float32)
         for l in range(n_lin)]
    b = [torch.stack([s[f'{2 * l}.bias'] for s in nn['states']])[:, None, :].to(device=device, dtype=torch.float32)
         for l in range(n_lin)]
    return {'W': W, 'b': b}


def nn_predict(nnc, x, with_var=False):
    """
    Mean (and spread) of the K networks.

    Parameters:
    nnc (dict): nn_cache of the family.
    x (torch.Tensor): (n, D) standardized GP inputs, on the device of the cache.
    with_var (bool): also the variance across the K networks.

    Returns:
    (torch.Tensor, torch.Tensor or None): mean (d, n) and, with with_var, the variance across the networks (d, n);
    the same orientation as the means of svgp.fast_predict.
    """
    h = x.to(nnc['W'][0].dtype).unsqueeze(0).expand(nnc['W'][0].shape[0], -1, -1)     # (K, n, D)
    last = len(nnc['W']) - 1
    for l, (W, b) in enumerate(zip(nnc['W'], nnc['b'])):
        h = torch.baddbmm(b, h, W)                                                        # (K, n, out)
        if l < last:
            h = torch.nn.functional.silu(h)
    mean = h.mean(0).T
    return mean, (h.var(0, unbiased=False).T if with_var else None)


# ----------------------------------------------------------------------------------------------- one family (training)
def nn_settings(args):
    """Ensemble settings from the --nn-* options of a training CLI (None = EMUL default)."""
    return {k: getattr(args, f'nn_{k}', None) for k in ('folds', 'width', 'depth', 'epochs', 'lr', 'batch')}


def fit_family_networks(Xz_tr, Yz_tr, groups, Xz_te, Yz_te, Xz_cal=None, Yz_cal=None, settings=None, device='cpu',
                        seed=42, ckpt=None):
    """
    The networks of one family and the residual targets of its GP (steps 1-4 of the module docstring), shared by
    the HII and PDR trainings.

    Parameters:
    Xz_tr, Yz_tr (array): GP inputs and targets of the training rows of the family.
    groups (array): cloud of every training row.
    Xz_te, Yz_te (array): holdout rows of the family.
    Xz_cal, Yz_cal (array or None): calibration clouds (early stopping of the networks).
    settings (dict or None): folds, width, depth, epochs, lr, batch (nn_settings; None = EMUL defaults).
    device (str): torch device of the networks.
    seed (int): seed of the folds and of the networks.
    ckpt (str or None): path of the ensemble checkpoint: read back if it exists (a resumed job trains its GP on the
        same residuals), written otherwise.

    Returns:
    (nn, res_tr, res_te, res_cal): the ensemble ({'states', 'config', 'oof'}) and the residual targets
    (training rows out-of-fold, holdout and calibration rows with the mean of the networks; res_cal None without
    calibration clouds).
    """
    import os
    if ckpt and os.path.isfile(ckpt):
        nn = torch.load(ckpt, map_location='cpu', weights_only=False)
        nn['config']['resumed'] = True
    else:
        nn = train_nn_ensemble(Xz_tr, Yz_tr, groups, device=device, seed=seed,
                               select=(Xz_cal, Yz_cal) if Yz_cal is not None else None,
                               **{k: v for k, v in (settings or {}).items() if v is not None})
        if ckpt:
            torch.save(nn, ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
    nnc = nn_cache(nn, 'cpu')
    mean = lambda X: nn_predict(nnc, torch.as_tensor(np.asarray(X), dtype=torch.float32))[0].T.numpy().astype(
        np.float64)
    res_cal = None if Yz_cal is None else Yz_cal - mean(Xz_cal)
    return nn, Yz_tr - nn['oof'], Yz_te - mean(Xz_te), res_cal


def rms(a):
    """Root mean square over all the elements (nan for an empty array)."""
    return float(np.sqrt(np.mean(np.square(a)))) if np.size(a) else float('nan')


def explained_per_output(res, ref):
    """1 - mean(res^2) / var(ref) per output: the explained variance of a prediction whose residual is `res`, against
    the original targets `ref` (nan for the outputs that do not vary)."""
    v = np.var(ref, axis=0)
    return 1.0 - np.mean(np.square(res), axis=0) / np.where(v > 1e-12, v, np.nan)


def neural_scores(nn, res_tr, res_te, mu_te, Yz_te):
    """
    Holdout scores of a neural family after the training of its GP (manifest, neural.per_family).

    Parameters:
    nn (dict): the ensemble; res_tr, res_te: residual targets of the training (out-of-fold) and holdout rows;
    mu_te: GP mean on the holdout rows; Yz_te: original holdout targets.
    """
    ex = lambda r: (float(np.nanmean(explained_per_output(r, Yz_te)))
                    if np.isfinite(explained_per_output(r, Yz_te)).any() else float('nan'))
    return {'config': {k: v for k, v in nn['config'].items() if k != 'calib_mse'},
            'rmse_z_te_constant': rms(Yz_te), 'rmse_z_te_networks': rms(res_te),
            'rmse_z_te_networks_gp': rms(res_te - mu_te), 'rmse_z_train_out_of_fold': rms(res_tr),
            'explained_te_networks': ex(res_te), 'explained_te_networks_gp': ex(res_te - mu_te)}
