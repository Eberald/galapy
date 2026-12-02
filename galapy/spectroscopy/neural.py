# Author: Enrico Veraldi
# Neural Network structure, main module for nboth HII and PDR
#  y_k(x) = R_k(x) + f_k(x),
#  R = mean of the K networks,
#  f_k ~ SVGP trained on y_k - R_k(x)

import copy
import numpy as np
import torch

import galapy.internal.emulators as EMUL


def build_mlp(d_in, d_out, width, depth):
    """
    Multilayer perceptron: depth hidden layers of `width` units with SiLU activation (smooth, so the emulated
    response stays differentiable along every input), linear output layer.
    silu(x)=x∗σ(x),where σ(x) is the logistic sigmoid
    differentiable everywhere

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
    _, gi = np.unique(np.asarray(groups), return_inverse=True) # transform etiquette in numbers (cloud 1 ...)
    # permute cloud type, divide k per fold, permutation and random assign (but each cloud type in same fold k)
    return (np.random.default_rng(seed).permutation(gi.max() + 1) % k)[gi]


def _fit_one(Xt, Yt, Xv, Yv, width, depth,
             epochs, lr, batch, weight_decay, seed, w=None):
    """
    Train one multilayer perceptron and keep the weights with the best
    validation mean squared error.

    The model is initialized with the supplied random seed, optimized with
    AdamW, and trained with a one-cycle learning-rate schedule. The training
    objective is the mean squared error over all outputs, each output weighted by w
    (normalized to mean 1; None = equal weights). Targets are expected
    to be whitened so that each output contributes on a comparable scale. When
    validation data is provided, the state from the epoch with the lowest
    validation error (same weights) is restored before returning. Without validation data, the
    final epoch state is returned and the validation score is reported as NaN.

    Args:
        Xt (torch.Tensor): Training input tensor. The second dimension is used
            as the model input size.
        Yt (torch.Tensor): Training target tensor. The second dimension is used
            as the model output size.
        Xv (torch.Tensor or None): Validation input tensor. If None, validation
            is skipped.
        Yv (torch.Tensor or None): Validation target tensor used with Xv.
        width (int): Hidden-layer width passed to the model builder.
        depth (int): Number of hidden layers passed to the model builder.
        epochs (int): Number of complete training passes over the training data.
        lr (float): Maximum learning rate used by the one-cycle scheduler.
        batch (int): Mini-batch size used for training.
        weight_decay (float): Weight-decay coefficient used by AdamW.
        seed (int): Random seed used for model initialization and shuffling.
        w (array-like or None): Weight of every output in the loss and in the validation error.

    Returns:
        tuple[torch.nn.Module, float]: The trained network in evaluation mode and
            the best validation mean squared error. The validation score is NaN
            when validation data is not provided.

    Raises:
        ValueError: If a numeric training option is invalid for batching,
            optimization, or scheduling.
        RuntimeError: If tensor shapes, tensor devices, model construction, or
            PyTorch training operations are incompatible.
    """
    torch.manual_seed(seed)
    net = build_mlp(Xt.shape[1], Yt.shape[1], width, depth).to(Xt.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * int(np.ceil(len(Xt) / batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05,
                                                final_div_factor=100)
    gen = torch.Generator().manual_seed(seed) # mix data, reproducible
    best, best_state = float('nan'), None     # best error and best_state weights
    # weight of every output, mean 1 (1 everywhere = the plain MSE)
    wt = torch.ones(Yt.shape[1], device=Xt.device) if w is None else (
        torch.as_tensor(np.asarray(w) / np.mean(w), dtype=torch.float32, device=Xt.device))

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen).to(Xt.device)
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = torch.mean(wt * (net(Xt[idx]) - Yt[idx]) ** 2)  # weighted MSE
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                v = float(torch.mean(wt * (net(Xv) - Yv) ** 2))
            if not best <= v:                       # also true at the first epoch (best is nan)
                best, best_state = v, copy.deepcopy(net.state_dict())
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, best


def train_nn_ensemble(Xz, Yz, groups, folds=None, width=None, depth=None,
                      epochs=None, lr=None, batch=None,
                      weight_decay=None, device='cpu', seed=42, select=None,
                      loss_weights=None):
    """
    Train a neural-network ensemble using cloud-based cross-validation.

    Fits one network for each cloud fold while holding out the corresponding fold for
    out-of-fold prediction. The training process uses configured neural-emulator
    defaults for any omitted hyperparameters. Early stopping (EMUL.NN_EARLY_STOP): 'fold' stops network j on
    its own left-out fold (the clouds it never sees), 'calib' on the separate set `select`.
    Trained network states are moved to CPU storage after fitting.
    DEFAULTS = EMUL.NN*

    Parameters:
        Xz (array-like): Standardized emulator inputs with shape `(n, D)`.
        Yz (array-like): Standardized emulator targets with shape `(n, d)`.
        groups (array-like): Cloud identifiers with shape `(n,)`, where each entry
            assigns one training model to a cloud.
        folds (int or None): Number of cloud folds to use. Uses the configured
            default when omitted.
        width (int or None): Hidden-layer width for each network. Uses the
            configured default when omitted.
        depth (int or None): Number of hidden layers for each network. Uses the
            configured default when omitted.
        epochs (int or None): Maximum number of training epochs. Uses the configured
            default when omitted.
        lr (float or None): Learning rate for optimization. Uses the configured
            default when omitted.
        batch (int or None): Mini-batch size for optimization. Uses the configured
            default when omitted.
        weight_decay (float or None): Weight-decay coefficient for optimization.
            Uses the configured default when omitted.
        device (str): Torch device used for tensor storage and network training.
        seed (int): Random seed used for fold construction and per-network
            initialization.
        select (tuple or None): Calibration inputs and targets used for early
            stopping when EMUL.NN_EARLY_STOP is 'calib'. The first element contains calibration inputs and the
            second element contains calibration targets.
        loss_weights (array-like or None): weight of every output in the loss (None = equal weights).

    Returns:
        dict: Ensemble training result containing CPU state dictionaries, the
            resolved configuration, per-network stopping errors, and out-of-fold
            predictions. {'states': K state dicts on the CPU, 'config': settings and the best error of every network
            on its stopping set ('stop_mse'), 'oof': (n, d) out-of-fold prediction of every training model (float64)}.

    Raises:
        ValueError: If fewer than two clouds are available for constructing
            out-of-fold residuals.
    """
    # defaults
    cfg = {'d_in': int(np.shape(Xz)[1]),
           'd_out': int(np.shape(Yz)[1]),
           'width': int(width or EMUL.NN_WIDTH),
           'depth': int(depth or EMUL.NN_DEPTH),
           'epochs': int(epochs or EMUL.NN_EPOCHS),
           'lr': float(lr or EMUL.NN_LR),
           'batch': int(batch or EMUL.NN_BATCH),
           'weight_decay': float(EMUL.NN_WEIGHT_DECAY if weight_decay is None else weight_decay),
           'seed': int(seed),
           'early_stop': EMUL.NN_EARLY_STOP,
           'loss': 'equal' if loss_weights is None else 'weighted'
           }

    # check folds
    n_groups = len(np.unique(np.asarray(groups)))
    k = int(min(folds or EMUL.NN_FOLDS, n_groups))
    if k < 2:
        raise ValueError(f"[neural] at least 2 clouds are needed for out-of-fold residuals, got {n_groups}")
    cfg['folds'] = k
    fold = cloud_folds(groups, k, seed)

    # data on device
    X = torch.as_tensor(np.asarray(Xz), dtype=torch.float32, device=device)
    Y = torch.as_tensor(np.asarray(Yz), dtype=torch.float32, device=device)
    Xv = Yv = None
    if select is not None and len(select[0]):
        Xv = torch.as_tensor(np.asarray(select[0]), dtype=torch.float32, device=device)
        Yv = torch.as_tensor(np.asarray(select[1]), dtype=torch.float32, device=device)

    oof = np.zeros(np.shape(Yz), dtype=np.float64)
    states, best = [], []
    for j in range(k):
        inside = torch.as_tensor(fold != j, device=device) # use for training data not in the fold j
        if EMUL.NN_EARLY_STOP == 'fold':  # stop on the clouds of fold j, never seen by network j
            Xv, Yv = X[~inside], Y[~inside]
        net, b = _fit_one(X[inside], Y[inside], Xv, Yv, cfg['width'], cfg['depth'], cfg['epochs'], cfg['lr'],
                          cfg['batch'], cfg['weight_decay'], seed + j, w=loss_weights) # train
        with torch.no_grad():
            oof[fold == j] = net(X[~inside]).cpu().numpy() # nn make prevision on not seen lines
        states.append({n: t.detach().cpu().clone() for n, t in net.state_dict().items()})
        best.append(b)
    cfg['stop_mse'] = best
    return {'states': states, 'config': cfg, 'oof': oof}


def nn_select_outputs(nn, keep):
    """
    Restricts a stored neural-network ensemble to a selected subset of output
    dimensions (for be compatible with the PCA analysis removal for SVGPs after training)

    The operation trims the final linear layer weights and biases in each stored
    network state and preserves the remaining ensemble metadata. Out-of-fold
    predictions are restricted to the same output subset when they are available.
    The input ensemble mapping is not modified in place.

    Args:
        nn (dict): Neural-network ensemble data containing configuration metadata
            and stored network states.
        keep (array-like): Output indices to retain.

    Returns:
        dict: New ensemble data restricted to the selected output dimensions.

    Raises:
        KeyError: If required ensemble keys or state entries are missing.
        TypeError: If the ensemble structure or selected indices are incompatible
            with the required operations.
        IndexError: If any selected output index is out of bounds.
    """
    keep = np.asarray(keep) # index to keep
    last = f"{2 * nn['config']['depth']}" # last linear layer (0, linear, 1 Silu, 2 Linear ... last linear)
    states = []
    for s in nn['states']:
        s = dict(s)
        # take oonly the keep
        s[f'{last}.weight'] = s[f'{last}.weight'][keep].clone()
        s[f'{last}.bias'] = s[f'{last}.bias'][keep].clone()
        states.append(s)
    # new ensemble dictionary, original nn is not modified
    out = {**nn, 'states': states, 'config': {**nn['config'], 'd_out': int(len(keep))}}
    if 'oof' in nn:
        out['oof'] = nn['oof'][:, keep]
    return out


def nn_cache(nn, device='cpu'):
    """
    Builds a batched cache of linear network parameters for efficient evaluation.

    The cache is constructed from an artifact containing multiple network states and
    a configuration that defines the network depth. For each linear layer, weights
    are transposed, stacked across all stored states, converted to floating point
    precision, and moved to the requested device. Biases are stacked in the same
    state order and reshaped to include a singleton batch dimension for broadcasted
    evaluation.

    Parameters:
    nn (dict): Network artifact containing a collection of state mappings and a
        configuration mapping with the model depth.
    device (str or torch.device): Target device used for the cached tensors.

    Returns:
    dict: Mapping containing stacked weight and bias tensors. The "W" entry contains
        one tensor per linear layer with shape (K, in_features, out_features). The
        "b" entry contains one tensor per linear layer with shape
        (K, 1, out_features).

    Raises:
    KeyError: If required artifact entries, configuration entries, or layer
        parameter entries are missing.
    ValueError: If the configured depth cannot be converted to an integer.
    RuntimeError: If tensors cannot be stacked, converted, or moved to the target
        device.
    """
    n_lin = int(nn['config']['depth']) + 1 # 4 linear layers per network + 1 output layer per network
    W = [torch.stack([s[f'{2 * l}.weight'].T for s in nn['states']]).to(device=device, dtype=torch.float32)
         for l in range(n_lin)] # impile weights
    b = [torch.stack([s[f'{2 * l}.bias'] for s in nn['states']])[:, None, :].to(device=device, dtype=torch.float32)
         for l in range(n_lin)] # impile biases
    return {'W': W, 'b': b}


def nn_predict(nnc, x, with_var=False):
    """
    Evaluates a cached ensemble of neural networks on standardized inputs and
    aggregates their predictions. The function performs the forward pass for all
    ensemble members in a batched manner, applies the hidden-layer activation, and
    returns the ensemble mean. When requested, it also returns the variance across
    ensemble members using the same output orientation as the mean.

    Parameters:
    nnc (dict): Cache containing the network weights and biases for the ensemble.
    x (torch.Tensor): Standardized input values on a device compatible with the
        cache tensors.
    with_var (bool): Whether to compute and return the variance across ensemble
        members.

    Returns:
    tuple[torch.Tensor, torch.Tensor or None]: Mean predictions with output
        dimensions first, and the variance across ensemble members with the same
        orientation when requested; otherwise None for the variance component.

    Raises:
    KeyError: If the cache does not contain the required entries.
    IndexError: If the required cache entries are empty.
    RuntimeError: If tensor shapes, devices, or dtypes are incompatible with the
        batched computation.
    """
    h = x.to(nnc['W'][0].dtype).unsqueeze(0).expand(nnc['W'][0].shape[0], -1, -1)     # (K, n, D)
    last = len(nnc['W']) - 1
    for l, (W, b) in enumerate(zip(nnc['W'], nnc['b'])):
        h = torch.baddbmm(b, h, W)                                                        # (K, n, out)
        if l < last:
            h = torch.nn.functional.silu(h)
    mean = h.mean(0).T
    return mean, (h.var(0, unbiased=False).T if with_var else None)


################################################################## TRAINING ONE FAMILY
def nn_settings(args):
    """
    Builds an ensemble configuration mapping from neural-network-related
    training CLI options. Each supported setting is read from the matching
    attribute prefixed with nn_. Missing attributes resolve to None so that
    the downstream EMUL default can be used.

    Args:
        args (argparse.Namespace): Object containing training CLI options.

    Returns:
        dict: Mapping of neural-network setting names to their configured
        values or None when a setting is not provided.

    Raises:
        AttributeError: Propagated if the supplied object raises an attribute
        access error while resolving an option.
    """
    return {k: getattr(args, f'nn_{k}', None) for k in ('folds', 'width', 'depth', 'epochs', 'lr', 'batch')}


def fit_family_networks(Xz_tr, Yz_tr, groups, Xz_te, Yz_te, Xz_cal=None, Yz_cal=None, settings=None, device='cpu',
                        seed=42, ckpt=None, loss_weights=None):
    """
    Fits or resumes a neural-network ensemble for one family and computes residual
    targets for subsequent Gaussian-process modeling.

    The function trains an ensemble on the provided family training rows, or loads an
    existing ensemble checkpoint when available. It then builds cached predictors,
    computes ensemble mean predictions for holdout and optional calibration rows,
    and returns residual targets obtained by subtracting neural-network predictions
    from the standardized targets. Training residuals are based on out-of-fold
    ensemble predictions so they can be reused consistently by resumed jobs.

    Parameters:
        Xz_tr (array-like): Standardized Gaussian-process input features for the
            family training rows.
        Yz_tr (array-like): Standardized Gaussian-process target values for the
            family training rows.
        groups (array-like): Group labels identifying the cloud associated with each
            training row.
        Xz_te (array-like): Standardized Gaussian-process input features for the
            family holdout rows.
        Yz_te (array-like): Standardized Gaussian-process target values for the
            family holdout rows.
        Xz_cal (array-like or None): Standardized Gaussian-process input features
            for optional calibration rows used for network selection or early
            stopping.
        Yz_cal (array-like or None): Standardized Gaussian-process target values for
            optional calibration rows.
        settings (dict or None): Neural-network training settings, such as folds,
            width, depth, epochs, learning rate, and batch size. Values set to None
            are ignored.
        device (str): Torch device used for neural-network training.
        seed (int): Seed used for fold construction and neural-network training.
        ckpt (str or None): Path to an ensemble checkpoint. An existing checkpoint is
            loaded and marked as resumed; otherwise, a newly trained ensemble is
            saved to this path when provided.
        loss_weights (array-like or None): weight of every output in the loss of the networks (None = equal)

    Returns:
        tuple: A tuple containing the ensemble object, training residual targets,
            holdout residual targets, and calibration residual targets. The
            calibration residual targets are None when no calibration targets are
            provided. With calibration targets, `nn['config']['calib_ensemble']` holds, on the calibration
            clouds (never seen by any network), the identity
            mse of one network = mse of the mean of the networks + spread among them,
            and sigma_ratio = sqrt(ensemble / one network): the GP learns on the residuals of one network

    Raises:
        OSError: If checkpoint loading, temporary checkpoint writing, or checkpoint
            replacement fails.
        RuntimeError: If neural-network training, checkpoint deserialization, tensor
            conversion, or prediction fails.
        ValueError: If the provided arrays, groups, settings, or target shapes are
            incompatible with training, prediction, or residual computation.
    """
    import os
    # checkpoint resume, for the training for restart from the last checkpoint
    if ckpt and os.path.isfile(ckpt):
        nn = torch.load(ckpt, map_location='cpu', weights_only=False)
        nn['config']['resumed'] = True
    else:
        # train
        nn = train_nn_ensemble(Xz_tr, Yz_tr, groups, device=device, seed=seed,
                               select=(Xz_cal, Yz_cal) if Yz_cal is not None else None, loss_weights=loss_weights,
                               **{k: v for k, v in (settings or {}).items() if v is not None})
        if ckpt:
            torch.save(nn, ckpt + '.tmp')
            os.replace(ckpt + '.tmp', ckpt)
    # put in cache
    nnc = nn_cache(nn, 'cpu')
    # function mean of the networks of X
    mean = lambda X: nn_predict(nnc, torch.as_tensor(np.asarray(X), dtype=torch.float32))[0].T.numpy().astype(
        np.float64)
    res_cal = None if Yz_cal is None else Yz_cal - mean(Xz_cal) # residual computation on the calibration cloud

    if res_cal is not None and len(res_cal):
        # one network vs mean of the networks on clouds no network has seen
        spread = float(nn_predict(nnc, torch.as_tensor(np.asarray(Xz_cal), dtype=torch.float32), with_var=True)[1].mean())
        ens = float(np.mean(np.square(res_cal)))
        nn['config']['calib_ensemble'] = {'mse_one_network': ens + spread, 'mse_ensemble': ens, 'spread': spread,
                                          'sigma_ratio': float(np.sqrt(ens / (ens + spread)))}
    # nn, 1 network that has not seen the cloud, mean networks on test, mean networks onf calibrations
    return nn, Yz_tr - nn['oof'], Yz_te - mean(Xz_te), res_cal


def rms(a):
    """
    Calculate the root mean square over all elements in the input.

    The computation squares each value, calculates the arithmetic mean of the
    squared values, and returns the square root of that mean. If the input contains
    no elements, the result is NaN.

    Parameters:
        a (array-like): Values used to calculate the root mean square.

    Returns:
        float: Root mean square of the input values, or NaN when the input is
        empty.
    """
    return float(np.sqrt(np.mean(np.square(a)))) if np.size(a) else float('nan')


def explained_per_output(res, ref):
    """
    Calculate the explained variance score for each output dimension.

    The function compares residual values against reference target values and returns a
    per-output explained variance measure. Outputs with near-zero variance in the
    reference values are reported as not-a-number because the score is undefined
    when the reference target does not vary.

    Parameters:
        res (array-like):
            Residual values for the predictions. The values are squared and averaged
            along the first axis for each output dimension.
        ref (array-like):
            Reference target values used to compute the per-output variance along
            the first axis.

    Returns:
        numpy.ndarray:
            Per-output explained variance values computed as one minus the mean
            squared residual divided by the reference variance.

    Raises:
        ValueError:
            Raised by NumPy operations if the inputs cannot be broadcast together or
            if their shapes are incompatible with the required axis operations.
    """
    # 1 - mean(res^2) / var(ref) per output
    v = np.var(ref, axis=0)
    return 1.0 - np.mean(np.square(res), axis=0) / np.where(v > 1e-12, v, np.nan)


def neural_scores(nn, res_tr, res_te, mu_te, Yz_te, weights=None):
    """
    Computes evaluation metrics for a neural-family ensemble after
    Gaussian-process correction.

    The calculation evaluates target-scale residual errors before and after
    applying the Gaussian-process mean, includes out-of-fold training error, and
    summarizes explained variation on the holdout split while ignoring non-finite
    explained-variation values.

    Parameters:
    nn (dict): Neural-family ensemble metadata and configuration.
    res_tr (array-like): Training residual targets computed out of fold.
    res_te (array-like): Holdout residual targets before Gaussian-process
    correction.
    mu_te (array-like): Gaussian-process mean predictions for the holdout rows.
    Yz_te (array-like): Original holdout targets on the standardized target scale.
    weights (array-like or None): loss weights of the outputs; given, the rmse_w_* entries report the weighted
                                    errors too.

    Returns:
    dict: Holdout and training score summary containing the public configuration,
    root-mean-square errors, and explained-variation metrics.

    Raises:
    None: No exceptions are raised explicitly.
    """
    ex = lambda r: (float(np.nanmean(explained_per_output(r, Yz_te)))
                    if np.isfinite(explained_per_output(r, Yz_te)).any() else float('nan'))
    # config : used settings
    # rmse_z_te_constant : error on the mean prediction
    # rmse_z_te_networks : error on the network predictions
    # rmse_z_te_networks_gp : error on the network predictions after Gaussian-process correction
    # rmse_z_train_out_of_fold : error on the training predictions out of fold
    # explained_te_networks : explained variation of the network predictions only
    # explained_te_networks_gp : explained variation of the network predictions after Gaussian-process correction
    out = {'config': {k: v for k, v in nn['config'].items() if k != 'stop_mse'},
          'rmse_z_te_constant': rms(Yz_te), 'rmse_z_te_networks': rms(res_te),
           'rmse_z_te_networks_gp': rms(res_te - mu_te), 'rmse_z_train_out_of_fold': rms(res_tr),
           'explained_te_networks': ex(res_te), 'explained_te_networks_gp': ex(res_te - mu_te)}


    # weighted loss: the same errors with the weights of the loss (the error that the networks minimize)
    if weights is not None:
        w = np.asarray(weights) / np.mean(weights)
        rw = lambda a: float(np.sqrt(np.mean(w * np.square(a)))) if np.size(a) else float('nan')
        out.update({'rmse_w_te_constant': rw(Yz_te), 'rmse_w_te_networks': rw(res_te),
                    'rmse_w_te_networks_gp': rw(res_te - mu_te)})

    return out
