# Author: Enrico Veraldi
# Holdout (validation) and emulators Gates
"""
This file:
  1. Define the holdouts (split training/test). holdout_split, encode_targets, holdout_scores,
     write_holdout and build_frozen_set. Called by training files
     (train_emulator_{hii,pdr}.py): holdout is the 10% (default) of the clouds
  2. Use the holdout. Gate tests on the test data. Report
     JSON + Markdown, state PASS / FAIL / SKIP / ERROR as in validate_grid.

    galapy-validate-emulator --sector hii                 # default in data/

Exit code: 1 if a gate FAIL or ERROR (with --strict also SKIP return 1).
"""

import argparse
import importlib
import json
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np

import galapy.internal.emulators as EMUL

PASS, FAIL, SKIP, ERROR = 'PASS', 'FAIL', 'SKIP', 'ERROR'
INFO = 'INFO'


#========================================== HOLDOUT = defined by training, here readed by validation

def cloud_id(key):
    """
    Extract the cloud identifier from a grid point identifier.

    This function takes a grid point identifier string formatted as
    'grid_point_<lhs>_<tau>_<Z>' and extracts the '<lhs>' portion,
    which represents the unique cloud identifier. The cloud identifier
    is typically the second component in the underscore-separated string.

    Parameters:
    key: str
        The grid point identifier string from which to extract the cloud
        identifier. Must follow the specific format
        'grid_point_<lhs>_<tau>_<Z>'.

    Returns:
    str
        The extracted cloud identifier '<lhs>'.
    """
    return str(key).split('_')[2]


def holdout_split(keys, X, axes_idx, frac=0.1, seed=20240601):
    """
    Performs a holdout split to validate the emulator by separating data per cloud
    and distributing it uniformly.

    This function allocates clouds to octants based on the primary axis and
    performs a stratified sampling to extract the test set for model validation.
    It ensures that the split is consistent and balanced based on the cloud
    distribution across different axes.

    Arguments:
        keys: List of unique identifiers for each data point.
        X: Numeric data array containing the feature values used for the split.
        axes_idx: Indices of the relevant axes used for stratification.
        frac: Proportion of the data to allocate to the holdout set. Must be a value
              between 0 and 1 (exclusive).
        seed: Random seed to ensure reproducibility of the split.

    Returns:
        A boolean array indicating the holdout membership for each data point in 'keys'.
        True values correspond to the holdout set, and False values correspond to the
        training set.

    Raises:
        ValueError: If the fraction 'frac' is not in the range (0, 1).
        ValueError: If the corpus size is too small to accommodate the required holdout set.
    """
    if not 0.0 < frac < 1.0:
        raise ValueError(f"[emul-val] holdout_frac = {frac}: mandatory 0 < frac < 1")
    clouds = np.array([cloud_id(k) for k in keys])
    uniq, inv = np.unique(clouds, return_inverse=True)
    # A = one row per cloud with the position on the axes (same cloud parameters, different others)
    A = np.zeros((uniq.size, len(axes_idx)))
    np.add.at(A, inv, np.asarray(X, float)[:, list(axes_idx)])
    A /= np.bincount(inv)[:, None]
    # assing every cloud to a octant (octant because 3 main axes logn logU logzeta)
    octant = ((A > np.median(A, axis=0)) * (2 ** np.arange(len(axes_idx)))).sum(axis=1)
    # stratified extraction
    rng = np.random.default_rng(seed)
    test = np.zeros(uniq.size, bool)
    for o in np.unique(octant):
        idx = np.flatnonzero(octant == o)
        test[rng.choice(idx, size=int(round(frac * idx.size)), replace=False)] = True
    # limit
    if not test.any():
        test[rng.integers(uniq.size)] = True
    if test.all():
        raise ValueError("[emul-val] corpus too small")
    return test[inv]


def log_targets(Y, offset=0.0, rel_floor=0.0):
    """
    Transforms target values to their logarithmic scale, preventing infinity by
    applying an offset and managing minimum allowable values.

    Parameters:
    Y : array-like
        Input array containing target values to be transformed. Values must be
        convertible to float64.
    offset : float, optional
        A constant offset added to the input values to avoid taking the logarithm of zero.
        Default is 0.0.
    rel_floor : float or array-like, optional
        Relative floor value(s), used to define a minimum cutoff based on a fraction of
        the maximum value in each row of the input. If an array is provided, its shape
        must be compatible with the rows of the input array. If set to 0, this feature
        is disabled. Default is 0.0.

    Returns:
    array-like
        Transformed array with the logarithm (base 10) of the input values. Values are
        floored to the greater of `EMUL.LOG_FLOOR` or a relative cutoff when `rel_floor` is
        specified.

    Raises:
    ValueError
        If `rel_floor` is specified as an array and its shape is not compatible with
        the input array when `Y` is 2-dimensional.
    """
    Y = np.asarray(Y, dtype=np.float64) + float(offset)
    # minimum admitted value in log
    floor = EMUL.LOG_FLOOR
    rel_floor = np.asarray(rel_floor, dtype=np.float64)
    # if rel floor is positive, use it as a relative floor for each row (e.g. per wavelength)
    if np.any(rel_floor > 0) and Y.ndim == 2:
        floor = np.maximum(rel_floor * Y.max(axis=1, keepdims=True), EMUL.LOG_FLOOR)
    return np.log10(np.maximum(Y, floor))


def encode_targets(prep, Y, log_scale=None):
    """
    Converts physical values into a transformed format for emulator usage. The transformation
    process involves applying logarithmic scaling to the physical values, optionally converting
    them to ratios relative to Hb, normalizing the data, applying PCA transformations if specified,
    and projecting onto the GP space.

    Parameters:
    prep (dict): Dictionary containing transformation settings such as offsets, relative floors,
                 ratio configuration, normalization means and standard deviations, and optional
                 PCA-related parameters.
    Y (ndarray): Physical value data to be transformed.
    log_scale (float, optional): Logarithmic scale factor used for ratio transformation.

    Returns:
    ndarray: Transformed data ready for emulator processing.

    Raises:
    ValueError: If ratio transformation is requested in `prep` and `log_scale` is not provided.
    """
    from galapy.spectroscopy.svgp import lines_to_ratio
    from galapy.spectroscopy.svgp import target_transform
    Y = target_transform(prep.get('transform'), Y)
    ytil = log_targets(Y, prep.get('offset', 0.0), prep.get('rel_floor', 0.0))   #log
    # lines treatment
    # if prep ratio exist, prediction is in ratio between lines and Hb
    if prep.get('ratio') is not None:
        if log_scale is None:
            raise ValueError("encode_targets: righe in forma a rapporti, serve log_scale")
        ytil = lines_to_ratio(ytil, prep['ratio']['ref'], log_scale, prep['ratio']['floor'])
    # normalization
    z = (ytil - np.asarray(prep['mu'])) / np.asarray(prep['sd'])
    pca = prep['pca']
    # optional pca
    if pca is None:
        return z
    # if pca, whitening of scores, so that variance is 1 for each PCA comp
    s = (z - np.asarray(pca['mean'])) @ np.asarray(pca['components']).T
    return s / np.asarray(pca['score_sd']) if 'score_sd' in pca else s


def latent_predict(model, Xz, device='cpu', chunk=1024, likelihood=None):
    """
    Predicts latent mean and variance for the given data points using a Gaussian Process model.

    This function evaluates a Gaussian Process model in a memory-efficient manner by dividing the data
    into chunks. It computes the posterior mean and variance for the provided data points and optionally
    adjusts the variance using the provided likelihood noise.

    Parameters:
    model: The Gaussian Process model used for predictions. It should have a `.eval()` method to switch
           to evaluation mode and support inference with `.mean` and `.variance` attributes in the posterior.
    Xz: Array-like, the input data points for which predictions are to be made.
    device: str, optional, specifies the device ('cpu' or 'cuda') where tensor computations are performed.
            Default is 'cpu'.
    chunk: int, optional, size of chunks into which the input data is split for memory-efficient
           processing. Default is 1024.
    likelihood: Optional, used to adjust the variance if specified. If provided, it should have a
                `.noise` attribute, which is a tensor that can be detached and converted to numpy.

    Returns:
    tuple: A tuple containing two numpy arrays:
        - The first array contains the predicted posterior mean for each input data point.
          Shape: (num_data_points, output_dimensions).
        - The second array contains the predicted posterior variance for each input data point.
          Shape: (num_data_points, output_dimensions).
    """
    import torch
    model.eval()          # model put in evaluation mode
    mu, var = [], []
    with torch.no_grad():                      # no gradient computation, we do not need it (memory saving)
        for i in range(0, len(Xz), chunk):     # working on the input points in chunks (matrix size of GP)
            post = model(torch.as_tensor(Xz[i:i + chunk], dtype=torch.float32, device=device))  # model posterior
            mu.append(post.mean.cpu().numpy())
            var.append(post.variance.cpu().numpy())
    var = np.concatenate(var, axis=1).T
    if likelihood is not None:
        var = var + likelihood.noise.detach().reshape(-1).cpu().numpy()
    return np.concatenate(mu, axis=1).T, var


def holdout_scores(model, Xz, Yz, device='cpu', chunk=1024, likelihood=None):
    """
    Calculates statistical scores for a test dataset (holdout set) based on predictions from
    a given model.

    Parameters:
    model : Any
        The predictive model used for making predictions on the test dataset.

    Xz : Any
        The feature data of the holdout set for which predictions are to be made.

    Yz : Any
        The ground truth target values corresponding to the holdout set.

    device : str, optional
        The computational device to use for making predictions. Defaults to 'cpu'.

    chunk : int, optional
        Batch size for processing data in chunks during prediction. Defaults to 1024.

    likelihood : Any, optional
        Specifies a predictive likelihood function to be used during prediction. Defaults to None.

    Returns:
    dict
        A dictionary containing three statistical scores:
        - 'rmse_z': The Root Mean Square Error (RMSE) calculated between the predicted and ground truth
          values.
        - 'cov68': The coverage percentage based on 68% confidence intervals (calculated as the
          proportion of absolute residuals <= standard deviation of predictions).
        - 'explained': The explained variance score (R²) averaged over the outputs with equal weights.

    Raises:
    KeyError
        If essential keys or parameters are missing during the calculation process.

    Notes:
    In case of an empty holdout set (no test data in Xz), returns NaN values for all output scores.
    """
    # no holdout case (no test set)
    if len(Xz) == 0:
        return {'rmse_z': float('nan'), 'cov68': float('nan'), 'explained': float('nan')}
    mu, var = latent_predict(model, Xz, device, chunk, likelihood)
    Yz = np.asarray(Yz)
    r = Yz - mu
    sd = np.sqrt(var)
    # explained = 1 - MSE / MSE of the constant predictor (z = 0, the training mean): an R^2
    # averaged over the outputs with equal weight
    return {'rmse_z': float(np.sqrt(np.mean(r ** 2))), 'cov68': float(np.mean(np.abs(r) <= sd)),
            'explained': float(1.0 - np.mean(r ** 2) / max(np.mean(Yz ** 2), 1e-30))}


def per_output_scores(model, Xz, Yz, device='cpu', chunk=1024):
    """
    Calculate holdout scorers for each output separately.

    This function computes error metrics for model predictions on holdout data,
    assessing the model's performance for each output dimension independently.
    The calculated metrics include the root mean square error (RMSE) and the
    coefficient of determination (R2 score) for each output.

    Parameters:
        model: Any
            The trained model used for predictions.
        Xz: Any
            Input data used for generating predictions.
        Yz: Any
            Ground truth output data corresponding to the input data.
        device: str
            Device identifier for computation (e.g., 'cpu' or 'cuda').
        chunk: int
            Chunk size to process input data in segments for efficient computation.

    Returns:
        tuple:
            A tuple containing the following:
            - Array of RMSE values for each output dimension.
            - Array of R2 scores for each output dimension.
    """
    mu, _ = latent_predict(model, Xz, device, chunk)
    Yz = np.asarray(Yz)
    mse = np.mean((Yz - mu) ** 2, axis=0)
    ref = np.maximum(np.mean(Yz ** 2, axis=0), 1e-30)
    return np.sqrt(mse), 1.0 - mse / ref



def calibration_scale(model, Xz, Yz, device='cpu', s_min=1.0, chunk=1024, quantile=None, likelihood=None):
    """
    Calibrate the scale factor for predictive uncertainty output by the given model using normalized
    residuals and a specific quantile. The function computes a scaling factor that ensures the output
    uncertainties align with the observed data quantile distribution, while clipping the result so that
    it does not narrow the uncertainty below a defined minimum value.

    Parameters:
    model: Predictive model used for generating latent predictions. The model's prediction functions
           are assumed to provide mean and variance estimates for input features.
    Xz: Array-like
        Input features to be used for generating predictions.
    Yz: Array-like
        Observed target values corresponding to the input features.
    device: str, optional
        Computational device to use, such as 'cpu' or 'cuda'. Defaults to 'cpu'.
    s_min: float, optional
        Minimum allowable value for the scale factor. Defaults to 1.0.
    chunk: int, optional
        Chunk size for processing data when predicting latent distributions. Defaults to 1024.
    quantile: float or None, optional
        Quantile value to use for scaling calibration. If None, a default quantile value is taken from the
        EMUL.CALIB_QUANTILE configuration.
    likelihood: Optional
        Model-specific likelihood information, if required for predictions.

    Returns:
    float
        The calibrated scaling factor for adjusting the predictive uncertainty of the model's output.
    Raises:
    ValueError
        If the quantile value provided is not within the open interval (0, 1).
    """
    from statistics import NormalDist
    q = EMUL.CALIB_QUANTILE if quantile is None else float(quantile)
    if not 0.0 < q < 1.0:
        raise ValueError(f"calibration_scale: quantile {q} must be in (0, 1)")
    mu, var = latent_predict(model, Xz, device, chunk, likelihood)      # prediction
    r = (np.asarray(Yz) - mu) / np.sqrt(np.maximum(var, 1e-30))         # normalised residuals
    s = np.quantile(np.abs(r), q, axis=0) / NormalDist().inv_cdf(0.5 * (1.0 + q))
    return np.maximum(s, s_min)                                         # clip, with s_min=1 never narrowed sigma


def fit_sigma_x(Xz, r, quantile=None, s_min=1.0, ridge=None, groups=None):
    """
    Fit the input-dependent sigma, sigma_k(x) = s_k * sigma_GP,k(x) * exp(g_k(x) / 2), on calibration models.

    The idea: if the residual of output k at x is e = y - mu ~ N(0, sigma_k(x)^2), the normalized residual
    r = e / sigma_GP has r^2 = (sigma_k(x) / sigma_GP)^2 * chi^2_1, so
        log r^2 = log of the variance factor at x + log chi^2_1.
    A regression of log r^2 on the inputs therefore estimates how much the GP sigma must be widened (where the
    emulator is bad) or narrowed (where it is good). log chi^2_1 has mean -gamma - log 2 = -1.27, not 0: it is
    added back to the targets (step 3), so g = 0 means "sigma_GP is right" and the clip of step 5 is symmetric.
    Any remaining constant offset (non-Gaussian residuals) is absorbed by the global s_k of step 6, which is why
    s_k is computed after the correction.

    Steps:
    1) box of the calibration inputs [lo, hi]: the polynomial is never evaluated outside it (clipped);
    2) features phi(x) = [1, x, x_i x_j] (svgp.sigma_x_features, the same function used in the prediction);
       with too few models per coefficient the fit is skipped and None is returned (the caller keeps s_k only);
    3) targets t = log(max(r^2, floor)) + 1.27: the floor stops an exact hit (r = 0) from giving -inf, the
       +1.27 removes the mean of log chi^2_1, so that E[t] = log of the variance factor;
    4) ridge least squares, all outputs at once: beta = (phi^T phi + ridge I)^-1 phi^T t, with the
       intercept not penalized (the penalty only shrinks the x-dependence towards a constant);
    5) g = clip(phi beta): the variance factor exp(g) is bounded to EMUL.SIGMA_X_LOG_CLIP;
    6) global scale on the corrected residuals r / exp(g / 2), exactly as calibration_scale:
       s_k = quantile_q(|r_corr|) / Phi^-1((1 + q) / 2), so the coverage q (default 0.90) on these clouds is the target.

    Parameters:
    Xz : (n, D) standardized GP inputs of the calibration models.
    r : (n, d) residuals normalized by the uncalibrated predictive sigma (latent + likelihood noise).
    quantile : quantile q of the global scale (default EMUL.CALIB_QUANTILE).
    s_min : lower clip of s_k (as in calibration_scale).
    ridge : ridge penalty (default EMUL.SIGMA_X_RIDGE).
    groups : (n,) cloud of each model. With at least EMUL.SIGMA_X_CV_FOLDS clouds, steps 4-5 become
        _sigma_x_cv: ridge per output chosen by cross-validation over clouds, and the g of step 6 is the
        out-of-fold one. None: fixed ridge, as before.

    Returns:
    None if there are too few models, else (sigma_x, s): sigma_x is the dict stored in the preprocessing
    {'coef' (d, P) float32, 'lo' (D,), 'hi' (D,), 'log_clip' (2,)}; s (d,) the global scale s_k.
    """
    import torch
    from statistics import NormalDist
    from galapy.spectroscopy.svgp import sigma_x_features
    q = EMUL.CALIB_QUANTILE if quantile is None else float(quantile)
    ridge = EMUL.SIGMA_X_RIDGE if ridge is None else float(ridge)
    Xz, r = np.asarray(Xz, dtype=np.float64), np.asarray(r, dtype=np.float64)
    # 1) box of the calibration inputs
    lo, hi = Xz.min(0), Xz.max(0)
    # 2) features, the same function as the prediction (computed in float64 for the least squares)
    phi = sigma_x_features(torch.as_tensor(Xz), torch.as_tensor(lo), torch.as_tensor(hi)).numpy()
    n, P = phi.shape
    if n < EMUL.SIGMA_X_MIN_POINTS * P:
        return None
    # 3) log of the squared residuals, the noisy estimate of the log variance factor, without the mean of
    #    log chi^2_1 (Euler gamma + log 2 = 1.2704)
    t = np.log(np.maximum(r ** 2, EMUL.SIGMA_X_R2_FLOOR)) + (np.euler_gamma + np.log(2.0))
    # with the clouds, ridge by cross-validation over clouds and out-of-fold g (see function _sigma_x_cv)
    ridge_n = None
    if groups is not None and len(np.unique(groups)) >= EMUL.SIGMA_X_CV_FOLDS:
        beta, g, ridge_n = _sigma_x_cv(phi, t, np.asarray(groups))
    else:
        # 4) ridge least squares, one solve for every output (same features, d right-hand sides)
        pen = ridge * np.eye(P)
        pen[0, 0] = 0.0                                                     # intercept not penalized
        beta = np.linalg.solve(phi.T @ phi + pen, phi.T @ t).T              # (d, P)
        # 5) log variance factor at the calibration models, clipped
        g = np.clip(phi @ beta.T, *EMUL.SIGMA_X_LOG_CLIP)                   # (n, d)
    # 6) global scale on the corrected residuals
    r_corr = r / np.exp(0.5 * g)
    s = np.quantile(np.abs(r_corr), q, axis=0) / NormalDist().inv_cdf(0.5 * (1.0 + q))
    sigma_x = {'coef': beta.astype(np.float32), 'lo': lo.astype(np.float32), 'hi': hi.astype(np.float32),
               'log_clip': np.asarray(EMUL.SIGMA_X_LOG_CLIP, dtype=np.float32)}
    # chosen ridge / n per output, for the diagnostics (not used by the prediction)
    if ridge_n is not None:
        sigma_x['ridge_over_n'] = ridge_n.astype(np.float32)
    return sigma_x, np.maximum(s, s_min)


def _sigma_x_cv(phi, t, groups):
    """
    Steps 4-5 of fit_sigma_x with the ridge chosen by cross-validation over clouds.

    1) the clouds are split at random (fixed seed) in EMUL.SIGMA_X_CV_FOLDS folds: all the models of one cloud
       are in the same fold, so the held-out fold is made of clouds that the fit has not seen;
    2) for every fold and every ridge of the grid (EMUL.SIGMA_X_RIDGE_GRID times n): fit on the other folds,
       clipped g on the held-out fold -> out-of-fold g for every model and ridge;
    3) out-of-fold error of each output and ridge: mean of (t - g)^2, the same loss as the fit;
    4) each output takes the ridge with the smallest error; final coefficients from the fit on all the models
       with that ridge (used by the prediction);
    5) returned g = the out-of-fold g at the chosen ridge: s_k is computed on it in fit_sigma_x, so the
       95% target holds on unseen clouds and not only on the clouds used for g_k.

    Returns beta (d, P), g (n, d), ridge / n (d,).
    """
    n, P = phi.shape
    d = t.shape[1]
    lams = n * np.asarray(EMUL.SIGMA_X_RIDGE_GRID, dtype=np.float64)
    I0 = np.eye(P)
    I0[0, 0] = 0.0                                                          # intercept not penalized
    # 1) folds of clouds
    _, gi = np.unique(groups, return_inverse=True)
    fold = (np.random.default_rng(0).permutation(gi.max() + 1) % EMUL.SIGMA_X_CV_FOLDS)[gi]
    # 2) out-of-fold g for every ridge
    g_oof = np.zeros((len(lams), n, d))
    for k in range(EMUL.SIGMA_X_CV_FOLDS):
        a, b = fold != k, fold == k
        A, c = phi[a].T @ phi[a], phi[a].T @ t[a]
        for j, lam in enumerate(lams):
            g_oof[j, b] = np.clip(phi[b] @ np.linalg.solve(A + lam * I0, c), *EMUL.SIGMA_X_LOG_CLIP)
    # 3) - 4) ridge per output and final fit on all the models
    best = ((g_oof - t[None]) ** 2).mean(1).argmin(0)                       # (d,)
    A, c = phi.T @ phi, phi.T @ t
    beta = np.empty((d, P))
    for j, lam in enumerate(lams):
        sel = best == j
        if sel.any():
            beta[sel] = np.linalg.solve(A + lam * I0, c[:, sel]).T
    # 5) out-of-fold g at the chosen ridge
    g = g_oof[best, :, np.arange(d)].T                                      # (n, d)
    return beta, g, lams[best] / n


def sigma_x_factor(sigma_x, Xz):
    """
    Compute the input-dependent variance scaling for a calibrated sigma model.

    This evaluates clipped calibration features, applies the learned linear
    log-variance model, clips the resulting log factors to configured bounds, and
    exponentiates the clipped values. If no sigma model is supplied, no scaling is
    computed.

    Parameters:
        sigma_x (dict or None): Sigma calibration data. Expected to contain the
            feature clipping lower bounds, feature clipping upper bounds, model
            coefficients, and log-factor clipping bounds.
        Xz (array-like): Standardized input locations with shape ``(n, d)``.

    Returns:
        numpy.ndarray or None: Variance factors for the provided standardized
            inputs, or ``None`` when no sigma model is supplied.

    Raises:
        ImportError: If the required torch or spectroscopy dependencies cannot be
            imported.
        KeyError: If required sigma calibration entries are missing.
        TypeError: If the inputs cannot be converted to the required numeric array
            representations.
        ValueError: If the input shapes or clipping bounds are incompatible with
            the feature computation or matrix multiplication.
    """
    if sigma_x is None:
        return None
    import torch
    from galapy.spectroscopy.svgp import sigma_x_features
    phi = sigma_x_features(torch.as_tensor(np.asarray(Xz, dtype=np.float64)),
                           torch.as_tensor(sigma_x['lo'], dtype=torch.float64),
                           torch.as_tensor(sigma_x['hi'], dtype=torch.float64)).numpy()
    return np.exp(np.clip(phi @ np.asarray(sigma_x['coef'], dtype=np.float64).T, *sigma_x['log_clip']))

def coverage_scores(model, Xz, Yz, scale=None, device='cpu', chunk=1024,
                    likelihood=None, var_factor=None):
    """
    Calculates statistical coverage scores based on model predictions and residuals.

    This function evaluates the coverage probabilities at 68% and 95% confidence levels and
    computes the proportion of residuals exceeding an absolute value of 5. Residuals are normalized
    using the predicted variance, and calibration scaling can be optionally applied.

    Args:
        model: Any
            The predictive model used for obtaining mean and variance of predictions.
        Xz: Any
            Input dataset or feature set corresponding to the predictions.
        Yz: Any
            Target or observed values for comparison with the model's predictions.
        scale: Optional[Any]
            Calibration scale factors applied to normalize the residuals. Defaults to None.
        device: str
            Computing device for inference ('cpu' or 'cuda'). Defaults to 'cpu'.
        chunk: int
            Batch size for processing data in chunks. Defaults to 1024.
        likelihood: Optional[Any]
            Optional likelihood model used during prediction. Defaults to None.

    Returns:
        dict: A dictionary containing the following coverage scores and metrics:
            - 'cov68': Float value representing the proportion of residuals within 68% coverage (|r| <= 1.0).
            - 'cov95': Float value representing the proportion of residuals within 95% coverage (|r| <= 1.96).
            - 'out5': Float value representing the proportion of residuals exceeding an absolute value of 5.0.
    """
    # predictions and normalized residuals
    mu, var = latent_predict(model, Xz, device, chunk, likelihood)
    r = (np.asarray(Yz) - mu) / np.sqrt(np.maximum(var, 1e-30))
    # application of calibration (optional)
    if scale is not None:
        r = r / np.asarray(scale)
    # input-dependent part, sigma -> sigma * sqrt(exp(g(x)))
    if var_factor is not None:
        r = r / np.sqrt(var_factor)
    return {'cov68': float(np.mean(np.abs(r) <= 1.0)), 'cov95': float(np.mean(np.abs(r) <= 1.96)),
            'out5': float(np.mean(np.abs(r) > 5.0))}


def write_holdout(path, keys, frac, seed, axes_keys, corpus=None, n_models=None):
    """
    save <stem>_holdout.json with the models not used for training and how the holdout
    has been selected for reproducibility.

    Parameters:
    path: str
        The file path where the holdout JSON file will be saved.
    keys: list[str]
        A list of model keys to be used for creating the holdout dataset.
    frac: float
        The fraction of the total dataset reserved for the holdout.
    seed: int
        The random seed value used for reproducibility of the holdout creation process.
    axes_keys: list[str]
        A list of axis keys on which stratification is applied for holdout selection.
    corpus: str or None, optional
        The name of the corpus (if any) related to the models in the holdout dataset.
    n_models: int or None, optional
        The total number of models available in the specified corpus.

    Returns:
    str
        The path of the JSON file where the holdout data was saved.

    Raises:
    None
    """
    keys = [str(k) for k in keys]
    payload = {'keys': keys, 'n_test': len(keys), 'n_clouds': len({cloud_id(k) for k in keys}),
               'frac': frac, 'seed': seed, 'stratified_on': list(axes_keys),
               'corpus': str(corpus) if corpus else None, 'n_models_corpus': n_models}
    pathlib.Path(path).write_text(json.dumps(payload, indent=1))
    return str(path)


def read_holdout(path):
    """
    Read the holdout data from a JSON file.

    Args:
        path (str): The path to the JSON file.

    Returns:
        dict: The holdout data loaded from the JSON file.
    """
    return json.loads(pathlib.Path(path).read_text())


def build_frozen_set(path, X, Y_gp, Y_phys, axes_idx, n_primary=8192,
                          n_physical=512, seed=42, families=None):
    """
    Creates and saves a subset of data extracted from the given dataset in a compressed .npz file
    format. The subset includes points distributed across octants in the GP input space and a further
    subset for validation or testing consistency. The function is particularly useful for evaluating
    emulator calibration and error distribution on physical observables.

    This function ensures a balanced representation by assigning points to octants based on median
    splits along specified axes and ensures additional random selection for unbalanced distributions
    or filling insufficient selections. It also allows optional inclusion of family and width data.

    Parameters:
        path (str): File path where the .npz file will be saved.
        X (numpy.ndarray): Input data array. Each row represents a data point.
        Y_gp (numpy.ndarray): Target data corresponding to the input X in GP space.
        Y_phys (numpy.ndarray): Target data corresponding to physical observables.
        axes_idx (sequence of int): Indices of axes to define octants in GP input space.
        n_primary (int, optional): Number of points to include in the primary subset. Default is 8192.
        n_physical (int, optional): Number of points to include in the physical subset. Default is 512.
        seed (int, optional): Random seed for reproducibility. Default is 42.
        families (list of tuples, optional): List of (family, width) mapping for metadata. Default is None.

    Returns:
        str: The path to the saved .npz file.

    Raises:
        ValueError: If input arrays X, Y_gp, or Y_phys have inconsistent shapes.
    """
    # random seed for extraction of sub-group
    rng = np.random.default_rng(seed)
    n_primary = min(n_primary, X.shape[0])
    # assign every point to an octant for the extraction
    A = X[:, list(axes_idx)]
    octant = ((A > np.median(A, axis=0)) * np.array([1, 2, 4])).sum(axis=1)
    sel = []
    for o in range(8):
        idx = np.flatnonzero(octant == o)
        if idx.size:
            sel.append(rng.choice(idx, size=min(n_primary // 8, idx.size), replace=False))
    sel = np.sort(np.concatenate(sel)) if sel else np.array([], int)
    # in case unbalanced octants: complete randomly
    if sel.size < n_primary:
        rest = np.setdiff1d(np.arange(X.shape[0]), sel)
        sel = np.sort(np.concatenate([sel, rng.choice(rest, size=n_primary - sel.size,
                                                      replace=False)]))

    # physical sub-sample
    phys = np.sort(rng.choice(sel, size=min(n_physical, sel.size), replace=False))
    fam = families or []
    np.savez_compressed(
        path, idx_primary=sel, idx_physical=phys,
        X=X[sel], Y_gp=Y_gp[sel], X_phys=X[phys], Y_phys=Y_phys[phys],
        seed=seed, axes_idx=np.asarray(axes_idx),
        families=np.array([f for f, _ in fam]), widths=np.array([w for _, w in fam], int))
    return path


#============================================= SECTORS (HII or PDR)

SECTORS = {
    'hii': {'train': 'galapy.spectroscopy.utils.hii.train_emulator_hii',
            'emulator': ('galapy.spectroscopy.hii_emulator', 'HIIEmulator'),
            'predict': 'predict_batch',
            'parts': ('lines', 'cont', 'grain', 'trans', 'scalars', 'trans_opaque', 'trans_thin', 'lyc'),
            'lines': 'lines'},
}


def _sector(name):
    """
    Fetches and processes sector-specific configuration and components.

    This function retrieves a dictionary of configuration details for a specified
    sector by its name. It dynamically imports the specified modules for training
    and emulation and appends the corresponding class definitions to the config
    dictionary for further use.

    Parameters:
        name (str): The name of the sector whose configuration is to be loaded.

    Returns:
        dict: A dictionary containing the sector configuration and dynamically
            imported components.
    """
    s = dict(SECTORS[name])
    s['train_mod'] = importlib.import_module(s['train'])
    mod, cls = s['emulator']
    s['emulator_cls'] = getattr(importlib.import_module(mod), cls)
    return s

################# CONTEXT CLASS ##################
class Context:
    """
    Load emulator+holdout+predictions, so that are avaiable for the tests of validate_emulator
    """

    def __init__(self, args):
        # sector (hii/pdr) and emulator
        self.args = args
        self.sector = _sector(args.sector)
        self.stem = str(args.emulator)
        self.emu = self.sector['emulator_cls']().load(self.stem)
        # metadata json of training
        self.meta = json.loads(pathlib.Path(args.meta).read_text()) if args.meta else {}
        # holdout and eventually sub-sample
        hold = read_holdout(args.holdout)
        keys = hold['keys']
        if args.max_points and len(keys) > args.max_points:
            rng = np.random.default_rng(args.seed)
            keys = sorted(rng.choice(keys, size=args.max_points, replace=False).tolist())
        # holdout json metadata
        self.holdout = {k: hold[k] for k in hold if k != 'keys'}
        self.holdout['n_evaluated'] = len(keys)
        # corpus .h5 file of CLOUDY points
        self.X, self.Y, self.corpus_meta = self.sector['train_mod'].load_corpus(args.corpus, keys=keys)
        self.keys = self.corpus_meta['keys']
        # predictions
        self.mu, self.var = predict_gp(self.emu, self.X)
        # targets (observations true) on GP space
        # a regime expert is encoded from the targets of its base family
        from galapy.spectroscopy.hii_emulator import regime_of
        self.Yz = {f: encode_targets(self.emu.prep[f], self.Y[regime_of(f)[0]], log_scale_of(self.emu, f, self.X))
                   for f in self.mu}
        # eventually noise
        self._noise = None

    def col(self, key):
        """
        Fetches a specific column from the dataset based on its key.
        Ex: context.col("logU")

        Parameters:
        key : str
            The string identifying the key of the column to extract.

        Returns:
        numpy.ndarray
            The column of the dataset corresponding to the provided key.
        """
        return self.X[:, self.emu.input_keys.index(key)]

    def phys(self, fam, idx=None):
        """
        Reports the median and variance of the specified family in physical units. This is achieved
        by decoding the family data and returning the computed median and standard deviation (sigma).

        Parameters:
        fam: str
            The identifier of the family for which the median and variance should be computed.
        idx: int, optional
            The index of the specific member within the family. If None, calculations are performed
            for the entire family.

        Returns:
        tuple
            A tuple containing the median and sigma (standard deviation) in physical units.
        """
        # trans, cont, grain and energy are decoded together, with the constraints of predict_batch
        if hasattr(self.emu, 'physical_constrained'):
            sl = slice(None) if idx is None else idx
            return self.emu.physical_constrained(fam, {f: v[sl] for f, v in self.mu.items()},
                                                 {f: v[sl] for f, v in self.var.items()}, self.X[sl])
        return physical(self.emu, fam, self.mu[fam] if idx is None else self.mu[fam][idx],
                        self.var[fam] if idx is None else self.var[fam][idx],
                        self.X if idx is None else self.X[idx])

    def noise(self):
        """
        Returns the noise value of the GaussianLikelihood for each family in the diagnostic.

        This method computes the noise value for the GaussianLikelihood associated with
        the specified diagnostic and its corresponding families. The computation is
        performed using a utility function if the noise value has not been previously
        calculated.

        Returns:
            float: The computed noise value.
        """
        if self._noise is None:
            self._noise = likelihood_noise(self.stem, self.sector['parts'])
        return self._noise

    def lines(self):
        """
        Create a catalog of lines consisting of names and wavelengths.

        Returns
        -------
        LineCatalogue
            An instance of `LineCatalogue` containing the line names and rest-frame
            wavelengths.
        """
        from galapy.spectroscopy.utils.validate_grid import LineCatalogue
        return LineCatalogue(self.emu.line_names, self.emu.line_wavelengths_rest)
##################################################

def predict_gp(emu, X, chunk=1024):
    """
    Predict latent mean and variance for each family of the emulator on physical inputs.

    This function computes the latent mean and variance of a Gaussian Process (GP) emulator
    for each family (e.g., lines, continuum, etc.) using the provided physical inputs X.
    The computation is performed in chunks of point blocks to optimize memory usage. It
    utilizes pre-computed matrices for efficiency instead of relying on a torch-based model.
    The result includes dictionaries containing the mean and variance for each family, each
    with dimensions of (N, d), where N is the number of input samples and d is the dimension
    of the output for each family.

    Parameters:
      emu: The emulator object, which contains families and cached matrices required
           for prediction.
      X: ndarray
           Input array of physical parameters with shape (N, p), where N is the number
           of samples and p is the number of input features.
      chunk: int, optional
           Number of samples to process in each chunk for memory efficiency. Default is 1024.

    Returns:
      tuple[dict[str, ndarray], dict[str, ndarray]]
           A tuple containing two dictionaries:
             - The first dictionary maps each family name to its corresponding latent means
               with dimensions (N, d).
             - The second dictionary maps each family name to its corresponding latent
               variances with dimensions (N, d).
    """
    import torch
    from galapy.spectroscopy.svgp import fast_predict
    mu, var = {}, {}
    # the emulator appends the SED descriptors (if trained with them) and normalises
    x = emu.standardize(X).cpu() if hasattr(emu, 'standardize') else (torch.as_tensor(X, dtype=torch.float32) - emu.x_mean) / emu.x_std
    with torch.no_grad():
        for fam, cache in emu.cache.items():
            m, v = zip(*(fast_predict(cache, x[i:i + chunk]) for i in range(0, len(x), chunk))) #(m1,v2) -> (m1, m2..), (v1, v2..)
            mu[fam] = torch.cat(m, dim=1).T.numpy().astype(float)   # (d,N), then transpose (N,d), float64
            var[fam] = torch.cat(v, dim=1).T.numpy().astype(float)
    return mu, var

def log_scale_of(emu, fam, X):
    """
    Calculate the base-10 logarithm of the analytic scale for encoding and decoding the
    specified family. The result depends on the emulator object and the provided family
    and input values. If the emulator does not have a 'log_scale' attribute, or if the
    input is None, the function returns None.

    Parameters:
    emu : object
        The emulator object, which may optionally define a 'log_scale' attribute
        representing the scaling function.
    fam : Any
        The family identifier for which the scale should be calculated, used as an
        input to the scaling function if applicable.
    X : Any
        The input value or parameter passed to the scaling function in combination
        with the family identifier.

    Returns:
    float or None
        Returns the calculated log10 scaling value if both the 'log_scale' attribute
        of the emulator and the input value X are provided. Returns None otherwise.
    """
    f = getattr(emu, 'log_scale', None)
    return None if f is None or X is None else f(fam, X)


def physical(emu, fam, mu, var, X=None):
    """
    Performs physical decoding of input parameters.

    This function computes the physical properties (e.g., median and sigma) for given inputs
    using Gaussian Process decoding. It optionally allows the processing of inputs for specific
    families in forms of ratios (e.g., Q_H and f_esc).

    Parameters:
        emu: The emulator object containing preprocessed data and configurations.
        fam: The family of models or dataset identifier to process.
        mu: The mean values as input for decoding, formatted as numpy or tensor-like array.
        var: The variance values as input for decoding, formatted as numpy or tensor-like array.
        X: Optional physical input corresponding to the same points being evaluated. It is
           particularly useful for ratio-based families (default is None).

    Returns:
        The result of the decoding process as defined by the Gaussian Process decoder.

    Raises:
        Any exception raised originates either from the decoding process or incompatible inputs.
    """
    import torch
    from galapy.spectroscopy.svgp import decode
    return decode(emu.prep[fam], torch.as_tensor(mu.T), torch.as_tensor(var.T),
                  log_scale=log_scale_of(emu, fam, X))

def likelihood_noise(stem, parts):
    """
    Calculate the likelihood noise values for each family based on the provided emulator file.

    This function reads from pre-saved emulator artifacts and retrieves the noise values
    for each family by loading GaussianLikelihood instances and extracting the
    noise parameters.

    Args:
        stem (str): The base name of the emulator file without extensions.
        parts (list of str): List of file suffixes corresponding to different parts of the
            emulator data.

    Returns:
        dict: A dictionary where keys are family names and values are numpy arrays of
        noise values for each family.
    """
    import gpytorch
    import torch
    from galapy.spectroscopy.svgp import load_artifacts
    fam, _ = load_artifacts([f"{stem}_{p}.pt" for p in parts if pathlib.Path(f"{stem}_{p}.pt").is_file()])
    out = {}
    for name, f in fam.items():
        d = f['model']['variational_strategy.inducing_points'].shape[0]
        lik = gpytorch.likelihoods.GaussianLikelihood(batch_shape=torch.Size([d]))
        lik.load_state_dict(f['likelihood'])
        out[name] = lik.noise.detach().reshape(-1).numpy().astype(float)
    return out


#============================= CHECKS (register, common checks to HII and PDR sectors)

CHECKS = {}            # id -> (function, sector, blocking/not blocking, description)


def register(gid, function, sector, blocking=False, title=''):
    """
    Registers a gate with the specified parameters.

    Adds a gate to the CHECK registry with the provided gate ID, function, sector,
    blocking option, and title.

    Parameters:
    gid: str
        The unique identifier for the check being registered.
    function: Callable
        The function to be executed by the check.
    sector: str
        The sector to which the check belongs.
    blocking: bool, optional
        Specifies whether the check operation is blocking. Defaults to False.
    title: str, optional
        A descriptive title for the check. Defaults to an empty string.
    """
    CHECKS[gid] = (function, sector, blocking, title)


def check(gid, sector, blocking=False, title=''):
    """
    Decorates a function to register it with a check system for the specified configuration.

    This decorator wraps a function for use with a configurable gate system, allowing it to
    be associated with a specific check ID, sector, and other optional attributes. The
    registration binds the function to the check ID and sector while modifying its runtime
    behavior if required by its blocking status or title.

    Parameters:
    gid: str
        The unique identifier for the check.
    sector: str
        The specific sector or category associated with the check.
    blocking: bool, optional
        Determines whether the check will block other operations until completion
        of the decorated function. Defaults to False.
    title: str, optional
        An optional descriptive title for the registration. Defaults to an
        empty string.

    Returns:
    function
        The wrapped function after it has been registered with the check system.
    """
    def deco(function):
        register(gid, function, sector, blocking, title)
        return function
    return deco

def _ks_p(r, n, rng):
    """
    Performs the Kolmogorov-Smirnov test to verify whether the residuals are
    normalized and follow a standard normal distribution (N(0, 1)).

    A subset of the residuals is used for testing, and if the size of the residuals
    is less than 20, the function returns NaN.

    Parameters:
    r (np.ndarray): The array of residuals to be tested.
    n (int): The size of the subset of residuals to be used for testing.
    rng (np.random.Generator): A random number generator to sample residuals.

    Returns:
    float: The p-value from the Kolmogorov-Smirnov test if the residual subset
           size is at least 20; otherwise, returns NaN.
    """
    from scipy.stats import kstest  # KS test
    r = r[np.isfinite(r)] # only finite values
    if r.size > n:
        r = rng.choice(r, size=n, replace=False)
    return float(kstest(r, 'norm').pvalue) if r.size >= 20 else float('nan')

def cloud_bootstrap_ci(abs_r, cloud, rng, n_boot=1000, level=0.90):
    """
    Interval of cov68 and cov95 resampling the CLOUDS with replacement: the models of a cloud are correlated, so the
    independent units of the holdout are the clouds, not the models.

    Parameters:
    abs_r (ndarray): |normalized residuals|, shape (n_models, n_outputs).
    cloud (ndarray): cloud index (0..n_clouds-1) of every model.
    rng (numpy.random.Generator): generator of the resampling.
    n_boot (int): bootstrap replicas.
    level (float): central probability of the interval.

    Returns:
    tuple: ([lo, hi] of cov68, [lo, hi] of cov95).
    """
    n_c = int(cloud.max()) + 1
    n = np.bincount(cloud, minlength=n_c) * abs_r.shape[1]                         # residuals per cloud
    k68 = np.bincount(cloud, weights=(abs_r <= 1).sum(1), minlength=n_c)           # within 1 sigma per cloud
    k95 = np.bincount(cloud, weights=(abs_r <= 1.96).sum(1), minlength=n_c)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))                                 # clouds drawn in every replica
    q = [(1 - level) / 2, (1 + level) / 2]
    ci = lambda k: [round(float(x), 4) for x in np.quantile(k[idx].sum(1) / n[idx].sum(1), q)]
    return ci(k68), ci(k95)

def calibration(ctx, rows=None, families=None, alpha=0.05):
    """
    Checks that the (calibrated) sigma of the emulator is honest on the holdout, family by family.

    Criterion: in every family the fraction of normalized residuals |r| = |y - mu| / sigma within
    1.96 is in EMUL.COV95_RANGE (0.90-0.99), and the fraction within 1 is in [EMUL.COV68_MIN, EMUL.COV68_MAX]
    (0.62-0.82).
    It matches the calibration of the training (s_k from the quantile EMUL.CALIB_QUANTILE = 0.90, see calibration_scale):
    the residuals have heavy tails, so a calibrated cov95 comes with a conservative cov68 and no
    single scale can give both 0.68 and 0.95.

    A Kolmogorov-Smirnov test of r against N(0, 1) per output (Bonferroni threshold alpha / n_output)
    is still reported, as information: with heavy tails and thousands of residuals it rejects
    gaussianity for any sigma, so it is not the criterion. Also as information, the 90% interval of cov68 and
    cov95 from a bootstrap over the clouds (cloud_bootstrap_ci): a family at the edge of a band by chance has
    an interval across the edge.

    Parameters:
    ctx: validation context (targets, mean and variance in the GP space, noise if requested).
    rows: optional indices of the holdout rows to use (default all), e.g. one tau_SSP bin.
    families: optional list of families (default all those of the emulator).
    alpha: significance level of the informative KS test.

    Return:
    (status, detail): PASS/FAIL/SKIP and, per family, cov68, cov95, fraction beyond 5 sigma, KS min p
    and whether the family passes; plus the failing families and a summary string.
    """
    rng = np.random.default_rng(ctx.args.seed)
    rng_ci = np.random.default_rng(ctx.args.seed + 1)  # bootstrap: own generator, the KS draws stay the same
    fams = families or list(ctx.mu)
    rows = slice(None) if rows is None else rows
    per, n_out, p_all, bad = {}, 0, [], []
    noise = ctx.noise() if getattr(ctx.args, 'noise_diagnostic', False) else {}
    lo, hi = EMUL.COV95_RANGE
    # a regime expert is checked on the rows of its regime only (it is not used outside it)
    from galapy.spectroscopy.hii_emulator import regime_mask
    rows_all = rows
    for f in fams:
        inr = regime_mask(f, ctx.emu.input_keys, ctx.X, (getattr(ctx.emu, 'regimes', None) or {}).get('ranges'))
        rows = (np.flatnonzero(inr) if isinstance(rows_all, slice) else
                np.asarray(rows_all)[inr[np.asarray(rows_all)]])
        y, m, v = ctx.Yz[f][rows], ctx.mu[f][rows], ctx.var[f][rows]  # targets, mean and variance
        r = (y - m) / np.sqrt(np.maximum(v, 1e-30))                    # normalised residuals
        if r.shape[0] < 20:
            continue
        p = np.array([_ks_p(r[:, j], ctx.args.n_ks, rng) for j in range(r.shape[1])])   # informative KS
        n_out += r.shape[1]
        p_all.append(p)
        c68, c95 = float(np.mean(np.abs(r) <= 1)), float(np.mean(np.abs(r) <= 1.96))
        # cov68 upper bound (a too conservative core fails)
        ok = lo <= c95 <= hi and EMUL.COV68_MIN <= c68 <= EMUL.COV68_MAX
        det = {'cov68': round(c68, 4), 'cov95': round(c95, 4), 'out5': round(float(np.mean(np.abs(r) > 5)), 4),
               'ks_min_p': float(np.nanmin(p)) if np.isfinite(p).any() else None, 'pass': ok}

        # 90% interval over the clouds (information; the criterion stays on cov68 / cov95)
        cloud = np.unique([str(ctx.keys[i]).split('_')[2] for i in np.arange(len(ctx.X))[rows]], return_inverse = True)[1]
        det['cov68_ci90'], det['cov95_ci90'] = cloud_bootstrap_ci(np.abs(r), cloud, rng_ci)
        det['n_clouds'] = int(cloud.max()) + 1

        if f in noise and 'noise' not in ctx.emu.cache.get(f, {}):
            rn = (y - m) / np.sqrt(v + noise[f])
            det['cov68_with_noise'] = float(np.mean(np.abs(rn) <= 1))
        per[f] = det
        if not ok:
            bad.append(f)
    if not per:
        return SKIP, {'reason': 'less than 20 residuals per output'}
    p_all = np.concatenate(p_all)
    thr = alpha / n_out
    return (FAIL if bad else PASS), {
        'criterion': f"cov95 in [{lo}, {hi}] and cov68 in [{EMUL.COV68_MIN}, {EMUL.COV68_MAX}] in every family",
        'families': per, 'failing_families': bad, 'n_outputs': n_out,
        'ks_info': {'threshold_p': thr, 'min_p': float(np.nanmin(p_all)),
                    'n_outputs_below': int(np.sum(p_all <= thr))},
        'summary': (f"cov95 {min(d['cov95'] for d in per.values()):.3f}-{max(d['cov95'] for d in per.values()):.3f} "
                    f"(need {lo}-{hi}), cov68 {min(d['cov68'] for d in per.values()):.3f}-{max(d['cov68'] for d in per.values()):.3f} (need {EMUL.COV68_MIN}-{EMUL.COV68_MAX})"
                    + (f"; failing: {', '.join(bad)}" if bad else ''))}


def rmse_dex(pred, true, graded):
    """
    Calculates the root mean square error (RMSE) in dex logarithm space
    between predicted and true values for the provided graded indices.

    This function computes the element-wise difference of the base-10
    logarithm of the predicted and true values for the subset of indices
    defined by the graded parameter, and returns the square root of the
    mean squared error of these differences. If the subset is empty, the
    function returns NaN.

    Args:
        pred (np.ndarray): An array of predicted values.
        true (np.ndarray): An array of true values.
        graded (np.ndarray): A boolean mask or index array specifying the
            subset of values to include in the calculation.

    Returns:
        float: The root mean square error in decadic logarithm space, or NaN
            if the subset is empty.
    """
    d = np.log10(pred[graded]) - np.log10(true[graded])
    return float(np.sqrt(np.mean(d ** 2))) if d.size else float('nan')


def ood_growth(ctx, n_probe=20, steps=(0.25, 0.5, 1.0, 2.0)):
    """
    Check that the emulator's latent sigma grows as we move away from the training domain.

    This function selects points from the holdout dataset and evaluates how the emulator's uncertainty
    (latent sigma) evolves as one axis at a time moves progressively further out of the training regime.
    It checks that the median sigma increases with distance and ensures that at the highest distance,
    the median sigma is at least 95% higher than within the training domain.

    Parameters:
    ctx : Context object
        The context containing emulator, training data, and metadata information.
    n_probe : int, optional
        Number of points to probe from the holdout dataset. Default is 20.
    steps : tuple of float, optional
        Steps representing the relative distances to move outside the training domain. Default is
        (0.25, 0.5, 1.0, 2.0).

    Returns:
    tuple
        A tuple containing:
        - A status indicating whether the test passed or failed (PASS or FAIL).
        - A dictionary containing detailed results, including:
            - Steps with calculated latent sigmas by step.
            - Whether the median sigma increases monotonically.
            - Fraction of samples above the reference sigma at the maximum distance.

    Raises:
    None
    """
    import torch
    from galapy.spectroscopy.svgp import fast_predict
    emu = ctx.emu
    # limits of the training domainm and axes of move (not the discrete nodes of SSPs)
    lo = np.asarray(ctx.meta.get('x_min') or ctx.X.min(0), float)
    hi = np.asarray(ctx.meta.get('x_max') or ctx.X.max(0), float)
    nodes = {'tau_SSP', 'Z_star'}
    axes = [i for i, k in enumerate(emu.input_keys) if k not in nodes]
    rng = np.random.default_rng(ctx.args.seed)
    # choose n_probe points from holdout
    base = ctx.X[rng.choice(len(ctx.X), size=min(n_probe, len(ctx.X)), replace=False)]

    def sig(X):
        """
        compute the median of the latent sigma for a given set of points
        """
        x = emu.standardize(X).cpu() if hasattr(emu, 'standardize') else (torch.as_tensor(X, dtype=torch.float32) - emu.x_mean) / emu.x_std
        with torch.no_grad():
            return {f: np.median(np.sqrt(fast_predict(c, x)[1].numpy()), axis=0)
                    for f, c in emu.cache.items()}
    s0 = sig(base) # reference sigma
    out, ok = {}, True
    for f in emu.cache:
        med, beyond = [], []
        # main cycle, steps moving away from the training domain
        for k in steps:
            sk = []
            for a in axes:
                Xk = base.copy()
                Xk[:, a] = hi[a] + k * (hi[a] - lo[a])
                sk.append(sig(Xk)[f])
            sk = np.concatenate(sk)
            med.append(float(np.median(sk)))
            beyond = sk > np.tile(s0[f], len(axes))
        mono = bool(np.all(np.diff(med) >= 0))
        frac = float(np.mean(beyond))
        out[f] = {'median_sigma_in_domain': float(np.median(s0[f])), 'median_sigma_by_step': med,
                  'monotone': mono, 'fraction_above_at_farthest': frac}
        ok &= mono and frac >= 0.95
    return (PASS if ok else FAIL), {'steps': list(steps), 'families': out}

def _in_domain(emu, X):
    """
    Limit sample coordinates to the emulator domain when a domain is available.

    If the emulator object does not provide domain bounds, the input is returned
    unchanged. When bounds are available, a floating-point copy of the input is
    created and the leading coordinate columns covered by the domain are clipped
    between their configured lower and upper limits.

    Parameters:
        emu (object): Object that may provide a domain mapping with lower and upper
            bounds.
        X (array-like): Samples to validate against the available domain.

    Returns:
        array-like or numpy.ndarray: Original samples when no domain is available;
            otherwise, a floating-point array copy with bounded coordinate columns.

    Raises:
        TypeError: Raised when the provided samples or domain bounds cannot be
            converted or compared as numeric array data.
        ValueError: Raised when the provided samples do not have a compatible shape
            for coordinate clipping.
        KeyError: Raised when the domain mapping is missing required bound entries.
    """
    dom = getattr(emu, 'domain', None)
    if not dom:
        return X
    X = np.array(X, dtype=float, copy=True)
    n = len(dom['lo'])
    X[:, :n] = np.clip(X[:, :n], dom['lo'], dom['hi'])
    return X


def _available_cpus():
    """
    Determines the number of available CPU cores on the system.

    This function attempts to calculate the number of CPU cores available
    for use by the program. It first tries to use the `os.sched_getaffinity`
    method to determine the count of available cores, which provides accurate
    information about CPU affinity. If that method is not supported on the
    operating system, it falls back to `os.cpu_count` to get a total count
    of CPUs. If no valid count is determined, it defaults to returning 1.

    Returns:
        int: The number of available CPU cores.
    """
    import os
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1

def throughput(ctx, threads=None, batches=None, min_time=0.5, min_calls=5, with_sigma=True, gp=True):
    """
    Measures the prediction speed of the emulator on a grid of torch thread counts x batch sizes.

    One spectrum of a galaxy needs the 8 nodes of tau_SSP, so the reference call is a batch of 8 rows
    (the acceptance criterion of the check). Larger batches are measured as well because a vectorized
    sampler can evaluate several points of the parameter space in a single call: the GP matrices are
    read from memory once per call, so up to some size the cost grows much less than the batch. Where
    the gain stops depends on the CPU (cache, memory bandwidth) and on M, so the grid is meant to be
    run on the machine of the fits, to choose threads and batch when integrating the emulator in galapy.

    Each configuration runs 3 warm-up calls, then repeats the call for at least `min_time` seconds and
    `min_calls` calls. Inputs are holdout points (repeated if the holdout is smaller than the batch).

    Parameters:
        ctx: validation context (emulator, sector, holdout inputs ctx.X).
        threads (Optional[Iterable[int]]): torch thread counts. Default 1, 2, 4, 8 and all the available
            CPUs, capped at the available CPUs.
        batches (Optional[Iterable[int]]): rows per call. Default 8, 16, 32, 64, 128.
        min_time (float): minimum seconds of measurement per configuration.
        min_calls (int): minimum calls per configuration.
        with_sigma (bool): passed to the predict call (False: means only).
        gp (bool): False passes gp=False to the predict call (the mean of the networks alone).

    Returns:
        dict: 'grid' {threads: {batch: ms_per_call, calls_per_s, rows_per_s, galaxies_per_s}}, 'eval_per_s_8_threads'
        (calls per second of the reference batch of 8 at 8 threads, or at the most threads available
        if fewer than 8), 'best' (configuration with most rows per second), 'cpus_available' and
        'rows_per_galaxy' (rows of one galaxy spectrum: one per tau_SSP node).
    """
    import torch
    call = getattr(ctx.emu, ctx.sector['predict'])
    n_cpu = _available_cpus()
    threads = sorted({t for t in (threads or (1, 2, 4, 8, n_cpu)) if 1 <= t <= n_cpu})
    batches = sorted(set(batches or (8, 16, 32, 64, 128)))
    pool = ctx.X if len(ctx.X) >= max(batches) else np.resize(ctx.X, (max(batches), ctx.X.shape[1]))
    pool = _in_domain(ctx.emu, pool)
    # one galaxy = one row per tau_SSP node (8 in the HII grid)
    rows_gal = len(getattr(ctx.emu, 'qh_nodes', {}).get('log_tau', ())) or 8
    grid, old = {}, torch.get_num_threads()
    kw = {} if gp else {'gp': False}  # networks alone (an emulator without the option is not asked)
    try:
        for nt in threads:
            torch.set_num_threads(nt)
            grid[nt] = {}
            for b in batches:
                theta = pool[:b]
                for _ in range(3):
                    call(theta, with_sigma=with_sigma, **kw)
                n, t0 = 0, time.perf_counter()
                while n < min_calls or time.perf_counter() - t0 < min_time:
                    call(theta, with_sigma=with_sigma, **kw)
                    n += 1
                dt = (time.perf_counter() - t0) / n
                grid[nt][b] = {'ms_per_call': 1e3 * dt, 'calls_per_s': 1.0 / dt, 'rows_per_s': b / dt,
                               'galaxies_per_s': b / dt / rows_gal}
    finally:
        torch.set_num_threads(old)
    ref_t = 8 if 8 in grid else max(grid)
    best_t, best_b = max(((t, b) for t in grid for b in grid[t]), key=lambda tb: grid[tb[0]][tb[1]]['rows_per_s'])
    return {'grid': grid, 'eval_per_s_8_threads': grid[ref_t][8]['calls_per_s'] if 8 in grid[ref_t] else float('nan'),
            'reference_threads': ref_t, 'cpus_available': n_cpu, 'rows_per_galaxy': rows_gal,
            'best': {'threads': best_t, 'batch': best_b, **grid[best_t][best_b]}}

def throughput_tables(res, res_mean=None):
    """
    Builds throughput report content from benchmark grid data.

    Creates Markdown-ready tables and aligned log lines for benchmark throughput
    measurements across thread counts and batch sizes. The generated content covers
    galaxies per second, optionally compares mean-only throughput, and includes
    milliseconds per call for measurements that include sigma values. The reference
    cell for one galaxy per call is marked with an asterisk, and summary lines
    identify the best observed throughput configurations.

    Args:
        res (dict): Benchmark result mapping containing grid data, rows per galaxy,
            available CPU count, reference thread count, and best throughput
            metadata for measurements that include sigma values.
        res_mean (dict | None): Optional benchmark result mapping with the same
            relevant structure as res for mean-only throughput measurements.

    Returns:
        tuple[str, list[str]]: Markdown report text and aligned text lines suitable
            for log output.

    Raises:
        KeyError: If required benchmark result keys or nested grid keys are missing.
        TypeError: If benchmark result values do not support the expected mapping,
            iteration, formatting, or string-joining operations.
        ValueError: If a numeric value cannot be formatted with the expected format
            specification.
    """
    grid, rg = res['grid'], res['rows_per_galaxy']
    batches = sorted({b for row in grid.values() for b in row})
    ref_t = res['reference_threads']
    def cell(g, t, b, key, fmt):
        v = format(g[t][b][key], fmt)
        return v + ('*' if (t, b) == (ref_t, 8) else '')
    intro = (f"{res['cpus_available']} CPUs available; 1 galaxy = {rg} rows (one per tau_SSP node), "
             f"batch B = rows per call = B/{rg} galaxies; * = 1 galaxy per call at {ref_t} threads.")
    best_line = lambda r, lab: (f"best {lab}: {r['best']['galaxies_per_s']:.0f} galaxies/s ({r['best']['rows_per_s']:.0f} "
                                f"rows/s) with {r['best']['threads']} threads and batch {r['best']['batch']}")
    tables = [('Galaxies per second, with sigma', grid, 'galaxies_per_s', '.0f')]
    if res_mean is not None:
        tables.append(('Galaxies per second, means only', res_mean['grid'], 'galaxies_per_s', '.0f'))
    tables.append(('Milliseconds per call, with sigma', grid, 'ms_per_call', '.1f'))
    bests = [best_line(res, 'with sigma')] + ([best_line(res_mean, 'means only')] if res_mean is not None else [])
    md = [intro, '', '; '.join(bests) + '.']
    for title, g, key, fmt in tables:
        md += ['', f'{title}:', '', '| threads | ' + ' | '.join(f'B={b}' for b in batches) + ' |',
               '|---|' + '---|' * len(batches)]
        md += [f"| {t} | " + ' | '.join(cell(g, t, b, key, fmt) for b in batches) + ' |' for t in g]
    w = max(7, max(len(f'B={b}') for b in batches) + 1)
    head = f"{'threads':>8} |" + ''.join(f"{f'B={b}':>{w}}" for b in batches)
    txt = ['Throughput: ' + intro]
    for title, g, key, fmt in tables:
        txt += [title, head, '-' * 9 + '+' + '-' * (w * len(batches))]
        txt += [f"{t:>8} |" + ''.join(f"{cell(g, t, b, key, fmt):>{w}}" for b in batches) for t in g]
    txt += [b_[0].upper() + b_[1:] for b_ in bests]
    return '\n'.join(md), txt

def footprint(ctx, budget_rss_gib=2.0):
    """
    Checks the size and memory footprint of the emulator in the context, verifying compliance with the specified
    budgets for file sizes (default 85 MiB) and peak memory usage.

    Loads the emulator from .pt files, measures the sizes of these files, and ensures their individual sizes
    do not exceed the specified budget. Additionally, emulates prediction by loading the emulator model and
    performing 20 batch predictions of 8 spectra each, while monitoring peak memory usage against the defined
    RAM budget. Returns pass or fail status along with the relevant measured statistics.

    Args:
        ctx: A context object containing metadata and configuration for the specific emulator. It must include
             attributes such as `stem` for file naming and `sector` with details like `parts`, `emulator`,
             and `predict`.
        budget_rss_gib (float, optional): The RAM budget in GiB for the peak memory usage during loading
                                          and predictions. Defaults to 2.0.

    Returns:
        tuple: A tuple comprising:
            - str: 'PASS' if the budget constraints are adhered to, otherwise 'FAIL'.
            - dict: A dictionary of statistics including individual file sizes in MiB, total file size,
                    file size budget per individual file, measured peak memory in GiB, and the RAM budget.
    """
    stem, parts = ctx.stem, ctx.sector['parts']
    # only the files of the artifact (the expert files are optional)
    sizes = {p: pathlib.Path(f"{stem}_{p}.pt").stat().st_size / 2 ** 20 for p in parts
             if pathlib.Path(f"{stem}_{p}.pt").is_file()} # size in MiB
    mod, cls = ctx.sector['emulator']
    # script to load emulator and predict 20 batches of 8 spectra, print peak memory usage
    # 8 holdout inputs, as in throughput: the mean input is not valid (tau_SSP must sit on a grid node)
    theta = ctx.X[:8] if len(ctx.X) >= 8 else np.repeat(ctx.X[:1], 8, axis=0)
    theta = _in_domain(ctx.emu, theta)
    code = (f"import resource, numpy as np\nfrom {mod} import {cls}\n"
            f"e = {cls}().load({str(pathlib.Path(stem).resolve())!r})\nx = np.array({theta.tolist()!r})\n"
            f"[e.{ctx.sector['predict']}(x) for _ in range(20)]\n"
            f"try:\n"
            f"    print(int([l for l in open('/proc/self/status') if l.startswith('VmHWM')][0].split()[1]) * 1024)\n"
            f"except OSError:\n"
            f"    import sys; r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
            f"    print(r if sys.platform == 'darwin' else r * 1024)")
    # Peak RSS in bytes. On Linux ru_maxrss of a child started by fork+exec also counts the peak of the
    # parent (the validation process, several GiB with the holdout loaded): VmHWM is the child's own.
    # `python -c` puts the current directory first on sys.path: run from the repository root it would
    # import the galapy source tree (no compiled *_core extensions) instead of the installed package.
    # Hence a neutral working directory, and the absolute path of the emulator above.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=tmp)
    if out.returncode != 0:
        raise RuntimeError(f"footprint subprocess failed:\n{out.stderr[-2000:]}")
    rss = int(out.stdout.split()[-1]) / 2 ** 30   # bytes -> GiB
    # budget and check
    budget = float(ctx.meta.get('size_budget_mib', 85))
    ok = all(s <= budget for s in sizes.values()) and rss <= budget_rss_gib
    return (PASS if ok else FAIL), {'file_mib': {p: round(s, 2) for p, s in sizes.items()},
                                    'total_mib': round(sum(sizes.values()), 2),
                                    'budget_mib_per_file': budget, 'peak_rss_gib': round(rss, 3),
                                    'budget_rss_gib': budget_rss_gib}


def per_node_bin(ctx, line_gate):
    """
    Divides holdout data per `tau_SSP` and, in every bin, repeats the line gate
    and calibration gate. This process is performed to identify local problems
    where the emulator may perform well on average but poorly for a specific
    population of ages.

    Parameters:
    ctx : Context object
        The context instance containing the dataset and relevant functionalities.
    line_gate : callable
        Function that evaluates the line gating process for a given set of rows.

    Returns:
    tuple
        A tuple where the first element is an overall status (`PASS` or `FAIL`),
        and the second element is a dictionary with detailed bin-wise evaluation
        results, including:
        - `n`: Number of rows in each bin.
        - `accuracy`: Accuracy metric achieved through line gating.
        - `calibration`: Calibration metric achieved.
        - `failing_families`: Families failing the calibration criterion in the bin.
        - `worst_line_dex`: Index of the worst-performing line in the bin.
    """
    lt = ctx.col('tau_SSP')
    bins, ok = {}, True
    for t in np.unique(np.round(lt, 4)):
        rows = np.flatnonzero(np.isclose(lt, t, atol=1e-4))
        s_acc, d_acc = line_gate(ctx, rows)
        s_cal, d_cal = calibration(ctx, rows=rows)
        bins[f"{10 ** t:.3g} yr"] = {'n': int(rows.size), 'accuracy': s_acc,
                                     'calibration': s_cal, 'failing_families': d_cal.get('failing_families'),
                                     'worst_line_dex': d_acc.get('worst_dex')}
        # the accuracy of the lines in a bin gives a warning (as crit_l above 5%), only the calibration fails
        ok &= s_cal != FAIL
    # warnings for the bins whose worst critical line is above the crit_l threshold; summary
    warn = [f"{b}: worst critical line {v['worst_line_dex']:.4f} dex > {EMUL.CRIT_LINE_MAX_DEX:.4f} (20%)"
            for b, v in bins.items() if v['accuracy'] == FAIL]
    bad_cal = {b: v['failing_families'] for b, v in bins.items() if v['calibration'] == FAIL}
    wl = [v['worst_line_dex'] for v in bins.values() if v['worst_line_dex'] is not None]
    return (PASS if ok else FAIL), {
        'bins': bins, 'warnings': warn,
        'summary': (f"calibration fails in {len(bad_cal)} of {len(bins)} bins"
                    + (f" ({', '.join(f'{b} {f}' for b, f in bad_cal.items())})" if bad_cal else '')
                    + (f"; worst critical line per bin {min(wl):.4f}-{max(wl):.4f} dex" if wl else '')
                    + f", {len(warn)} bins above 20%")}

def gpu_matches_cpu(ctx, tol=0.2, max_flips=1e-4):
    """
    Checks if the results from GPU and CPU computations match within a fraction of the emulator sigma.

    The networks and the GP run in float32, and their rounding differs between devices: relative to the value it can
    exceed 1e-3 (transmission of opaque clouds, SVGP with many inducing points), but it stays a small fraction of the
    sigma, which is what matters for the likelihood. Outputs without sigma are compared with 1% of their value.
    A continuum cell at the threshold of zero_lyc_floor can be zero on one device only: these cells are counted, not
    compared. If a GPU resource is unavailable, the function will skip the check.

    Parameters:
    ctx : Context object
        The context containing data, model emulator definitions, and configuration details.
    tol : float, optional
        Maximum |GPU - CPU| of the means in units of the sigma, default 0.2.
    max_flips : float, optional
        Maximum fraction of cells that are zero on one device only, default 1e-4.

    Returns:
    tuple
        A tuple where the first element is either PASS, FAIL, or SKIP, denoting the result
        of the comparison. The second element is a dictionary with additional details
        including the reason for skipping (if relevant), the worst difference of every output in units
        of its sigma, the fraction of cells zero on one device only, and the tolerances.
    """
    import torch
    if not torch.cuda.is_available():
        return SKIP, {'reason': 'no GPU found'}
    gpu = ctx.sector['emulator_cls']().load(ctx.stem, device='cuda')
    call_c, call_g = (getattr(e, ctx.sector['predict']) for e in (ctx.emu, gpu))
    a, b = call_c(ctx.X[:64]), call_g(ctx.X[:64])
    worst, flips, n = [], 0, 0
    for k in a:
        if k == 'lines_below_floor':  # flags
            continue
        (va, s), (vb, _) = (v if isinstance(v, tuple) else (v, None) for v in (a[k], b[k]))
        s = 0.01 * np.abs(va) if s is None else s
        both = (va > 0) == (vb > 0)
        flips, n = flips + int(np.sum(~both)), n + va.size
        worst[k] = float(np.max((np.abs(va - vb) / np.maximum(s, 1e-300))[both], initial=0.0))

    return (PASS if max(worst.values()) <= tol and flips <= max_flips * n else FAIL), {
            'max_diff_over_sigma': worst, 'tolerance': tol, 'flipped_fraction': flips / n,
            'max_flipped': max_flips, 'summary': f"max |GPU - CPU| / sigma {max(worst.values()):.2g} (<= {tol}),"
                                                 f" cells zero on one device only {flips / n:.1e}"}


def acceptance_gates(candidate, gate_set, base=None, alpha=0.05, max_degradation=0.01, n_ks=1000):
    """
    Decides whether a retrained emulator is acceptable as a substitute for the base emulator. The function
    evaluates the emulator's performance using the Kolmogorov-Smirnov (KS) test and Root Mean Square Error
    (RMSE) applied to a frozen dataset created during the initial training of the base emulator.

    Parameters:
        candidate (object): The retrained emulator to evaluate.
        gate_set (str): Path to the frozen dataset used for testing. Must be in a format compatible with numpy
            loading (e.g., .npz file).
        base (object, optional): The base emulator for comparison. If provided, ensures no significant
            degradation in performance.
        alpha (float, optional): Significance level for the KS test (default is 0.05).
        max_degradation (float, optional): Maximum allowable RMSE degradation in the retrained emulator
            relative to the base (default is 0.01).
        n_ks (int, optional): Maximum number of data points to sample for the KS test to improve performance
            (default is 1000).

    Returns:
        dict: A dictionary containing the following keys:
            - gates: A dictionary of individual evaluation gates with their conditions and pass status.
            - all_pass: A boolean indicating whether all gates have been passed.
            - gate_set: The path to the frozen dataset.
            - n_points: The number of points in the dataset used for evaluation.

    Raises:
        None
    """
    import torch
    from scipy.stats import kstest
    from galapy.spectroscopy.svgp import fast_predict
    z = np.load(gate_set)
    X, Yg = torch.as_tensor(z['X'], dtype=torch.float32), z['Y_gp']
    names, widths = list(z['families']), list(z['widths'])
    cols = dict(zip(names, np.split(np.arange(Yg.shape[1]), np.cumsum(widths)[:-1])))
    rng = np.random.default_rng(0)

    def score(emu):
        p, sq = [], []
        with torch.no_grad():
            for f in names:
                m, v = (t.T.numpy() for t in fast_predict(emu.cache[f], X))
                y = Yg[:, cols[f]]
                r = (y - m) / np.sqrt(np.maximum(v, 1e-30))
                sq.append(((y - m) ** 2).ravel())
                for j in range(r.shape[1]):
                    rj = r[:, j] if len(r) <= n_ks else rng.choice(r[:, j], n_ks, replace=False)
                    p.append(kstest(rj, 'norm').pvalue)
        return float(np.min(p)), float(np.sqrt(np.mean(np.concatenate(sq)))), len(p)

    p_min, rmse, n_out = score(candidate)
    checks = {'check calibration': {'value': p_min, 'threshold': alpha / n_out,
                                    'pass': p_min > alpha / n_out}}
    if base is not None:
        rmse_b = score(base)[1]
        checks['check no_degradation'] = {'value': rmse, 'base': rmse_b,
                                          'threshold': rmse_b * (1 + max_degradation),
                                          'pass': rmse <= rmse_b * (1 + max_degradation)}
    return {'checks': checks, 'all_pass': all(g['pass'] for g in checks.values()),
            'gate_set': str(gate_set), 'n_points': int(len(X))}


#=============================== HII SECTOR SPECIFIC CHECKS


def _line_index(ctx, name, table=EMUL.CRITICAL_HII):
    """
    Finds the index of a specific line in the context based on a given table.

    This function searches for a line in the context using a specified lookup
    table and returns the index of the line. The table contains mappings that
    are used to identify the target line in the context.

    Args:
        ctx: The context object containing lines to search.
        name: The key used to retrieve values from the lookup table.
        table: A dictionary-like object representing the lookup table.
            Defaults to EMUL.CRITICAL_HII.

    Returns:
        int: The index of the line found in the context or -1 if not found.
    """
    return ctx.lines().find(*table[name])


def _hbeta_graded(ctx, rows):
    """
    Evaluates where the truth condition exceeds the threshold of 1e-3 Hβ

    Args:
        ctx: Context object, which includes data used for evaluation.
        rows: Array or iterable of rows to evaluate.

    Returns:
        Array or iterable of evaluation results where the condition is met.
    """
    from galapy.spectroscopy.utils.validate_grid import T as TG
    hb = ctx.Y['lines'][rows, _line_index(ctx, 'H_beta')]
    return TG['oiii.min_hbeta'] * hb

@check('crit_l', 'hii', title='critical lines: RMSE(log10) on the holdout < 20% (warning above 5%)')
def critical_lines(ctx, rows=None):
    if _line_index(ctx, 'H_beta') is None:
        return SKIP, {'reason': 'H-beta not in the master list, no threshold of flux'}
    rows = np.arange(len(ctx.X)) if rows is None else rows
    pred = ctx.phys('lines', rows)[0]
    true = ctx.Y['lines'][rows]
    floor = _hbeta_graded(ctx, rows)
    out, worst = {}, 0.0
    for name in EMUL.CRITICAL_HII:
        j = _line_index(ctx, name)
        if j is None:
            out[name] = 'absent from the master list'
            continue
        g = (true[:, j] > 0) & (pred[:, j] > 0) & (true[:, j] >= floor)
        r = rmse_dex(pred[:, j], true[:, j], g)
        out[name] = {'n': int(g.sum()), 'rmse_dex': round(r, 5)}
        worst = max(worst, r) if np.isfinite(r) else worst
    #pass below CRIT_LINE_MAX_DEX (20%), warning for the lines above CRIT_LINE_WARN_DEX (5%)
    warn = [f"{name} {v['rmse_dex']:.4f} dex > 5% ({EMUL.CRIT_LINE_WARN_DEX:.4f})" for name, v in out.items()
            if isinstance(v, dict) and np.isfinite(v['rmse_dex']) and v['rmse_dex'] >= EMUL.CRIT_LINE_WARN_DEX]
    name_w = max((n for n, v in out.items() if isinstance(v, dict) and np.isfinite(v['rmse_dex'])),
                 key=lambda n: out[n]['rmse_dex'], default=None)
    return (PASS if worst < EMUL.CRIT_LINE_MAX_DEX else FAIL), {
        'threshold_dex': round(EMUL.CRIT_LINE_MAX_DEX, 5), 'warning_dex': round(EMUL.CRIT_LINE_WARN_DEX, 5),
        'worst_dex': round(worst, 5), 'lines': out, 'warnings': warn,
        'summary': (f"worst {name_w} {worst:.4f} dex (need < {EMUL.CRIT_LINE_MAX_DEX:.4f}, 20%); "
                    f"{len(warn)} of {len(out)} lines above 5%")}


@check('OIII r', 'hii', title='[O III] 4959/5007 emulated vs CLOUDY (same model)')
def oiii(ctx):
    from galapy.spectroscopy.utils.validate_grid import T as TG
    j5, j4 = _line_index(ctx, 'OIII_5007'), ctx.lines().find('O 3', 4958.9)
    if j5 is None or j4 is None or _line_index(ctx, 'H_beta') is None:
        return SKIP, {'reason': '[O III] not in the master list'}
    pred, true = ctx.phys('lines')[0], ctx.Y['lines']
    # the emulated ratio is compared with the CLOUDY ratio of the same model
    g = ((true[:, j5] >= _hbeta_graded(ctx, slice(None))) & (true[:, j4] > 0)
         & (pred[:, j4] > 0) & (pred[:, j5] > 0))
    r_emu, r_cl = pred[g, j4] / pred[g, j5], true[g, j4] / true[g, j5]
    dev = np.abs(r_emu / r_cl - 1.0)
    # the criterion is the typical model (median deviation < tolerance)
    tol = TG['oiii.max_rel_dev']
    out = dev > tol
    Xg, keys_g = ctx.X[g], np.asarray(ctx.keys)[g]
    where = {}
    for c, k in enumerate(ctx.emu.input_keys):
        edges = np.unique(np.quantile(Xg[:, c], np.linspace(0, 1, 6)))
        if len(edges) < 2:
            continue
        b = np.clip(np.searchsorted(edges, Xg[:, c], side='right') - 1, 0, len(edges) - 2)
        where[k] = {'edges': [round(float(e), 4) for e in edges],
                    'outlier_rate': [round(float(out[b == q].mean()), 4) if (b == q).any() else None
                                     for q in range(len(edges) - 1)]}
    top = sorted(((r, k, q) for k, v in where.items() for q, r in enumerate(v['outlier_rate']) if r is not None),
                 reverse=True)[:3]
    at = ', '.join(f"{k} in [{where[k]['edges'][q]:.3g}, {where[k]['edges'][q + 1]:.3g}] {r:.0%}" for r, k, q in top)
    worst10 = [{'key': str(keys_g[i]), 'rel_dev': round(float(dev[i]), 4),
                'inputs': {k: round(float(Xg[i, c]), 4) for c, k in enumerate(ctx.emu.input_keys)}}
               for i in np.argsort(dev)[::-1][:10]]
    return (PASS if np.median(dev) < tol else FAIL), {
        'n': int(g.sum()), 'worst_rel_dev_from_cloudy': round(float(dev.max()), 5),
        'p95_rel_dev_from_cloudy': round(float(np.percentile(dev, 95)), 5),
        'median_rel_dev_from_cloudy': round(float(np.median(dev)), 5), 'tolerance': TG['oiii.max_rel_dev'],
        'cloudy_ratio_median_p1_p99': [round(float(v), 5) for v in np.percentile(r_cl, [50, 1, 99])],
        # outliers and where they are
        'outliers': {'fraction': round(float(out.mean()), 4), 'n': int(out.sum()), 'by_input_quintile': where,
                     'highest_rates': [{'input': k, 'quintile': q + 1, 'rate': r} for r, k, q in top],
                     'worst_models': worst10},
        'summary': (f"emulated / CLOUDY ratio: median {np.median(dev):.2%} (need < {tol:.0%}), p95 "
                    f"{np.percentile(dev, 95):.2%}, worst {dev.max():.2%}; outliers > {tol:.0%}: {out.mean():.1%} of "
                    f"{int(g.sum())}, highest rates at {at}")}

@check('Balmer', 'hii', title='balmer decrement emulation')
def balmer(ctx):
    from galapy.spectroscopy.utils.validate_grid import T as TG
    ja, jb = _line_index(ctx, 'H_alpha'), _line_index(ctx, 'H_beta')
    if ja is None or jb is None:
        return SKIP, {'reason': 'H-alpha or H-beta not present in the master list'}
    pred, true = ctx.phys('lines')[0], ctx.Y['lines']
    w = ((np.abs(ctx.col('logU') - TG['case_b.logU_centre']) <= TG['case_b.logU_half_width'])
         & (ctx.col('z_CMB') <= TG['case_b.max_z_cmb']) & (true[:, jb] > 0))
    if not w.any():
        return SKIP, {'reason': 'no holdout point in the tested parameters range'}
    r_emu, r_true = pred[w, ja] / pred[w, jb], true[w, ja] / true[w, jb]
    dev = abs(np.median(r_emu) / TG['case_b.reference'] - 1.0)
    pct = lambda v: [round(float(x), 4) for x in np.percentile(v, (5, 50, 95))]
    return (PASS if dev < TG['case_b.max_rel_dev'] else FAIL), {
        'n': int(w.sum()), 'median_emulated': round(float(np.median(r_emu)), 4),
        'relative_deviation': round(float(dev), 4), 'p5_50_95_emulated': pct(r_emu),
        'p5_50_95_grid': pct(r_true)}

@check('Calibr.', 'hii', blocking=True, title='calibration of the sigma SVGP (blocking)')
def c_calibration(ctx):
    return calibration(ctx)

@check('Energy', 'hii', title='emulated energy balance against the one from the grid')
def energy(ctx, n_max=2048, tol=0.05, min_fraction=0.95):
    import h5py
    from galapy.spectroscopy.utils.validate_grid import T as TG
    rng = np.random.default_rng(ctx.args.seed)
    rows = np.sort(rng.choice(len(ctx.X), size=min(n_max, len(ctx.X)), replace=False))
    with h5py.File(ctx.args.corpus, 'r') as f:
        if 'incident/wave_grid' not in f:
            return SKIP, {'reason': 'corpus does not have the incident radiation (incident/)'}
        w_inc = f['incident/wave_grid'][:].astype(float)
        L_inc = np.array([f[ctx.keys[i]]['incident/sed_per_Msun'][:] for i in rows], float)
    w = np.asarray(ctx.emu.wave_grid, float)
    o = np.argsort(w)
    lw, lwi = np.log(w[o]), np.log(w_inc)
    trap = getattr(np, 'trapezoid', None) or np.trapz

    def closure(T, Ln):
        Ti = np.array([np.interp(lwi, lw, t[o]) for t in T])
        Li = np.array([np.interp(lwi, lw, l[o], left=0.0, right=0.0) for l in Ln])
        E = trap(L_inc, lwi, axis=1)
        return (trap(Ti * L_inc, lwi, axis=1) + trap(Li, lwi, axis=1)) / E
    T_emu, L_emu = ctx.phys('trans', rows)[0], ctx.phys('cont', rows)[0]
    R_emu = closure(T_emu, L_emu)
    R_true = closure(ctx.Y['trans'][rows], ctx.Y['cont'][rows])
    dev = np.abs(R_emu / R_true - 1.0)
    frac = float(np.mean(dev <= tol))
    t_tol = TG['transparency.tolerance']
    t_ok = bool(T_emu.min() >= -t_tol and T_emu.max() <= 1.0 + t_tol)
    # fraction within the tolerance (5%) decides, the one within 1% is reported
    return (PASS if frac >= min_fraction and t_ok else FAIL), {
        'n': int(rows.size), 'tolerance': tol, 'fraction_within_tolerance': round(frac, 4),
        'min_fraction': min_fraction, 'fraction_within_1pct': round(float(np.mean(dev <= 0.01)), 4),
        'rel_dev_p50_p95_p99': [round(float(x), 5) for x in np.percentile(dev, (50, 95, 99))],
        'T_min': float(T_emu.min()), 'T_max': float(T_emu.max()), 'T_tolerance': t_tol,
        'summary': (f"within {tol:.0%}: {frac:.3f} (need {min_fraction}); within 1%: {np.mean(dev <= 0.01):.3f}; "
                    f"|dev| p50/p95/p99 {np.percentile(dev, 50):.4f}/{np.percentile(dev, 95):.4f}/{np.percentile(dev, 99):.4f}")}


@check('Trans.', 'hii', title='emulated transmission against the one from the grid (reported)')
def trans(ctx, n_max=4096, tol=0.1):
    import galapy.internal.constants as CONST
    rng = np.random.default_rng(ctx.args.seed)
    rows = np.sort(rng.choice(len(ctx.X), size=min(n_max, len(ctx.X)), replace=False))
    w = np.asarray(ctx.emu.wave_grid, float)
    T, Tt = ctx.phys('trans', rows)[0], ctx.Y['trans'][rows]
    a = np.abs(T - Tt)
    h1, opt = (w >= 504.26) & (w < CONST.LyLimit), (w >= CONST.LyLimit) & (w < 1e4)
    d_lyc = np.abs(T[:, h1].mean(1) - Tt[:, h1].mean(1))
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, (50, 90, 99))] if len(v) else None
    fesc, (b0, b1) = ctx.col(EMUL.REGIME_INPUT)[rows], EMUL.REGIME_BLEND
    bins = {f'f_esc < {b0:g}': fesc < b0, f'{b0:g} - {b1:g}': (fesc >= b0) & (fesc <= b1), f'f_esc > {b1:g}': fesc > b1}
    stats = lambda m: {'n': int(m.sum()), f'fraction_cells_dT>{tol:g}': round(float(np.mean(a[m] > tol)), 5),
                        'mean|dT|_912A-1um_p50_p90_p99': q(a[m][:, opt].mean(1)),
                        '|d<T>|_504-912A_p50_p90_p99': q(d_lyc[m]), 'max|dT|_p50_p90_p99': q(a[m].max(1))}
    det = {'n': int(rows.size), 'tolerance': tol, **stats(np.ones(rows.size, bool)),
            'by_f_esc': {k: stats(m) for k, m in bins.items() if m.any()}}
    return INFO, {**det, 'summary': (
            f"cells |dT| > {tol:g}: {det[f'fraction_cells_dT>{tol:g}']:.3%}; |d<T>| 504-912 A p50/p90/p99 "
            + '/'.join(f'{x:.3f}' for x in det['|d<T>|_504-912A_p50_p90_p99']) + "; max |dT| p50/p90/p99 "
            + '/'.join(f'{x:.3f}' for x in det['max|dT|_p50_p90_p99']))}

@check('Dust', 'hii', title='dust mass: RMSE(log10) < 10% and scaling as CLOUDY')
def dust(ctx):
    from galapy.spectroscopy.utils.validate_grid import T as TG, _chemistry
    pred, true = ctx.phys('dust')[0][:, 0], ctx.Y['dust'][:, 0]
    g = (pred > 0) & (true > 0)
    r = rmse_dex(pred, true, g)
    try:
        chem = _chemistry()
    except Exception as exc:  # noqa: BLE001 - come validate_grid: non disponibile -> SKIP
        return SKIP, {'reason': f'abbundances module not avaiable: {exc}', 'rmse_dex': r}
    q_h = ctx.emu.Qh_unit_lookup(ctx.X)
    dust = ctx.col('xi_d') * np.array([chem.metal_mass_per_H(v) for v in ctx.col('log_zeta_O')])
    # emulator is compared with the CLOUDY fraction on the SAME models
    max_scaling_drop = 0.02
    scale_ref = np.log10((1.0 - ctx.col('f_esc_meas')) * dust * q_h) - ctx.col('lognH_HII')
    def scaling_fraction(m):
        with np.errstate(divide='ignore', invalid='ignore'):
            res = np.log10(m) - scale_ref
        ok = np.isfinite(res)
        return float(np.mean(np.abs(res[ok] - np.median(res[ok])) <= TG['dust.max_abs_residual'])), ok
    frac, ok = scaling_fraction(pred)
    frac_cl, _ = scaling_fraction(true)
    return (PASS if r < EMUL.FRAC_10PCT_DEX and frac >= frac_cl - max_scaling_drop else FAIL), {
        'rmse_dex': round(r, 5), 'threshold_dex': round(EMUL.FRAC_10PCT_DEX, 5),
        'scaling_fraction_within_0.2dex': round(frac, 4), 'scaling_fraction_cloudy': round(frac_cl, 4),
        'max_scaling_drop': max_scaling_drop, 'n': int(ok.sum()),
        'summary': (f"rmse {r:.4f} dex (need < {EMUL.FRAC_10PCT_DEX:.4f}); scaling within 0.2 dex: emulator "
                    f"{frac:.3f}, CLOUDY {frac_cl:.3f} (need >= CLOUDY - {max_scaling_drop})")}

@check('OOD', 'hii', title='inputs outside the training domain rejected (sigma growth reported)')
def ood(ctx, step=0.25):
    emu = ctx.emu
    dom = getattr(emu, 'domain', None)
    if not dom:
        return FAIL, {'reason': 'artifact without the training domain (extras["domain"]): inputs are not checked'}
    lo, hi = np.asarray(dom['lo'], float), np.asarray(dom['hi'], float)
    rng = np.random.default_rng(ctx.args.seed)
    base = _in_domain(emu, ctx.X[rng.choice(len(ctx.X), size=min(20, len(ctx.X)), replace=False)])
    try:
        emu.predict_batch(base, with_sigma=False)
        accepted = True
    except ValueError:
        accepted = False
    rejected = {}
    for c, k in enumerate(dom['keys']):
        for side, v in (('below', lo[c] - step * (hi[c] - lo[c])), ('above', hi[c] + step * (hi[c] - lo[c]))):
            x = base[:1].copy()
            x[0, c] = v
            try:
                emu.predict_batch(x, with_sigma=False)
                rejected[f'{k} {side}'] = False
            except ValueError as exc:
                rejected[f'{k} {side}'] = 'outside the training domain' in str(exc)
    g_status, g_detail = ood_growth(ctx)
    bad = [k for k, v in rejected.items() if not v]
    weak = [f for f, v in g_detail['families'].items() if not v['monotone'] or v['fraction_above_at_farthest'] < 0.95]
    return (PASS if accepted and not bad else FAIL), {
        'in_domain_accepted': accepted, 'rejected': rejected, 'not_rejected': bad,
        'domain': {k: [float(a), float(b)] for k, a, b in zip(dom['keys'], lo, hi)},
        'sigma_growth_reported': {'status': g_status, **g_detail},
        'summary': (f"{len(rejected) - len(bad)}/{len(rejected)} out-of-domain probes rejected, in-domain accepted: "
                    f"{accepted}; sigma growth (reported): {g_status}"
                    + (f", weak in {', '.join(weak)}" if weak else ''))}

@check('Th.put', 'hii', title='throughput on CPU: galaxies/s with sigma, means only and networks only (reported)')
def c_throughput(ctx):
    a = ctx.args
    args = (ctx, getattr(a, 'tp_threads', None), getattr(a, 'tp_batches', None), getattr(a, 'tp_min_time', 0.5))
    res, res_m = throughput(*args, with_sigma=True), throughput(*args, with_sigma=False)
    # with networks: also the mean of the networks alone (predict_batch gp=False)
    modes = [('with_sigma', res), ('means_only', res_m)]
    if getattr(ctx.emu, 'neural', None):
        modes.append(('networks_only', throughput(*args, with_sigma=False, gp=False)))

    md, txt = throughput_tables(res, res_m)
    print('\n'.join(f"[emul-val]   {line}" for line in txt), flush=True)
    t = res['reference_threads']
    one = {k: r['grid'][t][8]['galaxies_per_s'] if 8 in r['grid'][t] else float('nan') for k, r in modes}
    many = {k: r['best'] for k, r in modes}
    if 'networks_only' in one:
        print(f"[emul-val]   networks only: {one['networks_only']:.0f} galaxies/s at 1 galaxy per call ({t} thr), "
            f"best {many['networks_only']['galaxies_per_s']:.0f} (batch {many['networks_only']['batch']})", flush=True)

    grid = lambda r: {f"{t_} threads": {f"B={b}": {k: round(v, 2) for k, v in row_b.items()} for b, row_b in row.items()}
                      for t_, row in r['grid'].items()}
    return INFO, {
        'reference_threads': t,
        'cpus_available': res['cpus_available'],
        'galaxies_per_s_one_galaxy_per_call': {k: round(v, 1) for k, v in one.items()},
        'best': {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in many.items()},
        'grid': grid(res),
        'grid_means_only': grid(res_m),
        'markdown': md,
        **({'grid_networks_only': grid(dict(modes)['networks_only'])} if 'networks_only' in one else {}),
        'summary': (f"1 galaxy per call ({t} thr): {one['with_sigma']:.0f} galaxies/s with sigma, "
                    f"{one['means_only']:.0f} means only; best {many['with_sigma']['galaxies_per_s']:.0f} with sigma "
                    f"(batch {many['with_sigma']['batch']}), {many['means_only']['galaxies_per_s']:.0f} means only "
                    f"(batch {many['means_only']['batch']})"
                    + (f"; networks only {one['networks_only']:.0f} (1 galaxy per call), "
                    f"{many['networks_only']['galaxies_per_s']:.0f} best" if 'networks_only' in one else ''))}


@check('NN only', 'hii', title='mean of the networks alone (predict_batch gp=False) against networks + GP (reported)')
def nn_only(ctx, n_max=4096):
    import warnings
    import galapy.internal.constants as CONST
    if not getattr(ctx.emu, 'neural', None):
        return SKIP, {'reason': 'artifact without networks (--no-neural): no networks-only mode'}

    rng = np.random.default_rng(ctx.args.seed)
    rows = np.sort(rng.choice(len(ctx.X), size=min(n_max, len(ctx.X)), replace=False))
    th = _in_domain(ctx.emu, ctx.X[rows])
    Y = {k: ctx.Y[k][rows] for k in ('lines', 'cont', 'trans', 'dust')}
    hb = _hbeta_graded(ctx, rows) if _line_index(ctx, 'H_beta') is not None else 0.0
    w = np.asarray(ctx.emu.wave_grid, float)
    bands = {'<912A': w < CONST.LyLimit, '912A-1um': (w >= CONST.LyLimit) & (w < 1e4),
            '1-1000um': (w >= 1e4) & (w <= 1e7)}
    h1 = (w >= 504.26) & (w < CONST.LyLimit)
    q = lambda v: [round(float(x), 4) for x in np.nanpercentile(v, (50, 90))]

    def scores(out):
        L, C, T, yl = out['lines_emergent'][0], out['continuum_nebular'][0], out['transmission'][0], Y['lines']
        per_line = [rmse_dex(L[:, j], yl[:, j], (yl[:, j] > 0) & (L[:, j] > 0) & (yl[:, j] >= hb)) for j in range(L.shape[1])]
        crit = [per_line[j] for j in (_line_index(ctx, n) for n in EMUL.CRITICAL_HII) if j is not None]
        ok = (Y['cont'] > 1e-6 * Y['cont'].max(1, keepdims=True)) & (C > 0)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)            # models without graded cells in a band
            r = np.where(ok, np.abs(np.log10(np.where(ok, C, 1) / np.where(ok, Y['cont'], 1))), np.nan)
            d = np.log10(out['dust_mass_cloud'][0] / Y['dust'].ravel())
            cont = {f'cont_med|dlog|_{b}_p50_p90': q(np.nanmedian(r[:, m], 1)) for b, m in bands.items()}
        d_lyc = np.abs(T[:, h1].mean(1) - Y['trans'][:, h1].mean(1))
        return {'lines_rmse_dex_median': round(float(np.nanmedian(per_line)), 4),
                'critical_rmse_dex_worst': round(float(np.nanmax(crit)), 4), **cont,
                'trans_cells_dT>0.1': round(float(np.mean(np.abs(T - Y['trans']) > 0.1)), 5),
                'trans_|d<T>|_504-912A_p90': round(float(np.percentile(d_lyc, 90)), 4),
                'dust_rmse_dex': round(float(np.sqrt(np.nanmean(d[np.isfinite(d)] ** 2))), 4)}

    full, nn = (scores(ctx.emu.predict_batch(th, with_sigma=False, gp=g)) for g in (True, False))
    pair = lambda k, f='.4f': f"{full[k]:{f}}/{nn[k]:{f}}"
    return INFO, {'n': int(rows.size), 'networks_and_gp': full, 'networks_only': nn, 'summary': (
            f"networks + GP / networks only: lines median {pair('lines_rmse_dex_median')} dex, worst critical "
            f"{pair('critical_rmse_dex_worst')}; trans cells |dT| > 0.1 {pair('trans_cells_dT>0.1', '.3%')}; "
            f"dust {pair('dust_rmse_dex')}")}

@check('Size', 'hii', title='footprint of files and RAM at runtime')
def c_footprint(ctx):
    return footprint(ctx)

def _scan(ctx, axis, n_points=200, n_steps=5):
    """
    Scan the emulator along a specified input parameter axis. For each axis, the function evaluates
    200 points sampled from the holdout data. It calculates 4 diagnostic line ratios (in log10) along
    scan lines, including their respective uncertainties.

    Parameters:
    ctx: Context object
        The context containing all required data, including emulator, input keys, metadata, and lines data.
    axis: str
        The input parameter axis along which to perform the scan. Must match one of the emulator input keys.
    n_points: int, optional
        Number of holdout points to sample. Default is 200.
    n_steps: int, optional
        Number of sampling steps along the axis. Default is 5.

    Returns:
    dict
        A dictionary where each key represents a diagnostic ratio ('SII/Ha', 'SIII/Ha', 'OI/Ha', 'O32').
        Each value is a tuple of two numpy arrays:
        - The first array contains the calculated diagnostic ratio values reshaped for the specified
          number of points and steps.
        - The second array contains the corresponding uncertainties (standard deviances in log10 space),
          reshaped similarly.
        - The third array is True where a line of the ratio is at the training floor of the ratios
          (HIIEmulator lines_below_floor: emulated value not reliable), reshaped similarly.

    """
    rng = np.random.default_rng(ctx.args.seed)
    i = ctx.emu.input_keys.index(axis)
    lo = np.asarray(ctx.meta.get('x_min') or ctx.X.min(0), float)[i]
    hi = np.asarray(ctx.meta.get('x_max') or ctx.X.max(0), float)[i]
    base = ctx.X[rng.choice(len(ctx.X), size=min(n_points, len(ctx.X)), replace=False)]
    X = np.repeat(base, n_steps, axis=0)
    X[:, i] = np.tile(np.linspace(lo, hi, n_steps), len(base))
    mu, var = predict_gp(ctx.emu, X, chunk=4096)
    mean, sig = physical(ctx.emu, 'lines', mu['lines'], var['lines'], X)

    from galapy.spectroscopy.hii_emulator import lines_below_floor
    flag = lines_below_floor(ctx.emu.prep['lines'], mean)

    cat = ctx.lines()
    idx = {k: cat.find(*v) for k, v in EMUL.SCAN_HII.items()}
    s = lambda *names: sum(mean[:, idx[n]] for n in names)
    sl = lambda *names: np.sqrt(sum((sig[:, idx[n]] / mean[:, idx[n]]) ** 2 for n in names)) / np.log(10)
    ratios = {'SII/Ha': (np.log10(s('SII_6716', 'SII_6731') / s('H_alpha')),
                         sl('SII_6716', 'SII_6731', 'H_alpha')),
              'SIII/Ha': (np.log10(s('SIII_9069', 'SIII_9531') / s('H_alpha')),
                          sl('SIII_9069', 'SIII_9531', 'H_alpha')),
              'OI/Ha': (np.log10(s('OI_6300') / s('H_alpha')), sl('OI_6300', 'H_alpha')),
              'O32': (np.log10(s('OIII_5007') / s('OII_3726', 'OII_3729')),
                      sl('OIII_5007', 'OII_3726', 'OII_3729'))}

    lines_of = {'SII/Ha': ('SII_6716', 'SII_6731', 'H_alpha'), 'SIII/Ha': ('SIII_9069', 'SIII_9531', 'H_alpha'),
                'OI/Ha': ('OI_6300', 'H_alpha'), 'O32': ('OIII_5007', 'OII_3726', 'OII_3729')}
    fl = {k: np.any([flag[:, idx[n]] for n in names], axis=0) for k, names in lines_of.items()}
    return {k: (v.reshape(len(base), n_steps), e.reshape(len(base), n_steps), fl[k].reshape(len(base), n_steps))
            for k, (v, e) in ratios.items()}


def _monotone_fraction(ratio, err, sign, flagged=None):
    """
    Computes the fraction of monotonic scans in the expected direction within
    the GP error margins. A single step in the wrong direction is allowed if it
    stays below the combined sigma of the two adjacent points.

    Args:
        ratio: Array-like input of shape (n, m), where each row represents a
            sequence of values. The monotonic behavior is assessed for the
            columns of the input.
        err: Array-like input of the same shape as `ratio`. Represents the
            associated errors for each element, used to calculate the
            tolerance for monotonicity.
        sign: Integer indicating the expected direction of monotonicity. A
            positive `sign` checks for monotonic increase, while a
            negative `sign` checks for monotonic decrease.
        flagged: optional boolean array like `ratio`, True where a line of the ratio is at the
            training floor; a step that touches a flagged point is not graded (counts as monotone).

    Returns:
        float: The fraction of sequences (rows in the input) that satisfy the
            monotonicity condition within the calculated tolerance.
    """
    step = np.diff(ratio, axis=1) * sign
    tol = np.sqrt(err[:, 1:] ** 2 + err[:, :-1] ** 2)
    # steps touching a point at the ratio floor are not graded
    ok = step >= -tol
    if flagged is not None:
        ok |= flagged[:, 1:] | flagged[:, :-1]
    return float(np.mean(np.all(ok, axis=1)))

# diagnostic ratios of the trends and of the sensitivities: numerator lines, denominator lines
TREND_RATIOS = {'SII/Ha': (('SII_6716', 'SII_6731'), ('H_alpha',)), 'SIII/Ha': (('SIII_9069', 'SIII_9531'), ('H_alpha',)),
                'OI/Ha': (('OI_6300',), ('H_alpha',)), 'O32': (('OIII_5007',), ('OII_3726', 'OII_3729')),
                'NII/Ha': (('NII_6584',), ('H_alpha',))}

def _log_ratios(ctx, L):
    """
    Computes the log10 of the diagnostic line ratios in TREND_RATIOS from a set of line fluxes.

    The lines of each ratio are searched in the master list of the emulator, with the species and
    wavelengths given in EMUL.CRITICAL_HII and EMUL.SCAN_HII. The fluxes of the lines in the numerator
    and in the denominator are summed before the ratio. Ratios with at least one line missing from the
    master list are left out.

    Parameters:
    ctx: Context object
        The context containing the emulator, used to build the catalogue of the emulated lines.
    L: numpy.ndarray
        Line fluxes in physical units (not log), shape (n_models, n_lines), with the columns in the order
        of the master list. They can be either emulated or from CLOUDY.

    Returns:
    tuple
        A tuple containing the following:
        - A dictionary {ratio: array of shape (n_models,)} with the log10 of each available ratio. Values
          are not finite (inf or nan, without warnings) where one of the summed fluxes is zero.
        - A dictionary {line name: column index in L} for all the lines in TREND_RATIOS. The index is None
          if the line is not in the master list.
    """
    cat, table = ctx.lines(), {**EMUL.CRITICAL_HII, **EMUL.SCAN_HII}
    idx = {n: cat.find(*table[n]) for r in TREND_RATIOS.values() for n in r[0] + r[1]}
    with np.errstate(divide='ignore', invalid='ignore'):
        return ({r: np.log10(sum(L[:, idx[n]] for n in a) / sum(L[:, idx[n]] for n in b))
                for r, (a, b) in TREND_RATIOS.items() if all(idx[n] is not None for n in a + b)}, idx)


def _trends(ctx, lo, hi):
    """
    Computes the global linear trends of the diagnostic line ratios in TREND_RATIOS with the physical inputs,
    from CLOUDY and from the emulator on the same holdout models.

    For each ratio, log10(ratio) is fitted with a single least-squares linear model (intercept + all the inputs
    together), with the inputs scaled to [0, 1] between lo and hi. Each slope is then the change of the ratio in
    dex over the whole range of that input, with the other inputs fixed. Models are left out of the fit of a
    ratio, for both CLOUDY and the emulator, if the ratio is not finite or if one of its lines is at the training
    floor (lines_below_floor) in either of the two.

    Parameters:
    ctx: Context object
        The context containing the emulator, the holdout inputs, the CLOUDY line fluxes and the predictions.
    lo: numpy.ndarray
        Lower limits of the inputs, in the order of the columns of ctx.X. Only the physical inputs
        (emu.input_keys) are used, the SED descriptors in the last columns, if any, are ignored.
    hi: numpy.ndarray
        Upper limits of the inputs, same order as lo. An input with hi <= lo is shifted but not scaled.

    Returns:
    tuple
        A tuple containing the following:
        - A dictionary {ratio: {input: [b_cloudy, b_emulator]}} with the slopes in dex, rounded to 4 decimals.
          Ratios without more valid models than fit coefficients (number of inputs + 1) are left out.
        - A dictionary {ratio: number of models used in the fit}, which includes also the ratios left out of the
          first dictionary for too few models.
    """
    from galapy.spectroscopy.hii_emulator import lines_below_floor
    pred = ctx.phys('lines')[0]
    (E, idx), (T, _) = _log_ratios(ctx, pred), _log_ratios(ctx, ctx.Y['lines'])
    fl = lines_below_floor(ctx.emu.prep['lines'], pred) | lines_below_floor(ctx.emu.prep['lines'], ctx.Y['lines'])
    n = len(ctx.emu.input_keys)
    A = np.column_stack([np.ones(len(ctx.X)), (ctx.X[:, :n] - lo[:n]) / np.where(hi[:n] > lo[:n], hi[:n] - lo[:n], 1.0)])
    out, used = {}, {}
    for r in E:
        ok = (np.isfinite(E[r]) & np.isfinite(T[r])
                & ~np.any([fl[:, idx[m]] for m in TREND_RATIOS[r][0] + TREND_RATIOS[r][1]], axis=0))
        used[r] = int(ok.sum())
        if ok.sum() <= A.shape[1]:
            continue
        bT, bE = (np.linalg.lstsq(A[ok], v[r][ok], rcond=None)[0][1:] for v in (T, E))
        out[r] = {k: [round(float(bT[m]), 4), round(float(bE[m]), 4)] for m, k in enumerate(ctx.emu.input_keys)}

    return out, used

def _trends_off(trends, tol):
    """
    Selects the trends from _trends for which the emulator does not reproduce the CLOUDY slope within the tolerance.

    A (ratio, input) pair is selected if |b_emulator - b_cloudy| > tol[0] + tol[1] * |b_cloudy|.

    Parameters:
    trends: dict
        Slopes in dex over the range of each input, {ratio: {input: [b_cloudy, b_emulator]}}, as in the first
        output of _trends.
    tol: tuple of float
        Tolerance (absolute, relative): the absolute term is in dex, the relative one is a fraction of |b_cloudy|.

    Returns:
    dict
        A dictionary {'ratio input': [b_cloudy, b_emulator]} with only the pairs out of tolerance. It is empty if
        all the trends are reproduced.
    """
    return {f'{r} {k}': v for r, d in trends.items() for k, v in d.items() if
            abs(v[1] - v[0]) > tol[0] + tol[1] * abs(v[0])}

def _sensitivity(ctx, lo, hi, n_points=300, frac=0.02):

    """
    Computes the local sensitivity of the emulated diagnostic line ratios in TREND_RATIOS to each physical input.

    For each input, the ratios are emulated (mean prediction: networks + GP) on a random subset of the holdout models,
    with that input shifted by +/- frac of its range and the others fixed. The shifted values are clipped to [lo, hi],
    so the difference is one-sided for models at the edge of the range. The sensitivity is the median over the models
    of |d log10(ratio) / dx|, multiplied by the range of x. Differently from the slopes of _trends, it has no sign and
    it is not compared with CLOUDY.

    Parameters:
    ctx: Context object
        The context containing the emulator, the holdout inputs and the random seed (ctx.args.seed).
    lo: numpy.ndarray
        Lower limits of the inputs, in the order of the columns of ctx.X. Only the physical inputs
        (emu.input_keys) are shifted, the SED descriptors in the last columns, if any, are kept fixed.
    hi: numpy.ndarray
        Upper limits of the inputs, same order as lo. The sensitivity to an input with hi <= lo is nan.
    n_points: int, optional
        Maximum number of holdout models used, drawn without replacement. Default is 300.
    frac: float, optional
        Step on each side of the central difference, as a fraction of the range of the input. Default is 0.02.

    Returns:
    dict
        A dictionary {input: {ratio: sensitivity}} in dex over the whole range of the input, rounded to 4 decimals.
        Inputs for which the prediction raises a ValueError are left out: these are the ones accepted only on a
        table of nodes (tau_SSP).
    """
    rng = np.random.default_rng(ctx.args.seed)
    base = ctx.X[rng.choice(len(ctx.X), size=min(n_points, len(ctx.X)), replace=False)]

    def emulate(X):
        mu, var = predict_gp(ctx.emu, X, chunk=4096)
        return _log_ratios(ctx, physical(ctx.emu, 'lines', mu['lines'], var['lines'], X)[0])[0]

    out = {}
    for m, k in enumerate(ctx.emu.input_keys):
        Xp, Xm = base.copy(), base.copy()
        Xp[:, m] = np.minimum(base[:, m] + frac * (hi[m] - lo[m]), hi[m])
        Xm[:, m] = np.maximum(base[:, m] - frac * (hi[m] - lo[m]), lo[m])
        try:
            P, M = emulate(Xp), emulate(Xm)
        except ValueError:  # input on a table of nodes (Q_H of the SSP)
            continue
        dx = np.where(Xp[:, m] > Xm[:, m], Xp[:, m] - Xm[:, m], np.nan)
        out[k] = {r: round(float(np.nanmedian(np.abs(P[r] - M[r]) / dx) * (hi[m] - lo[m])), 4) for r in P}
    return out

@ check('ARD', 'hii', title='physical responses: trends against CLOUDY (networks) or ARD lengthscales '
                            '(SVGP alone), monotonic scans')
def ard(ctx, min_fraction=0.9, max_ls_ratio=10.0, trend_tol=(0.05, 0.10)):
    missing = [k for k, v in EMUL.SCAN_HII.items() if ctx.lines().find(*v) is None]
    if missing:
        return SKIP, {'reason': f'lines to scan are not in master list: {missing}'}
    keys = ctx.emu.input_keys
    lo = np.asarray(ctx.meta.get('x_min') or ctx.X.min(0), float)
    hi = np.asarray(ctx.meta.get('x_max') or ctx.X.max(0), float)
    # only the physical inputs (the SED descriptors, if any, are the last columns)
    n = len(keys)
    ls = (ctx.emu.cache['lines']['lengthscale'][:, 0, :n].numpy() * ctx.emu.x_std.numpy()[:n]
          / np.where(hi[:n] > lo[:n], hi[:n] - lo[:n], 1.0))
    cat = ctx.lines()
    active = [keys.index(k) for k in ('logU', 'lognH_HII', 'log_zeta_O')]
    f_star = keys.index('F_star')
    sulfur = [cat.find(*EMUL.SCAN_HII[k]) for k in ('SII_6716', 'SII_6731', 'SIII_9069', 'SIII_9531')]
    ratio_ls = [float(ls[j, f_star] / np.median(ls[j, active])) for j in sulfur if j is not None]
    a_ok = bool(ratio_ls) and all(np.isfinite(r) and r <= max_ls_ratio for r in ratio_ls)
    # trends against CLOUDY: the criterion with the networks, reported with the SVGP alone
    neural = bool(getattr(ctx.emu, 'neural', None))
    trends, n_used = _trends(ctx, lo, hi)
    off = _trends_off(trends, trend_tol)
    if neural:
        a_ok = bool(trends) and not off
    expect = {'F_star': {'SII/Ha': -1, 'SIII/Ha': -1},
              'f_esc_meas': {'O32': +1, 'SII/Ha': -1, 'OI/Ha': -1}}
    scans, ok = {}, a_ok
    # the steps touching a line at the training floor of the ratios are not graded;
    flagged = {}
    for axis, want in expect.items():
        sc = _scan(ctx, axis)
        scans[axis] = {k: round(_monotone_fraction(sc[k][0], sc[k][1], s, sc[k][2]), 3) for k, s in want.items()}
        flagged[axis] = {k: round(float(sc[k][2].mean()), 3) for k in want}
        ok &= all(v >= min_fraction for v in scans[axis].values())
    xi = _scan(ctx, 'xi_d')          # nessun verso atteso dichiarato: si riporta
    scans['xi_d (reported)'] = {k: round(float(np.median(v[:, -1] - v[:, 0])), 4)
                                 for k, (v, *_rest) in xi.items()}       # was: for k, (v, _e) in xi.items()
    low = {f'{a}: {k}': v for a, d in scans.items() if 'reported' not in a for k, v in d.items() if v < min_fraction}
    worst = max((abs(v[1] - v[0]) for d in trends.values() for v in d.values()), default=float('nan'))
    return (PASS if ok else FAIL), {'criterion': 'trends against CLOUDY' if neural else 'ARD lengthscales',
                                    'lengthscale_ratio_Fstar_over_active_sulfur': ratio_ls,
                                    'lengthscale_note': ('GP of the residual of the networks: not a relevance, '
                                            'not graded') if neural else 'graded',
                                    'max_ratio': max_ls_ratio,
                                    'trend_cloudy_vs_emulator': trends,
                                    'trend_models_used': n_used,
                                    'trend_tolerance_dex_rel': list(trend_tol),
                                    'trend_outside_tolerance': off,
                                    'sensitivity_dex_over_range': _sensitivity(ctx,lo,hi),
                                    'monotone_fraction': scans,
                                    'min_fraction': min_fraction, 'flagged_point_fraction': flagged,
                                    'summary': (f"monotone fractions (steps at the ratio floor not graded): "
                                                + ', '.join(f"{a} {k} {v}" for a, d in scans.items()
                                                            if 'reported' not in a for k, v in d.items())
                                                + (f"; below {min_fraction}: {low}" if low else '')
                                                + (f"; trends vs CLOUDY worst |db| {worst:.3f} dex, "
                                                    f"{len(off)} outside tolerance" + (
                                                    f": {sorted(off)}" if off else ''))
                                                + f"; lengthscale ratio max {max(ratio_ls, default=float('nan')):.2f} "
                                                + (f"(not graded with the networks)" if neural else f"(<= {max_ls_ratio})"))}

@check('Bins', 'hii', title='check per tau_ssp bins')
def bins(ctx):
    return per_node_bin(ctx, critical_lines)


@check('Midnodes', 'hii', title='interpolation on Z_star between nodes (CLOUDY runs)')
def midnode(ctx):
    if not ctx.args.midnode_corpus:
        return SKIP, {'reason': 'need --midnode-corpus (50 CLOUDY runs between nodes)'}
    from scipy.stats import kstest
    T = ctx.sector['train_mod']
    Xm, Ym, _ = T.load_corpus(ctx.args.midnode_corpus)
    mu, var = predict_gp(ctx.emu, Xm)
    f = ctx.sector['lines']
    z = encode_targets(ctx.emu.prep[f], Ym[f], log_scale_of(ctx.emu, f, Xm))
    r = ((z - mu[f]) / np.sqrt(np.maximum(var[f], 1e-30))).ravel()
    p = float(kstest(r[np.isfinite(r)], 'norm').pvalue)
    pred = physical(ctx.emu, f, mu[f], var[f], Xm)[0]
    good = (Ym[f] > 0) & (pred > 0)
    r_mid = rmse_dex(pred, Ym[f], good)
    hold = ctx.phys(f)[0]
    r_hold = rmse_dex(hold, ctx.Y[f], (ctx.Y[f] > 0) & (hold > 0))
    ok = p > 0.05 and r_mid <= 1.5 * r_hold
    return (PASS if ok else FAIL), {'n': int(len(Xm)), 'ks_p': p, 'rmse_dex_midnode': r_mid,
                                    'rmse_dex_holdout': r_hold, 'max_ratio': 1.5}


@check('GPU', 'hii', title='same predictions on GPU and CPU')
def gpu(ctx):
    return gpu_matches_cpu(ctx)


#========================================= EXECUTION AND REPORT GENERATION

def run_checks(ctx, only=None):
    """
    Executes a series of gate checks based on the given context and generates a report.

    The function iterates through the predefined checks in the `CHECKS` dictionary, applying
    each check that meets the specified conditions. It measures the execution time of each
    check and collects the results into a report. If an exception occurs during the execution
    of a check, the error information is recorded in the report.

    Parameters:
    ctx (Context): The current context containing the necessary data for the checks, including
        the sector information.
    only (Optional[Iterable[str]]): A set or list of gate IDs to restrict the execution to.
        If not provided, all gates applicable to the given sector are executed.

    Returns:
    dict: A report containing the results of the executed checks. Each entry in the dictionary
        corresponds to a gate ID and includes:
        - status: The result of the check, indicating success or failure.
        - blocking: A boolean indicating whether the gate is blocking.
        - title: A descriptive title of the gate check.
        - seconds: Execution time of the gate check in seconds.
        - detail: Additional information or error details, if applicable.
    """
    report = {}
    for gid, (fn, sector, blocking, title) in CHECKS.items():
        if sector != ctx.args.sector or (only and gid not in only):
            continue
        t0 = time.perf_counter()
        try:
            status, detail = fn(ctx)
        except Exception as exc:
            status, detail = ERROR, {'reason': f"{type(exc).__name__}: {exc}",
                                     'traceback': traceback.format_exc(limit=3)}
        report[gid] = {'status': status, 'blocking': blocking, 'title': title,
                       'seconds': round(time.perf_counter() - t0, 2), 'detail': detail}
        print(f"[emul-val] {gid:8s} {status:5s} {title}", flush=True)
        for w in (detail.get('warnings') or []) if isinstance(detail, dict) else []:
            print(f"[emul-val]   WARNING {gid}: {w}", flush=True)
    return report


def render_markdown(rep):
    """
    Converts a validation report into a formatted Markdown string.

    The function takes a dictionary containing details of an emulator validation
    report and processes its information into a human-readable Markdown format.
    The resulting Markdown includes a title, various details about the validation,
    and tabular data summarizing the results. The gates information is also
    embedded as a formatted JSON block for reference.

    Parameters:
        rep (dict): A dictionary containing the emulator validation report details.
            The dictionary should include information about the emulator, sector,
            holdout data, and gates.

    Returns:
        str: A string formatted as Markdown, including a tabular representation
            of the report and the JSON-encoded gate details.
    """
    rows = [f"# Emulator Validation {rep['sector'].upper()}", '',
            f"Artefatto `{rep['emulator']}`; holdout {rep['holdout'].get('n_evaluated')} punti "
            f"di {rep['holdout'].get('n_test')} ({rep['holdout'].get('n_clouds')} nubi).", '',
            '| Check | State | Blocking | Description | Summary |', '|---|---|---|---|---|']
    for gid, g in rep['gates'].items():
        d = g['detail']
        summ = d.get('summary') or d.get('reason') or ''
        if d.get('warnings'):
            summ += ' **WARNING:** ' + '; '.join(d['warnings'])
        rows.append(f"| {gid} | {g['status']} | {'si' if g['blocking'] else ''} | {g['title']} | {summ} |")
    # checks with their own tables (e.g. the throughput grid) get a section before the raw JSON
    for gid, g in rep['gates'].items():
        if isinstance(g['detail'], dict) and g['detail'].get('markdown'):
            rows += ['', f"## {gid}: {g['title']}", '', g['detail']['markdown']]
    gates = {gid: {**g, 'detail': {k: v for k, v in g['detail'].items() if k != 'markdown'}}
             if isinstance(g['detail'], dict) else g for gid, g in rep['gates'].items()}
    rows += ['', '```json', json.dumps(gates, indent=1, default=str), '```']
    return '\n'.join(rows) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sector', required=True, choices=('hii', 'pdr'))
    ap.add_argument('--emulator', help='emulators (default data/emulators/<s>)')
    ap.add_argument('--meta', help='training metadata (default <stem>_meta.json)')
    ap.add_argument('--corpus', help='corpus h5 (default data/products/<s>_grid.h5)')
    ap.add_argument('--holdout', help='holdout metadata (default <stem>_holdout.json)')
    ap.add_argument('--report', help='report JSON (default data/validation/report_emulator_<s>.json)')
    ap.add_argument('--markdown', help='report Markdown (default: data/validation/report_emulator_<s>.md)')
    ap.add_argument('--max-points', type=int, default=8192,
                    help='holdout points evaluated (0 = all; 8192 = cut of set checks)')
    ap.add_argument('--n-ks', type=int, default=1000, help='residuals per output in KS test')
    ap.add_argument('--noise-diagnostic', action='store_true',
                    help='report the coverege with the likelihood noise included')
    ap.add_argument('--midnode-corpus', help='activate CLOUDY check with models between nodes Z_star')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--strict', action='store_true', help='gate blocking if SKIP gives failure')
    ap.add_argument('--tp-threads', type=int, nargs='+', default=None,
                    help='torch thread counts of the throughput grid (default 1 2 4 8 and all available CPUs)')
    ap.add_argument('--tp-batches', type=int, nargs='+', default=None,
                    help='rows per call of the throughput grid (default 8 16 32 64 128)')
    ap.add_argument('--tp-min-time', type=float, default=0.5,
                    help='seconds of measurement per configuration of the throughput grid')
    ap.add_argument('--checks', '--gates', dest='checks', default=None,
                    help='run only these checks, comma-separated ids (default: all checks of the sector)')
    a = ap.parse_args(argv)
    s = a.sector
    a.emulator = a.emulator or f"data/emulators/{s}"
    a.meta = a.meta or f"{a.emulator}_meta.json"
    a.corpus = a.corpus or f"data/products/{s}_grid.h5"
    a.holdout = a.holdout or f"{a.emulator}_holdout.json"
    a.report = a.report or f"data/validation/report_emulator_{s}.json"
    a.markdown = a.markdown or str(pathlib.Path(a.report).with_suffix('.md'))

    ctx = Context(a)
    checks = run_checks(ctx, set(a.checks.split(',')) if a.checks else None)
    rep = {'sector': s, 'emulator': a.emulator, 'corpus': a.corpus, 'holdout': ctx.holdout,
           'gates': checks, 'summary': {st: sum(c['status'] == st for c in checks.values())
                                       for st in (PASS, FAIL, SKIP, ERROR, INFO)}}
    pathlib.Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.report).write_text(json.dumps(rep, indent=1, default=str))
    pathlib.Path(a.markdown).write_text(render_markdown(rep))
    bad = [g for g, v in checks.items() if v['blocking']
           and (v['status'] in (FAIL, ERROR) or (a.strict and v['status'] == SKIP))]
    print(f"[emul-val] {rep['summary']} -> {a.report}")
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())