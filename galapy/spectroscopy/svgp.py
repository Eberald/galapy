# Author: Enrico Veraldi
# SVGP (Sparse Variational Gaussian Process) main module shared between HII and PDR sectors
# Also opearation of load artifacts and decode the GP output in the form of physical units

import numpy as np
import torch
import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import (CholeskyVariationalDistribution, VariationalStrategy)
from galapy.spectroscopy.neural import nn_predict

################# SVGP CLASS #################
class BatchedSVGPS(ApproximateGP):
    """
    D SVGPs independent (One SVGP = One output), with the same input theta.
    D = n_lines or n_components_PCA (for continuum)
    """

    def __init__(self, inducing_points, d_out, ard_dims=None, mean='linear'):
        # The ard_dims (Automatic Relevance Determination dimensions)
        # is deduced from the number of inducing points
        # This is done for the kernel Matérn-5/2. Kernel measures how much
        # close are two points; with ard_dims there is a lenghtscale for each dimension.
        # In this way the GP can learn how much is relevant (in terms of correlation) each
        # single input parameter.

        if ard_dims is None:
            ard_dims = inducing_points.size(-1)
        # inducing_points shape: (d_out, M, ard_dims)

        bs = torch.Size([d_out]) # build of d_out independent SVGP in a single object
        # variational mean m and cholensku variational covariance L
        # we build the variational distribution on inducing points , q(u) = N(m,S), with S from Cholesky decomposition
        var_dist = CholeskyVariationalDistribution(inducing_points.size(-2), batch_shape=bs)
        # variational strategy compute q(f(x)) for any input x, and compute KL(q(f(x)) || p(f(x))) (divergence)
        # for the ELBO. With learn_inducing_locations=True, the inducing points are optimized during training
        var_strat = VariationalStrategy(self, inducing_points, var_dist, learn_inducing_locations=True)
        super().__init__(var_strat) # need to create the SVGP object
        # linear prior mean, m(x) = w . x + b, one per output. The global trends (logU, Z, F_star...) go into
        # the mean and the kernel models only the residuals
        if mean == 'linear':
            self.mean_module = gpytorch.means.LinearMean(ard_dims, batch_shape=bs)
            with torch.no_grad():
                self.mean_module.weights.zero_()
                self.mean_module.bias.zero_()
        else:
            self.mean_module = gpytorch.means.ConstantMean(batch_shape=bs) # mean of the prior (trainable) one per output
        # Covariance between points (Kernel):
        # 1) Computation of weighted distance using ARD lengthscales: r = sqrt(sum((\theta_i - \theta'_i)^2 / l_i^2))
        # 2) Covariance used in the kernel (MaternKernel): k(r) = (1 + sqrt(5)*r + 5*r^2/3) * exp(-sqrt(5)*r)
        #
        # nu=2.5 sets the kernel type. With nu=2.5 (Matérn 5/2), sampled functions are twice differentiable,
        # representing a good compromise between an RBF kernel (infinitely smooth) and Matérn-1/2 (rough functions).
        # scale kernel k_tot = sigma^2 * k(r) (scaled M atern Kernel)
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=ard_dims,
                                                        batch_shape=bs), batch_shape=bs)

    def forward(self,x):
        """
        return the predictive distribution p(f(x)) for any input x, using the mean and covariance modules.
        """
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )

###############################################


def load_artifacts(paths):
    """
    Read trained emulator artifacts from disk and load into RAM.

    This function processes a list of file paths, loads serialized PyTorch objects from
    the specified files, and organizes the contents into two dictionaries:
    - `fam`: Contains trained Gaussian Processes (GPs) representing various families such as
      lines, continuum, etc.
    - `ex`: Contains additional extras, such as hyperparameters or other metadata.

    Parameters:
    paths (list[str]): A list of file paths to .pt files containing the serialized
        emulator data.

    Returns:
    tuple[dict, dict]: A tuple containing two dictionaries:
        - The first dictionary (`fam`) comprises the trained GPs.
        - The second dictionary (`ex`) encompasses extra data.
    """
    fam, ex = {}, {}
    for f in paths:
        blob = torch.load(f, map_location='cpu', weights_only=False)
        fam.update(blob['families'])
        ex.update(blob['extras'])

    return fam, ex

@torch.no_grad()
def select_outputs(model, likelihood, idx):
    """
    Creates new BatchedSVGPS and GaussianLikelihood instances based on the provided indices `idx` to select
    specific outputs from a trained model and likelihood. The new instances retain the same parameters as
    the original ones. Tensors in the state dictionary with a leading dimension corresponding to the batch
    of outputs are indexed by `idx`, while scalar values are copied unchanged.

    Parameters:
    model : BatchedSVGPS
        The trained model from which the selected outputs will be extracted.
    likelihood : GaussianLikelihood
        The likelihood associated with the trained model that needs to be updated for the selected outputs.
    idx : Sequence[int]
        Indices of the outputs to retain in the new model and likelihood.

    Returns:
    Tuple[BatchedSVGPS, GaussianLikelihood]
        A tuple containing the new BatchedSVGPS model limited to the specified outputs and the updated
        GaussianLikelihood corresponding to those outputs.
    """
    Z = model.variational_strategy.inducing_points
    d, dev = Z.shape[0], Z.device
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=dev)
    cut = lambda sd: {k: (v[idx] if v.dim() > 0 and v.shape[0] == d else v) for k, v in sd.items()}
    sd = cut(model.state_dict())
    mean = 'linear' if isinstance(model.mean_module, gpytorch.means.LinearMean) else 'constant'
    new = BatchedSVGPS(sd['variational_strategy.inducing_points'].clone(), len(idx), Z.shape[-1], mean=mean).to(dev)
    new.load_state_dict(sd)
    lik = gpytorch.likelihoods.GaussianLikelihood(batch_shape=torch.Size([len(idx)])).to(dev)
    lik.load_state_dict(cut(likelihood.state_dict()))
    return new, lik

@torch.no_grad()
def predictive_cache(gp, likelihood=None):
    """
    Computes pre-computed quantities for variational strategy prediction in a GP model
    under a whitened approximation. These quantities are independent of the input data x
    and are useful for efficiently making predictions for new input data.

    VariationalStrategy (whitened) predict, with L = chol(K_ZZ + jitter):
        mean(x) = k_xZ L^-T m + c
        var(x)  = k_xx + jitter + k_xZ L^-T (S - I) L^-1 k_Zx

    Summary:
        - Computes the Cholesky decomposition of the covariance matrix of inducing points.
        - Computes key intermediary results using the variational distribution's mean and
          covariance parameters.
        - Returns these pre-computed quantities in a dictionary for subsequent prediction steps.

    Args:
        gp (Module): A Gaussian Process model containing the variational strategy, mean
                     module, covariance module, and related parameters.

    Returns:
        Dict[str, Union[Tensor, float]]: A dictionary containing pre-computed quantities:
            - Z (Tensor): The inducing points' positions.
            - A (Tensor): L^-T m, where L is the Cholesky factor of the covariance matrix
                          of inducing points and m is the variational mean.
            - Q (Tensor): L^-T (S - I) L^-1, where S is the variational covariance and I
                          is the identity matrix.
            - jitter (float): Jitter used for numerical stability in Cholesky decomposition.
            - c (Tensor): Constant mean of the GP model.
            - outputscale (Tensor): Output scale of the kernel.
            - lenghtscale (Tensor): Lengthscale of the kernel.
    """
    vs = gp.variational_strategy                                                # import the choosen variational strategy
    Z = vs.inducing_points.detach()                                             # (d, M, D)
    eye = torch.eye(Z.shape[-2], dtype=torch.float64)                           # identity matrix MxM
    Kzz = gp.covar_module(Z).to_dense().double()                                # K_ZZ, covariance prior btw inducing points
    L = torch.linalg.cholesky(Kzz + vs.jitter_val * eye)                        # factorize K_ZZ = L L^T, jitter for numerical stability
    Linv = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False)      # compute L_inv resolving LX=I
    q = vs._variational_distribution
    Ls = q.chol_variational_covar.double().tril()                               # L_S

    #pre-computed quantities
    A = (Linv.transpose(-1,-2) @ q.variational_mean.double().unsqueeze(-1)).squeeze(-1) # L^-T m
    Q = Linv.transpose(-1, -2) @ (Ls @ Ls.transpose(-1,-2) - eye) @ Linv                # L^-T (S - I) L^-1
    k = gp.covar_module                                                                 # kernel

    # linear mean; c bias, w (d, D) the weights; constant mean means c only
    mm = gp.mean_module
    linear = isinstance(mm, gpytorch.means.LinearMean)
    out = {'Z': Z, 'A': A.float(), 'Q' : Q.float(), 'jitter' : float(vs.jitter_val),
           'c' : (mm.bias if linear else mm.constant).detach().reshape(-1),
           'outputscale' : k.outputscale.detach().reshape(-1),
           'lengthscale' : k.base_kernel.lengthscale.detach()}
    if linear:
        out['w'] = mm.weights.detach()[..., 0]                                          # (d, D)
    # noise of the likelihood, added to the predictive variance by fast_predict. CLOUDY is deterministic,
    # so the noise is the misfit of the GP on the training points: the error of the emulator, part of its sigma.
    if likelihood is not None:
        out['noise'] = likelihood.noise.detach().reshape(-1)                            # (d,)
    # inducing points in units of the lengthscales and their squared norm, computed once (not at every call, fast)
    out['Zl'] = (Z / out['lengthscale']).contiguous()                                   # (d, M, D)
    out['Zl2'] = (out['Zl'] ** 2).sum(-1)                                              # (d, M)
    return out

# features of the input-dependent sigma. The same function is used in the training
# (fit of g_k) and in the prediction (fast_predict), so the two cannot disagree on the order of the terms.
def sigma_x_features(x, lo, hi):
    """
    Compute quadratic features for an input-dependent sigma correction in a
    Gaussian-process model.

    The transformation builds a polynomial basis consisting of an intercept,
    all first-order coordinate terms, and all second-order square and pairwise
    product terms. Coordinates are first constrained to the calibration domain so
    that the polynomial correction remains fixed at the boundary outside that
    domain, leaving out-of-domain uncertainty growth to the Gaussian-process
    variance component.

    Step by step:
    1) x is clipped to the box [lo, hi] of the calibration inputs. Outside the box the polynomial would
       extrapolate (a quadratic grows without limit); clipped, the correction stays at its value on the
       border, and the growth of sigma out of the domain is left to the GP variance.
    2) phi = [1, x_1 .. x_D, x_i x_j for i <= j]: intercept, linear terms and every square and product.
       With D = 12 inputs it is 1 + 12 + 78 = 91 terms, a negligible cost next to the M x M products of the GP


    Parameters:
    x : Tensor
        Standardized input values with shape `(n, D)`.
    lo : Tensor
        Lower calibration bounds with shape `(D,)`, in the same standardized units.
    hi : Tensor
        Upper calibration bounds with shape `(D,)`, in the same standardized units.

    Returns:
    Tensor
        Feature values with shape `(n, P)`, where
        `P = 1 + D + D * (D + 1) / 2`.

    Raises:
    RuntimeError
        Raised by the underlying tensor operations if shapes, devices, or dtypes
        are incompatible.
    """
    xc = torch.minimum(torch.maximum(x, lo.to(x)), hi.to(x))                     # clip to the calibration box
    i, j = torch.triu_indices(x.shape[1], x.shape[1], device=x.device)           # pairs i <= j
    return torch.cat([torch.ones_like(xc[:, :1]), xc, xc[:, i] * xc[:, j]], 1)   # [1, x, x_i x_j]

def fast_predict(cache, x, with_var=True, gp=True):
    """
    Computes the mean and variance of a Gaussian Process (GP) prediction at a new input point
    using pre-computed predictive cache quantities. This method is designed to be more efficient
    than direct GP computation by leveraging cached quantities. Variance computation can be skipped
    for faster execution if not required.

    Parameters:
    cache : dict
        Dictionary containing precomputed values needed for prediction. Keys must include:
        - 'lengthscale' : Tensor
        - 'outputscale' : Tensor
        - 'A' : Tensor
        - 'c' : Tensor
        Optional keys include:
        - 'Zl' : Tensor
        - 'Zl2' : Tensor
        - 'Z' : Tensor
        - 'w' : Tensor
        - 'jitter' : Tensor
        - 'noise' : Tensor
        - 'Q' : Tensor
        - 'var_scale' : Tensor
    x : Tensor
        Input point(s) where the prediction is to be made. Must be compatible with the dimensions
        of the cached values.
    with_var : bool, optional (default=True)
        Whether to compute and return the variance of the prediction or not. If set to False,
        only the mean is computed and returned, improving execution speed.
    gp : bool, optional (default=True)
        False: the mean of the networks alone (family with networks only), without the GP of the residual and
        without the variance: the fastest prediction, with no sigma.

    Returns:
    mean : Tensor
        Mean of the GP prediction at the input point(s).
    var : Tensor or None
        Variance of the GP prediction at the input point(s), if `with_var` is True; otherwise,
        returns None.
    """
    # networks alone: no kernel, no correction of the mean by the GP, no sigma
    if not gp:
        if 'nn' not in cache:
            raise ValueError('gp=False needs a family with networks (an artifact trained without --no-neural)')
        return nn_predict(cache['nn'], x)[0], None
    ls = cache['lengthscale'].to(x.device)                                                  # put lengthscale in device
    # |x/l - Z/l|^2 = |x/l|^2 + |Z/l|^2 - 2 (x/l).(Z/l) with Z/l and |Z/l|^2 from the cache
    if 'Zl' in cache:
        xl = x.unsqueeze(0) / ls                                                            # (d, n, D)
        r2 = (xl * xl).sum(-1, keepdim=True) + cache['Zl2'][:, None, :] - 2.0 * torch.bmm(xl, cache['Zl'].transpose(1, 2))
        s = 5.0 ** 0.5 * r2.clamp_min(0.0).sqrt()                                          # distance ARD
    else:
        s = 5.0 ** 0.5 * torch.cdist(x.unsqueeze(0) / ls, cache['Z'].to(x.device) / ls)     # distance ARD

    K = cache['outputscale'][:, None, None] * (1.0 + s + s * s / 3.0) * torch.exp(-s)       # kernel between x and Z
    mean = torch.einsum('dnm,dm->dn', K, cache['A']) + cache['c'][:, None]
    # linear part of the prior mean, w . x
    if 'w' in cache:
        mean = mean + cache['w'] @ x.T
    # neural family: the GP predicts the residual of the networks, + the mean of the K networks
    if 'nn' in cache:
        mean = mean + nn_predict(cache['nn'], x)[0]
    if not with_var:
        return mean, None # case only mean, not variance

    var = (cache['outputscale'][:, None] + cache['jitter'] + torch.einsum('dnm,dmk,dnk->dn', K, cache['Q'], K))
    # likelihood noise
    if 'noise' in cache:
        var = var + cache['noise'][:, None]
    # Post-hoc sigma calibratio: when the artifact carries
    # a scale s_k per output, the latent variance becomes s_k^2 var_k, i.e. sigma_k -> s_k sigma_k.
    # The mean is untouched. Applied here, in the one place every prediction goes through
    # (predict_batch, the validation gates), so the calibrated sigma is used consistently everywhere.
    if 'var_scale' in cache:
        var = var * cache['var_scale'][:, None]
    # input-dependent part of the calibration, var_k(x) -> var_k(x) * exp(g_k(x)).
    # 1) phi(x): quadratic features of the standardized inputs, (n, P)
    # 2) g = beta phi(x): one polynomial per output, (d, P) x (P, n) -> (d, n), the log of the variance factor
    # 3) clip g and multiply the variance by exp(g).
    # The mean is untouched. Artifacts without var_x_coef predict normally
    if 'var_x_coef' in cache:
        phi = sigma_x_features(x, cache['var_x_lo'], cache['var_x_hi'])               # phi(x)
        g = cache['var_x_coef'] @ phi.T                                               # beta * phi
        var = var * torch.exp(g.clamp(*cache['var_x_clip']))                          # clip g and * exp(g)
    return mean, var.clamp_min(0.0)

def array_module(a):
    """
    Return the array library that matches the type of the input.

    This lets the same code run on PyTorch tensors (CPU or GPU) and on numpy
    arrays, by calling the functions that the two libraries share (e.g. `exp`)
    through the returned module.

    Parameters:
    a : torch.Tensor or numpy.ndarray
        Array whose type selects the library. Only the type is checked: the
        values are not read, copied or converted.

    Returns:
    module
        `torch` if `a` is a tensor, `numpy` for anything else (scalars and
        lists included).
    """
    return torch if torch.is_tensor(a) else np


def prep_to_device(prep, device):
    """
    Move the preprocessing of a family to a device, as float64 tensors.

    The dictionary is walked recursively (e.g. the nested `prep['pca']`) and every
    numpy array is converted to a tensor on `device`, so that the decoding of the
    predictions can run there, without going back to the CPU. The precision is
    float64, as on the CPU, because the fluxes do not fit in the range of float32.

    Parameters:
    prep : dict
        Preprocessing of a family, as used by `decode` (keys such as 'mu', 'sd',
        'pca', 'offset'). Nested dictionaries are allowed.
    device : torch.device or str
        Device of the output tensors, e.g. `'cuda'` or `'cpu'`.

    Returns:
    dict
        New dictionary with the same keys and nesting. Arrays of any numeric dtype
        become float64 tensors; all the other values (scalars, strings, None, lists,
        existing tensors) are passed through unchanged. The input dictionary is not
        modified, but on the CPU the tensors share memory with the arrays that are
        already float64.
    """
    if isinstance(prep, dict):
        return {k: prep_to_device(v, device) for k, v in prep.items()}
    return torch.as_tensor(prep, dtype=torch.float64, device=device) if isinstance(prep, np.ndarray) else prep

def _matmul(a, b):
    """
    Computes the matrix multiplication of two numpy arrays using PyTorch.

    This function converts the input numpy arrays into PyTorch tensors in float64
    precision, performs the matrix multiplication using PyTorch operations, and
    converts the resulting tensor back into a numpy array. This approach prevents
    potential performance issues caused by the interplay between PyTorch's and
    numpy's thread pools during computation.

    Parameters:
    a : np.ndarray
        The left-hand side input array for the matrix multiplication. Must be
        convertible to a float64 PyTorch tensor.
    b : np.ndarray
        The right-hand side input array for the matrix multiplication. Must be
        convertible to a float64 PyTorch tensor.

    Returns:
    np.ndarray
        The result of the matrix multiplication as a numpy array in float64.
        Two tensors (decode on the GPU) are multiplied where they are, and the result is a tensor.
    """
    if torch.is_tensor(a):
        return a @ b
    a = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))
    b = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float64))
    return (a @ b).numpy()


def pca_decode(coeffs, components, pca_mean, mu, sd):
    """
    Decode PCA coefficients into the reconstructed physics field.

    This function takes the PCA coefficients produced by a Gaussian Process (GP),
    applies the inverse PCA transformation, and reconstructs the corresponding
    physics field (e.g., continuum field) by applying scaling and exponential
    transformation.

    Parameters
    ----------
    coeffs : list or numpy.ndarray
        The PCA coefficients produced by the GP. Expected as a 1D or 2D array.
    components : numpy.ndarray
        The PCA components matrix used during PCA decomposition. Should be 2D.
    pca_mean : numpy.ndarray
        The mean vector of the data used during PCA decomposition. Expected as
        a 1D array.
    mu : numpy.ndarray
        The mean of the field used to normalize the data. Expected as a 1D array.
    sd : numpy.ndarray
        The standard deviation of the field used to normalize the data. Expected
        as a 1D array.

    Returns
    -------
    numpy.ndarray
        The reconstructed physics field after applying the inverse PCA and
        data normalization. Output is a 2D array.

    Notes
    -----
    - The function assumes that all input arrays are compatible in terms of
      dimensions for matrix multiplication and addition.
    - The function performs the inverse PCA computation followed by unnormalization
      and exponential transformation to reconstruct the field.
    """
    xp = array_module(components)
    z = _matmul(xp.asarray(coeffs).T, components) + xp.asarray(pca_mean)  # inverse PCA, (B, n_wl)
    log_field = z * xp.asarray(sd) + xp.asarray(mu)  # de-normalization
    return 10.0 ** log_field
def target_transform(transform, Y):
    """
    Transforms the target array Y based on the provided transformation settings.

    This function applies a transformation to the target values depending on the
    specified transformation dictionary. If the transformation is defined with
    'kind' set to 'tau', the following transformation is applied:
    tau = -ln(T), clipped to a specified range (tau_min, tau_max), where T is the
    original target. If no transformation is specified, the function simply
    returns the input target array Y. This function is mainly done for Transmission treatment
    to improve the PCA analysis and training od SVGP. General in case different transformations
    for different targets need to be adopted

    Parameters:
    transform (dict or None): A dictionary containing the transformation settings.
                              If transform['kind'] is 'tau', the function applies
                              the log transformation and clipping as described.
                              Expected keys:
                              - 'kind' (str): Specifies the type of transformation.
                                             Supported value: 'tau'.
                              - 'tau_min' (float): The minimum clipping value
                                                   for the transformed output.
                              - 'tau_max' (float): The maximum clipping value
                                                   for the transformed output.
                              If None, no transformation is applied.
    Y (array-like): The target values to be transformed. Could be any numerical
                    array-like object.

    Returns:
    numpy.ndarray: The transformed target values if a 'tau' transformation is
                   specified. If no transformation is applied, the original
                   target array Y is returned unchanged.
    """
    if transform and transform.get('kind') == 'tau':
        T = np.asarray(Y, dtype=np.float64)
        return np.clip(-np.log(np.maximum(T, 1e-300)), transform['tau_min'], transform['tau_max'])
    return Y

def lines_to_ratio(ytil, ref, log_scale, floor=0.0):
    """
    Line targets in ratio form, from the log10 of the line fluxes.

    The reference line (H-beta) becomes log10(L_ref) - log_scale, with log_scale = log10[Q_H (1 - f_esc)]
    known analytically from the inputs: this removes the orders of magnitude due to the ionizing photons.
    Every other line becomes log10(L_i / L_ref), floored at log10(floor) when floor > 0, so the GP does not
    spend its capacity on lines far below the reference. Inverted by ratio_to_lines.

    Parameters:
        ytil (np.ndarray): log10 of the line fluxes, (N, n_lines).
        ref (int): index of the reference line.
        log_scale (np.ndarray): log10 of the analytic scale of the reference line, (N,).
        floor (float): minimum of L_i / L_ref (0 = none).

    Returns:
        np.ndarray: the targets, (N, n_lines).
    """
    ytil = np.asarray(ytil, dtype=np.float64)
    t = ytil - ytil[:, [ref]]
    if floor > 0:
        t = np.maximum(t, np.log10(floor))
    t[:, ref] = ytil[:, ref] - np.asarray(log_scale, dtype=np.float64)
    return t


def ratio_to_lines(t, var_t, ref, log_scale):
    """
    Inverse of lines_to_ratio: mean and variance of log10 of the line fluxes from those of the targets.
    The GPs of the lines are independent, so the variance of a line is its own plus that of the reference.
    """
    y_ref = t[:, ref] + log_scale
    y, v = t + y_ref[:, None], var_t + var_t[:, [ref]]
    y[:, ref], v[:, ref] = y_ref, var_t[:, ref]
    return y, v


def decode(prep, mean, var, log_scale=None):
    """
    Decode the Gaussian Process (GP) prediction from the transformed space of training
    (normalized, log10, PCA optionally) into mean and variance in physical units.

    This function handles the transformation of the GP-predicted mean and variance back
    into the physical units based on the preprocessing configuration. If the preprocessing
    involves PCA (Principal Component Analysis), the function applies the inverse of the
    PCA transformation; otherwise, it performs a direct transformation from the log10
    normalized space. The resulting mean and variance are adjusted accordingly.

    Parameters:
        prep (dict): A dictionary containing preprocessing configuration. Expected keys:
            - 'pca' (dict or None): Components and mean from PCA preprocessing, if used.
            - 'mu' (array-like): Training dataset's mean in log10 normalized space.
            - 'sd' (array-like): Training dataset's standard deviation in log10 normalized space.
            - 'offset' (float, optional): Offset value computed during training, if available.
        mean (torch.Tensor): Predicted mean by the GP in the transformed space.
        var (torch.Tensor): Predicted variance by the GP in the transformed space.
        log_scale (array-like, optional): log10 of the analytic scale of the reference line, one per
            input point. Required when prep['ratio'] is set (lines in ratio form, see lines_to_ratio).
            With a prep on the GPU (prep_to_device) everything stays there, in float64, and the outputs are tensors.

    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple containing:
            - y (np.ndarray): Decoded mean in physical units.
            - sigma (np.ndarray): Decoded standard deviation in physical units.
    """
    xp = array_module(prep['mu'])  # numpy, or torch with a prep on the GPU
    # from fast predict: to numpy on the cpu, or left on the GPU
    latent = (lambda v: v.detach().double()) if xp is torch else (lambda v: v.detach().cpu().numpy())
    mu_z = latent(mean)  # (d, N)
    #  var None (fast_predict with_var=False) : sigma None
    var_z = None if var is None else latent(var).T  # (N, d)
    pca = prep['pca']
    #case of pca or not, different decode
    if pca is not None:
        C = xp.asarray(pca['components'])                               # (n_pc, n_wl)
        if 'score_sd' in pca:                                           # undo the whitening of the scores
            s = xp.asarray(pca['score_sd'])
            mu_z, var_z = mu_z * s[:, None], (None if var_z is None else var_z * s ** 2)
        y = pca_decode(mu_z, C, pca['mean'], prep['mu'], prep['sd'])    # (N, n_wl)
        # C^2 squared once at load (HIIEmulator.load), the variance only when asked
        if var_z is not None:
            var_z = _matmul(var_z, pca['components_sq'] if 'components_sq' in pca else C ** 2)   # (N, n_wl)
        # variance not carried by the retained PCs (truncation + PCs removed after training), per wavelength
        if var_z is not None and 'resid_var' in pca:
            var_z = var_z + xp.asarray(pca['resid_var'])
    elif prep.get('ratio') is not None:
        if log_scale is None:
            raise ValueError("[svgp] lines in ratio form: decode needs log_scale (log10 Q_H (1 - f_esc))")
        sd = xp.asarray(prep['sd'])
        log_scale = np.asarray(log_scale, dtype=np.float64) if xp is np else torch.as_tensor(log_scale).to(mu_z)
        # without variance only the mean (sigma None)
        ylog, vlog = ratio_to_lines(mu_z.T * sd + xp.asarray(prep['mu']), xp.zeros_like(mu_z.T)
                                    if var_z is None else var_z * sd ** 2, prep['ratio']['ref'], log_scale)
        y = 10.0 ** ylog
        off = float(prep.get('offset', 0.0))
        return y - off, (None if var_z is None else np.log(10.0) * y * xp.sqrt(vlog))
    else:
        y = 10.0 ** (mu_z.T * xp.asarray(prep['sd']) + xp.asarray(prep['mu']))    # (N, d)

    # sigma None without variance
    sig_log = None if var_z is None else xp.sqrt(var_z) * xp.asarray(prep['sd'])  # std deviation, multiply by sd away the training division
    off = float(prep.get('offset', 0.0))                # offset computed by training (if present)
    sig = None if sig_log is None else np.log(10.0) * y * sig_log
    # transmission emulated as log10 tau, so T = exp(-tau) in (0, 1], sigma_T = T sigma_tau
    tr = prep.get('transform')
    if tr and tr.get('kind') == 'tau':
        T = xp.exp(-(y - off))
        return T, (None if sig is None else T * sig)
    return y - off, sig                                 # return mean and sigma

