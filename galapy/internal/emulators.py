# Author: Enrico Veraldi
""" Constants of the CloudIA emulators: inputs and output families, preprocessing of the targets,
calibration of the predictive sigma, and the thresholds and line tables of their validation.
"""

import math

#================================ HII: INPUTS ================================
# input free parameters of the training on HII
INPUT_KEYS_HII = ('logU', 'lognH_HII', 'log_zeta_O', 'z_CMB', 'xi_d', 'f_esc_meas', 'F_star', 'tau_SSP', 'Z_star')
LOG10_INPUTS_HII = ('tau_SSP', 'Z_star')
# axes that are dominant in the training, for PCA more impact (stratification of holdout and calibration clouds)
AXES_DOMINANT_KEYS_HII = ('logU', 'lognH_HII', 'log_zeta_O')
AXES_DOMINANT_HII = tuple(INPUT_KEYS_HII.index(k) for k in AXES_DOMINANT_KEYS_HII)
# descriptors of the ionizing SED of the SSP node, appended to the inputs of the GP (hii_emulator.augment_inputs).
# tau_SSP lives on 8 nodes and the ionizing SED changes by orders of magnitude between them (5 -> 10 Myr).
# Line ratios depend on the SHAPE of the SED, which these features give directly:
# log10 Q_H per Msun, log10 Q(He0)/Q(H), log10 Q(He+)/Q(H).
SED_INPUT_KEYS_HII = ('log_Qh_unit', 'log_hard_he0', 'log_hard_he1')
SED_EDGES_A = (504.26, 227.84)  # ionization edges of He0 (24.587 eV) and He+ (54.418 eV), Angstrom (12398.42 / E[eV])
# Floor of the hardness ratios: He II 4686 / H-beta ~ 2 Q(He+)/Q(H), so below 1e-6 He II is under RATIO_FLOOR (1e-5) and
# the exact value no longer matters; without a floor the old nodes reach 1e-18 and stretch the feature over 18 dex.
SED_HARDNESS_FLOOR = 1e-6

#=========================== HII: OUTPUT FAMILIES ===========================
FUV_N_OFFSET = 1e-6  # N_FUV >= 0, can be zero and in this case we add a small offset to avoid log(0)
# (name, compressed with PCA, offset added before the log10) of every family trained on HII
FAMILIES_HII = (('lines', False, 0.0), ('cont', True, 0.0), ('grain', True, 0.0), ('trans', True, 0.0),
                ('dust', False, 0.0), ('fuv_t', False, 0.0), ('fuv_n', False, FUV_N_OFFSET), ('energy', False, 0.0))
WAVE_FAMS = ('cont', 'grain', 'trans')              # families defined on the continuum wavelength grid
VECTOR_FAMS = ('lines', 'cont', 'grain', 'trans')   # families that get the relative floor
# regime experts for the transmission and the ionizing continuum :
#   - lyc = nebular continuum at lambda < CONST.LyLimit, a family of its own
#     the cont family keeps the whole grid and its LyC cells are replaced by lyc.
#   - every family in REGIME_FAMS is trained as two experts, <fam>_opaque and <fam>_thin, on the models whose
#     input REGIME_INPUT is in REGIMES (overlapping ranges); the emulator blends them with a smoothstep in
#     log f_esc over REGIME_BLEND (weight of the opaque expert 1 below, 0 above), mean in log space, mixture sigma.
#   - the overlap search (opaque f < 0.1 / 0.2 / 0.3, thin f > 0.02 / 0.005) chose opaque < 0.10, thin > 0.005.
#   - REGIME_EQUAL_STEPS: an expert sees fewer models, so with the same epochs it would make fewer optimizer steps
#     its epochs are scaled to the steps of the full training.
REGIME_EXPERTS = True
REGIME_FAMS = ('trans', 'lyc')
REGIME_INPUT = 'f_esc_meas'
REGIMES = {'opaque': (-math.inf, 0.10), 'thin': (0.005, math.inf)}  # open ranges of REGIME_INPUT of each expert
REGIME_BLEND = (0.02, 0.10)
REGIME_EQUAL_STEPS = True
REGIME_MIN_MODELS = 2000   # fewer training models in a regime: no experts in that training (single trans, no lyc)
FAMILIES_HII_SINGLE = FAMILIES_HII
if REGIME_EXPERTS:
    FAMILIES_HII = (tuple(e for f in FAMILIES_HII
                          for e in ([(f'{f[0]}_{r}',) + f[1:] for r in REGIMES] if f[0] in REGIME_FAMS else [f]))
                    + tuple((f'lyc_{r}', True, 0.0) for r in REGIMES))

#========================= PREPROCESSING OF THE TARGETS =========================
LOG_FLOOR = 1e-35   # avoid -inf on null fluxes
# Default floor of each vector family before the log10, relative to the peak of each model (row): values below
# rel_floor * max(row) are set to it. The floor fixes the depth where a spectrum goes to ~0: in log
# space a transition transparent -> opaque is a jump of -log10(rel_floor) dex, which a stationary GP kernel smooths
# over, spilling error onto the cells near the jump. So the floor should be as HIGH as the physics allows:
#   - trans: T = transmitted/incident <= 1, so T < 1e-5 is an opaque cloud, indistinguishable from 0. Floor 1e-5
#     vs 1e-10 (holdout, 40 epochs): error below 912 A p50 0.20 -> 0.12 dex, p90 0.76 -> 0.49 dex, cells with
#     |dT| > 0.1 35% -> 27%, nothing changes above 912 A.
#   - cont, grain: the spectrum spans ~10 dex (free-free radio tail far below the peak), a higher floor clips
#     cells that are needed (at 1e-5: 32% of the cells > 100 um, error p95 0.2 -> 2.3 dex), so they keep 1e-10
#     (except below 912 A, see REL_FLOOR_LYC).
#   - lines: with ratio targets the floor is ratio_floor (on L_i / H-beta), so no relative floor: it would be
#     relative to the brightest line (Ly-alpha ~ 20-40 H-beta) and clip at ~2e-9 H-beta, above ratio_floor.
#     With absolute targets they get REL_FLOOR_ABS_LINES.
REL_FLOOR = {'lines': 0.0, 'cont': 1e-10, 'grain': 1e-10, 'trans': 1e-5}
REL_FLOOR_ABS_LINES = 1e-10  # relative floor of the lines with --line-targets absolute
# Floor that REPLACES rel_floor at the ionizing wavelengths (lambda < CONST.LyLimit) of the families on the
# continuum wavelength grid. The Lyman break is where the transparent/opaque cliff lives, while the deep tails that
# need the low floor (free-free radio) are all at lambda > 912 A, so the two regimes get separate floors:
#   - cont, lyc 1e-5 + rest 1e-10 vs 1e-10 everywhere (holdout, 40 epochs): error below 912 A p50 0.39 -> 0.18 dex,
#     p90 2.1 -> 0.83 dex, |err|/peak p95 0.078 -> 0.046; above 912 A unchanged (radio tail p95 0.21 -> 0.20 dex).
#     Same gain below 912 A as a flat 1e-5, without its loss above (radio tail p95 2.3 dex).
#   - grain: no ionizing floor. Below 912 A the grain emission is already < 1e-10 of the peak in every model (a
#     constant column), so the ionizing floor changes nothing (identical holdout errors). A flat 1e-7 / 1e-5
#     gains <= 10% at 1-100 um but loses on the weak cells (1e-5: 100 um - 1 cm p90 0.18 -> 0.48 dex): 1e-10.
# Families not listed have no ionizing floor (their rel_floor holds at every wavelength).
REL_FLOOR_LYC = {'cont': 1e-5}
SD_FLOOR = 0.01     # minimum sd (dex) of the z-score: near-constant column otherwise blow numerical noise up to unit variance and inflate the PCA rank
# the transmission is emulated as log10 tau, tau = -ln T clipped to TRANS_TAU_RANGE, decoded as T = exp(-tau): T is
# in (0, 1] by construction. tau_min = 1e-3 -> T <= 0.999
# tau_max = ln 1e10 -> T >= 1e-10. With ln 1e5 the opaque clouds (f_esc < 0.1)
TRANS_TAU_RANGE = (1e-3, math.log(1e10))
TRANS_TARGET = 'tau'         # for trans_target function in svgp.py
# memory of the training on large dataset. The PCA of the wavelength
# families (cont, grain, trans) is fitted on at most PCA_FIT_MAX training models drawn at random (--pca-fit-max of
# galapy-train-hii, 0 = all); mean, sd and the PC scores of every model are computed by chunks of PCA_CHUNK rows.
PCA_FIT_MAX = 100000
PCA_CHUNK = 4096
# memory check of galapy-train-hii (estimate_train_memory): float64 copies of the PCA rows alive at the peak, fixed
# overhead (bytes), fraction of the available memory the estimate may reach. Measured on the 50k dataset
MEM_PCA_COPIES = 5.0
MEM_OVERHEAD = 4 * 2 ** 30
MEM_SAFETY = 0.85
# floor of the absorbed fraction and range of the exponent k of the rescaling of the
# transmission, T -> T^k, that gives the absorbed fraction emulated by energy (hii_emulator.apply_constraints)
#(if balance imposed as energy rescale)
ENERGY_A_FLOOR = 1e-10
ENERGY_K_RANGE = (1e-2, 1e2)
ENERGY_RESCALE = False
# below 912 A the continuum is trained with the floor REL_FLOOR_LYC * peak (CLOUDY zeros included), so the
# emulator returns that floor where CLOUDY has no flux . At decode the cells below LYC_ZERO_FACTOR * floor go to 0.
LYC_ZERO_FACTOR = 1.5
# a line whose emulated L / H-beta is below LINE_FLOOR_FLAG_FACTOR * ratio floor is at the floor of the training
#  and is flagged as not reliable.
LINE_FLOOR_FLAG_FACTOR = 1.5

#=============================== LINES: RATIO FORM ===============================
RATIO_REF = ('h 1', 4862.7)  # reference line of the ratio form (species, vacuum wavelength in Angstrom): H-beta
# Default floor of L_i / H-beta in the ratio form: lines below it are emulated at the floor. 1e-5 is below
# the faintest line ever measured in a nebular spectrum, ~2e-5 I(H-beta) (Orion nebula, VLT/UVES, 555 lines;
# Esteban et al. 2004, MNRAS, arXiv:astro-ph/0408249). Galaxy spectra are far shallower: the deepest composite
# (JWST/NIRSpec, ~600 object-hours, z ~ 2-3) reaches ~0.1% of H-alpha ~ 3e-3 H-beta (Strom et al. 2023, ApJL,
# arXiv:2308.13508), and ultra-deep spectra of single z = 6-8 galaxies (13-18 h NIRSpec G395M) detect lines at
# a few 1e-2 H-beta, e.g. He II 4686 / H-beta = 0.041 +- 0.008 at S/N ~ 5 (Rai et al. 2026, arXiv:2609.35526).
# A lower floor makes the GP spend capacity on unobservable ratios spanning many dex: on the HII holdout,
# 1e-10 instead of 1e-4 worsened the metal lines above 1e-3 H-beta by 10-25%.
RATIO_FLOOR = 1e-5
# floor of (1 - f_esc) in the analytic scale of the reference line (inference): f_esc -> 1 is not log(0)
ONE_MINUS_FESC_FLOOR = 1e-4

#========================== CALIBRATION OF THE SIGMA ==========================
CALIB_FRAC = 0.05   # default fraction of the CLOUDS kept out of training to estimate the scale s_k of sigma
CALIB_FAMS_HII = tuple(f for f, _, _ in FAMILIES_HII)  # default: every family calibrated
SIGMA_SCALE_MIN = 1.0  # lower clip of s_k: the calibration only widens sigma, never shrinks it
# lower clip of s_k when the predictive variance includes the likelihood noise
# The clip at 1 assumed a latent sigma that is always too narrow; latent + noise is instead
# slightly wide. 0.1 stop degenerate values
SIGMA_SCALE_MIN_NOISE = 0.1
# Median of |r| for r ~ N(0, 1): Phi^-1(0.75). Half of a standard normal lies within +-0.6745.
MEDIAN_ABS_STD_NORMAL = 0.6744897501960817
# Sigma calibration and its check: s_k from the 95% quantile of |r| on the
# calibration clouds; on the holdout every family must then hold 93-97% of the points within 1.96 sigma
# (cov95) and at least 60% within 1 sigma (cov68: a core that is not overconfident). With heavy-tailed
# residuals a calibrated cov95 implies a conservative cov68 (below consts sets the bands actually used).
#====== FIX
# fix 27: q = 0.90. On the 430k artifact (60 ep) q = 0.95 gave holdout cov95 0.954-0.966 and lyc_opaque cov68 0.856
# (> COV68_MAX): half of its rows have the LyC at the training floor, predicted almost exactly, and the 95% quantile
# of the other half widened every sigma. Refit with q = 0.90 on the same calibration clouds: all 11 families in the
# bands, cov95 0.946-0.954, cov68 0.70-0.79 (lyc_opaque 0.790 / 0.946)
# was: CALIB_QUANTILE = 0.95
CALIB_QUANTILE = 0.90
#======= END FIX
COV95_RANGE = (0.90, 0.99)
COV68_MIN = 0.62
COV68_MAX = 0.82

# input-dependent sigma, sigma_k(x) = s_k * sigma_GP,k(x) * exp(g_k(x) / 2).
# this because the majority of predictive variance is the likelihood noise, a constant, so sigma_GP is almost the same
# for every model, while the errors of the emulator depend strongly on the inputs.
# A constant sigma over x-dependent errors gives apparent heavy tails.
# g_k(x) is a quadratic polynomial of the standardized GP inputs, fitted on the calibration clouds; the global
# s_k is then computed on the corrected residuals (quantile CALIB_QUANTILE, fix 27).
SIGMA_X = True                  # fit g_k(x) in the training (False: only the global s_k)
SIGMA_X_RIDGE = 1.0             # ridge penalty of the least squares fit of g_k (the intercept is not penalized)
SIGMA_X_R2_FLOOR = 1e-8         # floor of r^2 before the log: an exact hit (r = 0) must not give log(0) = -inf
SIGMA_X_LOG_CLIP = (-4.6, 4.6)  # clip of g_k = log of the variance factor: sigma changes at most x0.1 - x10
SIGMA_X_MIN_POINTS = 10         # minimum calibration models per coefficient of the polynomial, else no g_k
#
SIGMA_X_CV_FOLDS = 5                                           # folds of clouds (fewer clouds: fixed ridge)
SIGMA_X_RIDGE_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)  # ridge / n_models; 100 = g_k almost constant

# a PCA component whose GP explains <= PC_MIN_EXPLAINED of its variance on the calibration clouds is no better
# than its mean and it is removed from the emulator and its variance goes into the residual variance of the decoding.
PC_MIN_EXPLAINED = 0.0
# cosine schedule of the learning rate, from lr down to lr * LR_MIN_FACTOR at the last epoch
LR_MIN_FACTOR = 0.05

#====== FIX
# fix 37: NEURAL NETWORKS + SVGP. Every family is y(x) = R(x) + f(x): R = mean of NN_FOLDS neural networks (MLP, NN_DEPTH
# hidden layers of NN_WIDTH units, SiLU) trained on the same standardized targets of the GP, network k on the clouds
# outside fold k, so that every training model has an out-of-fold prediction; f = the SVGP of the family, trained,
# checked and calibrated on the out-of-fold residuals y - R. The SVGP alone underfits on the 430k corpus (rmse_z on
# training rows = on the holdout in every family); a 4x256 network alone gives NII 0.015 dex against 0.061 of the
# SVGP. The GP keeps the calibrated sigma, its growth away from the data and the closed-form updates of the
# active learning (ADR-006). NEURAL False (or galapy-train-hii --no-neural) trains the SVGP alone, as before.
NEURAL = True
NN_FOLDS = 5             # networks per family = folds of clouds (out-of-fold residuals)
NN_WIDTH = 256           # 5 x 4x256 weigh ~4.4 MB per family (5 x 4x512 ~17 MB: the lines file would exceed 100 MiB)
NN_DEPTH = 4
NN_EPOCHS = 150          # one-cycle schedule; the weights kept are those of the best epoch on the calibration clouds
NN_LR = 2e-3
NN_BATCH = 1024
NN_WEIGHT_DECAY = 1e-6
#======= END FIX
#====== FIX
# fix 38: with the networks the GP models only the residual (its mean moved the holdout rmse_z of the lines from
# 0.0963 to 0.0961 in the integration test): its job is the sigma, and fewer inducing points suffice. M of every family
# when the networks are on and --inducing / --inducing-lines are not given (512 without the networks, as before).
# The sigma costs O(M^2) per output and the training O(M^3 + B M^2) per step: 512 -> 256 is ~4x on the sigma and
# ~4-6x on the GP training
NN_GP_INDUCING = 256
#======= END FIX

#================================ VALIDATION ================================
FRAC_5PCT_DEX = math.log10(1.05)        # "5% in log-space": RMSE of log10(pred/true)
FRAC_10PCT_DEX = math.log10(1.10)
#====== FIX
# fix 34: crit_l passes below 20% (RMSE of log10) and warns for every critical line above 5% (FRAC_5PCT_DEX).
# 430k artifact (M 512, 60 epochs): H-alpha, H-beta 0.006 dex, metal lines 0.045-0.064 dex
CRIT_LINE_MAX_DEX = math.log10(1.20)
CRIT_LINE_WARN_DEX = FRAC_5PCT_DEX
# fix 32: inputs of predict_batch outside the training domain (min-max of the training rows, saved in the artifact)
# are rejected; DOMAIN_REL_TOL * (max - min) of slack per input, so the edges of the design (e.g. logU = -4 when the
# training rows reach -3.99988) are accepted
DOMAIN_REL_TOL = 1e-3
#======= END FIX
# some critical lines (species, wavelength as printed by CLOUDY)
CRITICAL_HII = {'H_alpha': ('H 1', 6562.8), 'H_beta': ('H 1', 4861.3),
                'OIII_5007': ('O 3', 5006.8), 'NII_6584': ('N 2', 6583.5),
                'OII_3726': ('O 2', 3726.0), 'OII_3729': ('O 2', 3728.8),
                'CIII_1909': ('Blnd', 1909.0)}
# lines scanned along the input axes (ARD and monotonicity check)
SCAN_HII = {'SII_6716': ('S 2', 6716.4), 'SII_6731': ('S 2', 6730.8),
            'SIII_9069': ('S 3', 9068.6), 'SIII_9531': ('S 3', 9530.6),
            'OI_6300': ('O 1', 6300.3), 'H_alpha': ('H 1', 6562.8),
            'OIII_5007': ('O 3', 5006.8), 'OII_3726': ('O 2', 3726.0), 'OII_3729': ('O 2', 3728.8)}
