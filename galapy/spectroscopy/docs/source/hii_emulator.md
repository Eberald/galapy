# HII region: training the emulator

CloudIA implements the module `utils/hii/train_emulator_hii.py`, run by the console script `galapy-train-hii`, to
train the **HII emulator**, which replaces CLOUDY inside a fit: for every output family an ensemble of neural networks
predicts the mean and a Sparse Variational Gaussian Process (SVGP) models its residual and gives the sigma (with
`--no-neural`, the SVGP alone). Given the 9 inputs of an HII model, the emulator returns, per solar mass of SSP
formed, the emergent lines, the nebular and grain continua, the transmission, the dust mass, the FUV terms and the
energy fractions of the incident SED, each with its predictive uncertainty, which depends on the input (see
*Calibration of the sigma*). The ionizing continuum (with `--no-neural` the transmission too) is emulated by two
**regime experts**, for optically thick and thin clouds, blended in $f_{\rm esc}$. The decoded outputs obey three
physical constraints by construction: $0 < T \le 1$, grain emission $\le$ nebular continuum, and no flux where CLOUDY
has none below the Lyman limit.

Four more modules complete the emulator:

| Module | Role |
| :--- | :--- |
| `svgp.py` | The SVGP model shared by the HII and PDR sectors, its closed-form prediction and the decoding to physical units. |
| `neural.py` | The neural networks shared by the HII and PDR sectors: training on folds of clouds, residuals for the SVGP, prediction. |
| `hii_emulator.py` | `HIIEmulator`, the inference class: it loads the artifacts and predicts batches of models. |
| `utils/validate_emulator.py` | `galapy-validate-emul`, the validation of a trained emulator on its holdout. |

The constants of the emulators (inputs, families, floors, calibration, validation thresholds) are collected in
`galapy.internal.emulators`, imported as `EMUL`.

!!! warning
    Training and inference need `torch`, `gpytorch` and `scikit-learn`, which are not dependencies of the core of
    GalaPy. The artifacts are always saved on CPU: an emulator trained on a GPU is used without one, and an emulator
    trained on a CPU runs on a GPU (see *On a GPU* below).

---

## Inputs

The training reads the corpus written by [`galapy-merge-h5 --hii`](merge_grid.md), by default
`data/products/hii_grid.h5`. `load_corpus` checks it before using it:

- the root group `units` must be exactly the table `CLOUDY.Points_Units_HII`: a corpus in other units is refused;
- the models flagged `not_converged` are excluded;
- every model must declare `pumping_removed`, with the same value for all of them: a corpus written by an older
  parser, or mixing models with and without the pumping removed, is refused;
- $Q_H$ per $M_\odot$ of every SSP node is recovered from the stored geometric factor,
  $Q_{H,\rm unit} = s_k\, U\, n_H\, c$, and must be the same for all the models of the node (relative spread
  $< 10^{-5}$). The table of the 48 nodes travels inside the artifacts, so the emulator does not need the SSP
  metadata at runtime.

The 9 inputs are `EMUL.INPUT_KEYS_HII`; the two SSP node coordinates enter in $\log_{10}$:

| Input | Meaning | Scale |
| :--- | :--- | :--- |
| `logU` | Ionization parameter at the illuminated face | as stored (dex) |
| `lognH_HII` | Hydrogen density | as stored (dex) |
| `log_zeta_O` | Oxygen abundance relative to GC, $\zeta_O$ | as stored (dex) |
| `z_CMB` | Redshift of the CMB of the run | linear |
| `xi_d` | Dust-to-metal mass ratio | linear |
| `f_esc_meas` | **Measured** escape fraction of the H-ionizing photons | linear |
| `F_star` | Depletion strength $F_*$ (Jenkins 2009) | linear |
| `tau_SSP` | Age of the SSP node | $\log_{10}$ (yr) |
| `Z_star` | Metallicity of the SSP node | $\log_{10}$ |

The emulator is trained on the *measured* escape fraction, not on the target of the sampling: the parser measures
it from the transmitted continuum, and it is the quantity a fit constrains.

**SED descriptors.** When the corpus stores the incident SED of the nodes (`incident/sed_per_Msun`), three
descriptors of the ionizing spectrum of the SSP node are appended to the inputs of the networks and of the GP
(`EMUL.SED_INPUT_KEYS_HII`, `hii_emulator.sed_features`): $\log_{10} Q_{H,\rm unit}$,
$\log_{10} Q({\rm He^0})/Q({\rm H})$ and $\log_{10} Q({\rm He^+})/Q({\rm H})$, looked up like $Q_H$ (nearest
node in `tau_SSP`, linear in `Z_star`). They give the kernel the hardness of the incident spectrum, which
`tau_SSP` and `Z_star` carry only through a table the kernel cannot see. The GP then has 12 inputs;
`--no-sed-inputs` switches them off, and artifacts trained without them still load.

The outputs are split into **families**, `EMUL.FAMILIES_HII`, each trained as one batch of independent SVGPs (on the
residuals of its own networks, section *6-bis*). With the regime experts (`EMUL.REGIME_EXPERTS = True`, the default)
there are 11 of them: `trans` is replaced by its two experts `trans_opaque` and `trans_thin`, and the ionizing
continuum gets the family `lyc` with its two experts (see *Regime experts* below). `EMUL.FAMILIES_HII_SINGLE` is the
list without experts (8 families). With the networks (the default) only `lyc` is split: `EMUL.FAMILIES_HII_NEURAL` has
10 families, with a single `trans`; `--no-neural` keeps `EMUL.FAMILIES_HII`. Without `incident/sed_per_Msun` in the
corpus there is no `energy` family.

| Family | Corpus dataset | Outputs | Compression | Inducing points |
| :--- | :--- | :--- | :--- | :--- |
| `lines` | `lines_emergent/fluxes` | one per line of the list | none | `--inducing-lines` |
| `cont` | `continuum/nebular_emission_per_Msun` | PCA components | PCA | `--inducing` |
| `grain` | `continuum/grain_diag_per_Msun` | PCA components | PCA | `--inducing` |
| `trans_opaque`, `trans_thin` | `continuum/transmission`, emulated as $\log_{10}\tau$, $\tau = -\ln T$, on the models of each regime (a single `trans` with the networks and without experts) | PCA components | PCA | `--inducing` |
| `lyc_opaque`, `lyc_thin` | nebular continuum below the Lyman limit (911.76 Å), floored at $10^{-5}$ of the peak of the whole continuum, on the models of each regime | PCA components | PCA | `--inducing` |
| `dust` | `dust_mass_per_Msun` | 1 | none | `--inducing-lines` |
| `fuv_t` | `T_fuv_hii` | 1 | none | `--inducing-lines` |
| `fuv_n` | `N_fuv_hii` | 1 (offset $10^{-6}$, since it can be 0) | none | `--inducing-lines` |
| `energy` | absorbed and re-emitted fractions of the incident SED, from `incident/sed_per_Msun`, the transmission and the nebular continuum | 2 | none | `--inducing-lines` |

---

## Command Line Interface (CLI)

The command `galapy-train-hii` runs the whole training: split, preprocessing, networks, SVGPs, calibration and artifacts.

### Usage

```text
usage: galapy-train-hii [-h] [--corpus CORPUS] [--out OUT] [--meta META] [--inducing INDUCING]
                        [--inducing-lines INDUCING_LINES] [--var-target VAR_TARGET]
                        [--max-pca-components MAX_PCA_COMPONENTS]
                        [--rel-floor [FAM=]VALUE [[FAM=]VALUE ...]]
                        [--rel-floor-lyc [FAM=]VALUE [[FAM=]VALUE ...]] [--line-targets {ratio,absolute}]
                        [--ratio-floor RATIO_FLOOR] [--size-budget-mib SIZE_BUDGET_MIB] [--epochs EPOCHS]
                        [--batch-size BATCH_SIZE] [--lr LR] [--seed SEED] [--holdout-frac HOLDOUT_FRAC]
                        [--holdout-seed HOLDOUT_SEED] [--eval-every EVAL_EVERY] [--calib-frac CALIB_FRAC]
                        [--calib-families CALIB_FAMILIES] [--calib-quantile CALIB_QUANTILE] [--no-sigma-x]
                        [--no-sed-inputs] [--pca-fit-max PCA_FIT_MAX] [--no-memory-check]
                        [--device {auto,cpu,cuda}] [--checkpoint-dir CHECKPOINT_DIR] [--no-neural]
                        [--nn-folds NN_FOLDS] [--nn-width NN_WIDTH] [--nn-depth NN_DEPTH]
                        [--nn-epochs NN_EPOCHS] [--nn-lr NN_LR] [--nn-batch NN_BATCH]
```

### Options

| Flag | Argument | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | None | Show help message and exit. |
| `--corpus` | `CORPUS` | Merged HII corpus. <br> Default: `data/products/hii_grid.h5`. |
| `--out` | `OUT` | Stem of the artifacts: writes `<stem>_{lines,cont,grain,scalars}.pt`, the transmission (`<stem>_trans.pt`; with `--no-neural` its two experts, `<stem>_trans_opaque.pt` and `<stem>_trans_thin.pt`), `<stem>_lyc.pt` with the two experts of the ionizing continuum, and the companion files. <br> Default: `data/emulators/hii.pt`. |
| `--meta` | `META` | JSON manifest of the training. <br> Default: `data/emulators/hii_meta.json`. |
| `--inducing` | `INDUCING` | Inducing points of the PCA families. <br> Default: `256` with the networks (`EMUL.NN_GP_INDUCING`, the GP models only their residual), `512` with `--no-neural`. |
| `--inducing-lines` | `INDUCING_LINES` | Inducing points of the lines and of the scalars. <br> Default: `256` with the networks (`EMUL.NN_GP_INDUCING`), `512` with `--no-neural` (for the SVGP alone, on 45k models and 60 epochs, 512 lowered the median line error from 0.092 to 0.081 dex, at +5% prediction time with the means only and +25% with the sigma). |
| `--var-target` | `VAR_TARGET` | Variance the PCA components must explain. <br> Default: `0.9999`. |
| `--max-pca-components` | `MAX_PCA_COMPONENTS` | Maximum total of PCA components, shared in proportion within each group of families: those without experts, the opaque experts, the thin experts. <br> Default: `100`. |
| `--rel-floor` | `[FAM=]VALUE ...` | Floor before the $\log_{10}$, relative to the peak of each model; `FAM=VALUE` sets one family, a bare `VALUE` all of them, `0` disables it. For the transmission it only enters the number of PCA components, counted on $\log_{10} T$: the targets are $\log_{10}\tau$, with $\tau$ clipped (`EMUL.TRANS_TAU_RANGE`). <br> Default: `lines=0 cont=1e-10 grain=1e-10 trans=1e-05` (`lines=1e-10` with `--line-targets absolute`). |
| `--rel-floor-lyc` | `[FAM=]VALUE ...` | Relative floor that replaces `--rel-floor` below the Lyman limit (911.76 Å) for the families on the wavelength grid. <br> Default: `cont=1e-05 grain=0 trans=0`. |
| `--line-targets` | `{ratio,absolute}` | Targets of the lines family: ratios to H$\beta$ (see below) or $\log_{10}$ of the fluxes. <br> Default: `ratio`. |
| `--ratio-floor` | `RATIO_FLOOR` | Minimum of $L_i/L_{{\rm H}\beta}$ with `--line-targets ratio` (`0` disables it). <br> Default: `1e-05` (`EMUL.RATIO_FLOOR`). |
| `--size-budget-mib` | `SIZE_BUDGET_MIB` | Maximum size of every artifact file, in MiB. <br> Default: `100`. |
| `--epochs` | `EPOCHS` | Training epochs of every family (the regime experts get more, see *Regime experts*). <br> Default: `60`. |
| `--batch-size` | `BATCH_SIZE` | Mini-batch size. <br> Default: `1024`. |
| `--lr` | `LR` | Learning rate of Adam. <br> Default: `5e-3`. |
| `--seed` | `SEED` | Seed of the training (inducing points, mini-batches). <br> Default: `42`. |
| `--holdout-frac` | `HOLDOUT_FRAC` | Fraction of the **clouds** kept out as holdout. <br> Default: `0.1`. |
| `--holdout-seed` | `HOLDOUT_SEED` | Seed of the holdout split (the calibration split uses `HOLDOUT_SEED + 1`). <br> Default: `42`. |
| `--eval-every` | `EVAL_EVERY` | Epochs between two evaluations on the holdout and on the calibration clouds. <br> Default: `5`. |
| `--calib-frac` | `CALIB_FRAC` | Fraction of **all** the clouds kept out of training, disjoint from the holdout, to calibrate the sigma; `0` disables the calibration, the choice of the best epoch of the SVGP and the removal of the useless PCA components, which use the same clouds. <br> Default: `0.05`. |
| `--calib-families` | `CALIB_FAMILIES` | Comma-separated families whose sigma is calibrated; a base name (`trans`, `lyc`) means both its experts, and the name of an expert means the single family when that family is not split. <br> Default: all the families, `lines,cont,grain,trans_opaque,trans_thin,dust,fuv_t,fuv_n,energy,lyc_opaque,lyc_thin`. |
| `--calib-quantile` | `CALIB_QUANTILE` | Quantile $q$ of $\lvert r\rvert$ of the calibration estimator (`0.5` is the median estimator). <br> Default: `0.90`. |
| `--no-sigma-x` | None | Do not fit the input-dependent sigma $g_k(x)$ on the calibration clouds: only the global scale $s_k$. <br> Default: fitted (`EMUL.SIGMA_X = True`). |
| `--no-sed-inputs` | None | Do not append the SED descriptors of the node to the inputs of the networks and of the GP. <br> Default: appended when the corpus has the incident SED. |
| `--no-neural` | None | Train the SVGP alone, without the network ensemble for the mean (section *6-bis*). <br> Default: neural (`EMUL.NEURAL = True`). |
| `--nn-folds` | `NN_FOLDS` | Networks per family = folds of clouds of the out-of-fold residuals. <br> Default: `5`. |
| `--nn-width` / `--nn-depth` | `NN_WIDTH` / `NN_DEPTH` | Units per hidden layer and hidden layers of every network. <br> Default: `256` / `4`. |
| `--nn-epochs` | `NN_EPOCHS` | Epochs of every network (one-cycle schedule; the networks of a regime expert get the same optimizer steps as the full training, `EMUL.REGIME_EQUAL_STEPS`); the weights kept are those of the best epoch on the stopping set (`EMUL.NN_EARLY_STOP`). <br> Default: `150`. |
| `--nn-lr` / `--nn-batch` | `NN_LR` / `NN_BATCH` | Peak learning rate and batch size of the networks. <br> Default: `2e-3` / `1024`. |
| `--pca-fit-max` | `PCA_FIT_MAX` | Maximum number of training models the PCA of `cont`, `grain` and `trans` is fitted on, drawn at random with `--seed` (`0` = all). Mean, sd and PC scores use every training model. <br> Default: `100000` (`EMUL.PCA_FIT_MAX`). |
| `--no-memory-check` | None | Train even if the estimated peak memory exceeds 85% of the memory available to the job (see *Memory* below). |
| `--device` | `{auto,cpu,cuda}` | Device of the training; `auto` takes the GPU when available. <br> Default: `auto`. |
| `--checkpoint-dir` | `CHECKPOINT_DIR` | Directory of the per-family checkpoints, written at every epoch. If it already holds checkpoints of the same training, the training resumes from them (see *Checkpoints* below); they are removed at the end of a complete run. <br> Default: none (no checkpoints). |

**Memory.** `cont`, `grain` and `trans` (9244 wavelengths each) are kept in the dtype of the corpus (float32); their
mean, sd and PC scores are computed by chunks of `EMUL.PCA_CHUNK` rows, and the PCA is fitted on at most
`--pca-fit-max` models. Before reading the corpus the training estimates its peak memory (`estimate_train_memory`: the
float32 families, plus the training rows of one family and `EMUL.MEM_PCA_COPIES` float64 copies of the rows of its
PCA, or the frozen set of the holdout if it is larger, plus `EMUL.MEM_OVERHEAD`) and stops with an error if it exceeds
`EMUL.MEM_SAFETY` (85%) of the memory of the job (`available_memory`: the smallest of MemAvailable, the cgroup limit
and `SLURM_MEM_PER_NODE`). On 430k models with the PCA on 100k the estimate requires a 160 GB node.

### Examples

Train with the defaults, from the root of the data tree:

```bash
galapy-train-hii
```

Train a variant with more inducing points for the lines and scalars, in its own files, raising the size budget
(the lines file grows as $M^2$: 30 MiB at $M = 256$, 75 MiB at 512):

```bash
galapy-train-hii --inducing-lines 1024 --size-budget-mib 1000 \
    --out data/emulators/hii_L1024.pt --meta data/emulators/hii_L1024_meta.json
```

A long training split over several jobs (walltime): every job runs the same command; the second one redoes the
preprocessing, skips the families already finished and continues the current one from its last epoch:

```bash
galapy-train-hii --checkpoint-dir data/emulators/hii_ckpt
```

On SLURM, submit the same job script twice, the second with `sbatch --dependency=afternotok:$JOB`: it starts only if the
first one did not complete.

---

## From the corpus to the emulator

### 1. Holdout and calibration clouds

The models are split by **cloud**: the 48 SSP nodes of a cloud (same sampled axes, different `tau_SSP`,
`Z_star`) always end on the same side, so the holdout measures the interpolation to new clouds and not between
nodes of a cloud already seen. `holdout_split` averages the three dominant axes (`logU`, `lognH_HII`,
`log_zeta_O`, `EMUL.AXES_DOMINANT_KEYS_HII`) over the nodes of every cloud, assigns each cloud to an octant of
those axes around their medians, and draws the same fraction of clouds in every octant. The split is
deterministic for a given seed.

Two disjoint sets are drawn: the **holdout** (`--holdout-frac` of the clouds), never touched by the training, and
the **calibration** set (`--calib-frac` of all the clouds, drawn among the remaining ones), used only to
calibrate the sigma. The input standardization, $x_z = (x - \bar x)/\sigma_x$, uses every model but the holdout:
it reads the input positions of the calibration set, never its targets.

### 2. The targets

Every family is turned into well-scaled targets before the networks and the GP see it:

$$
\tilde y = \log_{10}\max\!\big(y + o,\ f\big), \qquad
f = \max\!\big(f_{\rm rel}\,\max_\lambda y,\ 10^{-35}\big), \qquad
z = \frac{\tilde y - \mu}{\max(\sigma, 0.01)} ,
$$

with $o$ the offset of the family, $f_{\rm rel}$ the relative floor of the model (row) and $\mu, \sigma$ the
mean and standard deviation of every column over the training models. The floor fixes the depth where a spectrum
goes to zero: a transparent/opaque transition is a jump of $-\log_{10} f_{\rm rel}$ dex, which a stationary
kernel smooths over, so the floor is as high as the physics allows. The continua keep $10^{-10}$ because their radio tail spans many decades, except below
the Lyman limit, where the nebular continuum gets $10^{-5}$ (`--rel-floor-lyc`). The minimum standard deviation of
0.01 dex keeps a nearly constant column from blowing numerical noise up to unit variance. With the networks the
transmission uses 0.3 dex (`EMUL.TRANS_SD_FLOOR`, `sd_floor` of its transform, `trans_sd_floor` in the manifest):
in 70-80% of its cells the cloud is transparent and $\tau$ sits at $\tau_{\min}$ in almost every model, and 0.01 dex
would turn changes of $\sim10^{-5}$ in $T$ into unit-variance targets that the PCA and the networks fit as signal;
the cells with a real spread ($\sim 1$ dex) are scaled as before. `--no-neural` keeps 0.01 dex.

**The transmission as optical depth.** $\log_{10} T$ has no upper bound, and an emulator of it returned $T > 1$
in 4.5% of the holdout cells and in 70% of the models (up to $T = 8.8$). The transmission is therefore emulated as
$\log_{10}\tau$, with $\tau = -\ln T$ clipped to $[10^{-3}, \ln 10^{10}]$ (`EMUL.TRANS_TAU_RANGE`,
`svgp.target_transform`; with the former cap $\ln 10^5$, i.e. $T \ge 10^{-5}$, the Lyman break of the opaque
clouds came out too shallow), and decoded as

$$
T = e^{-\tau} \in (0, 1], \qquad \sigma_T = T\,\sigma_\tau .
$$

$\tau_{\max} = \ln 10^{10}$ is $T \ge 10^{-10}$, zero for any use of an opaque cloud. $\tau_{\min} = 10^{-3}$
($T \le 0.999$, the transparency tolerance of the `Energy` check) because the cells with $T > 0.99$ are noise in
$\log\tau$: a PCA at `--var-target` would need 2064 components, so the transmission keeps the number of components of
$\log_{10} T$ (with its relative floor, `--rel-floor trans`). On the holdout, the cells with $|\Delta T| > 0.1$ went
from 2.2% to 0.10% above 912 Å and from 3.1% to 0.23% below.

The families on the wavelength grid (`cont`, `grain`, `trans` and `lyc`) are then compressed with a PCA. The number of
components of every family is the smallest that explains `--var-target` of the variance; when the total exceeds
`--max-pca-components`, the budget is shared in proportion (`allocate_pca_budget`), separately for the families
without experts, the opaque and the thin experts, which are separate files and are not all evaluated together. The
scores of each component are **whitened**, divided by their standard deviation, so that every GP starts at unit
variance.

### 3. The lines in ratio form

With `--line-targets ratio` (the default) the lines are emulated as ratios, which removes the orders of magnitude
carried by the ionizing photons:

$$
t_{{\rm H}\beta} = \log_{10} L_{{\rm H}\beta} - \log_{10}\!\big[Q_{H,\rm unit}\,(1 - f_{\rm esc})\big], \qquad
t_i = \max\!\Big(\log_{10}\frac{L_i}{L_{{\rm H}\beta}},\ \log_{10} f_{\rm ratio}\Big),
$$

where the scale $Q_{H,\rm unit}(1-f_{\rm esc})$ is analytic, computed from the inputs with the node table
(nearest node in $\tau$, linear in $Z_*$, $1-f_{\rm esc}$ floored at $10^{-4}$), and the same at training and at
inference. The reference line is H$\beta$ at 4862.7 Å (vacuum, `EMUL.RATIO_REF`), which must appear once in the
line list.

The ratio floor $f_{\rm ratio}$ (`--ratio-floor`, default $10^{-5}$) sets the faintest ratio the emulator
follows: below it a line is emulated at the floor. $10^{-5}$ lies below the faintest line ever measured in a
nebular spectrum, about $2\times10^{-5}\,I({\rm H}\beta)$ in the Orion nebula with VLT/UVES (Esteban et al. 2004),
and far below what galaxy spectra reach: about $3\times10^{-3}\,{\rm H}\beta$ in the deepest JWST composite of
$z\sim2$–3 galaxies (Strom et al. 2023), a few $10^{-2}\,{\rm H}\beta$ in single galaxies at $z = 6$–8
(Rai et al. 2026). A lower floor makes the GPs spend their capacity on unobservable ratios spanning many decades:
on the HII holdout, $10^{-10}$ instead of $10^{-4}$ worsened the metal lines above $10^{-3}\,{\rm H}\beta$ by
10–25%.

### 4. The energy family

The `Energy` check compares the energy budget of the emulated spectra with that of the grid, $R = 1 - a + c$,
with the absorbed fraction $a$ and the fraction $c$ re-emitted in the nebular continuum,

$$
a = 1 - \frac{\int T\, L_{\rm inc}\, d\ln\lambda}{\int L_{\rm inc}\, d\ln\lambda}, \qquad
c = \frac{\int L_{\rm cont}\, d\ln\lambda}{\int L_{\rm inc}\, d\ln\lambda},
$$

integrated on the wavelength grid of the incident SED $L_{\rm inc}$ of the node. The family `energy` emulates
$\log_{10}[a/(1-a)]$ (the odds of the absorbed fraction) and $\log_{10}(c/a)$, computed by `energy_targets` with
the integrals of the check (relative difference $6\times10^{-5}$); `predict_batch` returns them as $(a, c)$.

`hii_emulator.apply_constraints` can use them to close the budget exactly: $T \to T^k$, with $k$ from Newton so
that $\int T^k L_{\rm inc} = (1-a)\int L_{\rm inc}$, and $L_{\rm cont} \to s\,L_{\rm cont}$ with $s$ fixed by $c$.
This rescaling is **off** (`EMUL.ENERGY_RESCALE = False`). On the calibration clouds it brings the models within
1% of the budget from 78% to 89%, but it makes the transmission about 10 times worse ($|\Delta T| > 0.1$ in 1.2%
of the cells instead of 0.17%) and the optical continuum 2–3 times worse: a single exponent $k$ cannot correct an
error that has a shape. The transmission as $\tau$ alone already brought the holdout models within 1% of the
budget from 58% to 76%.

### 5. Regime experts

Radiation-bounded (opaque) and density-bounded (thin) HII regions differ in their ionization structure and in the
escape of the Lyman continuum (Pellegrini et al. 2012; Jaskot & Oey 2013): the transmission and the nebular
continuum below 912 Å change regime between them, the other outputs do not. One stationary kernel over both
regimes smooths the transition, and the Lyman break of the emergent spectrum came out wrong for the opaque clouds.
With `EMUL.REGIME_EXPERTS = True`:

- the nebular continuum below the Lyman limit is also a family of its own, `lyc`, so that its PCA is not dominated
  by the optical/IR continuum; it is floored at `EMUL.REL_FLOOR_LYC['cont']` ($10^{-5}$) of the peak of the
  **whole** continuum of the model (an opaque cloud has no flux below 912 Å, so a floor relative to its own peak
  would not exist). `cont` keeps the whole grid;
- every family of `EMUL.REGIME_FAMS` (`trans`, `lyc`; with the networks `EMUL.REGIME_FAMS_NEURAL`, `lyc` only:
  one `trans` with the loss weighted by the PCA variance matches its two experts) is trained as two experts, on the
  models whose input
  `EMUL.REGIME_INPUT` ($f_{\rm esc}$) is in the overlapping ranges of `EMUL.REGIMES`: `opaque` for
  $f_{\rm esc} < 0.10$, `thin` for $f_{\rm esc} > 0.005$. A wider opaque range spreads its inducing points on thin
  clouds and loses accuracy (searched: opaque $< 0.1, 0.2, 0.3$, thin $> 0.02, 0.005$);
- an expert sees fewer models, so with the same epochs it would make fewer optimizer steps: with
  `EMUL.REGIME_EQUAL_STEPS` its epochs are $\text{epochs} \times N_{\rm train} / N_{\rm train, regime}$, and its
  evaluation period scales in the same way (`epochs_per_family` in the manifest); the networks of an expert get the
  same rule on `--nn-epochs` (`nn_epochs_per_family`);
- each expert has its own PCA, its own best checkpoint, and its own calibration, on the models of its regime;
- with fewer than `EMUL.REGIME_MIN_MODELS` (2000) training models in a regime, the experts are switched off for that
  training (single `trans`, no `lyc`).

At prediction time the weight of the opaque expert is a smoothstep in $\log f_{\rm esc}$ over `EMUL.REGIME_BLEND`
$= (0.02, 0.10)$, continuous with its first derivative:

$$
w = 1 - (3t^2 - 2t^3), \qquad t = {\rm clip}\Big(\frac{\ln f_{\rm esc} - \ln 0.02}{\ln 0.10 - \ln 0.02},\ 0,\ 1\Big),
$$

and `blend_regimes` combines the decoded experts: the mean is the weighted geometric mean (log space), and the sigma
is that of the mixture $w\,\mathcal N(m_O, s_O) + (1-w)\,\mathcal N(m_T, s_T)$, which also contains the
disagreement of the experts,

$$
s^2 = w\, s_O^2 + (1-w)\, s_T^2 + w(1-w)(m_O - m_T)^2 .
$$

The `lyc` result then replaces the cells of `cont` below 912 Å. An expert with weight zero on the whole batch is not
evaluated, and in a mixed batch each expert is evaluated only on its rows (`fill_expert_rows`).

On a 45k-model test (same holdout clouds, 60 epochs) the experts left lines, continuum above 912 Å and dust
unchanged, and improved the transmission (cells with $|\Delta T| > 0.1$ from 0.37% to 0.17%, in the opaque clouds from
1.4% to 0.5%), the Lyman break of the emergent spectrum in the transition band (median error from 0.85 to 0.12 dex) and
the energy budget (99th percentile of the deviation from 0.37 to 0.24). One single GP for all the outputs remains
better for lines, continuum and dust: the data shared by the regimes matter more there than the non-stationarity.

### 6. The SVGPs

Every output is an independent SVGP (`svgp.BatchedSVGPS`) on the 12 standardized inputs (9 physical inputs and the
3 SED descriptors), with a linear mean, $m(x) = c + w\cdot x$, and a scaled Matérn-5/2 kernel with one
lengthscale per input (ARD):

$$
k(x, x') = \sigma_f^2 \left(1 + \sqrt5\, r + \tfrac53 r^2\right) e^{-\sqrt5\, r}, \qquad
r^2 = \sum_{d=1}^{12} \frac{(x_d - x'_d)^2}{\ell_d^2} .
$$

The $M$ inducing points are initialized at the k-means centres of the training inputs and then optimized with
the rest. All the outputs of a family are trained together, as one batch, by maximizing the variational ELBO with
Adam on mini-batches, with a cosine decay of the learning rate from `--lr` to 5% of it (`EMUL.LR_MIN_FACTOR`).
Adam and not AdamW: the default weight decay of AdamW (0.01) shrinks every parameter of the GP towards 0 at each
step (variational mean and Cholesky factor, inducing points, hyperparameters), which a GP has no reason for. The log reports, every `--eval-every` epochs, the score on the holdout in the GP space,
with the predictive variance (latent plus likelihood noise), as the emulator predicts:

```text
[hii-train] TE epoch  250/250  rmse_z 0.5087 (constant predictor 0.9894, good << it)  explained 73.6%  cov68 0.423 (calibrated 0.68)
```

`rmse_z` is the RMSE over all the outputs of the family, the *constant predictor* is the RMSE of predicting the
training mean ($z = 0$), and `explained` is $1 - {\rm MSE}/{\rm MSE}_{\rm const}$, an $R^2$ averaged over the outputs
with equal weight. `cov68` is the fraction of holdout values within $1\sigma$, before the calibration. With the
networks the targets of the SVGP are their residuals, so the *constant predictor* is the error of the networks alone
and `explained` the fraction of their residual variance that the GP recovers: a value near 0 is expected, and the
scores of networks + GP are printed at the end of the family (section *6-bis*).

For the PCA families the whitening gives the same weight to the first component, which carries most of the
spectrum, and to the last ones, which carry almost nothing and are close to noise. At the end of each PCA family
the training therefore prints the holdout score of **every** component and the explained variance **weighted**
by the variance each component carries in the spectrum:

$$
{\rm explained_w} = 1 - \frac{\sum_k s_k^2\, {\rm MSE}_k}{\sum_k s_k^2\, {\rm MSE}_{{\rm const},k}} ,
$$

with $s_k$ the standard deviation of the scores of component $k$. Since the components are orthonormal, it is the
fraction of the spectral variance (within the retained components) that the emulator reproduces. With the networks
both refer to their residual, as in the log above. On the HII pilot, with the SVGP alone, the poorly predicted last
components of the nebular continuum pull the equal-weight score down to 73%, while they carry almost none of the
spectrum:

```text
[hii-train] holdout per PC, cont: rmse_z (constant predictor ~1), explained, share of the spectral variance carried by the PC
[hii-train]   PC   1  rmse_z 0.0337  explained  99.89%  variance share  87.862%
[hii-train]   PC   2  rmse_z 0.0864  explained  99.27%  variance share   6.627%
...
[hii-train]   PC  37  rmse_z 0.7221  explained  46.59%  variance share   0.001%
[hii-train] cont: explained 73.3% (equal weight per PC), 99.59% (weighted by the variance of each PC)
```

**Checkpoints.** With `--checkpoint-dir`, every family writes at the end of each epoch a checkpoint
`<dir>/<family>.pt` (model, likelihood, optimizer, schedule, best state, histories, random state), to a temporary file
then renamed, so that a kill during the write leaves the previous checkpoint intact. A training started again with the
same settings recomputes the preprocessing (deterministic), skips the families already finished and continues the
current one from its last epoch, with the same result as an uninterrupted run. A fingerprint (number of models and
outputs, $M$, epochs, batch, sums of the targets) stops a resume on other data or settings: the checkpoint is then
ignored. The checkpoint of the networks (`<fam>_nn.pt`, section *6-bis*) has no fingerprint and is always reused:
start from an empty directory when the data, the split or the `--nn-*` settings change. The checkpoints are removed at
the end of a complete training.

Every `--eval-every` epochs the training also scores the family on the calibration clouds and keeps a copy of the best
state; at the end the family goes back to it (`best checkpoint on the calibration clouds: epoch ...`). Then, in the
PCA families, the components that the emulator (the GP, or networks + GP) does not predict better than their mean on
the calibration clouds (explained $\le 0$, `EMUL.PC_MIN_EXPLAINED`) are removed (`drop_pcs`): their variance, with the
variance of the components the PCA left out, becomes a residual variance per wavelength that the decoding adds to the
sigma. In the training on 430k models (without experts) this removed 13 of the 44 components of the transmission, the
noisy last ones, and none of the continua.

### 6-bis. Neural networks for the mean, SVGP on the residuals

Measured on the 430k corpus (60 epochs, $M = 512$), the SVGP alone **underfits**: in every family its rmse on the
training rows equals the one on the holdout (ratio 0.86–1.12), so more data do not help it (50k → 430k models moved
the lines by 4%) and more inducing points help little (−13% per doubling of $M$, at ×4 memory and sigma cost). A
small multilayer perceptron trained on the same targets is 3–5 times more accurate (holdout [N II] 6584: 0.061 → 0.012
dex). Every family is therefore **neural** (`EMUL.NEURAL`):

$$
y_k(x) = R_k(x) + f_k(x), \qquad R = \frac1K\sum_{j=1}^{K} \mathrm{NN}_j(x), \qquad f_k \sim \text{SVGP on } y_k - R_k(x),
$$

in the same space of the GP targets (standardized log targets, line ratios, whitened PCA scores), so preprocessing,
decoding, experts, constraints and validation are unchanged: `svgp.fast_predict` adds the mean of the networks to the
mean of the GP. The training of a family (module `galapy.spectroscopy.neural`):

1. the training clouds are dealt in $K$ folds (`--nn-folds`, all the models of a cloud in the same fold);
2. network $j$ (`--nn-depth` hidden layers of `--nn-width` units, SiLU, AdamW with a one-cycle learning rate) is
   trained on the clouds outside fold $j$, with early stopping on fold $j$ itself (`EMUL.NN_EARLY_STOP = 'fold'`,
   clouds it never sees; `'calib'` stops on the calibration clouds), so the calibration clouds are seen by no
   network. The loss is the MSE of the targets; in the families of `EMUL.NN_LOSS_WEIGHTED` (`cont`, `grain`,
   `trans`) every PCA component is weighted by its variance, ${\rm score\_sd}_k^2$ (normalized to mean 1), so the
   loss is the error of the z-scored spectrum and not of the whitened scores; lines, scalars and the `lyc` experts
   keep equal weights;
3. every training model gets the prediction of the network that has not seen it (**out-of-fold**): on its own rows a
   network errs about half as much as on new models, and a GP trained on in-sample residuals would give a sigma that
   is too small;
4. the SVGP is trained, checked, pruned of its useless PCs and calibrated on the out-of-fold residuals: every score of
   the log (`rmse_z`, coverage, $s_k$, $\sigma(x)$) is the one of the neural. A PC is kept if the neural predicts it
   better than its mean against the original targets; the `explained` of the holdout history is the one of the
   residual, the scores of the neural are in the manifest, `neural.per_family`: holdout rmse and explained variance of
   the networks (`rmse_z_te_networks`, `explained_te_networks`) and of networks + GP (`rmse_z_te_networks_gp`,
   `explained_te_networks_gp`), and the same errors with the weights of the loss (`rmse_w_te_*`) for the families of
   `EMUL.NN_LOSS_WEIGHTED`;
5. the $K$ networks travel in the artifact (`families[<fam>]['nn']`, ~4.4 MB per family at 5 × 4×256); their mean is
   the prediction, their spread an uncertainty of the networks (`HIIEmulator.latent_uncertainty`, the acquisition of
   the active learning together with the calibrated variance of the GP). On the calibration clouds the log and the
   configuration (`calib_ensemble`) give the identity MSE of one network = MSE of their mean + spread among them,
   and $\sqrt{{\rm mean}/{\rm one}}$, the $s_k$ expected since the GP learns the out-of-fold residuals of one
   network and the prediction uses the mean.

The sigma of a neural family is the calibrated sigma of its GP, which models the residual and grows away from the
data; the closed-form updates of the active learning (conjugate posterior of the inducing variables) apply unchanged
to that GP. With `--checkpoint-dir` the ensemble of every family is saved (`<fam>_nn.pt`), so a resumed job trains
the GP on the same residuals.

**Fewer inducing points for the GP of the residuals**. With the networks the GP models only their residual
(in the integration test its mean moved the holdout rmse_z of the lines from 0.0963 to 0.0961): its job is the sigma,
and by default it has $M = 256$ inducing points (`EMUL.NN_GP_INDUCING`) instead of 512. The sigma costs $O(M^2)$ per
output and the training $O(M^3 + BM^2)$ per step, so the GP trains ~5 times faster (~11 h instead of ~53 h on the
430k corpus). Prediction speed (`predict_batch`, laptop, 8 threads; the production artifact with the GP cut to $M$
and random networks of the right size, a timing only):

| galaxies per second | 1 galaxy per call, sigma | means only | 8 galaxies per call, sigma | means only |
|---|---|---|---|---|
| SVGP alone, $M = 512$ | 59 | 229 | 134 | 248 |
| networks + GP, $M = 512$ | 49 | 121 | 123 | 210 |
| networks + GP, $M = 256$ (default) | 76 | 127 | 173 | 261 |
| networks + GP, $M = 128$ | 92 | 133 | 194 | 276 |

With the means only the networks dominate the cost (their ~40 MB of weights do not fit in the CPU cache at one
galaxy per call). `--inducing` / `--inducing-lines` override the default; the calibration of the sigma (check
`Calibr.`) decides whether 128 is enough.

### 7. Calibration of the sigma

The SVGP sigma is not guaranteed to be honest, and it enters the likelihood of a fit as model error at every
evaluation. After each family, the training computes one scale factor $s_k$ per output from the normalized
residuals $r = (y - \mu)/\sigma$ on the calibration clouds:

$$
s_k = \frac{{\rm quantile}_q\big(\lvert r_{ik}\rvert\big)}{\Phi^{-1}\!\big(\tfrac{1+q}{2}\big)}, \qquad s_k \ge 0.1 ,
$$

and stores it in the artifact; at prediction time the variance is multiplied by $s_k^2$. The residuals have heavy
tails, so no single factor gives both 68% of the points within $1\sigma$ and 95% within $1.96\sigma$. The median
estimator ($q = 0.5$) fixes the core but leaves the tails overconfident (on the HII holdout, `cov95` 0.80–0.89 and
up to 3% beyond $5\sigma$); $q = 0.95$ gives `cov95` $= 0.95$ in every family and 0.1–0.6% beyond
$5\sigma$, with a conservative core (`cov68` 0.77–0.91). For a model error, an overconfident tail biases the
posterior while a conservative core only widens it. The default is $q = 0.90$: on the 430k artifact
(60 epochs, regime experts) $q = 0.95$ gave holdout `cov95` 0.954–0.966 and `lyc_opaque` failed the check with
`cov68` 0.856 (half of its rows have the LyC at the training floor, predicted almost exactly, so the 95% quantile of
the other half widened the core); refitted with $q = 0.90$ on the same calibration clouds every family is in the bands,
`cov95` 0.946–0.954 and `cov68` 0.70–0.79.

The sigma is that of a new CLOUDY model, not of the latent function: the predictive variance includes the noise
$\sigma_n^2$ of the Gaussian likelihood learned with the GP, and the calibration is estimated on latent + noise.
With the noise the raw sigma is slightly wide (holdout `cov95` 0.97–0.99), so $s_k$ may go below 1, down to
`EMUL.SIGMA_SCALE_MIN_NOISE` $= 0.1$ (artifacts without the noise keep $s_k \ge 1$). The log reports the effect
on the holdout:

```text
[hii-train] sigma calibration cont: s_k median 0.93, max 1.10 | holdout cov95 0.966 -> 0.956 (target 0.95), cov68 0.827 -> 0.795, |r|>5 0.001 -> 0.001
```

**Input-dependent sigma.** A global $s_k$ corrects the average over the input space, not regions where the
emulator is locally worse. In the trained families 77–90% of the predictive variance is the likelihood noise, a
constant, so $\sigma_{\rm GP}$ is almost the same for every model, while the errors depend strongly on the inputs
(transmission: rms of $r$ from 0.4 at low $\log U$ to 2.4 at high $\log U$). A constant sigma over input-dependent
errors gives the apparent heavy tails: calibrated on `cov95`, `cov68` stays at 0.80–0.92. The training therefore
fits, after each family (`fit_sigma_x`, `EMUL.SIGMA_X`),

$$
\sigma_k(x) = s_k\, \sigma_{{\rm GP},k}(x)\, e^{g_k(x)/2}, \qquad
g_k(x) = \beta_k \cdot \phi(x), \qquad \phi = [1,\ x_d,\ x_d x_{d'}]_{d \le d'} ,
$$

a quadratic polynomial of the 12 standardized inputs (91 terms, `svgp.sigma_x_features`). If the residual is
Gaussian with the true sigma, $\log r^2 = \log(\sigma_k^2/\sigma_{\rm GP}^2) + \log\chi^2_1$, so $g_k$ is a ridge
regression of $\log r^2 + 1.27$ on $\phi(x)$ (1.27 removes the mean of $\log\chi^2_1$). The inputs are clipped to
the box of the calibration inputs, so the polynomial never extrapolates (out of the domain the growth of the sigma is
left to the GP), and $g_k$ is clipped to $\pm 4.6$ (`EMUL.SIGMA_X_LOG_CLIP`: the sigma changes at most by a factor
10). The global $s_k$ is then computed as above on the corrected residuals $r\,e^{-g/2}$.

The models of one cloud are correlated, so ~1000 calibration models of ~40 clouds are ~40 independent points for 91
coefficients: with a fixed small ridge $g_k$ fits the calibration clouds and narrows the sigma too much on new ones
(holdout `cov95` 0.82 instead of 0.95 on a small expert). The ridge of every output is therefore chosen by
cross-validation over clouds (`EMUL.SIGMA_X_CV_FOLDS` = 5 folds, grid `EMUL.SIGMA_X_RIDGE_GRID` $\times N$), and
$s_k$ is computed on the out-of-fold $g_k$, so the target coverage holds on clouds the fit has not seen. With fewer than
`EMUL.SIGMA_X_MIN_POINTS` (10) models per coefficient no $g_k$ is fitted and only $s_k$ is kept; `--no-sigma-x`
switches it off. $g_k$ is stored in the preprocessing (`prep['sigma_x']`), and artifacts without it predict as
before. The log line of the calibration adds the spread of the factor $e^{g/2}$ on the holdout:

```text
[hii-train] sigma calibration lines: s_k median 1.17, max 1.50 | holdout cov95 0.982 -> 0.951 (target 0.95), cov68 0.921 -> 0.749, |r|>5 0.002 -> 0.001 | sigma(x) factor p5/p50/p95 0.10/0.38/1.00
```

The calibration makes the tails rarer without removing them.

---

## Inference: `HIIEmulator`

`HIIEmulator().load(stem)` reads the artifact files (lines, cont, grain, scalars, the single trans or its two experts,
and lyc when present), rebuilds the SVGPs, stacks the weights of the networks (`neural.nn_cache`) and precomputes, for
every family, the quantities that do not depend on the input (`svgp.predictive_cache`): with $L$ the Cholesky factor of
$K_{ZZ}$, $m$ and $S$ the variational mean and covariance,

$$
\mu(x) = R(x) + k_{xZ}\, L^{-T} m + c + w\cdot x, \qquad
\sigma^2(x) = \big[\sigma_f^2 + k_{xZ}\, L^{-T}(S - I)\,L^{-1} k_{Zx} + \sigma_n^2\big]\, s_k^2\, e^{g_k(x)} ,
$$

with $R(x)$ the mean of the networks (absent with `--no-neural`),
so a prediction (`svgp.fast_predict`) costs two products with cached matrices instead of a pass through gpytorch.
`svgp.decode` then brings mean and variance back to physical units: it undoes the whitening and the PCA (the
variance of a wavelength is $\sum_k C_{k\lambda}^2\, s_k^2\, \sigma_k^2$, here with $s_k$ the standard deviation of the
scores, plus the residual variance outside the components), the ratio form (the variance of a line
adds that of H$\beta$), the z-score and the $\log_{10}$, with $\sigma_y = \ln 10\; y\; \sigma_{\log y}$, and for the transmission
$T = e^{-\tau}$. The inducing points in units of the lengthscales, their squared norms and the squared PCA
components are cached once at load; `fast_predict(..., with_var=False)` skips the variance.

### Constraints of the decoding

After the decoding, `predict_batch` blends the regime experts into `trans` and `cont` (`blend_regimes`) and applies
the physical constraints on the outputs in physical units:

| Constraint | Where | What it does |
| :--- | :--- | :--- |
| $0 < T \le 1$ | `svgp.decode` | by construction, $T = e^{-\tau}$ |
| grain $\le$ continuum | `apply_constraints` | grain = min(grain, continuum): the grain emission is part of the nebular continuum (in CLOUDY grain > continuum only in 0.28% of the cells, by noise, at most 1.1×), while the two independent GPs gave grain > continuum in 4.8% of the holdout cells |
| no flux at the LyC floor | `zero_lyc_floor` | below 912 Å the nebular continuum is trained with the floor $10^{-5}$ of the peak (CLOUDY zeros included), so where CLOUDY has no flux the emulator returns the floor (median emulated/floor 0.98); the cells below 1.5 × the floor (`EMUL.LYC_ZERO_FACTOR`) are set to 0, then grain $\le$ continuum again |
| energy budget (off) | `apply_constraints` | $T \to T^k$ and $L_{\rm cont} \to s\,L_{\rm cont}$ from the `energy` family, only with `EMUL.ENERGY_RESCALE = True` (see the energy family) |

On the holdout the zeroing removes 93% of the cells at the floor and 0.7% of the cells with real flux (above
twice the floor), losing at most $10^{-5}$ of the continuum energy in 99% of the models; the median error of the
continuum below 912 Å goes from 0.145 to 0.132 dex. The sigma of a zeroed cell is kept. A lower floor is not an
alternative: with $10^{-10}$ below 912 Å the error there was twice as large (p50 0.39 instead of 0.18 dex).

### Prediction

`predict_batch(theta)` takes a batch of inputs in the order of `EMUL.INPUT_KEYS_HII`, with `tau_SSP` and `Z_star`
in $\log_{10}$, and returns numpy arrays:

| Key | Content | Shape |
| :--- | :--- | :--- |
| `lines_emergent` | (mean, sigma) of the line luminosities [${\rm erg\,s^{-1}\,M_\odot^{-1}}$] | `(N, n_lines)` each |
| `continuum_nebular` | (mean, sigma) of the nebular continuum, $\nu L_\nu$ [${\rm erg\,s^{-1}\,M_\odot^{-1}}$] | `(N, n_wave)` each |
| `continuum_grain` | (mean, sigma) of the grain continuum | `(N, n_wave)` each |
| `transmission` | (mean, sigma) of the transmission | `(N, n_wave)` each |
| `dust_mass_cloud` | (mean, sigma) of the dust mass [$M_\odot\,M_\odot^{-1}$] | `(N,)` each |
| `T_fuv_hii` | FUV transmittance (mean) | `(N,)` |
| `N_fuv_hii` | FUV own emission over incident (mean) | `(N,)` |
| `energy_fractions` | (mean, sigma) of $(a, c)$: absorbed fraction of the incident energy and fraction re-emitted in the nebular continuum | `(N, 2)` each |
| `lines_below_floor` | `True` where the emulated $L_i/L_{{\rm H}\beta}$ is below 1.5 × the ratio floor (`EMUL.LINE_FLOOR_FLAG_FACTOR`): the line is at the floor of the training and the true value can be anything lower. Do not use these lines, or use them as upper limits | `(N, n_lines)`, bool |

`lines_below_floor` flags 98% of the holdout lines that CLOUDY puts below the ratio floor and 0.002% of those above
twice the floor. `predict_batch(theta, with_sigma=False)` returns the same means with sigma `None`, 3–4 times faster
with the SVGP alone and 1.5–2 times with the networks (table of section *6-bis*): for a sampler whose likelihood does
not use the emulator sigma. With networks, `predict_batch(theta, gp=False)` returns the mean of the networks alone,
the fastest mode: no GP of the residual (neither its correction of the mean nor the sigma, which is `None`), with the
same decoding, experts, constraints and domain check. On the first networks + SVGP artifact (430k models, 8192 holdout
models) lines, continuum and dust come out as with networks + GP within $10^{-4}$ dex, while the transmission loses
the correction of its GP (cells with $\lvert\Delta T\rvert > 0.1$ from 0.15% to 0.22%); at 8 threads, one galaxy per
call, it makes 176 galaxies/s against 128 with the means only and 78 with the sigma (277, 223 and 119 at batch 64).
The check `NN only` measures this cost on every artifact. An artifact trained with `--no-neural` has no networks, and
`gp=False` raises `ValueError`.

Every input must be inside the training domain and `tau_SSP` must sit on a node of the grid (within $10^{-4}$ dex),
otherwise `ValueError`; `Z_star` is interpolated
linearly between nodes, as GalaPy does for the CSP. The wavelength grid, the line names and their vacuum
wavelengths are attributes of the instance (`wave_grid`, `line_names`, `line_wavelengths_rest`).

**On a GPU.** `HIIEmulator().load(stem, device='auto')` puts the emulator on the GPU when there is one, otherwise on
the CPU; `device='cuda'` asks for it, and the default is the CPU (a sampler that forks its workers cannot use CUDA in
them). Networks, GP and decoding (inverse PCA, powers of 10, blend of the experts, constraints) all run on the GPU, the
decoding in float64 as on the CPU; only the lookups of the SSP nodes stay on the CPU. The outputs are the same numpy
arrays, copied back at the end of the call; with `predict_batch(theta, to_numpy=False)` they stay on the GPU as
tensors, for a likelihood computed there. The CPU and the GPU agree within a small fraction of the sigma (check `GPU`):
the networks and the GP run in float32, whose rounding depends on the device. A GPU pays off on large batches: one
galaxy (8 rows) is mostly the launch of many small operations. With `EMUL.ENERGY_RESCALE` (default `False`) the
decoding stays on the CPU.

!!! note "Speed"
    One galaxy spectrum needs the 8 `tau_SSP` nodes, i.e. a batch of 8 rows. The cost of a call is dominated by
    reading the cached matrices ($d \times M \times M$ per family) from memory, so up to some size a larger batch
    costs much less than proportionally: a sampler that evaluates several points of the parameter space per call
    (e.g. nautilus with `vectorized=True`, emcee with `vectorize=True`) gains about a factor 2–3. The decoding
    products run in torch, not numpy: two thread pools (torch OpenMP and numpy OpenBLAS) alternating on the same
    cores oversubscribe them, and made a batch of 8 at 8 threads 8 times slower than with a single pool. The
    variance cost grows as $M^2$: a larger $M$ is paid at every evaluation of a fit. With 8 threads on an
    8-core laptop CPU (AMD Ryzen 7 8845HS), one galaxy (batch 8) takes about 12 ms with sigma and 5 ms with
    `with_sigma=False` (emulator trained on 430k models, without experts, lines at $M = 256$). The experts add
    about 50% on batches that mix the regimes (both experts evaluated, on their rows only), and lines and scalars
    at $M = 512$ add 5% with the means only and 25% with the sigma (45k-model test). The sigma is the dominant
    cost: `with_sigma=False` is 3–4 times faster, while $M$ changes the time by tens of percent. These times are of
    the SVGP alone; those with the networks are in the table of section *6-bis*.

---

## Validating the emulator

The command `galapy-validate-emul` runs the checks of a sector on the holdout written by the training, and
writes a JSON and a Markdown report.

### Usage

```text
usage: galapy-validate-emul [-h] --sector {hii,pdr} [--emulator EMULATOR] [--meta META] [--corpus CORPUS]
                            [--holdout HOLDOUT] [--report REPORT] [--markdown MARKDOWN]
                            [--max-points MAX_POINTS] [--n-ks N_KS] [--noise-diagnostic]
                            [--midnode-corpus MIDNODE_CORPUS] [--seed SEED] [--strict]
                            [--tp-threads TP_THREADS [TP_THREADS ...]]
                            [--tp-batches TP_BATCHES [TP_BATCHES ...]] [--tp-min-time TP_MIN_TIME]
                            [--checks CHECKS]
```

### Options

| Flag | Argument | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | None | Show help message and exit. |
| `--sector` | `{hii,pdr}` | Sector of the emulator; only `hii` is implemented for now. **(Required)** |
| `--emulator` | `EMULATOR` | Stem of the artifacts. <br> Default: `data/emulators/<sector>`. |
| `--meta` | `META` | Manifest of the training. <br> Default: `<stem>_meta.json`. |
| `--corpus` | `CORPUS` | Corpus the emulator was trained on. <br> Default: `data/products/<sector>_grid.h5`. |
| `--holdout` | `HOLDOUT` | Holdout keys written by the training. <br> Default: `<stem>_holdout.json`. |
| `--report` | `REPORT` | JSON report. <br> Default: `data/validation/report_emulator_<sector>.json`. |
| `--markdown` | `MARKDOWN` | Markdown report. <br> Default: the JSON path with suffix `.md`. |
| `--max-points` | `MAX_POINTS` | Holdout points evaluated, a random subset when the holdout is larger (`0` = all). <br> Default: `8192`. |
| `--n-ks` | `N_KS` | Residuals per output in the (informative) KS test. <br> Default: `1000`. |
| `--noise-diagnostic` | None | Also report the coverage with the likelihood noise added to the latent variance (only for old artifacts, whose sigma does not include it already). |
| `--midnode-corpus` | `MIDNODE_CORPUS` | Corpus of CLOUDY runs with `Z_star` between the nodes, for `Midnodes`. |
| `--seed` | `SEED` | Seed of the subsets drawn by the checks. <br> Default: `0`. |
| `--strict` | None | A blocking check in `SKIP` also fails the validation. |
| `--tp-threads` | `TP_THREADS ...` | Torch thread counts of the throughput grid. <br> Default: 1, 2, 4, 8 and all the available CPUs. |
| `--tp-batches` | `TP_BATCHES ...` | Rows per call of the throughput grid. <br> Default: `8 16 32 64 128`. |
| `--tp-min-time` | `TP_MIN_TIME` | Seconds of measurement per configuration of the throughput grid. <br> Default: `0.5`. |
| `--checks`, `--gates` | `CHECKS` | Run only these checks, comma-separated ids (quote ids with spaces). <br> Default: all the checks of the sector. |

### Statuses and report

Every check ends in `PASS`, `FAIL`, `SKIP` (an input is missing, the detail says which), `INFO` (a measurement
reported without a criterion) or `ERROR` (the check raised; the error and the tail of the traceback are reported). The
validation exits with status `1` if a blocking check ends in `FAIL` or `ERROR`, or in `SKIP` under `--strict`. The
JSON report records the emulator, the corpus, the holdout, the summary of the statuses and, for every check (key
`gates`), its status, blocking flag, title, duration and a detail with the numbers behind the verdict. The Markdown
report shows a summary table (`Check`, `State`, `Blocking`, `Description`, `Summary`), the tables of the checks that
produce them (the throughput grid) and the full JSON of the details.

### The checks

| Check | Blocking | Property tested | Criterion |
| :--- | :---: | :--- | :--- |
| `crit_l` | | Accuracy of the critical lines (H$\alpha$, H$\beta$, [O III] 5007, [N II] 6584, [O II] 3726, 3729, C III] 1909) | worst RMSE of $\log_{10}$, on the holdout lines above $10^{-3}\,{\rm H}\beta$, $< \log_{10}1.20 = 0.0792$ dex (`EMUL.CRIT_LINE_MAX_DEX`); a warning for every line above $\log_{10}1.05 = 0.0212$ dex |
| `OIII r` | | [O III] 4959/5007 of the emulator equals that of CLOUDY for the same model, which the independent GPs do not impose | median deviation from the CLOUDY ratio of the model $< 2\%$, on the points with [O III] 5007 $\ge 10^{-3}\,{\rm H}\beta$; the outliers ($> 2\%$) are reported: fraction, rate in the quintiles of every input, 10 worst models |
| `Balmer` | | H$\alpha$/H$\beta$ follows Case B | median within 5% of 2.86, for $\log U = -3 \pm 0.25$, $z_{\rm CMB} \le 1$ |
| `Calibr.` | yes | The calibrated sigma is honest | in every family `cov95` in $[0.90, 0.99]$ (`EMUL.COV95_RANGE`) and `cov68` in $[0.62, 0.82]$ (`EMUL.COV68_MIN`, `EMUL.COV68_MAX`); a regime expert on the holdout models of its regime; the 90% interval of both over a bootstrap of the clouds is reported (`cov68_ci90`, `cov95_ci90`) |
| `Trans.` | | The emulated transmission against the grid | reported (status `INFO`): fraction of the cells with $\lvert\Delta T\rvert > 0.1$, mean $\lvert\Delta T\rvert$ 912 Å–1 µm, $\lvert\Delta\langle T\rangle\rvert$ 504–912 Å, largest $\lvert\Delta T\rvert$ per model, overall and in the $f_{\rm esc}$ bins of the experts |
| `Energy` | | The emulated transmission and continuum close the energy budget of the incident SED as the grid does | $\ge 95\%$ of (up to 2048) points within 5% of the grid (the fraction within 1% is reported), and $-10^{-3} \le T \le 1 + 10^{-3}$ |
| `Dust` | | Accuracy of the dust mass and its Strömgren scaling $M_d \propto (1 - f_{\rm esc})\,\xi_d\, m_Z\, Q_H / n_H$ | RMSE $< \log_{10}1.10 = 0.0414$ dex, and the fraction of points within 0.2 dex of the scaling at most 0.02 below that of CLOUDY on the same models (CLOUDY itself follows it in about 80% of the models) |
| `OOD` | | Inputs outside the training domain are rejected | `predict_batch` raises `ValueError` for every input moved 0.25 domain widths below or above the training domain, and accepts the in-domain models; the growth of the sigma out of the domain (median sigma at 0.25, 0.5, 1, 2 widths) is reported |
| `Th.put` | | Speed on CPU | reported (status `INFO`, no threshold): galaxies/s with the sigma, with the means only and, with networks, with the networks alone (`gp=False`), on the grid threads × batch |
| `NN only` | | Accuracy of the networks alone | reported (status `INFO`; `SKIP` without networks): critical and median line RMSE, continuum bands, transmission and dust mass of `predict_batch(gp=False)` next to networks + GP, both against CLOUDY |
| `Size` | | Size of the artifacts and memory at runtime | every file within the size budget of the training, and peak RSS $\le 2$ GiB to load the emulator and predict 20 batches of 8 |
| `ARD` | | The response to the inputs is physical | SVGP alone: $\ell_{F_*}$ / median $\ell$ of `logU`, `lognH_HII`, `log_zeta_O` $\le 10$ for the sulfur lines; with the networks (the GP models only their residual, its lengthscales are the smoothness of the residual, not a relevance): every global trend of S II/H$\alpha$, S III/H$\alpha$, O I/H$\alpha$, O32, N II/H$\alpha$ on every input within $0.05 + 0.10\,\lvert b_{\rm CLOUDY}\rvert$ dex of the CLOUDY one on the same holdout models (trends and local sensitivities reported in both modes); in $\ge 90\%$ of the scans (200 holdout points) S II/H$\alpha$ and S III/H$\alpha$ decrease with $F_*$, O32 increases and S II/H$\alpha$, O I/H$\alpha$ decrease with $f_{\rm esc}$ ($\xi_d$ reported); a step that touches a line at the training floor of the ratios (`lines_below_floor`) is not graded |
| `Bins` | | Accuracy and calibration in every age node | `Calibr.` passes in every `tau_SSP` node; a node where `crit_l` fails (worst critical line above 20%) gives a warning |
| `Midnodes` | | Interpolation in `Z_star` between the nodes | KS $p > 0.05$ of the line residuals and RMSE $\le 1.5\times$ that of the holdout (needs `--midnode-corpus`) |
| `GPU` | | Same predictions on GPU and CPU | $\lvert$GPU $-$ CPU$\rvert \le 0.2\sigma$ for every output on 64 points (1% of the value as $\sigma$ for the outputs without it), and at most $10^{-4}$ of the cells zero on one device only (`SKIP` without a GPU) |

The checks decode the transmission, the continua and the energy fractions together, with the constraints of
`predict_batch` (`HIIEmulator.physical_constrained`). The criterion of `Calibr.` matches the estimator of the training: with heavy-tailed residuals a calibrated `cov95`
comes with a conservative `cov68` (about 0.79–0.80 with a global $s_k$ only), so `cov68` has a band, with an upper
bound that a too conservative core fails. The ARD scans use 200 holdout points: with 20, one non-monotone trace moved
the fraction by 0.05 and the check flipped between holdouts of the same emulator. In CLOUDY the emergent
[O III] 4959/5007 is not exactly the atomic one (escape probability and continuous absorption at each line), so
`OIII r` compares with the CLOUDY ratio of the same model (median 0.346, scatter 0.16% in the corpus); the worst
emulated models are those with weak [O III] ($10^{-3}$–$10^{-2}\,{\rm H}\beta$), where the error comes from the single
lines and not from their ratio. A Kolmogorov-Smirnov test of the residuals
against $\mathcal N(0,1)$ per output is still reported, as information: with thousands of heavy-tailed residuals it
rejects gaussianity for any sigma.

Warnings of a check (e.g. the critical lines above 5% in `crit_l`) are printed below its status in the log and
appended to its summary in the report. The artifact stores the training domain (min–max of the
training rows of every physical input, `extras['domain']`) and `HIIEmulator.predict_batch` raises `ValueError`, naming
the inputs, for any row outside it (slack `EMUL.DOMAIN_REL_TOL` = $10^{-3}$ of the range): out of the domain the GP
sigma does not grow reliably (for `lyc_opaque` the latent variance is the same at two domain widths), so an
extrapolation would come with a wrong sigma.

`Th.put` measures `predict_batch` on a grid of torch thread counts and batch sizes, in galaxies per second, with the
sigma and with the means only, and prints it to the log as well as to the report; the asterisk marks one galaxy per
call (batch 8) at the reference threads. The layout is the one below (the table with the sigma, measured on an older
artifact); the tables of the means only and of the milliseconds per call, and with the networks a line for the networks
alone, follow:

```text
[emul-val]   Throughput: <n> CPUs available; 1 galaxy = 8 rows (one per tau_SSP node), batch B = rows per call = B/8 galaxies; * = 1 galaxy per call at 8 threads.
[emul-val]   Galaxies per second, with sigma
[emul-val]    threads |    B=8   B=16   B=32   B=64  B=128
[emul-val]   ---------+-----------------------------------
[emul-val]          1 |     33     56     73     84     75
[emul-val]          4 |     77    119    166    183    165
[emul-val]          8 |    89*    140    202    219    187
...
[emul-val]   Best with sigma: 219 galaxies/s (1752 rows/s) with 8 threads and batch 64
```

The grid is meant to be run on the machine of the fits, to choose threads and batch when the emulator is used in
a sampler. Thread counts beyond the physical cores are usually slower. `Size` measures the memory in a fresh
process, from its own peak (`VmHWM`): `ru_maxrss` of a child started by fork+exec would also count the peak of the
validation process.

---

## Output Structure and File Formats

### 1. The artifacts

From the stem `<stem>` of `--out`:

| File | Content |
| :--- | :--- |
| `<stem>_lines.pt`, `<stem>_cont.pt`, `<stem>_grain.pt`, `<stem>_trans.pt` | State of the SVGPs, of the likelihood and of the networks (`nn`) of one family, plus the shared `extras`. With the experts of the transmission (`--no-neural`) there is no `<stem>_trans.pt`. |
| `<stem>_trans_opaque.pt`, `<stem>_trans_thin.pt` | Only with `--no-neural`: the two experts of the transmission, one per file (each about as large as the single `trans`). |
| `<stem>_lyc.pt` | The two experts of the ionizing continuum, `lyc_opaque` and `lyc_thin` (absent when a regime has too few models). |
| `<stem>_scalars.pt` | The scalar families `dust`, `fuv_t`, `fuv_n` and `energy`. |
| `<stem>_holdout.json` | Keys of the holdout models, number of models and clouds, fraction, seed, stratification axes, corpus. |
| `<stem>_calib.json` | Keys of the calibration models, in the same format (absent with `--calib-frac 0`). |
| `<stem>_gate_set_frozen.npz` | Frozen subset of the holdout (inputs, targets in the GP space and in physical units, families and widths; without the regime experts), to compare a refined emulator with the base one without the corpus (`acceptance_gates`). |

The `extras` carry everything inference needs: input standardization, input keys and $\log_{10}$ inputs, node table of
$Q_{H,\rm unit}$, line names and vacuum wavelengths, wavelength grid, training domain (`domain`), and per family the
preprocessing (`<fam>_prep`: means, standard deviations, floors, PCA components and score deviations, ratio form,
calibration scales `sigma_scale` and the input-dependent sigma `sigma_x`), the ELBO and holdout histories, the best
epoch, the scores of the networks (`<fam>_neural`) and, for the PCA families, the per-component holdout scores; with
the experts, `regimes` (input, ranges and blend window used by the emulator). Every file is checked against
`--size-budget-mib`.

### 2. The manifest `--meta`

The JSON manifest records the configuration and the outcome of the training: number of models; holdout (file, frozen
set, fraction, seed, number of training and holdout models, final holdout score of every family with the raw sigma,
weighted explained variance of the PCA families, both on the residuals of the networks when they are used); sigma
calibration (file, fraction, number of models, families, estimator and quantile, the input-dependent sigma, and per
family the median and maximum $s_k$ with the holdout `cov68`, `cov95` and fraction beyond $5\sigma$ before and after);
the regime experts (`regimes`) and the epochs of every family (`epochs_per_family`, and `nn_epochs_per_family` for the
networks), with the epoch of the model kept (`best_epoch`); the settings and the holdout scores of the networks
(`neural.per_family`, `null` with `--no-neural`); input keys and their training range (`x_min`, `x_max`, used by `OOD`
and `ARD`); inducing points; artifact paths and the $\Delta M$ each file could still take within the budget; floors
(`sd_floor`, `trans_sd_floor`), line targets and ratio floor, PCA settings and removed components (`dropped_pcs`); the
constraints of the decoding (`constraints`: target of the transmission and $\tau$ range, energy family, $k$ range,
grain $\le$ continuum, energy rescaling); the map $T_{\rm FUV} \to$ FUV tilt fitted on the corpus (`tilt_from_tfuv`:
$\Delta_{\rm tilt} = a\,L + b\,L^2$ with $L = -\log_{10} T_{\rm FUV}$, its rms and number of models; the same
dictionary is in the artifact and in `HIIEmulator.tilt_from_tfuv`, and the PDR derives its $\beta$ from it); epochs,
batch, learning rate, seed, timing and device; and the outputs of every family.

### 3. Failure modes

The messages are prefixed with `[hii-train]`, `[hii-emulator]` or `[emul-val]`:

| Error | Cause |
| :--- | :--- |
| `ValueError: [hii-train] No grid points found in the corpus file` | The corpus holds no `grid_point_*` group: the fragments were not merged. |
| `ValueError: [hii-train] Units mismatch in the corpus file` | The corpus was not written with the current units table (`CLOUDY.Points_Units_HII`): parse and merge it again. |
| `ValueError: [hii-train] ... without pumping removed` | A model comes from a parser that did not remove the continuum pumping. |
| `ValueError: [hii-train] ... pumping removed for some models and not for others` | The corpus mixes fragments of different parser versions. |
| `ValueError: [hii-train] node (...): Q_H values are not consistent` | The models of an SSP node disagree on $Q_{H,\rm unit}$: the grid mixes SED extractions. |
| `ValueError: [hii-train] reference line ('h 1', 4862.7) not found once in the line list` | H$\beta$ is missing from the line list (or repeated): use another list, or `--line-targets absolute`. |
| `ValueError: [hii-train] --calib-frac ... too large with --holdout-frac ...` | Holdout and calibration together leave no clouds for training. |
| `ValueError: [hii-train] --calib-families: unknown families` / `--rel-floor...: unknown family` | A family name is not one of `EMUL.FAMILIES_HII` (or a base name of the experts, `trans`, `lyc`). |
| `SystemExit: [hii-train] ERROR: estimated peak memory ...` | The estimate exceeds 85% of the memory of the job: lower `--pca-fit-max`, use a larger node, or `--no-memory-check`. |
| `SystemExit: [hii-train] Files exceeding the size budget` | An artifact is larger than `--size-budget-mib` (e.g. a larger $M$): raise the budget. |
| `FileNotFoundError: [hii-emulator] None of the files ... exist` | The stem does not point to a complete set of artifacts. |
| `ValueError: [hii-emulator] ... rows outside the training domain` | An input of `predict_batch` is outside the range of the training models: the message names it. |
| `ValueError: gp=False needs a family with networks` | `predict_batch(gp=False)` on an artifact trained with `--no-neural`. |
| `ValueError: [hii-emulator] log10 tau_SSP ... out of nodes range` | An input age is not a node of the grid. |
| `ValueError: [hii-emulator] Q_H, unit absent for the requested node` | The corpus did not cover all the 48 nodes. |
| `RuntimeError: footprint subprocess failed` | The process of `Size` could not load the emulator; its error follows. |

---

# Python API

::: galapy.spectroscopy.utils.hii.train_emulator_hii.main
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.train_emulator_hii.load_corpus
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.train_emulator_hii.preprocess_targets
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.train_emulator_hii.allocate_pca_budget
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.train_emulator_hii.train_family
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.train_emulator_hii.report_per_pc
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.HIIEmulator
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.apply_constraints
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.zero_lyc_floor
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.lines_below_floor
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.regime_weight
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.blend_regimes
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.fill_expert_rows
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.hii_emulator.sed_features
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.neural.train_nn_ensemble
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.neural.fit_family_networks
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.neural.nn_predict
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.neural.neural_scores
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.BatchedSVGPS
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.predictive_cache
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.fast_predict
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.sigma_x_features
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.decode
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.target_transform
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.svgp.lines_to_ratio
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.main
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.holdout_split
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.calibration_scale
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.fit_sigma_x
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.sigma_x_factor
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.calibration
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.throughput
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.footprint
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.validate_emulator.acceptance_gates
    options:
      show_root_heading: true
      show_source: false

### Example Code

```python
import json
import numpy as np
from galapy.spectroscopy.hii_emulator import HIIEmulator

# load the emulator (CPU) and predict the 8 age nodes of one HII model
emu = HIIEmulator().load('data/emulators/hii')
print(emu.input_keys)                       # logU, lognH_HII, log_zeta_O, z_CMB, xi_d, f_esc_meas, F_star, tau_SSP, Z_star
taus = [1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 7e7, 1e8]
theta = np.array([[-2.5, 2.0, -0.3, 0.0, 0.4, 0.1, 0.5, np.log10(t), np.log10(0.004)] for t in taus])
out = emu.predict_batch(theta)

L_lines, sig_lines = out['lines_emergent']      # (8, n_lines), erg/s per Msun of SSP
L_neb, sig_neb = out['continuum_nebular']       # (8, n_wave), on emu.wave_grid
T, sig_T = out['transmission']                  # 0 < T <= 1
a, c = out['energy_fractions'][0].T             # absorbed and re-emitted fractions of the incident energy
L_lines = np.where(out['lines_below_floor'], np.nan, L_lines)   # lines at the ratio floor: not reliable
fast = emu.predict_batch(theta, with_sigma=False)                # means only, sigma None, faster
names = [' '.join(str(n).split()) for n in emu.line_names]
j = [i for i, (n, w) in enumerate(zip(names, emu.line_wavelengths_rest)) if n == 'H 1' and abs(w - 4862.7) < 1][0]
print('H-beta per Msun:', L_lines[:, j], '+-', sig_lines[:, j])

# the training manifest: holdout score and calibration of every family
meta = json.load(open('data/emulators/hii_meta.json'))
print(meta['holdout']['final']['lines'], meta['holdout']['explained_weighted'])
print({f: (d['holdout_cov95_after'], d['s_median']) for f, d in meta['sigma_calibration']['per_family'].items()})
```
