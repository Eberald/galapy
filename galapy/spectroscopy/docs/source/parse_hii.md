# HII region: parsing the CLOUDY models

CloudIA implements the module `utils/hii/parse_one_hii.py` to turn the working directory of **one** CLOUDY run
into **one** HDF5 fragment, `<job_id>.h5`. The parser reads the saves of the model and rescales them from the
per-unit-area outputs of CLOUDY to quantities per solar mass of SSP formed. Along the way it computes the
diagnostics of the run: measured escape fraction, FUV transmittance, energy and reprocessing budgets and dust
mass.

The parser is normally not called by hand. [`galapy-run-cloudy-hii`](run_hii.md) runs it in the same worker,
right after each successful CLOUDY run, and `--parse-only` re-runs it on existing working directories. It can
also be called standalone, to debug a single model or as a separate step of a pipeline.

The fragments of a grid are then merged into a single corpus file by `galapy-merge-h5 --hii`.

!!! warning
    Only **successful** runs are parsed: the working directory must hold `converged.flag` and no `RUN_FAILED`
    marker (see [Running CLOUDY](run_hii.md#3-running-cloudy)). Non-converged models and models with CLOUDY
    warnings are parsed and flagged.

---

## Inputs

The parser combines three sources, all resolved from the `job_id`, i.e. the **name of the working directory**:

| Source | Path | What is read |
| :--- | :--- | :--- |
| Working directory | `data/hii/work/<job_id>/` | Outcome markers, the CLOUDY saves `hii_<job_id>.*`, the deck `hii_<job_id>.in` and the table SED it reads, `SED/<sed_file>`. |
| Job specification | `--spec`, i.e. `hii_grid_spec.h5` | The row of the job: the 7 sampled axes plus `tau_SSP`, `Z_star`. |
| SSP metadata | `--ssp-meta`, i.e. `ssp_metadata.json` | $Q_H$ per $M_\odot$ (`Qh_unit`) of the SSP node `(tau_SSP, Z_star)`. |

The job is looked up in the spec through an index `job_id → row`, built once per process and cached
(`spec_index`). Under `galapy-run-cloudy-hii` a worker therefore reads the `job_id` column only once, however
many models it parses. A duplicated `job_id` in the spec raises `ValueError`. A job that is not part of the spec
raises `KeyError`.

The SSP node is matched on the exact `(tau_SSP, Z_star)` pair. The spec and the metadata must therefore come from
the same `galapy-sed-cloudy-extract` run.

The table SED is the file the run actually read: its name comes from the `table SED "..."` command of the deck
(`staged_sed`, with `run_core.sed_referenced_by`), and the runner stages it into `<workdir>/SED/` before the run.
When the node of `--ssp-meta` carries `sed_file`, it must be the same name: $Q_H$ (hence $s_k$) and the stored
incident SED then come from the same file.

Of the saves written by the deck, four are parsed, plus the pump list when present and the table SED:

| File | Content | Parsed by |
| :--- | :--- | :--- |
| `hii_<job_id>.con` | Continuum: $\lambda$ plus the components below, in $\nu F_\nu$ [${\rm erg\,cm^{-2}\,s^{-1}}$] | `parse_cloudy_con` |
| `hii_<job_id>.con_grain` | Grain emissivity of the last zone: $\lambda$, graphite, silicates, total | `parse_cloudy_cong` |
| `hii_<job_id>.lines` | Emergent absolute line intensities [${\rm erg\,cm^{-2}\,s^{-1}}$] | `parse_cloudy_linelist` |
| `hii_<job_id>.pump` | Intrinsic intensities of the pumped lines (blends and single lines), of their components and of their `Pump` entries (optional) | `remove_pumping` |
| `hii_<job_id>.dusa` | Dust mass density per zone, and the depth of the zones | `integrate_grain_abundance`, `zone_edges` |
| `SED/<sed_file>` | Incident stellar SED: $\lambda$ [Å], $\nu L_\nu$ [${\rm erg\,s^{-1}}$] per $1\,M_\odot$ of SSP | `parse_table_sed` |

`hii_<job_id>.grain_temp` is saved for diagnostics only, and is not read.

!!! note "Units, verified on the CLOUDY C25.00 source"
    The deck sets the field with `ionization parameter` and no radius (*intensity case*), so every output is
    **per cm² of the illuminated face** (`zone_startend.cpp`: "intensity per unit inner cloud area").

    | Output | Units | Source |
    | :--- | :--- | :--- |
    | `save continuum`, columns 2–9 | $\nu F_\nu$ [${\rm erg\,cm^{-2}\,s^{-1}}$] | `save_do.cpp`, `flxCell` |
    | `save continuum ... units angstrom`, column 1 | Å, **vacuum** | `energy.cpp`, `angstromVac` |
    | `save continuum grain` | emissivity of the **last zone** [${\rm erg\,cm^{-3}\,s^{-1}}$], same mesh and order as the continuum | `save_do.cpp`, branch `CONG` |
    | `save line list ... absolute` | ${\rm erg\,cm^{-2}\,s^{-1}}$ into $4\pi$, **linear** | `cddrive.cpp`, `cdLine_ip` |
    | wavelength in the line labels | Å/µm/cm, **air** above 2000 Å, vacuum below | `cddefines.cpp`, `t_wavl::sprt_wl` |
    | `save grain abundance` | ${\rm g\,cm^{-3}}$ per zone, depth in cm | `save_do.cpp`, branch `DUSA` |
    | `CMB z` | adds $4\pi\nu B_\nu(2.725\,(1+z)\,{\rm K})$ to the incident column | `parse_CMB.cpp` |

---

## Command Line Interface (CLI)

The module has no console script: it is run as a module.

### Usage

```text
usage: python -m galapy.spectroscopy.utils.hii.parse_one_hii [-h] [--spec SPEC] [--ssp-meta SSP_META]
                                                             [--out OUT]
                                                             workdir
```

### Options

| Flag | Argument | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | None | Show help message and exit. |
| `workdir` | `WORKDIR` | Working directory of a single job, e.g. `data/hii/work/<job_id>`. Its name is the `job_id`. **(Required)** |
| `--spec` | `SPEC` | Job specification produced by `galapy-gen-lhs-hii`. <br> Default: `data/grids/hii/hii_grid_spec.h5`. |
| `--ssp-meta` | `SSP_META` | `ssp_metadata.json` written by `galapy-sed-cloudy-extract`. <br> Default: `data/cloudy_seds/ssp_metadata.json`. |
| `--out` | `OUT` | Output fragment, as a file or a directory, see below. <br> Default: `data/hii/parsed`. |

`--out` is interpreted by `resolve_out`:

- an **existing directory**, or a path **without extension** (like the default `data/hii/parsed`), is a
  directory, and the fragment is written to `<out>/<job_id>.h5`;
- anything else is the **file** to write, e.g. `<job_id>.h5`, or `<job_id>.h5.part` for a batch script that
  renames the file itself once done.

Missing parent directories are created.

### Example

Parse a single model into the default fragment directory:

```bash
python -m galapy.spectroscopy.utils.hii.parse_one_hii data/hii/work/00042_003_02
```

The same, for a grid staged elsewhere, writing to an explicit file:

```bash
python -m galapy.spectroscopy.utils.hii.parse_one_hii /scratch/hii/work/00042_003_02 \
    --spec /scratch/grids/hii_grid_spec.h5 --ssp-meta /scratch/seds/ssp_metadata.json \
    --out /scratch/hii/parsed/00042_003_02.h5
```

---

## From the CLOUDY outputs to the physical quantities

### 1. The run check

`require_successful_run` is called **before** any number is read:

- a missing `converged.flag` raises `FileNotFoundError`, since the convergence of the run is unknown;
- a `RUN_FAILED` marker raises `RuntimeError`, reporting the reason stored in the marker;
- otherwise the flag gives the convergence status (`0` means not converged), stored as the attribute
  `not_converged` of the fragment;
- the `WARNINGS` marker, written by the runner when CLOUDY ended with warnings, is stored as the attribute
  `cloudy_warnings`. The working directories are transient, so the fragment is where this information survives.

### 2. The continuum

`parse_cloudy_con` reads five columns of `save continuum` (1-based indices, CLOUDY header names in brackets):

| Column | Symbol | Content |
| :--- | :--- | :--- |
| 1 [`nu`] | $\lambda$ | Wavelength in Å, in vacuum (the deck saves with `units angstrom`). |
| 2 [`incident`] | ${\rm col}_2$ | Incident field: the SED and the CMB of the run. |
| 3 [`trans`] | ${\rm col}_3$ | Transmitted SED: the incident one attenuated by the cloud, with no diffuse emission. |
| 4 [`DiffOut`] | ${\rm col}_4$ | Diffuse outward emission of the cloud: gas and grains, lines included. |
| 9 [`outlin`] | ${\rm col}_9$ | Outward line emission only. |

The wavelength column must be strictly monotonic, otherwise the file is rejected. The integrals below are
computed with the trapezoidal rule, on the wavelength grid reversed into increasing $\lambda$.

### 3. The geometric factor $s_k$

The deck fixes the incident field through the `ionization parameter`, so CLOUDY returns every output **per unit
area** of the illuminated face. The flux of ionizing photons there is $\Phi_H = U\, n_{\rm H}\, c$. For the SSP
node $k = (\tau_{\rm SSP}, Z_*)$, of ionizing photon rate $Q_{H,k}$ per $1\,M_\odot$ formed, the area that
receives exactly that rate is

$$
s_k = \frac{Q_{H,k}(1\,M_\odot)}{U\, n_{\rm H}\, c} \qquad [{\rm cm^2}\,M_\odot^{-1}]
$$

computed by `s_k_factor` from `logU`, `lognH_HII` and `Qh_unit` [photons ${\rm s^{-1}}\,M_\odot^{-1}$]. Multiplying
any per-${\rm cm^2}$ output by $s_k$ turns it into a luminosity (or a mass) **per $1\,M_\odot$ of SSP formed**, the
normalization of the GalaPy SSP libraries. $s_k$ is stored in the fragment, so every per-$M_\odot$ quantity can be
brought back to the per-${\rm cm^2}$ units of CLOUDY.

### 4. Derived quantities

**Nebular continuum.** The diffuse emission without the lines,

$$
L^{\rm neb}_\lambda = \left({\rm col}_4 - {\rm col}_9\right) s_k
\qquad [{\rm erg\,s^{-1}}\ (\nu L_\nu)\ {\rm per}\ M_\odot]
$$

The lines are removed here because they are stored separately, as integrated fluxes. Two corrections follow.

*Line-dominated cells.* CLOUDY prints the columns with 4 significant digits. In a cell where a line dominates,
${\rm col}_4 - {\rm col}_9$ falls below that precision and is numerical noise (or negative). The cells with
${\rm col}_9 > 0$ and ${\rm col}_4 - {\rm col}_9 \le 10^{-3}\,{\rm col}_4$ are therefore treated as holes and
filled by linear interpolation in $\ln L^{\rm neb}$ vs $\ln\lambda$ from the other cells with
$L^{\rm neb} > 0$.

*Diffuse Lyman continuum.* With `sphere` (closed geometry) CLOUDY counts all the diffuse emission in the
outward beam (Hazy 1 §9.11, p. 113): each zone puts both halves of its emission in the outward beam, which is then
attenuated by the rest of the cloud (`zone_startend.cpp`, `outwrd = 1`; `rt_continuum.cpp`, `ConEmitOut`), so
${\rm col}_4 = 2\,O_\lambda$, twice the outward half. In a closed shell the inward half $R_\lambda$ crosses the
central cavity and then the whole far side, with transmission $T_\lambda = {\rm col}_3/{\rm col}_2$: the emergent
continuum is $O_\lambda + R_\lambda T_\lambda$. In thin clouds $R_\lambda \simeq O_\lambda$, in opaque ones
$R_\lambda T_\lambda \ll O_\lambda$; in both limits, below the H threshold $\lambda < 911.76$ Å
(`CONST.LyLimit`),

$$
L^{\rm neb}_\lambda \to L^{\rm neb}_\lambda \,\frac{1 + T_\lambda}{2},
\qquad \lambda < 911.76\ {\rm Å}
$$

cell by cell ($T_\lambda = 1$, no correction, where ${\rm col}_2 = 0$); the emission at $\lambda \ge 911.76$ Å
is left untouched. On 60 grid models (20 per bin $f_{\rm esc} < 0.02$, $0.02-0.10$, $\ge 0.10$), each also run as
an open slab to get $R_\lambda$ (reflected continuum ${\rm col}_6 - {\rm col}_8$ minus the albedo times
${\rm col}_2$, Hazy 1 §16.42.8, p. 201 and §16.42.21, p. 206), the rule recovers
${\rm col}_4/2 + R_\lambda T_\lambda$ in the 850-912 Å band within 0.012 dex in the two lower bins and 0.06 dex
above 0.10; the escaping H-ionizing photons (transmitted plus nebular) within 0.011 dex. The rule
$2T_\lambda/(1+T_\lambda)$ misses by 0.3-19 dex (median of the bins). The open slab is not a closed-shell
reference by itself: without the diffuse field of the far side the ionization front often does not cross the
column (open $f_{\rm esc}$ below a tenth of the closed one in 14 of the 40 models with $f_{\rm esc} < 0.10$). The
diagnostics below are computed on the raw columns, before this correction.

**Transmission.** The fraction of the incident SED that crosses the cloud,

$$
T(\lambda) = \frac{{\rm col}_3}{{\rm col}_2}
$$

set to $1$ wherever ${\rm col}_2 = 0$ (`support_safe_ratio`). Since $T$ is meaningful only where there is an
incident field, the wavelength range with ${\rm col}_2 > 0$ is stored as `sed_support_A`.

**Measured escape fraction.** The ratio between transmitted and incident radiation below the Lyman limit,
$\lambda < 911.6$ Å (`CONST.LymanA`):

$$
f_{\rm esc}^{\rm meas} = \frac{\int_{\lambda < 911.6} {\rm col}_3\, d\lambda}{\int_{\lambda < 911.6} {\rm col}_2\, d\lambda}
$$

Since ${\rm col}_n$ is $\nu F_\nu = \lambda F_\lambda$, $\int \nu F_\nu\, d\lambda = hc \int (F_\lambda / h\nu)\, d\lambda$
is proportional to the photon rate. $f_{\rm esc}^{\rm meas}$ is therefore the escape fraction of ionizing
**photons**, with no further weighting. It is clipped to $[0, 1]$, and set to $0$ when the grid has no point
below the Lyman limit. Compared with `f_esc_target`, the value used by `galapy-gen-lhs-hii` to set the stopping
column density, it measures how well the Strömgren stopping criterion reproduces the target.

**FUV terms.** Over the Habing band, $6$–$13.6$ eV, i.e. $911.76 \le \lambda \le 2066$ Å
(`CONST.FUV_Lo_A`, `CONST.FUV_Hi_A`), `fuv_transmittance_hii` computes

$$
T_{\rm FUV} = \frac{\int_{\rm FUV} {\rm col}_3\, d\ln\lambda}{\int_{\rm FUV} {\rm col}_2\, d\ln\lambda},
\qquad
N_{\rm FUV} = \frac{\int_{\rm FUV} {\rm col}_4\, d\ln\lambda}{\int_{\rm FUV} {\rm col}_2\, d\ln\lambda}
$$

$T_{\rm FUV}$, clipped to $[0, 1]$, is the fraction of the stellar FUV field that crosses the ionized layer.
$N_{\rm FUV} \ge 0$ is the FUV emission of the ionized gas itself (two-photon continuum, Ly$\alpha$), in units of
the incident field. Both are set to $0$ when the band is empty or not illuminated. Together they describe the
FUV field reaching the photodissociation region behind the HII region.

Both are ratios of **energy** fluxes ($\int \nu F_\nu\, d\ln\lambda = \int F_\lambda\, d\lambda$), unlike
$f_{\rm esc}^{\rm meas}$: they correct $G_0$, an energy flux in the Habing band (the PDR deck imposes
$\int F_\nu\, d\nu$ over 6–13.6 eV), and the PDR must receive the energy that the ionized layer transmits.

**Energy budget.** The relative mismatch between the incident energy and the energy that leaves the cloud,
computed by `energy_balance`:

$$
\epsilon = \frac{\left| I_2 - (I_3 + I_4) \right|}{I_2^{\star}},
\qquad
I_n = \int {\rm col}_n\, d\ln\lambda = \int F_{\lambda,n}\, d\lambda,
\qquad
I_2^{\star} = \int_{\lambda < 10\,\mu{\rm m}} {\rm col}_2\, d\ln\lambda
$$

with $I_2$, $I_3$, $I_4$ integrated over the full wavelength grid, and stored as `energy_balance_rel`. The
integral is taken in $d\ln\lambda$ because $\int \nu F_\nu\, d\lambda$, the weighting of $f_{\rm esc}^{\rm meas}$,
counts **photons**. Photon number is not conserved: the dust re-emits every absorbed UV photon as many IR
photons, so a photon budget would never close. $\epsilon$ is `NaN` if the reference energy is zero.

The reference $I_2^{\star}$ is the **stellar** incident energy. With `CMB z_CMB` the incident column also holds
$4\pi\nu B_\nu(T_{\rm CMB})$, which in many models carries more energy than the SED: referred to the whole $I_2$,
the imbalance would measure the CMB, which balances itself, and stay blind to a double-counted stellar
component. The split at $10\,\mu$m (`CLOUDY.Stellar_Max_A`) is exact enough for this: below it the CMB of every
$z_{\rm CMB} \le 12$ carries $\sim 3\times10^{-14}$ of its energy, above it the SSP nodes carry at most $1.3\%$ of
theirs. The weight of the CMB is stored as

$$
\texttt{cmb\_incident\_ratio} = \frac{\int_{\lambda \ge 10\,\mu{\rm m}} {\rm col}_2\, d\ln\lambda}{I_2^{\star}}
$$

In the models where it is large, the print precision of CLOUDY ($3$ decimals) sets the floor of $\epsilon$:
the grid validation grades the energy budget only below a threshold of this ratio.

**Reprocessing budget.** `reprocessing_budget` compares the energy the cloud emits with the energy it absorbs,
over the full grid:

$$
E_n = \int {\rm col}_n\, d\ln\lambda,
\qquad
E_{\rm abs} = E_2 - E_3
$$

$$
\texttt{reprocessing\_excess} = \frac{E_4 - E_{\rm abs}}{E_{\rm abs}},
\qquad
\texttt{absorbed\_fraction} = \frac{E_{\rm abs}}{E_2},
\qquad
\texttt{lyc\_emit\_fraction} = \frac{E_4(\lambda < 911.76\ {\rm Å})}{E_{\rm abs}}
$$

`reprocessing_excess` is signed: it is $0$ for a cloud that re-emits exactly what it absorbs, and positive when
it emits more, as with `sphere`, where the gas also absorbs the diffuse field of the far side of the shell
(Hazy 1 §9.11, p. 113), energy not counted in ${\rm col}_2$. `absorbed_fraction` is the share
of the incident energy (SED and CMB) absorbed by the cloud, and `lyc_emit_fraction` the diffuse Lyman continuum
emitted, before the $(1+T_\lambda)/2$ correction, in units of the absorbed energy. If $E_{\rm abs} \le 0$ the three
values are `NaN`, $0$, `NaN`. They are stored as attributes, as diagnostics only.

!!! warning "The CMB in the per-$M_\odot$ outputs"
    The CMB is a field per unit area that does not scale with the stellar mass, while $s_k$ scales everything per
    $M_\odot$. The incident column ${\rm col}_2$ is neither stored nor emulated (the stored incident SED is the
    table SED file, with no CMB): through it the CMB only reaches the diagnostics (`energy_balance_rel`,
    `cmb_incident_ratio`, `sed_support_A`). It cancels in
    `continuum/transmission` (the same transmission of the medium for SED and CMB, pure absorption), and it is
    negligible in $f_{\rm esc}^{\rm meas}$, $T_{\rm FUV}$ and $N_{\rm FUV}$ (below 2066 Å).

    The emulated quantities are touched only through the **own emission**: the grains re-emit the CMB they
    absorb, and CLOUDY includes it in ${\rm col}_4$. The observed continuum is the contrast against the
    background, $I_{\rm obs}(\lambda) = I_{\rm emitted}(\lambda) - (1 - T(\lambda))\, 4\pi\nu B_\nu(T_{\rm CMB})$.
    On the pilot grid this correction is below $10^{-3}$ of the own emission in most models, a few per cent at
    high $z$ and intermediate $U n_{\rm H}$, and 33–37% of the far-IR energy (above 50 µm) at $z \approx 9$–10
    with $n_{\rm H} \approx 1$–3 cm⁻³. How to subtract it (da Cunha et al. 2013) is an open modelling decision.

**Dust mass.** `integrate_grain_abundance` sums the dust mass density $\rho_{d,k}$ of each zone (the `total`
column of `save grain abundance`, in ${\rm g\,cm^{-3}}$) times the zone thickness $\Delta r_k$:

$$
\Sigma_d = \sum_k \rho_{d,k}\, \Delta r_k \quad [{\rm g\,cm^{-2}}],
\qquad
M_d = \frac{\Sigma_d\, s_k}{M_\odot} \quad [M_\odot\ {\rm per}\ M_\odot\ {\rm of\ SSP\ formed}]
$$

The first column of the file is the depth of the **middle** of each zone, $r_k$. `zone_edges` rebuilds the zone
boundaries from it, starting at the illuminated face:

$$
e_0 = 0, \qquad e_k = \frac{r_{k-1} + r_k}{2} \quad (0 < k < N), \qquad e_N = 2\, r_{N-1} - e_{N-1},
$$

so that $\Delta r_k = e_{k+1} - e_k$ and the last edge is the thickness of the cloud. The exact recurrence
$e_{k+1} = 2 r_k - e_k$ is not used: it accumulates the print rounding of $r_k$ with alternating sign, and in the thin
zones at the ionization front the edges stop increasing (about 4% of the HII pilot). With a single zone the edges
$[0, 2 r_0]$ are exact. Depths that are not positive and strictly increasing raise `ValueError`. Unlike a trapezoidal
integral over $r_k$, the sum covers the whole cloud, the half-zones at the two faces included.

The file is validated strictly: its header must start with `#Depth` and end with `total`, it must contain at
least one zone, and the depth must be strictly increasing. A non-increasing depth means that several iterations
were concatenated, i.e. the deck lost its `last` keyword, and the integral would be overestimated.

**Lines.** `parse_cloudy_linelist` reads the `column` format of `save line list`, one line per row: label,
wavelength with its unit, intensity. The label is rebuilt by joining its tokens with a single space, so the
CLOUDY label `H  1` is stored as `H 1`. The wavelength is converted to Å (`m` for µm: $\times 10^4$; `c` for cm:
$\times 10^8$; `A` or no unit: $\times 1$); a trailing `?` after the wavelength (e.g.
`1234.5A?`) is accepted and dropped. A negative intensity raises `ValueError`. A row starting with `iteration` restarts the
list, so only the last iteration is kept. The intensities, `absolute` and `emergent`, are multiplied by $s_k$.
The lines follow the order of `hii_lines.dat`, i.e. of the master list (see [Line list](line_list.md)).

**Continuum pumping.** When the run saved `hii_<job_id>.pump` (see
[Line list](line_list.md#pumped-resonance-blends)), `remove_pumping` removes from each pumped line the share due
to continuum pumping, before the scaling by $s_k$. The pump file is a sequence of groups: the master-list entry (a
blend, or the line itself), then each component and its `Pump` entry, all as **intrinsic** intensities. For each
line $b$:

$$
F_b^{\rm emergent} \to F_b^{\rm emergent} \left(1 - \frac{\sum_c I_c^{\rm Pump}}{\sum_c I_c}\right)
$$

where $c$ runs over its components (a single line is its own component), $I_c$ is the intrinsic intensity of the
component and $I_c^{\rm Pump}$ that of its `Pump` entry; the factor is floored at 0, since the print rounding of a
fully pumped line can make the `Pump` entry exceed it. A line of `hii_lines.dat` is matched to the head of a group
by its label (case and inner spaces ignored) and the wavelength rounded to $0.1$ Å. The other lines, and those
with zero intrinsic intensity, are left as they are. When neither the pump file nor
`hii_pump.dat` is in the working directory, the lines are stored as CLOUDY computes them, pumping included; if
`hii_pump.dat` was staged, the missing pump file raises `FileNotFoundError`. The attribute `pumping_removed` records
which of the two happened.

CLOUDY prints the line wavelengths in **air** above 2000 Å (far-IR and radio lines included) and in vacuum
below, while the continuum mesh is in vacuum. The printed values are stored as they are, since they identify the
line (Decision 15), and `air_to_vacuum_A` converts them to vacuum with the same formula CLOUDY uses
(`t_wavl::p_wlAirVac`, Peck & Reeder 1972): H$\alpha$ $6562.80 \to 6564.61$ Å. The vacuum values are the ones to
place the lines on the continuum mesh, or to compare with an observed wavelength.

**Incident SED.** `parse_table_sed` reads the table SED file of the run, as written by
[`galapy-sed-cloudy-extract`](ssp_extraction.md): $\lambda$ in Å, strictly increasing, and $\nu L_\nu$ in
${\rm erg\,s^{-1}}$ per $1\,M_\odot$ of SSP formed. It is stored **as it is, on its own wavelength grid**
(`incident/wave_grid`): no CMB, no $s_k$ (the file is already per $M_\odot$), no rebinning on the CLOUDY mesh.
The columns are read as `extract_spectra.cloudy_sed_QH` reads them to compute `Qh_unit`. The file is validated:
the keywords `nuFnu units Angstroms` must be on its first data row and its header must declare the normalization
`per 1 Msun`, otherwise the stored units would be false.

CLOUDY reads these wavelengths in vacuum (`Energy::set`, $\lambda \to$ `RYDLAM`$/\lambda$) and samples the SED at
the centre of each cell of its mesh, interpolating linearly in log-log, with $0$ outside the file
(`cont_ffun.cpp`, `cont_setintensity.cpp`). With the keyword `extrapolate`, CLOUDY instead extends the reddest
segment as a power law to the low-energy limit of the code: that extension is not part of the stored SED.

**Grain emission.** `save continuum grain` gives the grain emissivity of the **last zone** of the cloud, in the
optically thin limit [${\rm erg\,cm^{-3}\,s^{-1}}$]. Its `total` column is multiplied by the thickness of the
cloud (the last edge of `zone_edges`, in cm), which turns it into a per-${\rm cm^2}$ emission, and then by $s_k$:

$$
L^{\rm grain}_\lambda = j^{\rm grain}_{\lambda,\,\rm last}\ \Delta R\ s_k
$$

This is exact only for a uniform grain temperature across the cloud, so the array is kept as a **diagnostic** of
the dust emission and never added to the SED. Its wavelength column must coincide with that of the continuum
(`parse_cloudy_cong(..., wave_ref=wave)`), so the stored array is on `continuum/wave_grid`.

---

## Output Structure and File Formats

### 1. The fragment `<job_id>.h5`

```text
00042_003_02.h5
├── units/                                 # attrs: unit of every member of grid_point_*
├── descriptions/                          # attrs: description of every member of grid_point_*
├── continuum/wave_grid                    # shared
├── line_names                             # shared
├── lines_emergent/wavelengths_rest        # shared
├── lines_emergent/wavelengths_rest_vacuum # shared
├── incident/wave_grid                     # shared
└── grid_point_00042_003_02/
    ├── f_esc_meas
    ├── T_fuv_hii
    ├── N_fuv_hii
    ├── dust_mass_per_Msun
    ├── s_k
    ├── continuum/
    │   ├── nebular_emission_per_Msun
    │   ├── grain_diag_per_Msun
    │   └── transmission
    ├── incident/
    │   └── sed_per_Msun
    └── lines_emergent/
        └── fluxes
```

**Units.** The units are written in the fragment itself, from the tables `Root_Units_HII` and
`Points_Units_HII` of `galapy.internal.cloudy` (unit strings in the astropy *generic* syntax: `Msun` is `solMass`, `''` dimensionless or flag, `dex(X)`
the log10 of a quantity in X):

- each **root** dataset carries the attributes `units`, `description` and, for the wavelengths,
  `wavelength_medium`;
- the members of every `grid_point_<job_id>` group, attributes and datasets, are described **once per file** by
  the root groups `units` and `descriptions`, keyed by attribute name or by dataset path relative to the group
  (e.g. `continuum/transmission`). Writing them once avoids repeating the same strings in every model of the
  corpus;
- `check_point_units` refuses to write a fragment with a member missing from `Points_Units_HII`, or with an
  entry of the table that was not written, and `galapy-merge-h5` refuses to merge fragments with a different
  legend or different root attributes.

The five **root** datasets depend only on the CLOUDY version, the deck template, `hii_lines.dat` and the
`galapy-sed-cloudy-extract` run (SSP library and wavelength cuts, the same for every node), so they are identical
in every fragment of a grid. `galapy-merge-h5` verifies this, and keeps a single copy of them in the corpus file:

| Dataset | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `continuum/wave_grid` | `float32[n_λ]` | Å, vacuum | Wavelength grid of the continuum, in the native CLOUDY order. |
| `line_names` | `bytes[n_lines]` | — | CLOUDY labels of the lines, e.g. `b'H 1'`. |
| `lines_emergent/wavelengths_rest` | `float32[n_lines]` | Å, air above 2000 Å | Rest wavelengths of the lines, as printed by CLOUDY. |
| `lines_emergent/wavelengths_rest_vacuum` | `float32[n_lines]` | Å, vacuum | The same, in vacuum (`air_to_vacuum_A`). |
| `incident/wave_grid` | `float32[n_sed]` | Å, vacuum | Wavelength grid of the table SED file, increasing. |

The group `grid_point_<job_id>` holds the model itself. It is named after the job, so the fragments of a grid
can be merged without collisions. Its datasets are:

| Dataset | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `continuum/nebular_emission_per_Msun` | `float32[n_λ]` | `erg s-1 Msun-1` ($\nu L_\nu$) | $({\rm col}_4 - {\rm col}_9)\, s_k$, line-dominated cells interpolated, $\lambda < 911.76$ Å multiplied by $(1+T_\lambda)/2$ |
| `continuum/grain_diag_per_Msun` | `float32[n_λ]` | `erg s-1 Msun-1` ($\nu L_\nu$) | Grain emissivity of the last zone $\times$ thickness $\times\, s_k$ (diagnostic) |
| `continuum/transmission` | `float32[n_λ]` | `''` | $T(\lambda) = {\rm col}_3 / {\rm col}_2$ |
| `incident/sed_per_Msun` | `float32[n_sed]` | `erg s-1 Msun-1` ($\nu L_\nu$) | Incident stellar SED of the table SED file, on `incident/wave_grid` |
| `lines_emergent/fluxes` | `float32[n_lines]` | `erg s-1 Msun-1` | Emergent line **luminosities**; the lines of the pump list (below 10 μm) without continuum pumping |
| `f_esc_meas` | scalar | `''` | Measured ionizing escape fraction (photons) |
| `T_fuv_hii` | scalar | `''` | FUV energy transmittance of the ionized layer |
| `N_fuv_hii` | scalar | `''` | FUV emission of the ionized layer, in units of the incident energy |
| `dust_mass_per_Msun` | scalar | `Msun Msun-1` | Dust mass of the cloud per $M_\odot$ of SSP formed |
| `s_k` | scalar | `cm2 Msun-1` | Area of the illuminated face per $M_\odot$ of SSP formed |

Every quantity "per Msun" is per $M_\odot$ of SSP **formed**.

and its attributes:

| Attribute | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `logU` | `float` | `dex` | $\log_{10} U$, copied from the spec. |
| `lognH_HII` | `float` | `dex(cm-3)` | $\log_{10} n_{\rm H}$, copied from the spec. |
| `log_zeta_O` | `float` | `dex` | $\log_{10}\zeta_O$, copied from the spec. |
| `z_CMB`, `xi_d`, `f_esc_target`, `F_star` | `float` | `''` | The other sampled axes, copied from the spec. |
| `tau_SSP` | `float` | `yr` | Age of the SSP node. |
| `Z_star` | `float` | `''` | Metallicity (mass fraction) of the SSP node. |
| `not_converged` | `bool` | `''` | `True` if CLOUDY did not converge (`converged.flag` = `0`). |
| `cloudy_warnings` | `bool` | `''` | `True` if CLOUDY ended with warnings (exit code `2`, marker `WARNINGS`). |
| `f_esc_meas` | `float` | `''` | Same value as the dataset, for quick filtering. |
| `energy_balance_rel` | `float` | `''` | The energy-budget mismatch $\epsilon$, over the stellar incident energy. |
| `cmb_incident_ratio` | `float` | `''` | Incident energy of the CMB over the stellar one. |
| `reprocessing_excess` | `float` | `''` | $(E_4 - E_{\rm abs}) / E_{\rm abs}$: emitted over absorbed energy, minus 1 (signed). |
| `absorbed_fraction` | `float` | `''` | $E_{\rm abs} / E_2$: share of the incident energy (SED and CMB) absorbed by the cloud. |
| `lyc_emit_fraction` | `float` | `''` | $E_4(\lambda < 911.76\ {\rm Å}) / E_{\rm abs}$, before the $(1+T_\lambda)/2$ correction. |
| `pumping_removed` | `bool` | `''` | `True` if the continuum pumping was removed from the pumped lines (pump file read). |
| `sed_support_A` | `float[2]` | `Angstrom` | $(\lambda_{\min}, \lambda_{\max})$ where the incident field (SED and CMB) is non-zero. |

### 2. Atomic writing

The fragment is first written to `<out>.part`, and renamed to its final name only once the file is complete
(`atomic_h5`). On any error the partial file is deleted. The runner also deletes the old fragment before each new
run of a job. Together, the two rules guarantee that **a fragment exists only if the last run of its job was
parsed successfully**. This is the invariant that `galapy-run-cloudy-hii --resume` relies on.

### 3. Failure modes

The messages of the parser checks are prefixed with `[parse_one/hii]`. No error leaves a partial fragment behind:

| Error | Cause |
| :--- | :--- |
| `FileNotFoundError: ... converged.flag: absent` | The run never reached its end (timeout, crash), or was never run. |
| `RuntimeError: ... RUN_FAILED (...)` | CLOUDY returned a code other than `0` and `2`, or missed a save: the run is not parsed. |
| `KeyError: ... absent in <spec>` | The working directory does not belong to the grid of `--spec`. |
| `KeyError: (tau_SSP, Z_star)` | The SSP node of the job is missing from `--ssp-meta`. |
| `FileNotFoundError: ... missing CLOUDY deck` | The deck `hii_<job_id>.in` is not in the working directory. |
| `ValueError: ... no 'table SED' command in the deck` | The deck does not read a table SED. |
| `FileNotFoundError: ... missing table SED` | The table SED was not staged into `<workdir>/SED/`. |
| `ValueError: ... the deck reads <a>, <ssp_meta> gives <b>` | The deck and `--ssp-meta` disagree on the SED file of the node. |
| `ValueError: ... table SED not in 'nuFnu units Angstroms'` / `not normalized per 1 Msun` | The table SED was not written by `galapy-sed-cloudy-extract` for an SSP node. |
| `FileNotFoundError` | A save is missing. The runner would have marked such a run `RUN_FAILED`. |
| `FileNotFoundError: ... .pump absent but hii_pump.dat staged` | The deck asked for the pump list, but its output is missing. |
| `ValueError: ... not strictly monotonic` | Corrupted continuum. |
| `ValueError: ... columns, expected columns: 4` | The grain continuum does not have the expected layout. |
| `ValueError: ... wavelength column differs from the continuum mesh` | The grain continuum is not on the mesh of the continuum (e.g. a different `units` on its save). |
| `ValueError: ... units table out of date` | A quantity is written without its units in `CLOUDY.Points_Units_HII`, or an entry of the table is not written (a development error). |
| `ValueError: ... expected header '#Depth<TAB>...<TAB>total'` | The grain abundance format changed. |
| `ValueError: ... depth not strictly increasing` | Several iterations were saved: the `last` keyword is missing from the deck. |
| `ValueError: ... no zone found` | The grain abundance has a header but no zones. |
| `ValueError: ... zone depths not positive and strictly increasing` | The depth column of the grain abundance does not start from a positive depth. |
| `ValueError: ... values out of the float32 range` | A quantity per $M_\odot$ overflows `float32`: wrong units or a wrong $s_k$. |
| `ValueError: ... negative line intensity` | A negative intensity in the line list or in the pump list. |
| `ValueError: ... no lines extracted` | Empty line list. |

---

# Python API

::: galapy.spectroscopy.utils.hii.parse_one_hii.main
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.require_successful_run
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.resolve_out
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.spec_index
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.parse_cloudy_con
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.parse_cloudy_cong
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.parse_cloudy_linelist
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.remove_pumping
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.staged_sed
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.parse_table_sed
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.integrate_grain_abundance
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.zone_edges
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.s_k_factor
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.fesc
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.fuv_transmittance_hii
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.energy_balance
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.reprocessing_budget
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.cmb_incident_ratio
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.air_to_vacuum_A
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.support_safe_ratio
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.atomic_h5
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.write_units_legend
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.write_root_dataset
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.hii.parse_one_hii.check_point_units
    options:
      show_root_heading: true
      show_source: false

### Example Code

```python
import h5py

# read back one fragment
with h5py.File('data/hii/parsed/00042_003_02.h5', 'r') as f:
    wave = f['continuum/wave_grid'][:]
    names = f['line_names'][:].astype(str)
    g = f['grid_point_00042_003_02']
    print(dict(g.attrs))
    L_neb = g['continuum/nebular_emission_per_Msun'][:]
    L_lines = g['lines_emergent/fluxes'][:]
    wave_sed = f['incident/wave_grid'][:]             # its own grid, not continuum/wave_grid
    L_inc = g['incident/sed_per_Msun'][:]
    print(f"f_esc: target {g.attrs['f_esc_target']:.3f}, measured {g.attrs['f_esc_meas']:.3f}")
    print(f"reprocessing excess {g.attrs['reprocessing_excess']:.3e}, absorbed {g.attrs['absorbed_fraction']:.3f}")

    # units: of the root datasets on the datasets, of the grid_point members in the root legend
    print(f['continuum/wave_grid'].attrs['units'], f['continuum/wave_grid'].attrs['wavelength_medium'])
    units = dict(f['units'].attrs)
    print(units['continuum/nebular_emission_per_Msun'], units['dust_mass_per_Msun'], units['tau_SSP'])
    print(f['descriptions'].attrs['energy_balance_rel'])
```
