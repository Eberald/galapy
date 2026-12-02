# Extraction of Single Stellar Populations in CLOUDY format

CloudIA implements the module `utils/extract_spectra.py` to manage the extraction of Simple Stellar Populations (SSP) and 
Composite Stellar Populations (CSP) from GalaPy's spectral libraries. These stellar spectra are converted into the 
standard `table SED` format required by CLOUDY simulations to model the incident radiation field.

The extraction tools are accessible both as a Command Line Interface (CLI) and programmatically through a Python API.

## Command Line Interface (CLI)

The module exposes a CLI entrypoint `galapy-sed-cloudy-extract` to directly generate the necessary `.sed` files for a 
set of stellar ages ($\tau$) and metallicities ($Z$).

### Usage

```text
usage: galapy-sed-cloudy-extract [-h] [-s SSP_LIB] (--hii | --pdr) [-o OUT]
                                 [-r TRUNCATE_RED] [-t TAU [TAU ...]]
                                 [--Z Z [Z ...]] [-e]
```

### Options

| Flag | Argument | Description                                                                                                                                                |
| :--- | :--- |:-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-h`, `--help` | None | Show help message and exit.                                                                                                                                |
| `-s`, `--ssp-lib` | `SSP_LIB` | Name of the SSP spectral library. Default: `parsec22.NT`.                                                                                                  |
| `--hii` | None | HII sector: complete SEDs, plus the `ssp_metadata.json` catalog. One of `--hii`/`--pdr` is required. |
| `--pdr` | None | PDR sector: SEDs truncated at the Lyman limit, $\lambda \geq$ `CONST.LyLimit` (911.76 Å), that illuminate the PDR slab, plus the same `ssp_metadata.json` of `--hii` (`Qh_unit` is the one of the complete SED). |
| `-o`, `--out` | `OUT` | Directory path where output files and metadata will be saved. <br> Default: `data/cloudy_seds/` (`--hii`), `data/cloudy_seds_trunc/` (`--pdr`). |
| `-r`, `--truncate-red` | `TRUNCATE_RED` | Maximum wavelength (red-side) cutoff in Angstroms. Wavelengths above this value are truncated. Default: `CLOUDY.SED_cut` (`1e6` Å).                         |
| `-t`, `--tau` | `TAU [TAU ...]` | List of target SSP ages in years (e.g., `--tau 1e6 2e6 5e6`). <br> Default: `CLOUDY.SSP_TAUS` (`[1e6, 2e6, 5e6, 1e7, 2e7, 5e7, 7e7, 1e8]`).                                    |
| `--Z` | `Z [Z ...]` | List of target SSP metallicities (e.g., `--Z 0.0001 0.0005 0.0010`). <br> Default: `CLOUDY.SSP_Z` (`[0.0001, 0.0005, 0.0010, 0.0040, 0.0080, 0.0200]`).                     |
| `-e`, `--extrapolate` | None | Append the `extrapolate` keyword to the SED, so that CLOUDY extrapolates it to the low-energy limit of the code. <br> Default: off. |

### Example

To extract complete SED files for younger stars at low metallicity with extrapolation enabled:

```bash
galapy-sed-cloudy-extract --hii -o ./ssp_seds -t 1e6 5e6 --Z 0.0001 0.0010 -e
```

To extract the SEDs truncated at the Lyman limit for the PDR, on the default nodes, into `data/cloudy_seds_trunc/`:

```bash
galapy-sed-cloudy-extract --pdr
```

---

## Output Structure and File Formats

When running the batch extraction, the output directory will contain:

- An individual `.sed` file for each stellar age and metallicity node.
- A `ssp_metadata.json` summary catalog, the same for `--hii` and `--pdr`: `Qh_unit` is always computed on the complete SED of the node.

### 1. The CLOUDY `.sed` File Format

The resulting file is formatted to match the CLOUDY `table SED` specification:

- A comment line starting with `#` describing the columns.
- Two space-separated columns:
    - **Wavelength** in Angstroms ($\text{A}$).
    - **$\nu F_\nu$ linear** ($\lambda L_\lambda$ or $\nu L_\nu$) scaled to units of $\text{erg/s}$ per $1\,M_\odot$ SSP
      (the SSP tables of GalaPy give $L_\lambda$ in $L_\odot\,$Å$^{-1}\,M_\odot^{-1}$). A file written from a CSP
      is the luminosity of the whole population, and its header says so (`of the whole CSP`).
- Wavelengths are filtered to be strictly monotonically increasing.
- When the SED crosses the Lyman limit, two nodes are added at `CONST.LyLimit` $\pm\,0.01$ Å (911.75 and 911.77 Å), with
  the values of the nearest bluer and redder points of the table (`_lyman_edge_nodes`). The Lyman break is then a step at
  the edge, while CLOUDY would otherwise interpolate it over the whole interval between two points of the SSP table.
- The first data row contains the unit and configuration prefix: `nuFnu units Angstroms` (and optionally `extrapolate` if requested).

Example file header (with extrapolation):
```text
# CLOUDY table SED | col1 = lambda[Angstrom], col2 = nu*Fnu linear (erg/s per 1 Msun SSP)
1.000000e+00 1.000000e-300 nuFnu units Angstroms extrapolate
4.595000e+01 1.000000e-300
9.090000e+01 1.000000e-300
9.350000e+01 4.448357e+27
9.610000e+01 8.672182e+27
...
```

### 2. The `ssp_metadata.json` Catalog

This file lists all exported nodes in a JSON array of objects. It is the input of
[`galapy-gen-lhs-hii`](gen_hii.md) and of the HII parser, which reads the ionizing photon rate per $M_\odot$
(`Qh_unit`) of each node from it (see [Parse HII](parse_hii.md)). The units of its fields are: `tau_SSP` in yr,
`Z_star` as a mass fraction, `Qh_unit` in photons ${\rm s^{-1}}\,M_\odot^{-1}$ (ionizing photons below the Lyman limit,
`CONST.LyLimit` = 911.76 Å, of the complete SED of the node).

`Qh_unit` is computed by `cloudy_sed_QH` the way CLOUDY reads the table: the $\nu L_\nu$ of the `.sed` file is
interpolated **linearly in log-log** on a fine logarithmic grid (20000 points) from its bluest wavelength up to
the threshold, and the photon rate

$$
Q_H = \frac{1}{hc} \int_{\lambda < \lambda_{\rm thr}} \nu L_\nu\, d\lambda
$$

is integrated with the trapezoidal rule on that grid (`_q_h`). Integrating the coarse table points directly
would instead interpolate linearly in $\nu L_\nu$ between them, and differ from the rate CLOUDY sees. Values
$\le 0$ are floored at $10^{-300}$ before taking the logarithm. `cloudy_sed_QH_reference`, the same rate
computed from the raw SSP cube, adds the same two nodes at the Lyman limit and uses the same integrator.

Example:
```json
[
  {
    "tau_SSP": 1000000.0,
    "Z_star": 0.0001,
    "sed_file": "ssp_tau1.000e+06_Z0.0001.sed",
    "it": 6,
    "iz": 0,
    "Qh_unit": 6.905723e+46
  }
]
```

# Python API

::: galapy.spectroscopy.utils.extract_spectra.load_ssp_cube
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.sed_from_ssp_cube_node
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.sed_from_csp
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.write_cloudy_sed
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.to_cloudy_sed
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.cloudy_sed_QH
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.cloudy_sed_QH_reference
    options:
      show_root_heading: true
      show_source: false

::: galapy.spectroscopy.utils.extract_spectra.extract_ssp_seds
    options:
      show_root_heading: true
      show_source: false

### Example Code

```python
from galapy.spectroscopy.utils.extract_spectra import extract_ssp_seds

# Batch extract SSPs with extrapolation enabled
n_files, metadata = extract_ssp_seds(
    outdir="./ssp_seds",
    target_taus=[1e6, 2e6],
    target_Z=[0.0001, 0.0200],
    extrapolate=True
)
print(f"Generated {n_files} SED files.")
```


