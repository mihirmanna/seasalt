import astropy.constants as const
import astropy.units as u
import astropy.wcs as fits_wcs
import barycorrpy as bc
import numpy as np
from astropy.io import fits
from astroquery.gaia import Gaia
from dataclasses import dataclass
from PyAstronomy import pyasl
from specutils import Spectrum
from specutils.manipulation import FluxConservingResampler

from keplersplinev2 import keplersplinev2

DEFAULT_RV_CONFIG = {
    # Spectral range and segmentation
    "min_wl": 4000,
    "max_wl": 5000,
    "split": 5,
    # CCF computation
    "rv_step": 0.05,
    "min_rv": -100,
    "max_rv": 100,
    "use_gaia_coords": False,
    # Spectral flattening
    "bkspace": 15,
    # Gaussian fitting to CCF
    "gauss_width": 40,
    "jump_array": [0.0002, 0.05, 0.05, 0.0002],
    "n_links": 4000,
    "n_burn_in": 2000,
    # CMD isochrone
    "parsec_file": None,
    "iso_min": None,
    "iso_max": None,
    "iso_step": None,
}


def apparent_to_absolute(apparent_mag: float, parallax_mas: float) -> float:
    """
    Converts apparent to absolute magnitude.
    :param apparent_mag: The apparent magnitude of the target
    :param parallax_mas: The parallax of the target in milliarcseconds (mas)
    """

    parallax_as = parallax_mas / 1000
    absolute_mag = apparent_mag + 5 * np.log10(parallax_as) + 5

    return absolute_mag


def gaussian_fit(
    x: np.ndarray,
    y: np.ndarray,
    start_pos: list[float],
    jump_width: list[float] | float,
    errs: np.ndarray,
    n_links: int = 50_000,
    n_burn_in: int = 10_000,
) -> np.ndarray:
    """
    Performs an MCMC Gaussian fit for the cross-correlation function.
    Adapted from the MCMC tutorial on Andrew Vanderburg's GitHub: https://github.com/avanderburg
    :param x: An array of inputs
    :param y: An array of outputs
    :param start_pos: The start position of the MCMC chain in parameter space
    :param jump_width: How far the MCMC chain moves between steps for each parameter
    :param n_links: The total number of links in the MCMC chain
    :param n_burn_in: The number of initial "burn-in" steps in the MCMC chain
    :return: A clipped MCMC chain with the same shape as start_pos
    """

    def log_likelihood(
        p: list[float], x: np.ndarray, y: np.ndarray, e: np.ndarray
    ) -> float:
        """
        Calculates the log likelihood (logL) of a given state fit to a Gaussian model.
        :param p: A list of the model parameters (amplitude, mean, stdev, vert)
        :param x: An array of inputs
        :param y: An array of outputs
        :param e: An array of error values
        :return: The log of the χ² likelihood for a given state
        """
        model = p[0] * np.exp(-0.5 * ((x - p[1]) ** 2) / (p[2] ** 2)) + p[3]
        chi_sq = np.sum(((y - model) / e) ** 2)

        return -0.5 * chi_sq

    # MCMC parameters
    n_params = len(start_pos)
    chain = np.full((n_links, n_params), np.nan)

    for i in range(n_links):
        if i == 0:
            # First link in the MCMC chain is already given by start_pos
            this_pos = start_pos
            this_logL = log_likelihood(this_pos, x, y, errs)
        if i > 0:
            # Jump to a trial position, ensuring non-negative amplitude and stdev values for the Gaussian
            last_pos = chain[i - 1, :]
            trial_pos = last_pos + np.random.normal(0, 1, n_params) * jump_width
            if trial_pos[0] < 0:
                trial_pos[0] = 1e-4
            if trial_pos[2] < 0:
                trial_pos[2] = 1e-4

            # Compare likelihood of trial position relative to current position
            trial_logL = log_likelihood(trial_pos, x, y, errs)
            with np.errstate(over="ignore"):
                likelihood_ratio = np.exp(trial_logL - this_logL)

            # Update position according to calculated likelihood
            if likelihood_ratio > np.random.uniform():
                this_pos = trial_pos
                this_logL = trial_logL
            else:
                this_pos = last_pos
                this_logL = last_logL

        # Update MCMC chain
        chain[i, :] = this_pos
        last_logL = this_logL  # Used in the next loop iteration

    # Trim initial burn-in phase from MCMC chain
    clipped_chain = chain[n_burn_in:, :]

    return clipped_chain


@dataclass
class RVResult:
    rv: float
    err: float
    segment_results: list[dict]
    target_slices: list
    template_slices: list


def salt_rv(
    target: fits.HDUList,
    template: fits.HDUList,
    DR3_id: int | None = None,
    config: dict | None = None,
) -> float:
    """
    TODO: Doc string
    :param target:
    :param template:
    :param DR3_id:
    :param config:
    :return:
    """

    config = DEFAULT_RV_CONFIG | (config or {})

    # These are used often enough that we unpack them here
    min_wl = config["min_wl"]
    max_wl = config["max_wl"]

    # Load target and identify DR3 name from FITS header, if none provided
    target_data = target[0].data
    target_header = target[0].header
    if DR3_id is None:
        DR3_id = target_header["Object"].split()[2]
    print(f"Gaia DR3 {DR3_id}")

    # Compute barycentric correction
    gaia_record = query_gaia(DR3_id)
    if config["use_gaia_coords"]:
        ra = gaia_record["ra"]
        dec = gaia_record["dec"]
    else:
        ra = (target_header["RA"] * u.hourangle).to(u.deg).value
        dec = target_header["DEC"]
    bc_vel = bc.get_BC_vel(
        JDUTC=target_header["JD"],
        ra=ra,
        dec=dec,
        lat=target_header["SITELAT"],
        longi=target_header["SITELONG"],
        alt=target_header["SITEELEV"],
    )[0][0] * (u.m / u.s)
    print(f"BC correction: {bc_vel.to('km/s'):.3f}")  # FIXME: Printing for debug

    # Calculate target flux and wavelength arrays
    target_wcs = fits_wcs.WCS(
        header={
            "CDELT1": target_header["CDELT1"],
            "CRVAL1": target_header["CRVAL1"],
            "CTYPE1": "WAVE",
            "CRPIX1": target_header["CRPIX1"],
        }
    )
    target_flux = target_data
    target_spec1D = Spectrum(flux=(target_flux * u.Jy), wcs=target_wcs)
    target_wl = target_spec1D.spectral_axis.value

    # Barycentric correction
    target_wl = np.array(target_wl) * (1 + bc_vel / const.c)

    # Calculate template wavelength and (normalized) flux arrays
    template_wl = template[1].data.wavelength
    template_flux = template[1].data.flux / np.nanmedian(
        template[1].data.flux
    )  # Normalize to improve CCF fitting
    template_spec1D = Spectrum(
        flux=(template_flux * u.Jy), spectral_axis=(template_wl * u.AA)
    )

    # Re-sample template spectrum to match target wavelength grid
    template_resampled = FluxConservingResampler()(template_spec1D, target_wl * u.AA)
    rebinned_wl = template_resampled.spectral_axis.value
    rebinned_flux = template_resampled.flux.value

    # Flatten target and template spectra to improve CCF fitting
    target_flat = flatten_spectrum(target_wl, target_flux, bkspace=config["bkspace"])
    template_flat = flatten_spectrum(
        rebinned_wl, rebinned_flux, bkspace=config["bkspace"]
    )

    # Collect CCF results in loop over each wavelength segment
    segment_results = []
    target_slices = []
    template_slices = []
    for i in range(config["split"]):
        # Compute wavelength bounds for current segment
        wl_i = min_wl + (max_wl - min_wl) / config["split"] * i
        wl_f = min_wl + (max_wl - min_wl) / config["split"] * (i + 1)

        # Slice + flatten spectra
        target_slice = slice_spectrum(target_wl, target_flat, wl_i, wl_f)
        template_slice = slice_spectrum(rebinned_wl, template_flat, wl_i, wl_f)
        target_slices.append(target_slice)
        template_slices.append(template_slice)

        # Compute segment CCF
        result = compute_segment_rv(*target_slice, *template_slice, config)
        segment_results.append(result)

    # Combine segment RVs using a weighted average
    mu = []
    weight = []
    for i in range(config["split"]):
        mu_i = np.median(segment_results[i]["mcmc_chain"], axis=0)[1]
        err_i = segment_results[i]["mcmc_chain"].std(axis=0)[1]
        w_i = 1 / err_i**2
        mu.append(mu_i)
        weight.append(w_i)
    mu = np.array(mu)
    weight = np.array(weight)

    mu_tot = np.sum(weight * mu) / np.sum(weight)
    err_tot = max(1 / np.sqrt(np.sum(weight)), np.std(mu))

    return RVResult(
        rv=mu_tot,
        err=err_tot,
        segment_results=segment_results,
        target_slices=target_slices,
        template_slices=template_slices,
    )


def query_gaia(DR3_id: int) -> dict[str, float]:
    """
    Queries the Gaia DR3 catalogue for a given DR3 ID.
    :param DR3_id: The DR3 ID of the target object
    :return: A dictionary with the target's RA, DEC, parallax (mas), g-mag, g-band extinction, bp-rp, and reddening
    """

    query = f"""
    SELECT ra, dec, parallax, phot_g_mean_mag, ag_gspphot, bp_rp, ebpminrp_gspphot 
    FROM gaiadr3.gaia_source gs 
    WHERE gs.source_id in ({DR3_id});
    """
    results = Gaia.launch_job_async(query).get_results()
    selected_params = results[0]

    return dict(selected_params)


def flatten_spectrum(
    wavelength: np.ndarray,
    flux: np.ndarray,
    bkspace: int = DEFAULT_RV_CONFIG["bkspace"],
) -> np.ndarray:
    """
     Flattens a spectrum via spline division.
    :param wavelength: An array of wavelength values
    :param flux: An array of flux values
    :param bkspace: The break-point spacing used for the best-fit spline
    :return: The flattened flux values
    """

    s = keplersplinev2(wavelength, flux, bkspace=bkspace)
    return flux / s


def slice_spectrum(
    wavelength: np.ndarray,
    flux: np.ndarray,
    min_wl: float,
    max_wl: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slices a spectrum based on the given wavelength bounds.
    :param wavelength: An array of wavelength values
    :param flux: An array of flux values
    :param min_wl: The lower bound of the slice
    :param max_wl: The upper bound of the slice
    :return: The wavelength and flux slices
    """

    mask = (wavelength >= min_wl) & (wavelength <= max_wl)
    wl_slice = wavelength[mask]
    flux_slice = flux[mask]

    return wl_slice, flux_slice


def compute_segment_rv(
    target_wl: np.ndarray,
    target_flux: np.ndarray,
    template_wl: np.ndarray,
    template_flux: np.ndarray,
    config: dict,
) -> dict:
    """
    Compute RV for a single wavelength segment.
    :param target_wl: Target wavelength segment
    :param target_flux: Target flux segment
    :param template_wl: Template wavelength segment
    :param template_flux: Template flux segment
    :param config: A dictionary with program config parameters
    :return: A dictionary with RV/CCF slice values and the MCMC Gaussian fit
    """

    # Computation of the CCF
    rv, cc = pyasl.crosscorrRV(
        target_wl,
        target_flux,
        template_wl,
        template_flux,
        config["min_rv"],
        config["max_rv"],
        config["rv_step"],
        skipedge=200,
    )

    # Estimate RV at the peak of the CCF and cut out a window around it
    rv_estimate = rv[np.argmax(cc)]
    mask = (rv >= rv_estimate - 0.5 * config["gauss_width"]) & (
        rv <= rv_estimate + 0.5 * config["gauss_width"]
    )
    rv_slice = rv[mask]
    cc_slice = cc[mask] / cc.max()

    # Estimate baseline noise value for MCMC fitting
    baseline = cc[~mask] / cc.max()
    ccf_noise = np.std(np.diff(baseline)) / np.sqrt(2)

    # Run the MCMC loop on this RV
    mcmc_chain = gaussian_fit(
        rv_slice,
        cc_slice,
        [0.005, rv_slice.mean(), rv_slice.std(), cc_slice.min()],
        config["jump_array"],
        ccf_noise,
        n_links=config["n_links"],
        n_burn_in=config["n_burn_in"],
    )

    return {
        "rv": rv_slice,
        "cc": cc_slice,
        "mcmc_chain": mcmc_chain,
    }
