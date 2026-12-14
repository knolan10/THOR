import redback
import os
import numpy as np
import matplotlib.pyplot as plt

VALID_SOURCES = ('otter', 'oac_tde', 'oac_sn', 'fink_tde', 'fink_sn')

# Band colors physically motivated by each filter's central wavelength.
# Used by all plotting functions; extend as needed.
BAND_COLORS = {
    # LSST
    'lsstu': 'violet',
    'lsstg': 'forestgreen',
    'lsstr': 'tomato',
    'lssti': 'darkorange',
    'lsstz': 'firebrick',
    'lssty': 'saddlebrown',
    # ZTF (both prefixed and bare names used by different redback versions)
    'ztfg': 'forestgreen', 'g': 'forestgreen',
    'ztfr': 'crimson',     'r': 'crimson',
    'ztfi': 'darkorange',  'i': 'darkorange',
    # Swift/UVOT (both short and full names used by different redback versions)
    'W2': 'darkviolet',   'UVW2': 'darkviolet',
    'M2': 'blueviolet',   'UVM2': 'blueviolet',
    'W1': 'mediumslateblue', 'UVW1': 'mediumslateblue',
    'U':  'slateblue',    'UVU':  'slateblue',
    'B':  'royalblue',    'UVB':  'royalblue',
    'V':  'yellowgreen',  'UVV':  'yellowgreen',
    # Johnson-Cousins
    'Uj': 'violet',
    'Bj': 'royalblue',
    'Vj': 'yellowgreen',
    'Rj': 'tomato',
    'Ij': 'saddlebrown',
}


def load_data_redback_object(object_name, data_source, outdir=None):
    """
    Load photometry for a transient via redback and return the data table.

    Parameters
    ----------
    object_name : str
        Transient name (e.g. 'AT2019cmw', 'ZTF25acfyeke').
    data_source : str
        One of:
          'otter'    – TDE from the OTTER catalog
          'oac_tde'  – TDE from the Open Access Catalog
          'oac_sn'   – supernova from the Open Access Catalog
          'fink_tde' – TDE from Fink (ZTF stream)
          'fink_sn'  – supernova from Fink (ZTF stream)
    outdir : str or None
        Root directory under which redback will write its data subdirectories
        (e.g. 'supernova/<name>/').  Defaults to the current working directory.

    Returns
    -------
    data : pd.DataFrame
        Photometry table returned by redback.
    """
    if data_source not in VALID_SOURCES:
        raise ValueError(f"data_source must be one of {VALID_SOURCES}, got {data_source!r}")

    # redback bug fix: otter requires this directory to exist before fetching
    # Redback hardcodes paths relative to CWD; temporarily switch to outdir.
    _original_cwd = os.getcwd()
    if outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        os.chdir(outdir)
    try:
        if data_source == 'otter':
            uvoir_dir = f'tidal_disruption_event/{object_name}/uvoir'
            os.makedirs(uvoir_dir, exist_ok=True)
            # if a previous run failed after writing the raw file but before writing
            # metadata, delete the raw file so both get re-fetched cleanly
            raw = f'{uvoir_dir}/{object_name}_rawdata.csv'
            meta = f'{uvoir_dir}/{object_name}_metadata.csv'
            if os.path.exists(raw) and not os.path.exists(meta):
                os.remove(raw)

        if data_source == 'otter':
            return redback.get_data.get_tidal_disruption_event_data_from_otter(transient=object_name)
        elif data_source == 'oac_tde':
            return redback.get_data.get_tidal_disruption_event_data_from_open_transient_catalog_data(transient=object_name)
        elif data_source == 'oac_sn':
            return redback.get_data.get_supernova_data_from_open_transient_catalog_data(transient=object_name)
        elif data_source == 'fink_tde':
            return redback.get_data.get_fink_data(transient=object_name, transient_type='tidal_disruption_event')
        elif data_source == 'fink_sn':
            return redback.get_data.get_fink_data(transient=object_name, transient_type='supernova')
    finally:
        os.chdir(_original_cwd)


def create_redback_transient(object_name, data_source, data,
                              data_mode='flux_density', exclude_bands=None, outdir=None):
    """
    Create a redback transient object from previously loaded photometry data.

    Parameters
    ----------
    object_name : str
        Transient name (e.g. 'AT2019cmw').
    data_source : str
        Same source used in load_data_redback_object. Controls which redback
        class and constructor are used.
    data : pd.DataFrame
        Output of load_data_redback_object — used to determine available bands.
    data_mode : str
        Redback data mode. Default: 'flux_density'.
    exclude_bands : list or None
        Bands to exclude from active_bands (e.g. ['W2', 'M2', 'W1', 'U']).
        If None, all bands in the data are used.
    outdir : str or None
        Must match the outdir passed to load_data_redback_object so redback
        can find the saved data files. Defaults to current working directory.

    Returns
    -------
    transient_object : redback transient
        Redback TDE or Supernova object ready for fitting/plotting.
    """
    if data_source not in VALID_SOURCES:
        raise ValueError(f"data_source must be one of {VALID_SOURCES}, got {data_source!r}")

    bands = data['band'].unique()
    if exclude_bands is not None:
        bands = [b for b in bands if b not in exclude_bands]

    _original_cwd = os.getcwd()
    if outdir is not None:
        os.chdir(outdir)
    try:
        if data_source == 'otter':
            transient = redback.tde.TDE.from_otter(
                name=object_name, data_mode=data_mode, active_bands=bands)
        elif data_source in ('oac_tde', 'fink_tde'):
            transient = redback.tde.TDE.from_open_access_catalogue(
                name=object_name, data_mode=data_mode, active_bands=bands)
        elif data_source in ('oac_sn', 'fink_sn'):
            transient = redback.supernova.Supernova.from_open_access_catalogue(
                name=object_name, data_mode=data_mode, active_bands=bands)
        # Redback stores outdir as a relative path; make it absolute so that
        # plot_data() and fit_redback_model() work after CWD is restored.
        if hasattr(transient, 'outdir'):
            transient.outdir = os.path.abspath(transient.outdir)
        return transient
    finally:
        os.chdir(_original_cwd)


def _sort_transient_by_time(transient_object):
    """Sort all per-observation arrays on a redback transient in-place by time.

    Workaround for a redback bug in Diffusion.convert_input_luminosity where
    dense_times is built from time[-1] rather than time.max(), causing an
    IndexError when the data are not time-ordered.
    """
    import numpy as np
    idx = np.argsort(transient_object.x)
    for attr in ('x', 'y', 'y_err', 'x_err', 'bands', 'frequency'):
        arr = getattr(transient_object, attr, None)
        if arr is not None and hasattr(arr, '__len__') and len(arr) == len(idx):
            setattr(transient_object, attr, arr[idx])


def fit_redback_model(
    transient_object,
    object_name,
    model='tde_analytical',
    sampler='dynesty',
    nlive=500,
    npool=4,
    resume=True,
    prior_overrides=None,
    multiband_filters=None,
    random_models=100,
    outdir_root='redback_inference',
    model_kwargs_overrides=None,
):
    """
    Run redback inference on a transient object and plot results.

    Parameters
    ----------
    transient_object : redback transient
        Output of create_redback_transient.
    object_name : str
        Transient name — used for outdir and result label.
    model : str
        Redback model name. Default: 'tde_analytical'.
    sampler : str
        Bilby sampler. Default: 'dynesty'.
    nlive : int
        Number of live points. Default: 500.
    npool : int
        Number of parallel processes. Default: 4.
    resume : bool
        Resume from existing checkpoint if available. Default: True.
    prior_overrides : dict or None
        Parameter overrides applied on top of the default priors.
        Values can be floats (fixed) or bilby Prior objects.
        Example::

            import bilby
            prior_overrides = {
                'redshift': 0.403,
                'temperature_0': bilby.core.prior.Uniform(10000, 60000,
                                     name='temperature_0',
                                     latex_label='$T_0$ (K)'),
            }

    multiband_filters : list of str or None
        Filters for plot_multiband_lightcurve (e.g. ['ztfg', 'ztfr']).
        If None, the multiband plot is skipped.
    random_models : int
        Number of posterior draws to overplot. Default: 100.
    outdir_root : str
        Root directory for inference outputs. Default: 'redback_inference'.
    model_kwargs_overrides : dict or None
        Extra kwargs merged into model_kwargs before fitting. Useful for
        sncosmo-based models, e.g. {'sncosmo_model': 'salt2-extended'}.

    Returns
    -------
    result : redback result
        Bilby/redback result object.
    """
    # Workaround for redback bug in Diffusion.convert_input_luminosity:
    # dense_times uses time[-1] as the max, which is only correct if times are
    # sorted. Unsorted data causes searchsorted to return an out-of-bounds index.
    _sort_transient_by_time(transient_object)

    outdir = f'{outdir_root}/{object_name}/{model}'
    os.makedirs(outdir, exist_ok=True)

    priors = redback.priors.get_priors(model=model)
    if prior_overrides:
        for key, val in prior_overrides.items():
            priors[key] = val

    model_kwargs = dict(
        frequency=transient_object.filtered_frequencies,
        output_format='flux_density',
    )
    if model_kwargs_overrides:
        model_kwargs.update(model_kwargs_overrides)

    result = redback.fit_model(
        transient=transient_object,
        model=model,
        sampler=sampler,
        model_kwargs=model_kwargs,
        prior=priors,
        sample='rslice',
        nlive=nlive,
        npool=npool,
        resume=resume,
        outdir=outdir,
        label=f'{object_name}_nlive{nlive}',
        plot=False,
    )

    # result.transient reconstructs from metadata with wrong path;
    # use transient_object directly for plots
    model_func = redback.model_library.all_models_dict[model]

    result.plot_corner(save=False, show=True)
    plt.show()
    plt.close('all')

    transient_object.plot_lightcurve(
        model=model_func,
        posterior=result.posterior,
        model_kwargs=result.model_kwargs,
        random_models=random_models,
        band_colors=BAND_COLORS,
        save=False,
        show=True,
    )

    if multiband_filters is not None:
        transient_object.plot_multiband_lightcurve(
            model=model_func,
            posterior=result.posterior,
            model_kwargs=result.model_kwargs,
            random_models=random_models,
            filters=multiband_filters,
            band_colors=BAND_COLORS,
            save=False,
            show=True,
        )

    # delete dynesty checkpoint plots and resume pickle — not useful after a
    # completed run; the result.json retains everything needed for analysis
    import glob
    for pat in ('*_checkpoint_*.png', '*_resume.pickle'):
        for f in glob.glob(os.path.join(outdir, pat)):
            os.remove(f)

    return result


def load_redback_result(
    name,
    data_source,
    model,
    nlive=500,
    exclude_bands=None,
    base_dir='redback_inference',
    data_dir=None,
    random_models=100,
    plot=False,
    extension='json',
    l0_scale=None,
):
    """
    Load a saved redback result from disk and optionally plot the lightcurve.

    Parameters
    ----------
    name : str
        Transient name (e.g. 'ZTF18acecugr').
    data_source : str
        Same source used when fitting. One of VALID_SOURCES.
    model : str
        Redback model name (e.g. 'tde_analytical').
    nlive : int
        Number of live points used during fitting — used to reconstruct the result label.
    exclude_bands : list or None
        Bands to exclude when recreating the transient object.
    base_dir : str
        Root directory containing the inference output subdirectories.
        Default: 'redback_inference'.
    data_dir : str or None
        Directory where redback writes/reads its data CSVs (e.g.
        'tidal_disruption_event/<name>.csv').  If None, defaults to the
        parent of base_dir so data files land next to the inference directory
        rather than in the notebook's CWD.
    random_models : int
        Number of posterior draws to overplot. Default: 100.
    plot : bool
        If True, plot the lightcurve with posterior draws. Default: False.
    l0_scale : float or None
        Multiplicative factor applied to the peak luminosity in the posterior.
        Scales the entire posterior distribution, not just the median, so all
        downstream uses (plots, RubinSimulator) see the rescaled luminosity.
        Handles both 'l0' and 'log10_l0' column names automatically.
        None leaves the posterior unchanged. Default: None.

    Returns
    -------
    result : redback result
        The loaded result object (posterior scaled if l0_scale is given).
    transient : redback transient
        The recreated transient object.
    """
    import numpy as np

    result = redback.result.read_in_result(
        outdir=f'{base_dir}/{name}/{model}',
        label=f'{name}_nlive{nlive}',
        extension=extension,
    )

    if l0_scale is not None:
        result.posterior = result.posterior.copy()
        if 'log10_l0' in result.posterior.columns:
            result.posterior['log10_l0'] += np.log10(l0_scale)
        elif 'l0' in result.posterior.columns:
            result.posterior['l0'] *= l0_scale
        else:
            raise ValueError("l0_scale given but posterior has neither 'l0' nor 'log10_l0' column.")

    if data_dir is None:
        data_dir = os.path.dirname(os.path.abspath(base_dir))

    data = load_data_redback_object(object_name=name, data_source=data_source,
                                    outdir=data_dir)
    transient = create_redback_transient(
        object_name=name,
        data_source=data_source,
        data=data,
        data_mode='flux_density',
        exclude_bands=exclude_bands,
        outdir=data_dir,
    )

    if plot:
        model_func = redback.model_library.all_models_dict[model]
        transient.plot_lightcurve(
            model=model_func,
            posterior=result.posterior,
            model_kwargs=result.model_kwargs,
            random_models=random_models,
            band_colors=BAND_COLORS,
            save=False,
            show=True,
        )

    return result, transient


# backwards-compatible alias
plot_redback_result = load_redback_result



_BAND_FREQS_HZ = {
    'u': 8.60e14, 'g': 6.38e14, 'r': 4.86e14,
    'i': 4.01e14, 'z': 3.30e14, 'y': 3.00e14,
}

_TDE_ANALYTICAL_DEFAULTS = {
    'mej': 1.0, 'vej': 1e4, 'kappa': 0.1, 'kappa_gamma': 10.0,
    'temperature_floor': 5000.0, 'l0': 1e55, 't_0_turn': 50.0,
}


def plot_sed(
    result,
    model,
    t_days_from_peak=0,
    title=None,
    model_func=None,
    redshift=None,
    n_draws=200,
    n_freq=500,
    apply_igm=True,
    sigma=5,
    figsize=(9, 7),
    plot_blackbody=None,
    blackbody_radius_cm=None,
    peak_search_range=(0.1, 500),
    peak_search_n=300,
    log=False,
    y_units='flux_density',
    distance_modulus=True,
):
    """
    Plot the posterior-predictive SED from a fitted redback result at a fixed
    observer-frame time relative to the light curve peak.

    Evaluates the model at ``t_days_from_peak`` across a grid of observer-frame
    frequencies, then plots flux density (μJy) vs observer-frame wavelength (Å).
    The peak time is found by evaluating the median posterior over
    ``peak_search_range`` and summing flux across all LSST bands.

    Parameters
    ----------
    result : redback result
        Fitted result object.
    model : str
        Redback model name (e.g. 'tde_analytical').
    t_days_from_peak : float
        Observer-frame days relative to peak (negative = before peak,
        positive = after). Default: 0 (at peak).
    title : str or None
        Full plot title. None generates a default from model/t_days/redshift.
    model_func : callable or None
        Model function. If None, looked up from redback.model_library.
    redshift : float, list of float, or None
        Redshift(s) to plot. If a list, one curve per redshift is drawn using
        a colour gradient. If None, uses the median posterior redshift.
    n_draws : int
        Number of posterior samples. Default: 200.
    n_freq : int
        Number of frequency grid points. Default: 500.
    apply_igm : bool
        If True (default), apply Madau (1995) Lyman-alpha forest IGM
        absorption to the SED. Observer-frame wavelengths below
        1216*(1+z) Å are attenuated; below 912*(1+z) Å are zeroed.
    figsize : tuple
        Figure size. Default: (9, 7).
    plot_blackbody : float or None
        If given, overlay a blackbody at this temperature (Kelvin) for each
        redshift, with IGM applied. Requires ``blackbody_radius_cm``.
        Default: None.
    blackbody_radius_cm : float or None
        Photospheric radius in cm used to compute the solid angle Ω = π (R/d_L)².
        Typical TDE photospheres are 10¹³–10¹⁵ cm (a few to tens of AU).
        Required when ``plot_blackbody`` is set.
    peak_search_range : tuple of (float, float)
        Observer-frame time range (days) to search for the peak.
        Default: (0.1, 500).
    peak_search_n : int
        Number of time points in the peak search grid. Default: 300.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    import numpy as np
    import scipy.stats

    if result is not None and model_func is None:
        model_func = redback.model_library.all_models_dict[model]

    if result is not None:
        param_cols = [c for c in result.posterior.columns if c not in ('log_likelihood', 'log_prior')]
        samples = result.posterior[param_cols].sample(n_draws, replace=True).reset_index(drop=True)
        median_params_base = result.posterior[param_cols].median().to_dict()
    else:
        param_cols = samples = median_params_base = None

    # Normalise redshift to a list; track whether single-z mode for title/labels.
    if isinstance(redshift, (list, tuple)):
        redshift_list = list(redshift)
        multi_z = True
    else:
        z_val = redshift if redshift is not None else result.posterior['redshift'].median()
        redshift_list = [z_val]
        multi_z = False

    import sncosmo

    c_angstrom = 2.998e18  # speed of light in Å/s

    # Derive plot wavelength range from the actual sncosmo LSST bandpasses.
    _lsst_bands = ['lsstu', 'lsstg', 'lsstr', 'lssti', 'lsstz', 'lssty']
    _bps = [sncosmo.get_bandpass(b) for b in _lsst_bands]
    wave_plot_min = min(bp.wave[bp.trans > 0.001 * bp.trans.max()].min() for bp in _bps)
    wave_plot_max = max(bp.wave[bp.trans > 0.001 * bp.trans.max()].max() for bp in _bps)

    # Frequency grid spanning the full Rubin observer-frame coverage.
    freq_min = c_angstrom / wave_plot_max
    freq_max = c_angstrom / wave_plot_min
    freq_obs = np.linspace(freq_min, freq_max, n_freq)
    wave_obs_ang = c_angstrom / freq_obs  # observer-frame wavelength
    order = np.argsort(wave_obs_ang)
    w = wave_obs_ang[order]

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 5], hspace=0.0)
    ax_filt = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    lsst_colors = [BAND_COLORS[b] for b in _lsst_bands]
    for color, bp in zip(lsst_colors, _bps):
        ax_filt.plot(bp.wave, bp.trans, color=color, lw=2, alpha=0.8)
    ax_filt.set_xlim(wave_plot_min, wave_plot_max)
    ax_filt.axis('off')

    if title is None:
        sign = '+' if t_days_from_peak >= 0 else ''
        if multi_z:
            title = f'{model}  |  {sign}{t_days_from_peak:.1f} d from peak'
        else:
            title = f'{model}  |  {sign}{t_days_from_peak:.1f} d from peak  |  z = {redshift_list[0]:.3f}'
    ax_filt.set_title(title, fontsize=40)

    # Colour map: single z → steelblue; multiple z → gradient low→high z.
    if multi_z:
        cmap = plt.cm.plasma
        z_norm = [(z - min(redshift_list)) / (max(redshift_list) - min(redshift_list) or 1)
                  for z in redshift_list]
        curve_colors = [cmap(0.15 + 0.7 * t) for t in z_norm]
    else:
        curve_colors = ['steelblue']

    tail = (1 - scipy.stats.norm.cdf(sigma)) * 100

    # Pre-compute reference d_L for distance_modulus=False rescaling of model draws.
    if not distance_modulus and result is not None:
        from astropy.cosmology import Planck18 as cosmo
        _d_ref_cm = cosmo.luminosity_distance(redshift_list[0]).to('cm').value

    for z, color in zip(redshift_list, curve_colors):
        if apply_igm and z > 0:
            from thor.utils.lightcurve_sims import igm_laf_transmission
            igm_trans = igm_laf_transmission(wave_obs_ang, z)
        else:
            igm_trans = np.ones(n_freq)

        if result is not None:
            # Find peak at this redshift.
            median_params = dict(median_params_base)
            median_params['redshift'] = z
            t_search = np.linspace(peak_search_range[0], peak_search_range[1], peak_search_n)
            total_flux = np.zeros(peak_search_n)
            for freq in freq_obs[::max(1, n_freq // 20)]:
                try:
                    total_flux += model_func(
                        t_search, **median_params,
                        frequency=np.full(peak_search_n, freq),
                        output_format='flux_density',
                    )
                except Exception:
                    pass
            t_peak = t_search[np.argmax(total_flux)]
            t_days = t_peak + t_days_from_peak
            times_grid = np.full(n_freq, t_days)

            draws = []
            for _, row in samples.iterrows():
                params = row.to_dict()
                params['redshift'] = z
                try:
                    fd = model_func(
                        times_grid, **params,
                        frequency=freq_obs,
                        output_format='flux_density',
                    )
                    draws.append(fd * 1e3 * igm_trans)  # mJy → μJy, IGM applied
                except Exception:
                    continue

            if not draws:
                print(f"  Warning: all draws failed for z={z}, skipping.")
            else:
                draws = np.array(draws)

                # Remove distance dimming: rescale all z to the reference distance.
                if not distance_modulus:
                    from astropy.cosmology import Planck18 as cosmo
                    d_l_z_cm = cosmo.luminosity_distance(z).to('cm').value
                    draws = draws * (d_l_z_cm / _d_ref_cm) ** 2

                # Convert μJy → F_λ [erg/s/cm²/Å] if requested.
                # F_λ = F_ν * c / λ²,  F_ν[cgs] = flux_μJy * 1e-29 erg/s/cm²/Hz
                if y_units == 'spectral_flux_density':
                    conv = c_angstrom * 1e-29 / wave_obs_ang ** 2  # shape (n_freq,)
                    draws = draws * conv[np.newaxis, :]

            median = np.median(draws, axis=0)
            lo, hi = np.percentile(draws, [tail, 100 - tail], axis=0)

            z_label = f'z = {z:.2f}' if multi_z else 'Thermal TDE'
            ax.plot(w, median[order], color=color, lw=2, label=z_label)
            ax.fill_between(w, lo[order], hi[order], alpha=0.15, color=color,
                            label=f'{sigma}σ' if not multi_z else None)

        if plot_blackbody is not None:
            from thor.utils.lightcurve_sims import sim_blackbody
            from astropy.cosmology import Planck18 as cosmo
            if distance_modulus and blackbody_radius_cm is None:
                raise ValueError("blackbody_radius_cm is required when plot_blackbody is set and distance_modulus=True.")
            if distance_modulus:
                d_l_cm = cosmo.luminosity_distance(z).to('cm').value
                solid_angle_sr = np.pi * (blackbody_radius_cm / d_l_cm) ** 2
            else:
                solid_angle_sr = np.pi
            bb_wave, bb_f_lam = sim_blackbody(
                plot_blackbody, z,
                wavelengths_ang=c_angstrom / freq_obs / (1 + z),
                solid_angle_sr=solid_angle_sr,
                apply_igm=apply_igm,
            )
            if y_units == 'spectral_flux_density':
                # sim_blackbody already returns F_λ [erg/s/cm²/Å]
                bb_y = bb_f_lam
            else:
                # Convert F_λ → F_ν [μJy]
                bb_f_nu_ujy = bb_f_lam * bb_wave ** 2 / c_angstrom / 1e-23 * 1e6
                bb_y = bb_f_nu_ujy
            bb_order = np.argsort(bb_wave)
            if multi_z:
                bb_label = f'z = {z:.2f}'
            else:
                bb_label = f'BB {plot_blackbody:.0f} K'
            ax.plot(bb_wave[bb_order], bb_y[bb_order],
                    color=color, lw=2, ls='--', label=bb_label)

    ax.set_xlabel('Observer-frame wavelength (Å)', fontsize=36)
    if y_units == 'spectral_flux_density':
        ax.set_ylabel(r'Spectral flux density (erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)', fontsize=36)
    else:
        ax.set_ylabel('Flux density (μJy)', fontsize=36)
    ax.tick_params(axis='both', labelsize=28, length=12, width=3)
    ax.set_xlim(wave_plot_min, wave_plot_max)
    if log:
        ax.set_yscale('log')
    ax.legend(fontsize=28)

    plt.tight_layout()
    plt.show()

    return fig, ax


def plot_tde_analytical(
    redshift=0.01,
    times=None,
    params=None,
    bands=None,
    ax=None,
):
    """
    Plot a TDE analytical model light curve with manually specified parameters.

    Parameters
    ----------
    redshift : float
        Source redshift. Default: 0.01.
    times : array-like or None
        Observer-frame time grid in days. Default: np.linspace(0, 300, 500).
    params : dict or None
        Model parameters passed to tde_analytical. Any keys not supplied
        fall back to _TDE_ANALYTICAL_DEFAULTS:
        mej, vej, kappa, kappa_gamma, temperature_floor, l0, t_0_turn.
    bands : list of str or None
        Bands to plot. Must be keys of _BAND_FREQS_HZ.
        Default: all six ugrizy bands.
    ax : matplotlib Axes or None
        Axes to plot into. If None, creates a (3:1) two-panel figure with
        a parameter summary on the right.

    Returns
    -------
    fig, ax : Figure and Axes  (fig is None when an external ax is passed)
    """
    import numpy as np
    from redback.transient_models.tde_models import tde_analytical

    if times is None:
        times = np.linspace(0, 300, 500)
    times = np.asarray(times, dtype=float)

    p = dict(_TDE_ANALYTICAL_DEFAULTS)
    if params is not None:
        p.update(params)

    if bands is None:
        bands = list(_BAND_FREQS_HZ.keys())

    standalone = ax is None
    if standalone:
        fig, (ax, ax_text) = plt.subplots(
            1, 2, figsize=(12, 5), gridspec_kw={'width_ratios': [3, 1]}
        )
    else:
        fig = None

    for band in bands:
        freq = _BAND_FREQS_HZ[band]
        color = BAND_COLORS.get(band, None)
        flux = tde_analytical(
            times, redshift=redshift, **p,
            frequency=np.full(len(times), freq),
            output_format='flux_density',
        ) * 1e-26  # mJy → erg/s/cm²/Hz
        ax.plot(times, flux, color=color, label=band)

    ax.legend(fontsize=13)
    ax.set_xlabel('Time (days)', size=16)
    ax.set_ylabel(r'Flux density (erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$)', size=16)
    ax.set_title(f'TDE Analytical Light Curve  z = {redshift}', size=16)

    if standalone:
        param_str = f'redshift = {redshift}\n' + '\n'.join(
            f'{k} = {v:.3g}' for k, v in p.items()
        )
        ax_text.axis('off')
        ax_text.text(0.1, 0.5, param_str, transform=ax_text.transAxes,
                     fontsize=12, verticalalignment='center', family='monospace')
        plt.tight_layout()
        plt.show()

    return fig, ax


class RubinSimulator:
    """
    Simulate Rubin/LSST photometry for a fitted redback model using lightcurvelynx.

    Parameters
    ----------
    result : redback result
        Fitted result object. Median posterior is used as the model parameters.
    model : str
        Redback model name (e.g. 'tde_analytical', 'salt2').
    survey : str
        'baseline' or 'ddf'. Selects the correct OpSim database automatically
        when used with data_dir.
    data_dir : str
        Directory containing the OpSim .db files. The correct file is chosen
        based on survey. Default: current working directory.
    opsim_path : str or None
        Explicit path to an OpSim database, overriding data_dir + survey lookup.
    redshift : float or None
        Override redshift. None uses the median posterior redshift.
    filters : list of str or None
        LSST filters to simulate. Default: ['g', 'r', 'i', 'z'].
    phase_bounds : tuple of (float or None, float or None)
        (min, max) phase in days passed to RedbackWrapperModel. Use None for
        open-ended upper bound (observations beyond the model range are
        zero-padded). Default: (0.1, None).
    obs_time_window_offset : tuple of (float, float) or None
        (days_before, days_after) the explosion time to include observations.
        E.g. (-5, 20) observes from 5 days before to 20 days after t0,
        producing pre-explosion non-detections useful for constraining t0.
        None uses the full survey window. Default: None.
    min_snr : float
        Minimum SNR threshold for flagging an observation as a detection
        in results_augment_lightcurves. Default: 5.0.
    """

    OPSIM_FILENAMES = {
        'baseline': 'p13_baseline_v5.3.0_10yrs.db',
        'ddf':      'ddf_sd_v5.3.0_10yrs.db',
    }

    # Models that must go through SncosmoWrapperModel rather than RedbackWrapperModel.
    # Maps redback model name → sncosmo source name.
    SNCOSMO_MODELS = {
        'salt2': 'salt2',
        'salt3': 'salt3',
    }

    BAND_COLORS = {
        'u': BAND_COLORS['lsstu'],
        'g': BAND_COLORS['lsstg'],
        'r': BAND_COLORS['lsstr'],
        'i': BAND_COLORS['lssti'],
        'z': BAND_COLORS['lsstz'],
        'y': BAND_COLORS['lssty'],
    }

    def __init__(
        self,
        result,
        model,
        survey,
        data_dir='.',
        opsim_path=None,
        redshift=None,
        filters=None,
        phase_bounds=(0.1, None),
        obs_time_window_offset=None,
        min_snr=5.0,
        apply_igm=True,
    ):
        if survey not in ('baseline', 'ddf'):
            raise ValueError(f"survey must be 'baseline' or 'ddf', got {survey!r}")

        self.result = result
        self.model = model
        self.survey = survey
        self.opsim_path = opsim_path or os.path.join(data_dir, self.OPSIM_FILENAMES[survey])
        self.redshift = redshift
        self.filters = filters or ['g', 'r', 'i', 'z']
        self.phase_bounds = phase_bounds
        self.obs_time_window_offset = obs_time_window_offset
        self.min_snr = min_snr
        self.apply_igm = apply_igm
        self.lightcurves = None
        self._params = None

        self._setup()

    @classmethod
    def from_params(
        cls,
        params,
        model,
        survey,
        data_dir='.',
        opsim_path=None,
        filters=None,
        phase_bounds=(0.1, None),
        obs_time_window_offset=None,
        min_snr=5.0,
        apply_igm=True,
    ):
        """
        Create a RubinSimulator from a manually-specified parameter dict,
        without requiring a fitted redback result object.

        Parameters
        ----------
        params : dict
            Model parameters (e.g. ``{'mej': 1.0, 'vej': 1e4, 'kappa': 0.1,
            'redshift': 0.5, ...}``).  A ``'redshift'`` key is required.
            ``'t0'`` will be set automatically to the survey start time.
        model : str
            Redback model name (e.g. 'tde_analytical').
        survey : str
            'baseline' or 'ddf'.
        data_dir : str
            Directory containing the OpSim .db files. Default: current directory.
        opsim_path : str or None
            Explicit path to an OpSim database, overriding data_dir + survey lookup.
        filters : list of str or None
            LSST filters to simulate. Default: ['g', 'r', 'i', 'z'].
        phase_bounds : tuple of (float or None, float or None)
            (min, max) phase in days. Default: (0.1, None).
        obs_time_window_offset : tuple of (float, float) or None
            (days_before, days_after) around explosion. Default: None.
        min_snr : float
            Detection SNR threshold. Default: 5.0.
        apply_igm : bool
            Apply Madau (1995) IGM Lyman-alpha forest absorption. Default: True.

        Returns
        -------
        sim : RubinSimulator

        Examples
        --------
        >>> sim = RubinSimulator.from_params(
        ...     params={
        ...         'mej': 1.0, 'vej': 1e4, 'kappa': 0.1,
        ...         'kappa_gamma': 10.0, 'temperature_floor': 5000.0,
        ...         'l0': 1e55, 't_0_turn': 50.0, 'redshift': 0.5,
        ...     },
        ...     model='tde_analytical',
        ...     survey='baseline',
        ...     data_dir='../../data',
        ...     filters=['g', 'r', 'i', 'z'],
        ... )
        >>> sim.simulate()
        >>> sim.plot()
        """
        if 'redshift' not in params:
            raise ValueError("params must contain a 'redshift' key.")

        # Build a minimal mock object that _setup() can use in place of a real result.
        # We store _manual_params so _setup() can detect this path.
        instance = cls.__new__(cls)
        instance.result = None
        instance._manual_params = dict(params)
        instance.model = model
        instance.survey = survey
        if survey not in ('baseline', 'ddf'):
            raise ValueError(f"survey must be 'baseline' or 'ddf', got {survey!r}")
        instance.opsim_path = opsim_path or os.path.join(data_dir, cls.OPSIM_FILENAMES[survey])
        instance.redshift = params['redshift']
        instance.filters = filters or ['g', 'r', 'i', 'z']
        instance.phase_bounds = phase_bounds
        instance.obs_time_window_offset = obs_time_window_offset
        instance.min_snr = min_snr
        instance.apply_igm = apply_igm
        instance.lightcurves = None
        instance._params = None
        instance._setup()
        return instance

    def _setup(self):
        """Load OpSim db, build survey_info and the appropriate source model."""
        from lightcurvelynx.obstable.opsim import OpSim
        from lightcurvelynx.astro_utils.passbands import PassbandGroup
        from lightcurvelynx.survey_info import SurveyInfo
        from lightcurvelynx.math_nodes.ra_dec_sampler import ObsTableRADECSampler
        from lightcurvelynx.utils.extrapolate import ZeroPadding
        import numpy as np

        opsim_db = OpSim.from_db(self.opsim_path)
        opsim_db = opsim_db.filter_rows(np.isin(opsim_db['filter'], self.filters))
        t_min, _ = opsim_db.time_bounds()

        self._survey_info = SurveyInfo(
            obstable=opsim_db,
            passbands=PassbandGroup.from_preset(preset='LSST', filters=self.filters, units='nm'),
        )

        if hasattr(self, '_manual_params'):
            # from_params() path: use the dict directly
            params = dict(self._manual_params)
        else:
            params = (
                self.result.posterior
                .drop(columns=['log_likelihood', 'log_prior'], errors='ignore')
                .median()
                .to_dict()
            )
            if self.redshift is not None:
                params['redshift'] = self.redshift
        self._params = params

        ra_dec_radius = 1.5 if self.survey == 'ddf' else 3.0
        ra_dec_sampler = ObsTableRADECSampler(opsim_db, radius=ra_dec_radius)

        if self.model in self.SNCOSMO_MODELS:
            # sncosmo-native models: use SncosmoWrapperModel to avoid the
            # sncosmo.Model vs sncosmo.Source mismatch in RedbackWrapperModel.
            from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel
            self._t0 = t_min  # place SN peak at survey start so it falls in the LSST window
            self._source = SncosmoWrapperModel(
                self.SNCOSMO_MODELS[self.model],
                x0=params['x0'],
                x1=params['x1'],
                c=params['c'],
                redshift=params['redshift'],
                t0=self._t0,
                ra=ra_dec_sampler.ra,
                dec=ra_dec_sampler.dec,
                time_extrapolation=(ZeroPadding(), ZeroPadding()),
            )
        else:
            from lightcurvelynx.models.redback_models import RedbackWrapperModel
            params['t0'] = t_min  # redback t0 = survey start MJD
            self._t0 = t_min

            # RedbackWrapperModel calls the redback function with
            # output_format='sncosmo_source' then queries it at observer-frame
            # wavelengths in compute_sed().  Wrapping the model function at the
            # frequency level would never fire, so IGM must be applied inside
            # compute_sed() where the wavelength array is available.
            if self.apply_igm and params.get('redshift', 0) > 0:
                from thor.utils.lightcurve_sims import igm_laf_transmission as _igm_fn
                _igm_z = float(params['redshift'])

                class _IGMRedbackWrapperModel(RedbackWrapperModel):
                    def compute_sed(self, times, wavelengths, graph_state=None, **kwargs):
                        flux = super().compute_sed(times, wavelengths, graph_state, **kwargs)
                        igm = _igm_fn(wavelengths, _igm_z)
                        return flux * igm[np.newaxis, :]

                wrapper_cls = _IGMRedbackWrapperModel
            else:
                wrapper_cls = RedbackWrapperModel

            self._source = wrapper_cls(
                redback.model_library.all_models_dict[self.model],
                parameters=params,
                ra=ra_dec_sampler.ra,
                dec=ra_dec_sampler.dec,
                phase_bounds=self.phase_bounds,
                time_extrapolation=(ZeroPadding(), ZeroPadding()),
            )

    def simulate(self, n_sims=1):
        """
        Run the simulation.

        Parameters
        ----------
        n_sims : int
            Number of lightcurves to simulate. Default: 1.

        Returns
        -------
        lightcurves : nested_pandas.NestedFrame
            Augmented with SNR, detection flag, AB mag/magerr columns.
        """
        from lightcurvelynx.simulate import simulate_lightcurves
        from lightcurvelynx.utils.post_process_results import results_augment_lightcurves
        self.lightcurves = simulate_lightcurves(
            self._source, n_sims, self._survey_info,
            obs_time_window_offset=self.obs_time_window_offset,
        )
        results_augment_lightcurves(self.lightcurves, min_snr=self.min_snr)
        return self.lightcurves

    # Short-name → LSST-qualified name for filter remapping before from_lightcurvelynx.
    _FILTER_REMAP = {
        'u': 'lsstu', 'g': 'lsstg', 'r': 'lsstr',
        'i': 'lssti', 'z': 'lsstz', 'y': 'lssty',
    }

    def to_transient(
        self,
        name,
        idx=0,
        use_phase_model=False,
        include_upper_limits=False,
        active_bands='all',
    ):
        """
        Convert a simulated lightcurve to a redback Transient object.

        Chains results_augment_lightcurves (already called by simulate()),
        remaps short filter names (g → lsstg etc.), and calls
        Transient.from_lightcurvelynx.

        Parameters
        ----------
        name : str
            Transient name passed to from_lightcurvelynx.
        idx : int
            Index of the simulated lightcurve to use. Default: 0.
        use_phase_model : bool
            If True, pass raw MJD times and use a t0_* fit model (e.g.
            t0_tde_analytical) so the explosion epoch is a free parameter.
            Default: False.
        include_upper_limits : bool
            Keep non-detections as upper limits. Default: False.
        active_bands : array-like or 'all'
            Bands to activate on the transient. Default: 'all'.

        Returns
        -------
        transient : redback Transient
        """
        import numpy as np

        if self.lightcurves is None:
            raise RuntimeError("No lightcurves yet — call simulate() first.")

        lc = self.lightcurves.iloc[idx]['lightcurve'].copy()

        # results_augment_lightcurves adds mag/magerr/detection; call it here
        # in case the user is calling to_transient() without having called
        # simulate() through the normal path (e.g. after loading from disk).
        if 'mag' not in lc.columns:
            from lightcurvelynx.utils.post_process_results import augment_single_lightcurve
            augment_single_lightcurve(lc, min_snr=self.min_snr, t0=self._t0)
        elif 'time_rel' not in lc.columns:
            lc['time_rel'] = lc['mjd'] - self._t0

        # Remap short filter names → LSST-qualified names for redback.
        lc['filter'] = lc['filter'].map(lambda f: self._FILTER_REMAP.get(f, f))

        return redback.transient.TDE.from_lightcurvelynx(
            name=name,
            data=lc,
            use_phase_model=use_phase_model,
            include_upper_limits=include_upper_limits,
            active_bands=active_bands,
        )

    def plot(self, idx=0, tmax_days=None, plot_magnitudes=True, title=None, ax=None):
        """
        Plot a simulated lightcurve.

        Parameters
        ----------
        idx : int
            Index into lightcurves to plot. Default: 0.
        tmax_days : float or None
            Clip lightcurve to this many days after t0. None shows all.
        plot_magnitudes : bool
            Plot AB magnitude instead of flux. Default: True.
        title : str or None
            Full plot title. None generates a default title from model/redshift/survey.
        ax : matplotlib Axes or None
            Axes to plot into. None creates a new figure.

        Returns
        -------
        ax : matplotlib Axes
        """
        import numpy as np

        if self.lightcurves is None:
            raise RuntimeError("No lightcurves yet — call simulate() first.")

        lc = self.lightcurves.iloc[idx]['lightcurve'].copy()
        lc['days'] = lc['mjd'] - self._t0
        if tmax_days is not None:
            lc = lc[lc['days'] <= tmax_days]

        if title is None:
            z = self._params['redshift']
            title = f'{self.model} z={z:.3f} [{self.survey}] simulated LSST photometry'

        if ax is None:
            fig, ax = plt.subplots(figsize=(9, 7))

        filters = lc['filter'].values
        days = lc['days'].values

        if plot_magnitudes and 'mag' in lc.columns:
            det = lc['detection'].values if 'detection' in lc.columns else np.ones(len(lc), dtype=bool)
            for band in sorted(set(filters)):
                mask = (filters == band) & det
                if not mask.any():
                    continue
                color = self.BAND_COLORS.get(band, None)
                ax.errorbar(
                    days[mask], lc['mag'].values[mask],
                    yerr=lc['magerr'].values[mask],
                    fmt='o', color=color, label=band,
                    markersize=12, elinewidth=3, capsize=6,
                )
        else:
            fluxes = lc['flux'].values
            fluxerrs = lc['fluxerr'].values
            for band in sorted(set(filters)):
                mask = filters == band
                color = self.BAND_COLORS.get(band, None)
                ax.errorbar(
                    days[mask], fluxes[mask], yerr=fluxerrs[mask],
                    fmt='o', color=color, label=band,
                    markersize=12, elinewidth=3, capsize=6,
                )

        ax.set_xlabel('Days', fontsize=36)
        ylabel = 'AB magnitude' if plot_magnitudes else 'Flux (nJy)'
        ax.set_ylabel(ylabel, fontsize=36)
        ax.set_title(title, fontsize=40)
        ax.tick_params(axis='both', labelsize=28, length=12, width=3)
        if plot_magnitudes:
            ax.invert_yaxis()
        ax.legend(fontsize=14, markerscale=1.5)
        plt.tight_layout()
        plt.show()
        return ax

    def plot_composite_lightcurve(
        self, colors, idx=0, tmax_days=None, max_sep_days=7, title=None, ax=None
    ):
        """
        Plot color lightcurves from paired band observations.

        For each color string in ``colors`` (e.g. ``'g-r'``), finds pairs of
        detections in the two bands within ``max_sep_days`` of each other,
        computes the magnitude difference (band1 - band2), and plots it at the
        median day of the two observations.

        Parameters
        ----------
        colors : list of str
            Color indices to compute, e.g. ``['g-r', 'u-g']``.  Each string
            must be of the form ``'<band1>-<band2>'``.
        idx : int
            Index into lightcurves to use. Default: 0.
        tmax_days : float or None
            Clip to this many days after t0. None shows all.
        max_sep_days : float
            Maximum separation in days between paired observations. Default: 7.
        title : str or None
            Plot title. None generates a default.
        ax : matplotlib Axes or None
            Axes to plot into. None creates a new figure.

        Returns
        -------
        ax : matplotlib Axes
        """
        import numpy as np

        if self.lightcurves is None:
            raise RuntimeError("No lightcurves yet — call simulate() first.")

        lc = self.lightcurves.iloc[idx]['lightcurve'].copy()
        lc['days'] = lc['mjd'] - self._t0
        if tmax_days is not None:
            lc = lc[lc['days'] <= tmax_days]

        det = lc['detection'].values if 'detection' in lc.columns else np.ones(len(lc), dtype=bool)
        lc = lc[det & np.isfinite(lc['mag'].values) & np.isfinite(lc['magerr'].values)]

        if title is None:
            z = self._params['redshift']
            title = f'{self.model} z={z:.3f} [{self.survey}] color lightcurves'

        if ax is None:
            fig, ax = plt.subplots(figsize=(9, 7))

        for color_str in colors:
            parts = color_str.split('-')
            if len(parts) != 2:
                raise ValueError(f"Color string must be '<band1>-<band2>', got {color_str!r}")
            band1, band2 = parts

            b1 = lc[lc['filter'] == band1]
            b2 = lc[lc['filter'] == band2]
            if b1.empty or b2.empty:
                continue

            days1 = b1['days'].values
            mag1 = b1['mag'].values
            err1 = b1['magerr'].values
            days2 = b2['days'].values
            mag2 = b2['mag'].values
            err2 = b2['magerr'].values

            used_j = set()
            plot_days, plot_col, plot_err = [], [], []
            for i in range(len(days1)):
                diffs = np.abs(days2 - days1[i])
                candidates = np.where(diffs <= max_sep_days)[0]
                if len(candidates) == 0:
                    continue
                j = candidates[np.argmin(diffs[candidates])]
                if j in used_j:
                    continue
                used_j.add(j)
                plot_days.append((days1[i] + days2[j]) / 2.0)
                plot_col.append(mag1[i] - mag2[j])
                plot_err.append(np.sqrt(err1[i] ** 2 + err2[j] ** 2))

            if not plot_days:
                continue

            plot_days = np.array(plot_days)
            plot_col = np.array(plot_col)
            plot_err = np.array(plot_err)
            order = np.argsort(plot_days)

            fill_color = self.BAND_COLORS.get(band2, 'gray')
            edge_color = self.BAND_COLORS.get(band1, 'black')
            ax.errorbar(
                plot_days[order], plot_col[order], yerr=plot_err[order],
                fmt='o', color=fill_color, mec=edge_color, mew=2,
                label=color_str, markersize=10, elinewidth=2, capsize=5,
                ecolor=fill_color,
            )

        ax.axhline(0, color='gray', lw=1, ls='--', alpha=0.5)
        ax.set_xlabel('Days', fontsize=36)
        ax.set_ylabel('Color (mag)', fontsize=36)
        ax.set_title(title, fontsize=40)
        ax.tick_params(axis='both', labelsize=28, length=12, width=3)
        ax.legend(fontsize=22, markerscale=1.5)
        plt.tight_layout()
        plt.show()
        return ax


class ArtificialRubinSimulator:
    """
    Simulate Rubin/LSST photometry with idealized uniform cadence.

    Instead of an OpSim pointing database, generates one observation per filter
    per ``cadence_days`` over a fixed time window.  Uses LSST filter central
    frequencies and representative single-visit 5σ depths to add realistic
    photometric noise.

    Parameters
    ----------
    result : redback result
        Fitted result object. Median posterior is used as the model parameters.
    model : str
        Redback model name (e.g. 'tde_analytical').
    redshift : float or None
        Override redshift. None uses the median posterior redshift.
    filters : list of str, 'rubin', 'flat', or None
        LSST filters to simulate. 'rubin' (default) evaluates the model at each
        filter's central frequency. 'flat' integrates across each filter's full
        wavelength range with 100% throughput (average of ``flat_n_samples``
        frequencies uniformly spaced across the band). A list of band names uses
        central-frequency mode for those bands.
    flat_n_samples : int
        Number of frequency samples per band in flat-filter mode. Default: 20.
    cadence_days : float
        Days between observations in each filter. Default: 7.
    t_start : float
        Start time in days post-explosion. Default: 0.1.
    t_end : float
        End time in days post-explosion. Default: 300.
    apply_igm : bool
        Apply Madau (1995) IGM Lyman-alpha forest absorption. Default: True.
    min_snr : float
        SNR threshold for flagging a point as a detection. Default: 5.0.
    """

    # Representative single-visit 5σ depths (AB mag), from Ivezic+2019
    LSST_5SIGMA_DEPTHS = {
        'u': 23.9, 'g': 25.0, 'r': 24.7, 'i': 24.0, 'z': 23.3, 'y': 22.1,
    }

    # Central frequencies in Hz
    LSST_FREQS_HZ = {
        'u': 8.60e14, 'g': 6.38e14, 'r': 4.86e14,
        'i': 4.01e14, 'z': 3.30e14, 'y': 3.00e14,
    }

    # Band edge frequencies in Hz (ν_min, ν_max), from approximate LSST filter edges
    LSST_BAND_RANGES_HZ = {
        'u': (7.50e14, 9.38e14),  # 320–400 nm
        'g': (5.44e14, 7.50e14),  # 400–551 nm
        'r': (4.34e14, 5.44e14),  # 552–691 nm
        'i': (3.66e14, 4.34e14),  # 691–819 nm
        'z': (3.25e14, 3.66e14),  # 819–923 nm
        'y': (2.78e14, 3.16e14),  # 950–1080 nm
    }

    BAND_COLORS = RubinSimulator.BAND_COLORS

    def __init__(
        self,
        result=None,
        model=None,
        redshift=None,
        filters=None,
        cadence_days=7,
        t_start=0.1,
        t_end=300,
        apply_igm=True,
        min_snr=5.0,
        flat_n_samples=20,
        blackbody_temperature_k=None,
        blackbody_radius_cm=None,
    ):
        if result is None and blackbody_temperature_k is None:
            raise ValueError("Provide either 'result' (redback fit) or 'blackbody_temperature_k'.")
        self.result = result
        self.model = model
        self.redshift = redshift
        self.blackbody_temperature_k = blackbody_temperature_k
        self.blackbody_radius_cm = blackbody_radius_cm
        if filters == 'flat':
            self._filter_mode = 'flat'
            self.filters = ['u', 'g', 'r', 'i', 'z', 'y']
        elif filters == 'rubin' or filters is None:
            self._filter_mode = 'rubin'
            self.filters = ['u', 'g', 'r', 'i', 'z', 'y']
        else:
            self._filter_mode = 'rubin'
            self.filters = filters
        self.flat_n_samples = flat_n_samples
        self.cadence_days = cadence_days
        self.t_start = t_start
        self.t_end = t_end
        self.apply_igm = apply_igm
        self.min_snr = min_snr
        self.lightcurves = None
        self._setup()

    def _setup(self):
        import numpy as np

        # 1σ flux noise per filter from 5σ depth [μJy] — same for both modes
        self._sigma_ujy = {
            f: 3631e6 * 10 ** (-self.LSST_5SIGMA_DEPTHS[f] / 2.5) / 5
            for f in self.filters
        }

        if self.blackbody_temperature_k is not None:
            self._bb_mode = True
            self._setup_blackbody()
        else:
            self._bb_mode = False
            self._setup_redback()

    def _setup_redback(self):
        import numpy as np

        param_cols = [c for c in self.result.posterior.columns
                      if c not in ('log_likelihood', 'log_prior')]
        self._params = self.result.posterior[param_cols].median().to_dict()
        if self.redshift is not None:
            self._params['redshift'] = self.redshift
        # Times are relative to explosion, so set t0=0
        self._params['t0'] = 0.0

        self._model_func = redback.model_library.all_models_dict[self.model]

        # IGM transmission at each filter's central wavelength
        z = self._params.get('redshift', 0)
        c_angstrom = 2.998e18  # Å/s
        if self.apply_igm and z > 0:
            from thor.utils.lightcurve_sims import igm_laf_transmission
            self._igm = {
                f: igm_laf_transmission(
                    np.array([c_angstrom / self.LSST_FREQS_HZ[f]]), z
                )[0]
                for f in self.filters
            }
        else:
            self._igm = {f: 1.0 for f in self.filters}

    def _setup_blackbody(self):
        import numpy as np
        from thor.utils.lightcurve_sims import sim_blackbody

        c_angstrom = 2.998e18  # Å/s
        z = self.redshift or 0

        if self.blackbody_radius_cm is not None:
            from astropy.cosmology import Planck18 as cosmo
            d_l_cm = cosmo.luminosity_distance(z).to('cm').value if z > 0 else 1e-10
            solid_angle = np.pi * (self.blackbody_radius_cm / d_l_cm) ** 2
        else:
            solid_angle = np.pi

        # Compute per-band flux [μJy] by integrating sim_blackbody across each band.
        # sim_blackbody returns F_λ [erg/s/cm²/Å] at observer-frame wavelengths.
        # Convert to F_ν [μJy]: F_ν = F_λ × λ_obs² / c
        self._bb_flux_ujy = {}
        for band in self.filters:
            nu_min, nu_max = self.LSST_BAND_RANGES_HZ[band]
            sample_freqs = np.linspace(nu_min, nu_max, self.flat_n_samples)
            wave_rest_ang = c_angstrom / sample_freqs / (1 + z)
            _, f_lam = sim_blackbody(
                self.blackbody_temperature_k, z,
                wavelengths_ang=wave_rest_ang,
                solid_angle_sr=solid_angle,
                apply_igm=self.apply_igm,
            )
            wave_obs_ang = wave_rest_ang * (1 + z)
            # F_λ → F_ν [μJy]: F_ν[erg/s/cm²/Hz] = F_λ × λ²/c → ×1e23 Jy → ×1e6 μJy
            f_nu_ujy = f_lam * wave_obs_ang ** 2 / c_angstrom / 1e-23 * 1e6
            self._bb_flux_ujy[band] = float(np.mean(f_nu_ujy))

    def simulate(self, n_sims=1):
        """
        Run the simulation.

        Parameters
        ----------
        n_sims : int
            Number of independent lightcurves to simulate. Default: 1.

        Returns
        -------
        lightcurves : list of pd.DataFrame
            One DataFrame per simulation with columns: mjd, filter, flux,
            fluxerr, mag, magerr, snr, detection.  flux/fluxerr in μJy.
        """
        import numpy as np
        import pandas as pd

        times = np.arange(self.t_start, self.t_end + self.cadence_days,
                          self.cadence_days)
        self.lightcurves = []

        for _ in range(n_sims):
            rows = []
            for band in self.filters:
                if self._bb_mode:
                    # Blackbody mode: constant flux at each time point
                    flux_true = np.full(len(times), self._bb_flux_ujy[band])
                elif self._filter_mode == 'flat':
                    # Integrate model SED across band with 100% throughput:
                    # sample n frequencies uniformly across the band and average.
                    nu_min, nu_max = self.LSST_BAND_RANGES_HZ[band]
                    sample_freqs = np.linspace(nu_min, nu_max, self.flat_n_samples)
                    flux_samples = np.array([
                        self._model_func(
                            times, **self._params,
                            frequency=np.full(len(times), nu),
                            output_format='flux_density',
                        )
                        for nu in sample_freqs
                    ])
                    flux_true = flux_samples.mean(axis=0) * 1e3 * self._igm[band]
                else:
                    freq = self.LSST_FREQS_HZ[band]
                    flux_mjy = self._model_func(
                        times, **self._params,
                        frequency=np.full(len(times), freq),
                        output_format='flux_density',
                    )
                    flux_true = flux_mjy * 1e3 * self._igm[band]  # mJy → μJy

                sigma = self._sigma_ujy[band]
                flux_obs = flux_true + np.random.normal(0, sigma, len(times))

                with np.errstate(divide='ignore', invalid='ignore'):
                    mag = np.where(
                        flux_obs > 0,
                        -2.5 * np.log10(flux_obs * 1e-6 / 3631),
                        np.nan,
                    )
                    magerr = np.where(
                        flux_obs > 0,
                        2.5 / np.log(10) * sigma / flux_obs,
                        np.nan,
                    )

                snr = flux_obs / sigma
                for i, t in enumerate(times):
                    rows.append({
                        'mjd':       t,
                        'filter':    band,
                        'flux':      flux_obs[i],
                        'fluxerr':   sigma,
                        'mag':       mag[i],
                        'magerr':    magerr[i],
                        'snr':       snr[i],
                        'detection': snr[i] >= self.min_snr,
                    })

            lc = (pd.DataFrame(rows)
                  .sort_values('mjd')
                  .reset_index(drop=True))
            self.lightcurves.append(lc)

        return self.lightcurves

    def plot(self, idx=0, tmax_days=None, plot_magnitudes=True, title=None, ax=None):
        """
        Plot a simulated lightcurve.

        Parameters
        ----------
        idx : int
            Index into lightcurves to plot. Default: 0.
        tmax_days : float or None
            Clip to this many days. None shows all.
        plot_magnitudes : bool
            Plot AB magnitude instead of flux. Default: True.
        title : str or None
            Plot title. None generates a default.
        ax : matplotlib Axes or None
            Axes to plot into. None creates a new figure.

        Returns
        -------
        ax : matplotlib Axes
        """
        import numpy as np

        if self.lightcurves is None:
            raise RuntimeError("No lightcurves yet — call simulate() first.")

        lc = self.lightcurves[idx].copy()
        if tmax_days is not None:
            lc = lc[lc['mjd'] <= tmax_days]

        if title is None:
            z = self._params['redshift']
            title = (f'{self.model} z={z:.3f} '
                     f'[artificial {self.cadence_days:.0f}d cadence] simulated LSST photometry')

        if ax is None:
            fig, ax = plt.subplots(figsize=(9, 7))

        for band in sorted(lc['filter'].unique()):
            mask = (lc['filter'] == band) & lc['detection']
            if not mask.any():
                continue
            color = self.BAND_COLORS.get(band)
            if plot_magnitudes:
                ax.errorbar(
                    lc.loc[mask, 'mjd'], lc.loc[mask, 'mag'],
                    yerr=lc.loc[mask, 'magerr'],
                    fmt='o', color=color, label=band,
                    markersize=12, elinewidth=3, capsize=6,
                )
            else:
                ax.errorbar(
                    lc.loc[mask, 'mjd'], lc.loc[mask, 'flux'],
                    yerr=lc.loc[mask, 'fluxerr'],
                    fmt='o', color=color, label=band,
                    markersize=12, elinewidth=3, capsize=6,
                )

        ax.set_xlabel('Days', fontsize=36)
        ax.set_ylabel('AB magnitude' if plot_magnitudes else 'Flux (μJy)', fontsize=36)
        ax.set_title(title, fontsize=40)
        ax.tick_params(axis='both', labelsize=28, length=12, width=3)
        if plot_magnitudes:
            ax.invert_yaxis()
        ax.legend(fontsize=14, markerscale=1.5)
        plt.tight_layout()
        plt.show()
        return ax

    def plot_composite_lightcurve(
        self, colors, idx=0, tmax_days=None, max_sep_days=7, title=None, ax=None
    ):
        """
        Plot color lightcurves from paired band observations.

        For each color string in ``colors`` (e.g. ``'g-r'``), finds pairs of
        detections in the two bands within ``max_sep_days`` of each other,
        computes the magnitude difference (band1 - band2), and plots it at the
        median day of the two observations.

        Parameters
        ----------
        colors : list of str
            Color indices to compute, e.g. ``['g-r', 'u-g']``.
        idx : int
            Index into lightcurves to use. Default: 0.
        tmax_days : float or None
            Clip to this many days. None shows all.
        max_sep_days : float
            Maximum separation in days between paired observations. Default: 7.
        title : str or None
            Plot title. None generates a default.
        ax : matplotlib Axes or None
            Axes to plot into. None creates a new figure.

        Returns
        -------
        ax : matplotlib Axes
        """
        import numpy as np

        if self.lightcurves is None:
            raise RuntimeError("No lightcurves yet — call simulate() first.")

        lc = self.lightcurves[idx].copy()
        if tmax_days is not None:
            lc = lc[lc['mjd'] <= tmax_days]

        det = lc['detection'].values if 'detection' in lc.columns else np.ones(len(lc), dtype=bool)
        lc = lc[det & np.isfinite(lc['mag'].values) & np.isfinite(lc['magerr'].values)]

        if title is None:
            z = self._params['redshift']
            title = (f'{self.model} z={z:.3f} '
                     f'[artificial {self.cadence_days:.0f}d cadence] color lightcurves')

        if ax is None:
            fig, ax = plt.subplots(figsize=(9, 7))

        for color_str in colors:
            parts = color_str.split('-')
            if len(parts) != 2:
                raise ValueError(f"Color string must be '<band1>-<band2>', got {color_str!r}")
            band1, band2 = parts

            b1 = lc[lc['filter'] == band1]
            b2 = lc[lc['filter'] == band2]
            if b1.empty or b2.empty:
                continue

            days1 = b1['mjd'].values
            mag1 = b1['mag'].values
            err1 = b1['magerr'].values
            days2 = b2['mjd'].values
            mag2 = b2['mag'].values
            err2 = b2['magerr'].values

            used_j = set()
            plot_days, plot_col, plot_err = [], [], []
            for i in range(len(days1)):
                diffs = np.abs(days2 - days1[i])
                candidates = np.where(diffs <= max_sep_days)[0]
                if len(candidates) == 0:
                    continue
                j = candidates[np.argmin(diffs[candidates])]
                if j in used_j:
                    continue
                used_j.add(j)
                plot_days.append((days1[i] + days2[j]) / 2.0)
                plot_col.append(mag1[i] - mag2[j])
                plot_err.append(np.sqrt(err1[i] ** 2 + err2[j] ** 2))

            if not plot_days:
                continue

            plot_days = np.array(plot_days)
            plot_col = np.array(plot_col)
            plot_err = np.array(plot_err)
            order = np.argsort(plot_days)

            fill_color = self.BAND_COLORS.get(band2, 'gray')
            edge_color = self.BAND_COLORS.get(band1, 'black')
            ax.errorbar(
                plot_days[order], plot_col[order], yerr=plot_err[order],
                fmt='o', color=fill_color, mec=edge_color, mew=2,
                label=color_str, markersize=10, elinewidth=2, capsize=5,
                ecolor=fill_color,
            )

        ax.axhline(0, color='gray', lw=1, ls='--', alpha=0.5)
        ax.set_xlabel('Days', fontsize=36)
        ax.set_ylabel('Color (mag)', fontsize=36)
        ax.set_title(title, fontsize=40)
        ax.tick_params(axis='both', labelsize=28, length=12, width=3)
        ax.legend(fontsize=22, markerscale=1.5)
        plt.tight_layout()
        plt.show()
        return ax
