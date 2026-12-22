"""Thermal emission from an optically thin graphite ring, calibrated by band excess."""
from pathlib import Path
from functools import lru_cache
import re
import numpy as np
from lifesim.core.modules import PhotonNoiseHEZDModule, TransmissionModule
from lifesim.util.constants import h, c, k, radius_sun as rsun, m_per_au as au

mearth = 5.9722e24      # Earth Mass [kg]
integrate = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz

@lru_cache(maxsize=4)
def _read_gra81(path):
    """
    Read, sort, and cache the graphite absorption-efficiency table Gra_81.

    Parameters
    ----------
    path : str
        Path to the Gra_81 optical-property file.

    Returns
    -------
    radii : np.ndarray
        Available grain radii in [micrometers], sorted in ascending order.
    wavelength : np.ndarray
        Wavelength grid in [m], sorted in ascending order.
    values : np.ndarray
        Dimensionless absorption efficiencies Q_abs for each grain radius and
        wavelength; shape (n_radii, n_wavelengths).

    Raises
    ------
    ValueError
        If the file contains no complete grain-radius blocks or if its blocks
        do not share the same wavelength grid.

    Notes
    -----
    The file's data are cached by path to avoid reading and parsing it repeatedly.
    """
    radii, blocks, waves, q = [], [], [], []
    reference = None
    def finish():
        """
        Validate and store the current grain-radius wavelength block.

        Returns
        -------
        None
            Updates the enclosing wavelength-grid reference and the list of
            absorption-efficiency blocks.

        Raises
        ------
        ValueError
            If the current block has a different wavelength grid from the first
            completed block.

        Notes
        -----
        This helper uses the enclosing ``waves``, ``q``, ``reference``, and
        ``blocks`` variables. Empty wavelength blocks are ignored.
        """
        nonlocal reference
        if not waves:
            return
        w = np.asarray(waves)
        if reference is None:
            reference = w
        elif w.shape != reference.shape or not np.allclose(w, reference):
            raise ValueError('Gra_81 blocks must share the wavelength grid.')
        blocks.append(q.copy())
    with open(path, encoding='ascii', errors='replace') as stream:
        for line in stream:
            match = re.match(r'\s*([+\-0-9.EeDd]+)\s*=\s*radius\(micron\)', line, re.I)
            if match:
                finish()
                radii.append(float(match.group(1).replace('D', 'E').replace('d', 'e')))
                waves, q = [], []
            elif radii:
                fields = line.replace('D', 'E').replace('d', 'e').split()
                try:
                    w, v = float(fields[0]), float(fields[1])
                except (ValueError, IndexError):
                    continue
                waves.append(w)
                q.append(v)
    finish()
    if not blocks or len(blocks) != len(radii):
        raise ValueError('No complete Gra_81 radius blocks found.')
    ri, wi = np.argsort(radii), np.argsort(reference)
    radii, wavelength = np.asarray(radii)[ri], reference[wi] * 1e-6
    values = np.asarray(blocks)[ri][:, wi]
    return radii, wavelength, values


def _planck(wavelength, temperature):
    """
    Calculate the blackbody energy spectral radiance from Planck's law.

    Parameters
    ----------
    wavelength : float or np.ndarray
        Wavelength or wavelengths in [m].
    temperature : float or np.ndarray
        Blackbody temperature or temperature map in [K].

    Returns
    -------
    B_lambda : float or np.ndarray
        Energy spectral radiance in [W m^-2 sr^-1 m^-1]. The output follows
        NumPy broadcasting of the wavelength and temperature inputs.

    Notes
    -----
    For positive wavelengths, zero temperature produces zero radiance.
    ``np.expm1`` improves numerical accuracy at small exponents, while
    exponents larger than 700 are treated as negligible emission to avoid
    floating-point overflow. This function returns energy, not photon,
    spectral radiance. Could also be implemented/changed in lifesim.util.radiation
    """
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        x = h * c / (np.asarray(wavelength) * k * np.asarray(temperature))
        return np.where(x > 700, 0.0,
                        2 * h * c**2 / np.asarray(wavelength)**5 / np.expm1(np.minimum(x, 700)))



class PhotonNoiseHEZD(PhotonNoiseHEZDModule):
    """Return transmitted photon rates for a uniform, face-on graphite ring."""

    def __init__(self, name, outer_radius_factor=11.5, grain_size_um=0.1,
                 sublimation_temperature=2000.0):
        super().__init__(name=name)
        self.add_socket(s_name='transmission_hezd', s_type=TransmissionModule)
        self.b = outer_radius_factor
        self.grain_size_um = grain_size_um
        self.t_sub_k = sublimation_temperature
        self.grain_density_kg_m3 = 2240.0
        self.gra_file = None
        self._thermal_cache = None

    def _optics(self):
        """Load and interpolate graphite absorption efficiencies for the grain size.

        Returns
        -------
        wavelength : np.ndarray
            Wavelength grid of the Gra_81 table in [m].
        q : np.ndarray
            Dimensionless absorption-efficiency spectrum Q_abs at the configured
            grain radius.
        key : tuple
            Cache-identification tuple containing the resolved file path and
            grain radius in [micrometers].

        Raises
        ------
        FileNotFoundError
            If the Gra_81 table cannot be found.
        ValueError
            If ``grain_size_um`` lies outside the grain-radius range in the table,
            or if the underlying table is invalid.

        Notes
        -----
        Q_abs is interpolated linearly between table values in log10(grain radius),
        not by selecting the nearest grain size. No extrapolation beyond the table
        is performed. Table data are cached using the resolved file path.
        """
        # Gra_81 is installed as package data in lifesim/data/.
        # Keep a manually specified path as an optional override.
        if self.gra_file is None:
            path = Path(__file__).resolve().parent.parent / 'data' / 'Gra_81'
        else:
            path = Path(self.gra_file).expanduser()

        if not path.is_file():
            raise FileNotFoundError(f'Gra_81 file not found: {path}')

        path = path.resolve()
        radii, wavelength, table = _read_gra81(str(path))
        a = self.grain_size_um

        if a < radii[0] or a > radii[-1]:
            raise ValueError('grain_size_um={} outside Gra_81 range [{}, {}] um.'.format(a, radii[0], radii[-1]))
        q = np.array([np.interp(np.log10(a), np.log10(radii), col) for col in table.T])
        return wavelength, q, (str(path), a)


    def noise(self, index=None, excess=0.01, band_um=(1.50, 1.80)):
        """Calibrate to a fractional energy-flux excess in a uniform band (µm).

        Read the target from the catalogue or data.single. Return photons/s
        per LIFE wavelength bin before throughput. dust_mass is in Earth masses.
        """
        # Read the host star and check the stellar and ring parameters.
        row = self.data.single if index is None else self.data.catalog.iloc[index]
        temp, radius, distance = (float(row[k]) for k in ('temp_s', 'radius_s', 'distance_s'))
        params = [temp, radius, distance, self.t_sub_k, self.grain_size_um,
                  self.grain_density_kg_m3]
        if not all(np.isfinite(params)) or min(params) <= 0:
            raise ValueError('Stellar and graphite parameters must be finite and positive.')
        if not np.isfinite(self.b) or self.b <= 1 or not np.isfinite(excess) or excess < 0:
            raise ValueError('Require outer_radius_factor > 1 and finite nonnegative excess.')

        # Load graphite absorption efficiencies and check the calibration band.
        wave, q, key = self._optics()
        lo, hi = np.asarray(band_um, dtype=float) * 1e-6
        if not wave[0] <= lo < hi <= wave[-1]:
            raise ValueError('Calibration band must be increasing and within Gra_81.')

        # Tabulate graphite emission on a temperature grid. This cooling curve
        # can be inverted to find dust temperatures and reused across stars.
        if self._thermal_cache is None or self._thermal_cache[0] != key:
            temperatures = np.geomspace(1, 1e5, 12000)
            cooling = integrate(q * _planck(wave, temperatures[:, None]), wave, axis=1)
            self._thermal_cache = key, temperatures, cooling
        _, temperatures, cooling = self._thermal_cache

        # Find the inner radius where stellar heating balances grain emission
        # at the sublimation temperature. The outer radius is a fixed multiple.
        heating = integrate(q * _planck(wave, temp), wave)
        sub_emission = integrate(q * _planck(wave, self.t_sub_k), wave)
        rin = radius * rsun / (2 * au) * np.sqrt(heating / sub_emission)
        rout = self.b * rin

        # Build a grid in AU spanning the outer diameter and select ring pixels.
        n = self.data.options.other['image_size']
        pixel_au = 2 * rout / n
        coord = (np.arange(n) - (n - 1) / 2) * pixel_au
        x, y = np.meshgrid(coord, coord)
        r = np.hypot(x, y)
        ring = (r >= rin) & (r <= rout)
        if not ring.any():
            raise ValueError('HEZD ring is unresolved on the selected grid.')
        r = r[ring]

        # Stellar heating falls as 1/r². Look up the temperature at which
        # each pixel’s grains emit as much power as they absorb.
        dust_t = np.interp(sub_emission * (rin / r)**2, cooling, temperatures)

        # Integrate stellar and dust emission over the same calibration band.
        # Uniform surface density gives each equal-area ring pixel equal weight.
        band = np.unique(np.r_[np.linspace(lo, hi, 129), wave[(wave > lo) & (wave < hi)]])
        star_band = integrate(_planck(band, temp), band) * np.pi * (radius * rsun)**2
        dust_band = integrate(np.interp(band, wave, q) *
                              np.array([_planck(w, dust_t).mean() for w in band]), band)

        # Solve for the total grain cross section giving the requested excess,
        # then convert it to mass using the size and density of spherical grains.
        cross_section = excess * star_band / dust_band
        self.dust_mass = (cross_section * 4 * self.grain_density_kg_m3 *
                          self.grain_size_um * 1e-6 / (3 * mearth))

        # Project ring pixels onto the sky and evaluate LIFE transmission
        # at their angular offsets for each wavelength bin.
        inst = self.data.inst
        wl = np.asarray(inst['wl_bins'])
        rad_per_au = np.deg2rad(1 / 3600) / distance
        tm = self.run_socket(s_name='transmission_hezd', method='transmission_map',
                             map_selection=['tm3'], direct_mode=True,
                             d_alpha=x[ring][None, :] * rad_per_au,
                             d_beta=y[ring][None, :] * rad_per_au)[2]
        tm = np.asarray(tm).reshape(len(wl), r.size)
        if self.data.options.models['fov_taper'] == 'none':
            tm *= r * rad_per_au <= np.asarray(inst['hfov']).reshape(-1, 1)

        # Average the transmitted radiance over the ring. The apparent grain
        # solid angle, collecting area and bin width give the collected power
        # after weighting by graphite emissivity. Divide by photon energy hc/λ.
        radiance = (_planck(wl[:, None], dust_t) * tm).mean(axis=1)
        solid_angle = cross_section * (rad_per_au / au)**2
        return (radiance * np.interp(wl, wave, q) * solid_angle * inst['telescope_area']
                * inst['wl_bin_widths'] * wl / (h * c))
