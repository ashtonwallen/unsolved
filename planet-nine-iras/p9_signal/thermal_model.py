import numpy as np
from scipy.constants import astronomical_unit, c, h, k
from scipy.optimize import brentq


FREQUENCIES = c / (np.array([60, 100]) * 1e-6)
FLUX = np.array([0.2396, 0.5164])
SIGMA = FLUX * np.array([0.16, 0.23])
EARTH_RADIUS_M = 6.371e6


def thermal_radiance(frequency, temperature):
    return 2 * h * frequency**3 / c**2 / np.expm1(h * frequency / (k * temperature))


def nominal_fit():
    def color_residual(temp):
        spectrum = thermal_radiance(FREQUENCIES, temp)
        return spectrum[0] / spectrum[1] - FLUX[0] / FLUX[1]

    temperature = brentq(color_residual, 10, 100)
    solid_angle = FLUX[1] * 1e-26 / thermal_radiance(FREQUENCIES[1], temperature)
    return temperature, solid_angle


def flux_profiles(frequency):
    # Profile a single-band amplitude under a fixed-emissivity blackbody model.
    temperature = np.linspace(12, 180, 16801)
    ratios = thermal_radiance(FREQUENCIES[:, None], temperature) / thermal_radiance(frequency, temperature)
    inv_var = 1 / SIGMA[:, None]**2
    weight = np.sum(ratios**2 * inv_var, axis=0)
    fit_amp = np.sum(ratios * FLUX[:, None] * inv_var, axis=0) / weight
    chi2 = np.sum(((ratios * fit_amp - FLUX[:, None]) / SIGMA[:, None])**2, axis=0)
    allowed = chi2 < 3.841459
    spread = np.sqrt((3.841459 - chi2[allowed]) / weight[allowed])
    return np.min(fit_amp[allowed] - spread), np.max(fit_amp[allowed] + spread)


if __name__ == "__main__":
    temperature, solid_angle = nominal_fit()
    print(f"T={temperature:.2f} K; apparent disk solid angle={solid_angle:.3e} sr")
    for distance in (500, 600, 700):
        radius = np.sqrt(solid_angle / np.pi) * distance * astronomical_unit
        print(f"at {distance} AU, radius={radius/EARTH_RADIUS_M:.3f} Earth radii")
    for name, frequency in (("95 GHz", 95e9), ("150 GHz", 150e9), ("220 GHz", 220e9),
                            ("857 GHz", 857e9), ("90 um", c / 90e-6)):
        nominal = solid_angle * thermal_radiance(frequency, temperature) * 1e29
        low, high = [1000 * x for x in flux_profiles(frequency)]
        print(f"{name}: {nominal:.2f} mJy (IRAS-only 95% profile {low:.2f} to {high:.2f} mJy)")
