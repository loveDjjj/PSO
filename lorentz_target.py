import numpy as np


def lorentzian_profile(wavelengths_um: np.ndarray, center_um: float, fwhm_um: float) -> np.ndarray:
    """
    Lorentzian line shape with unit peak and FWHM defined in wavelength domain.
    """
    if fwhm_um <= 0:
        raise ValueError("fwhm_um must be > 0")
    gamma = 0.5 * float(fwhm_um)
    x = (wavelengths_um - float(center_um)) / gamma
    return 1.0 / (1.0 + x * x)


def _normalize_peaks(center_um=None, fwhm_um=None, peaks=None):
    if peaks is None:
        if center_um is None or fwhm_um is None:
            raise ValueError("Either peaks or center_um/fwhm_um must be provided")
        peaks = [{"center_um": center_um, "fwhm_um": fwhm_um, "amplitude": 1.0}]

    normalized = []
    for peak in peaks:
        normalized.append(
            {
                "center_um": float(peak["center_um"]),
                "fwhm_um": float(peak["fwhm_um"]),
                "amplitude": float(peak.get("amplitude", 1.0)),
            }
        )
    if not normalized:
        raise ValueError("peaks must contain at least one peak")
    return normalized


def build_lorentz_target(
    wavelengths_um: np.ndarray,
    center_um: float = None,
    fwhm_um: float = None,
    peaks=None,
    combine: str = "max",
    clip: bool = True,
) -> np.ndarray:
    peak_profiles = []
    for peak in _normalize_peaks(center_um=center_um, fwhm_um=fwhm_um, peaks=peaks):
        profile = peak["amplitude"] * lorentzian_profile(
            wavelengths_um,
            peak["center_um"],
            peak["fwhm_um"],
        )
        peak_profiles.append(profile)

    stacked = np.stack(peak_profiles, axis=0)
    if combine == "max":
        target = stacked.max(axis=0)
    elif combine in {"sum", "add"}:
        target = stacked.sum(axis=0)
    elif combine in {"sum_clip", "add_clip"}:
        target = np.clip(stacked.sum(axis=0), 0.0, 1.0)
    else:
        raise ValueError(f"Unsupported Lorentz combine mode: {combine}")

    if clip:
        target = np.clip(target, 0.0, 1.0)
    return target.astype(float)
