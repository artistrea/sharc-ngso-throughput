"""
Non-GSO satellite pfd masks in the (latitude, azimuth, elevation) form of
Rec. ITU-R S.1503-3 (Annex 1, § C4 and § D5.1.5; angles as in § D6.4.5).

A mask gives, for one orbit shell, the pfd a satellite produces on the ground
in a reference bandwidth, as a function of the satellite's latitude and of the
direction from the satellite to the ground point:

- satellite frame (§ D6.4.5, Fig. 59): X east, Y towards the centre of the
  Earth (nadir), Z north, all from the satellite;
- azimuth = angle from Y towards X, elevation = angle from the X-Y plane
  towards Z.

Lookup (§ C4.1, § D5.1.5):

1. the table with the nearest latitude is used;
2. the pfd is bilinearly interpolated in (azimuth, elevation), in dB;
3. outside the table's azimuth / elevation range the last valid value is used.

File format (numpy .npz):

    lat_deg          (n_lat,)              ascending
    azimuth_deg      (n_az,)               ascending
    elevation_deg    (n_el,)               ascending
    pfd_dBW_m2       (n_lat, n_az, n_el)   pfd in ref_bandwidth_Hz; filings
                                           use very low values (e.g. -999)
                                           for "no emission"
    ref_bandwidth_Hz ()                    reference bandwidth of the values
"""
from pathlib import Path

import numpy as np


class PfdMask:
    """One S.1503 (latitude, azimuth, elevation) pfd mask."""

    def __init__(  # noqa: D107
        self,
        lat_deg: np.ndarray,
        azimuth_deg: np.ndarray,
        elevation_deg: np.ndarray,
        pfd_dBW_m2: np.ndarray,
        ref_bandwidth_Hz: float,
    ):
        self.lat_deg = np.asarray(lat_deg, dtype=float)
        self.azimuth_deg = np.asarray(azimuth_deg, dtype=float)
        self.elevation_deg = np.asarray(elevation_deg, dtype=float)
        self.pfd_dBW_m2 = np.asarray(pfd_dBW_m2, dtype=float)
        self.ref_bandwidth_Hz = float(ref_bandwidth_Hz)
        shape = (
            len(self.lat_deg), len(self.azimuth_deg), len(self.elevation_deg)
        )
        if self.pfd_dBW_m2.shape != shape:
            raise ValueError(
                f"pfd_dBW_m2 has shape {self.pfd_dBW_m2.shape}, "
                f"expected {shape}"
            )
        for name in ("lat_deg", "azimuth_deg", "elevation_deg"):
            ax = getattr(self, name)
            if len(ax) > 1 and np.any(np.diff(ax) <= 0):
                raise ValueError(f"{name} must be strictly ascending")
        if np.isnan(self.pfd_dBW_m2).any():
            raise ValueError("pfd_dBW_m2 has NaN values")

    @classmethod
    def load(cls, path: str | Path) -> "PfdMask":
        """Load a mask from an .npz file (see the module docstring)."""
        with np.load(path) as z:
            return cls(
                z["lat_deg"], z["azimuth_deg"], z["elevation_deg"],
                z["pfd_dBW_m2"], float(z["ref_bandwidth_Hz"]),
            )

    def pfd(
        self, lat_deg: np.ndarray, azimuth_deg: np.ndarray,
        elevation_deg: np.ndarray,
    ) -> np.ndarray:
        """pfd [dBW/m^2 in ref_bandwidth_Hz] at the given mask coordinates."""
        lat_deg = np.asarray(lat_deg, dtype=float)
        li = np.abs(lat_deg[..., None] - self.lat_deg).argmin(axis=-1)
        ia, wa = _bracket(self.azimuth_deg, azimuth_deg)
        ie, we = _bracket(self.elevation_deg, elevation_deg)
        t = self.pfd_dBW_m2
        return (
            (1 - wa) * (1 - we) * t[li, ia, ie]
            + wa * (1 - we) * t[li, ia + 1, ie]
            + (1 - wa) * we * t[li, ia, ie + 1]
            + wa * we * t[li, ia + 1, ie + 1]
        )

    def pfd_towards(
        self, sat_ecef: np.ndarray, ground_ecef: np.ndarray
    ) -> np.ndarray:
        """
        pfd [dBW/m^2 in ref_bandwidth_Hz] that satellites at sat_ecef
        (shape (n, 3)) produce at the ground point ground_ecef (shape (3,)).
        Both in the same Earth-centred Earth-fixed frame.
        """
        lat, az, el = satellite_mask_angles(sat_ecef, ground_ecef)
        return self.pfd(lat, az, el)


def _bracket(axis: np.ndarray, x) -> tuple[np.ndarray, np.ndarray]:
    """
    Lower index and interpolation weight of x on an ascending axis. Values
    outside the axis are clamped (last valid value, S.1503-3 § C4.1).
    For a one-point axis the index is 0 and the weight 0, so the caller's
    index + 1 must stay valid: the table is padded virtually by clamping.
    """
    x = np.clip(np.asarray(x, dtype=float), axis[0], axis[-1])
    if len(axis) == 1:
        raise ValueError("pfd mask axes need at least two values")
    i = np.clip(np.searchsorted(axis, x, side="right") - 1, 0, len(axis) - 2)
    w = (x - axis[i]) / (axis[i + 1] - axis[i])
    return i, w


def satellite_mask_angles(
    sat_ecef: np.ndarray, ground_ecef: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Latitude of each satellite and azimuth / elevation of the ground point as
    seen from it, in the satellite frame of S.1503-3 § D6.4.5 (degrees).
    The latitude is geocentric (spherical Earth, as in S.1503 § D6).
    """
    s = np.atleast_2d(np.asarray(sat_ecef, dtype=float))
    g = np.asarray(ground_ecef, dtype=float).reshape(1, 3)
    r = np.linalg.norm(s, axis=-1, keepdims=True)
    s_hat = s / r
    lat = np.degrees(np.arcsin(np.clip(s_hat[:, 2], -1, 1)))

    y = -s_hat                                      # nadir
    x = np.cross(np.array([0.0, 0.0, 1.0]), s_hat)  # east
    x_norm = np.linalg.norm(x, axis=-1, keepdims=True)
    # over a pole east is undefined: use any horizontal direction
    x = np.where(x_norm > 1e-12, x / np.where(x_norm > 0, x_norm, 1),
                 np.array([0.0, 1.0, 0.0]))
    z = np.cross(s_hat, x)                          # north

    v = g - s
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    az = np.degrees(np.arctan2((v * x).sum(-1), (v * y).sum(-1)))
    el = np.degrees(np.arcsin(np.clip((v * z).sum(-1), -1, 1)))
    return lat, az, el
