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


class PfdMaskSet:
    """
    The masks of one system, the mask of each satellite (mask_of_sat) and a
    dB offset per mask (offset_db, e.g. the reference-bandwidth conversion). pfd_towards looks up any mix
    of satellites in one vectorized call: the tables are flattened into one
    array and, when all masks share their azimuth / elevation axes, the
    interpolation is done once for all satellites (the per-mask Python loop
    dominated the run time: a few satellites per mask, many tiny numpy calls).
    Same lookup rules and arithmetic as PfdMask.pfd.
    """

    def __init__(  # noqa: D107
        self, masks: list[PfdMask], mask_of_sat: np.ndarray,
        offset_db: np.ndarray,
    ):
        self.masks = list(masks)
        self.mask_of_sat = np.asarray(mask_of_sat, dtype=int)
        self.offset_db = np.asarray(offset_db, dtype=float)
        m0 = self.masks[0]
        self.shared_axes = all(
            np.array_equal(m.azimuth_deg, m0.azimuth_deg)
            and np.array_equal(m.elevation_deg, m0.elevation_deg)
            for m in self.masks
        )
        if not self.shared_axes:
            return
        self.azimuth_deg, self.elevation_deg = m0.azimuth_deg, m0.elevation_deg
        self.n_az, self.n_el = len(self.azimuth_deg), len(self.elevation_deg)
        self.table_start = np.cumsum(
            [0] + [m.pfd_dBW_m2.size for m in self.masks[:-1]]
        )
        self.table = np.concatenate([m.pfd_dBW_m2.ravel() for m in self.masks])
        # latitude axes padded with +inf, which is never the nearest
        n_lat = max(len(m.lat_deg) for m in self.masks)
        self.lat_deg = np.full((len(self.masks), n_lat), np.inf)
        for k, m in enumerate(self.masks):
            self.lat_deg[k, :len(m.lat_deg)] = m.lat_deg
        for m in self.masks:            # the flat table holds the values
            m.pfd_dBW_m2 = None

    def pfd_towards(
        self, sat_ecef: np.ndarray, sat_idx: np.ndarray,
        ground_ecef: np.ndarray,
    ) -> np.ndarray:
        """
        pfd [dBW/m^2] plus offset_db of the satellites sat_idx (positions
        sat_ecef, shape (n, 3)) at the ground point ground_ecef (shape (3,)).
        """
        k = self.mask_of_sat[sat_idx]
        if not self.shared_axes:
            pfd = np.empty(len(k))
            for j in np.unique(k):
                sel = k == j
                pfd[sel] = self.masks[j].pfd_towards(sat_ecef[sel], ground_ecef)
            return pfd + self.offset_db[k]
        lat, az, el = satellite_mask_angles(sat_ecef, ground_ecef)
        li = np.abs(lat[:, None] - self.lat_deg[k]).argmin(axis=-1)
        ia, wa = _bracket(self.azimuth_deg, az)
        ie, we = _bracket(self.elevation_deg, el)
        b = self.table_start[k] + (li * self.n_az + ia) * self.n_el + ie
        t = self.table
        return (
            (1 - wa) * (1 - we) * t[b]
            + wa * (1 - we) * t[b + self.n_el]
            + (1 - wa) * we * t[b + 1]
            + wa * we * t[b + self.n_el + 1]
        ) + self.offset_db[k]


def satellite_mask_angles(
    sat_ecef: np.ndarray, ground_ecef: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Latitude of each satellite and azimuth / elevation of the ground point as
    seen from it, in the satellite frame of S.1503-3 § D6.4.5 (degrees).
    The latitude is geocentric (spherical Earth, as in S.1503 § D6).
    Cross and dot products are written per component (np.cross on a few
    points costs more than the arithmetic).
    """
    s = np.atleast_2d(np.asarray(sat_ecef, dtype=float))
    g = np.asarray(ground_ecef, dtype=float).reshape(3)
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    r = np.sqrt(sx * sx + sy * sy + sz * sz)
    sx, sy, sz = sx / r, sy / r, sz / r             # unit vector; nadir = -s
    lat = np.degrees(np.arcsin(np.clip(sz, -1, 1)))

    # east = z_axis x s_hat = (-sy, sx, 0); over a pole use (0, 1, 0)
    xn = np.sqrt(sy * sy + sx * sx)
    ok = xn > 1e-12
    safe = np.where(ok, xn, 1.0)
    ex, ey = np.where(ok, -sy / safe, 0.0), np.where(ok, sx / safe, 1.0)
    # north = s_hat x east (east has no z component)
    nx, ny, nz = -sz * ey, sz * ex, sx * ey - sy * ex

    vx, vy, vz = g[0] - s[:, 0], g[1] - s[:, 1], g[2] - s[:, 2]
    vn = np.sqrt(vx * vx + vy * vy + vz * vz)
    vx, vy, vz = vx / vn, vy / vn, vz / vn
    az = np.degrees(np.arctan2(vx * ex + vy * ey, -(vx * sx + vy * sy + vz * sz)))
    el = np.degrees(np.arcsin(np.clip(vx * nx + vy * ny + vz * nz, -1, 1)))
    return lat, az, el
