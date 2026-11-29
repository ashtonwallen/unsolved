"""Check the published SPT-3G search's kinematic and approximate sky support."""

from pathlib import Path
import sys

from astropy.time import Time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "p9_orbit_check"))
import orbit_footprint as orbit


def main():
    start, velocity, epochs = orbit.orbit_family()
    act_ref = Time("2017-01-01")
    tds = (act_ref.tdb.jd - epochs) / 365.25
    state = orbit.propagate(start, velocity, tds)
    later = orbit.propagate(start, velocity, tds + 1e-3)
    current_velocity = (later - state) / 1e-3
    r = orbit.norm(state)
    angular_rad = orbit.norm(np.cross(state, current_velocity)) / r**2
    sky_speed = np.rad2deg(angular_rad) * 60
    print("Barycentric distance min/max AU", r.min(), r.max())
    print("Barycentric tangent angular speed min/max arcmin/year", sky_speed.min(), sky_speed.max())
    print("Percent nominal grid in ACT [1.5,2.3]/(r/500)^2 speed band",
          np.mean((1.5 <= sky_speed * (r / 500)**2) & (sky_speed * (r / 500)**2 <= 2.3)) * 100)
    print("Percent nominal grid in 3G [0.25, escape at r] speed band",
          np.mean((sky_speed >= .25) & (angular_rad <= np.sqrt(2 * orbit.MU / r**3))) * 100)
    for obs in ("2019-03-21", "2019-12-30", "2020-03-23", "2020-11-25", "2022-11-30"):
        print("Exact date conditional box", orbit.footprint(start, velocity, epochs, obs))


if __name__ == "__main__":
    main()
