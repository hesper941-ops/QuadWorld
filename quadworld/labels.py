"""Physical event confirmation and censored horizon labels."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Boundary:
    angle_deg: float
    min_height_m: float
    duration_s: float
    onset: float | None = None
    confirmed: float | None = None
    cause: str | None = None
    longest_recovered_excursion_s: float = 0.0
    starts: dict[str, float] = field(default_factory=dict)

    @property
    def run_start(self):
        return min(self.starts.values(), default=None)

    def update(self, t, height, roll_pitch, trunk_contact):
        conditions = {
            "attitude": max(np.abs(roll_pitch)) > self.angle_deg,
            "height": height < self.min_height_m,
        }
        confirmed = []
        for cause, exceeded in conditions.items():
            if exceeded:
                start = self.starts.setdefault(cause, t)
                if t - start + 1e-10 >= self.duration_s:
                    confirmed.append((start, cause))
            elif cause in self.starts:
                duration = t - self.starts.pop(cause)
                self.longest_recovered_excursion_s = max(self.longest_recovered_excursion_s, duration)
        if confirmed:
            self.onset, self.cause = min(confirmed)
            self.confirmed = t
            return
        if trunk_contact:
            self.onset, self.confirmed, self.cause = t, t, "trunk_contact"


def classify(times, on_grid, state, boundary, horizons, history_frames):
    """Use observed time, including a possible off-grid physical end."""
    eps = 1e-9
    times = np.asarray(times)
    future = times[:, None] + np.asarray(horizons)
    before_event = np.ones(len(times), dtype=bool)
    if boundary.onset is not None:
        before_event = times < boundary.onset - eps
        positive = (future >= boundary.onset - eps) & before_event[:, None]
        negative = (future < boundary.onset - eps) & before_event[:, None]
    else:
        positive = np.zeros(future.shape, dtype=bool)
        negative = future <= times[-1] + eps
        if boundary.run_start is not None:
            negative &= future < boundary.run_start - eps
    valid = (positive | negative) & on_grid[:, None] & before_event[:, None]
    label = np.full(future.shape, -1, dtype=np.int8)
    label[valid] = positive[valid]
    eligible = on_grid & before_event & (np.cumsum(on_grid) >= history_frames)
    if boundary.onset is None and boundary.run_start is not None:
        eligible &= times < boundary.run_start - eps

    # A measured confirmation-period state is still a valid prediction target.
    # The event cutoff applies to anchors and to classification labels.
    indices = np.minimum(np.searchsorted(times, future - eps), len(times) - 1)
    state_valid = (np.abs(times[indices] - future) <= eps) & on_grid[:, None]
    state_valid &= eligible[:, None]
    targets = np.where(state_valid[..., None], state[indices], np.nan).astype(np.float32)
    return label, valid, eligible, targets, state_valid
