"""Motor torque capacity of the direct-drive G1 model."""

import numpy as np


def capacity(m):
    if not (np.allclose(m.actuator_gear[:, 0], 1.0) and np.all(m.actuator_ctrllimited)):
        raise ValueError("Expected the direct motor G1 actuator layout")
    return np.minimum(abs(m.actuator_ctrlrange).min(1), abs(m.jnt_actfrcrange[1:]).min(1))
