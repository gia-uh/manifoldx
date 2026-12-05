"""Public declarations used by the native brick-wall scene."""

import numpy as np
import manifoldx as mx


def test_asleep_is_an_initial_condition_on_an_independent_declaration():
    active = mx.RigidBody.dynamic(mass=2, velocity=(1, 2, 3))
    dormant = active.asleep()
    np.testing.assert_array_equal(active.get_data(1)[0], [2, 1, 2, 3, 0, 0, 0, 0])
    np.testing.assert_array_equal(dormant.get_data(1)[0], [2, 1, 2, 3, 0, 0, 0, 1])
