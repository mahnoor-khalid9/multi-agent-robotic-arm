import numpy as np

from perception.instances import exclusive


def test_smaller_object_keeps_the_shared_pixels():
    grill = np.zeros((20, 20), bool); grill[2:18, 2:18] = True
    meat = np.zeros((20, 20), bool); meat[8:12, 8:12] = True
    other = np.zeros((20, 20), bool); other[0:3, 0:3] = True  # touches the grill's corner
    masks = {1: grill.copy(), 2: meat.copy(), 3: other.copy()}
    assert exclusive(masks) == {1}
    assert (masks[2] == meat).all() and (masks[3] == other).all()  # smaller outlines unchanged
    assert not (masks[1] & meat).any() and not (masks[1] & other).any()  # the grill lost exactly them
    assert masks[1].sum() == grill.sum() - meat.sum() - 1
    assert exclusive(masks) == set()  # already exclusive: nothing changes
