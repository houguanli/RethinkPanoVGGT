"""Warp intrinsics recognized by the A5 SIMT AST compiler."""


def simt_all(predicate):
    """Return int32 one when every active lane's predicate is nonzero."""
    return 0


def simt_any(predicate):
    """Return int32 one when any active lane's predicate is nonzero."""
    return 0


def simt_ballot(predicate):
    """Return a uint32 bit mask of active lanes with nonzero predicates."""
    return 0


def simt_activemask():
    """Return the uint32 mask of currently active lanes in this warp."""
    return 0


def simt_shfl(value, src_lane, width=32):
    """Read src_lane modulo width relative to this lane's group."""
    return value


def simt_shfl_up(value, delta, width=32):
    """Read lane minus delta, retaining value at the lower group boundary."""
    return value


def simt_shfl_down(value, delta, width=32):
    """Read lane plus delta, retaining value at the upper group boundary."""
    return value


def simt_shfl_xor(value, lane_mask, width=32):
    """Read lane XOR lane_mask, allowing sources in earlier groups."""
    return value


def simt_reduce_add(value):
    """Sum the values of active lanes, preserving the input dtype."""
    return value


def simt_reduce_max(value):
    """Return the maximum value among active lanes in this warp."""
    return value


def simt_reduce_min(value):
    """Return the minimum value among active lanes in this warp."""
    return value
