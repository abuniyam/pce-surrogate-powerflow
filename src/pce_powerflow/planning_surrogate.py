"""Decision-augmented polynomial coordinates for snapshot planning.

The last two coordinates are deterministic planning variables encoded in [-1,1].
Their uniform measure defines the training basis, not operational probabilities.
"""
from __future__ import annotations

import numpy as np
from .mixed_pce import terms_for

SOURCE_RANGE=(1.0,1.05)
PV_SCALE_RANGE=(0.0,1.8)


def augment(z, source, pv_scale):
    z=np.asarray(z,dtype=float)
    if z.ndim!=2 or not np.isfinite(z).all():
        raise ValueError("Expected finite sample-by-input array")
    source=np.broadcast_to(np.asarray(source,dtype=float),(len(z),))
    pv_scale=np.broadcast_to(np.asarray(pv_scale,dtype=float),(len(z),))
    parts=[]
    for values,(lo,hi) in ((source,SOURCE_RANGE),(pv_scale,PV_SCALE_RANGE)):
        if not np.isfinite(values).all() or np.any((values<lo)|(values>hi)):
            raise ValueError("Planning decision outside trained domain")
        parts.append(2*(values-lo)/(hi-lo)-1)
    return np.column_stack((z,*parts))


def planning_terms(scenario,degree):
    d=scenario.dimension
    terms=list(terms_for(scenario,degree))
    terms += [((d,1),),((d+1,1),)]
    if degree==2:
        terms += [((d,2),),((d+1,2),)]
        terms += [((i,1),(j,1)) for i in range(d) for j in (d,d+1)]
        terms += [((d,1),(d+1,1))]
    return terms
