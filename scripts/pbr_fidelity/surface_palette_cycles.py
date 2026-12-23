"""Experimental pigment relocation. A permitted assignment must be a whole
permutation cycle: no cloning good marks and no deleting a donor's pigment.
Train and confirmation gains are from different spatial blocks of a view.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def confirmed_cycles(train, confirm, permitted, *, minimum=.5):
    train, confirm=np.asarray(train,dtype=float),np.asarray(confirm,dtype=float)
    permitted=np.asarray(permitted)
    if (train.ndim!=2 or len(train)!=train.shape[1] or confirm.shape!=train.shape
        or permitted.shape!=train.shape or permitted.dtype!=bool or not np.isfinite(train).all()
        or not np.isfinite(confirm).all() or not np.isfinite(minimum) or minimum<0
        or not permitted.diagonal().all()):
        raise ValueError("invalid paired assignment")
    n=len(train);p=np.arange(n);eligible=permitted.copy()
    # Costs are gains *over keeping the present assignment*.
    t=train-np.diag(train)[:,None];c=confirm-np.diag(confirm)[:,None]
    eligible&=(t>=-.25);np.fill_diagonal(eligible,True)
    _,order=linear_sum_assignment(np.where(eligible,-t,np.inf))
    visited=np.zeros(n,bool);sizes=[]
    for i in range(n):
        if visited[i]:continue
        cyc=[];j=i
        while not visited[j]:
            visited[j]=True;cyc.append(j);j=order[j]
        ix=np.asarray(cyc)
        if len(ix)<2:continue
        gains=c[ix,order[ix]]
        if gains.min()>=-.25 and gains.mean()>minimum and t[ix,order[ix]].mean()>minimum:
            p[ix]=order[ix];sizes.append(len(ix))
    return p,sizes
