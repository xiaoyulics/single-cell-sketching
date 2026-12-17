"""Finite-population ridge prediction certificate. Run with python3 audit_certificate.py.
The inputs are frozen 50-PC arrays and cell labels.
PC construction used all rows, hence this is a transductive pilot.
No donor or external generalization inference. NumPy 2.3.5, Numba 0.62.1.
"""
from pathlib import Path
import csv
import math
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent
PATHS = ['bm_bench', 'lung', 'thymus']
J, SEEDS, ALPHA, DELTA = 512, (31001, 31002, 31003), 0.9, 0.05
BUDGETS = (250, 500, 1000, 2000, 4000)
BETS = np.array([.1, .25, .5, .8])
FLOORS = np.array([0., 2., 4.])

@njit(boundscheck=True)
def certify(h, mass, remainder, y, ranking, floors, norm, bets, log_threshold):
    # The order of testing may be adaptive. Every rival must be rejected.
    # h[j,t] = z_j' inv(A) x_{I_t}/(n p_{I_t}).
    J, m = h.shape
    assert norm.shape == floors.shape and norm.shape[0] == J
    assert len(mass) == len(remainder) == len(y) == m
    ok = np.ones(J, dtype=np.bool_)
    for j in range(J):
        a = ranking[j,0]
        for k in range(1, ranking.shape[1]):
            b = ranking[j,k]
            total = -np.inf
            for l in range(floors.shape[1]):
                D = norm[j,l]
                if D <= 0.0:
                    continue
                log_product = np.zeros(len(bets))
                old = 0.0
                for t in range(m):
                    x = h[j,t]
                    sign = 1 if y[t]==a else (-1 if y[t]==b else 0)
                    value = max(abs(x), floors[j,l]) + x*sign
                    U = (old + remainder[t]*value)/D - 1.
                    old += mass[t]*value
                    for z in range(len(bets)):
                        log_product[z] += math.log(1.+bets[z]*U)
                for z in range(len(bets)):
                    total = np.logaddexp(total, log_product[z])
            if not math.isfinite(total) or total < log_threshold + math.log(floors.shape[1]*len(bets)):
                ok[j] = False
                break
    return ok

def projection(X, Z, A, p):
    # Compute the offsets in streaming blocks. Only source features enter.
    P = np.linalg.solve(A, Z.T).T
    floors = np.zeros((len(Z), len(FLOORS)))
    norm = floors.copy()
    for start in range(0,len(Z),32):
        block = slice(start,start+32)
        h = np.abs(P[block] @ X.T)/(len(X)*p)
        floors[block] = (h @ p)[:,None] * FLOORS
        for l in range(len(FLOORS)):
            norm[block,l] = np.maximum(h, floors[block,l,None]) @ p
    return P, floors, norm

def pilot(name):
    with np.load(ROOT/'v4_code_and_data'/'data'/(name+'_inputs.npz')) as data:
        order = np.random.default_rng(20261216).permutation(len(data['X']))
        both = np.column_stack((data['X'][order],np.ones(len(order))))
        Z, X = both[:J], both[J:]
        vocabulary, labels = np.unique(data['labels'][order[J:]], return_inverse=True)
        rare = (np.bincount(labels)/len(X) < .02)
        query_truth = data['labels'][order[:J]]
    n, d = X.shape
    K = len(vocabulary)
    G = X.T @ X / n
    eig = np.linalg.eigvalsh(G)
    reg = np.median(eig[eig>0])*np.eye(d)
    A = G + reg
    lever = np.einsum('ij,ji->i', X, np.linalg.solve(A,X.T))/n
    p = (1-ALPHA)/n + ALPHA*lever/lever.sum()
    p /= p.sum()
    assert np.all(p>0)
    P, floors, norm = projection(X,Z,A,p)
    # One family includes all three tissues, both paths, all seeds, all prefixes.
    log_threshold = np.log(J*(K-1)*len(PATHS)*2*len(SEEDS)/DELTA)
    for law in ('iid_HH', 'successive_raw'):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            if law=='iid_HH':
                draw = rng.choice(n, max(BUDGETS), replace=True, p=p)
                mass = np.zeros(len(draw))
            else:
                draw = np.argsort(rng.exponential(size=n)/p)[:max(BUDGETS)]
                mass = p[draw]
            R = 1.-np.r_[0.,np.cumsum(mass)[:-1]]
            assert R.min()>0
            h = np.ascontiguousarray((P @ X[draw].T)/(n*p[draw]))
            for m in BUDGETS:
                s = draw[:m]
                w = 1./(m*n*p[s]) if law=='iid_HH' else np.full(m,1./m)
                design = X[s].T*w
                theta = np.linalg.solve(design@X[s]+reg,design@np.eye(K)[labels[s]])
                ranking = np.argsort(-(Z@theta), axis=1, kind='stable')
                pred = ranking[:,0]
                ok = certify(h[:,:m],mass[:m],R[:m],labels[s],ranking,
                             floors,norm,BETS,log_threshold)
                # Full labels below are for scoring only. The declared class
                # vocabulary is fixed for the finite-population exercise.
                full = np.argmax(P @ (X.T @ np.eye(K)[labels]/n), axis=1)
                agree = pred==full
                rare_q = np.isin(query_truth,vocabulary[rare])
                yield dict(tissue=name,law=law,seed=seed,m=m,n_source=n,K=K,
                           unique=len(np.unique(s)),queries=J,agree=agree.sum(),
                           certified=ok.sum(),false_cert=(ok & ~agree).sum(),
                           rare_queries=rare_q.sum(),rare_cert=(ok & rare_q).sum(),
                           log_threshold=log_threshold)

def check():
    # Check all three steps for a tiny PPS design and compare a hand-coded
    # likelihood product with the compiled decisions on either side of it.
    p = np.array([.2,.5,.3])
    y = np.array([0,1,0])
    h = np.array([[2.,-.3,1.]])
    L = np.abs(h[0])@p
    for wor in (True, False):
        mass = p if wor else np.zeros(3)
        R = 1.-np.r_[0., np.cumsum(mass)[:-1]]
        v = np.maximum(np.abs(h[0]), L) + h[0]*np.where(y==0,1.,-1.)
        D = p@np.maximum(np.abs(h[0]), L)
        W = (np.r_[0., np.cumsum(mass*v)[:-1]] + R*v)/D
        log_mix = np.log(np.prod(1.+BETS[:,None]*(W-1.),axis=1).mean())
        args = (h,mass,R,y,np.array([[0,1]]),np.array([[L]]),np.array([[D]]),BETS)
        assert certify(*args,log_mix-1e-8)[0] and not certify(*args,log_mix+1e-8)[0]

        # The number of query rows differs from the number of offsets.
        varied = np.array([0., L, 2.*L])
        ds = np.maximum(np.abs(h), varied[:,None]) @ p
        values = np.maximum(np.abs(h),varied[:,None]) + h*np.where(y==0,1.,-1.)
        old = np.column_stack([np.zeros(3),np.cumsum(values*mass,axis=1)[:,:-1]])
        increments = (old+values*R)/ds[:,None] - 1.
        expected = np.log(np.prod(1.+BETS[:,None,None]*increments,axis=2).mean())
        args2 = (np.tile(h,(5,1)), mass, R, y, np.tile([[0,1]],(5,1)),
                 np.tile(varied,(5,1)),np.tile(ds,(5,1)), BETS)
        assert certify(*args2,expected-1e-8).all() and not certify(*args2,expected+1e-8).any()

if __name__=='__main__':
    check()
    results=[]
    for name in PATHS:
        results.extend(pilot(name))
        for law in ('iid_HH','successive_raw'):
            sub = [r for r in results if r['tissue']==name and r['law']==law]
            print(name,law,[(m,sum(r['certified'] for r in sub if r['m']==m))
                            for m in BUDGETS],flush=True)
    print('False certifications across prefixes',sum(r['false_cert'] for r in results))
    with (ROOT/'audit_certificate.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
