"""Township planning model. Run with Python 3 and NumPy."""
from math import sqrt,ceil,pi,exp,log10
import numpy as np
import csv,time,random,heapq
S=336
SEED=275
U=[1000,10000,20000,100000]
def B(m,a):
    b=1.
    for j in range(1,m+1):
        b=a*b/(j+a*b)
    return b
def limit(m):
    lo,hi=0.,2.*m
    for _ in range(60):
        mid=(lo+hi)/2
        if B(m,mid)>.02: hi=mid
        else: lo=mid
    return lo
# Example calculation
# m = 48, requested target = 0.02
# Initial interval = [0, 96] E
# First midpoint = 48 E → exceeds target
# Second midpoint = 24 E → below target
# Converged limit = 38.391641 E
def grid(N,count,R):
    i,j=next((i,j) for i in range(1,N+1)
             for j in range(i+1) if i*i+i*j+j*j==N)
    # Sort axial coordinates by squared distance.
    h=ceil(sqrt(count))+2
    pts=sorted((x*x+x*y+y*y,x,y)
        for x in range(-h,h+1) for y in range(-h,h+1))
    ids={}
    for _,x,y in pts[:count]:
        key=(((i+j)*x+j*y)%N,(-j*x+i*y)%N)
        k=ids.setdefault(key,len(ids))
        assert k<N
        yield sqrt(3)*R*(x+y/2),1.5*R*y,list(range(k,S,N))
def split(c,r,users,cap):
    if users*.025<=c*cap: return c,r
    return split(4*c,r/2,users,cap)
# Example lattice for N = 7
# (i, j) = (2, 1)
# Residues = ((3x + y) mod 7, (−x + 2y) mod 7)
# Origin (0, 0) gives (0, 0).
# Step (2, 1) gives (0, 0).
# Neighbour (1, 0) gives (3, 6).
# Only the first two share a frequency group.
def plan(mode,N,u):
    g=3 if mode=='B' else 1
    m=S//N//g
    t=g*limit(m)
    if mode=='C':
        c,r=split(12,sqrt(1/2.598076211),u,t)
    else:
        c=max(12,ceil(.025*u/t))
        r=sqrt(12/(2.598076211*c))
    layout=list(grid(N,c,r))
    pools=[ch[s:m*g:g] for x,y,ch in layout for s in range(g)]
    assert all(len(p)==m for p in pools)
    return c,r,g,m,t,B(m,.025*u/(g*c))
# Example call: plan('B', 7, 100000)
# g = 3, m = 16, t = 29.485348 E
# c = ceiling(2500 / 29.485348) = 85 sites
# r = 0.233107 km, pool load = 9.803922 E
# B = 0.019684, or about 1.9684%
# Channel check for a group starting at index 0
# Panel 1 receives 0, 21, 42, ... , 315.
# Panel 2 receives 7, 28, 49, ... , 322.
# Panel 3 receives 14, 35, 56, ... , 329.
def radio(N,n,sector,sigma=4,size=30000):
    rng=np.random.default_rng(SEED)
    # Fold three identical panels into a 120 degree window.
    x,y=rng.uniform(-1,1,(2,size*3))
    keep=(abs(x)<=sqrt(3)/2)&(abs(y)+abs(x)/sqrt(3)<=1)
    z=(x+1j*y)[keep][:size]
    assert len(z)==size
    z*=np.exp(-2j*pi/3*np.floor((np.angle(z)+pi/3)/(2*pi/3)))
    i,j=next((i,j) for i in range(1,N+1)
             for j in range(i+1) if i*i+i*j+j*j==N)
    d=sqrt(3)*(i+j*np.exp(1j*pi/3))
    p=d*np.exp(1j*np.arange(6)*pi/3)
    # Two dominant sites nearest the panel direction.
    order=np.argsort(abs(np.angle(p+1e-10j)))
    mask=order[:2 if sector else 6]
    noise=rng.normal(size=(7,size))
    gain=10**(sigma*noise/10)
    wanted=gain[0]*abs(z)**(-n)
    other=gain[1:]*abs(z-p[:,None])**(-n)
    return 10*np.log10(wanted/other[mask].sum(axis=0))
# Example: radio(7, 4, False)
# Mean = 27.24 dB, fifth percentile = 14.67 dB
# 508 of 30,000 locations fall below 12 dB.
def calls(m,a,trials=60000):
    rng=random.Random(SEED)
    ends=[]
    lost=0
    t=0.
    for k in range(trials+5000):
        t+=rng.expovariate(a)
        duration=rng.expovariate(1.)
        while ends and ends[0]<=t: heapq.heappop(ends)
        if len(ends)<m: heapq.heappush(ends,t+duration)
        elif k>=5000: lost+=1
    return lost/trials
def run():
    with open('results.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('mode N n users sites R pools m E_site block MCblock mean_dB p05_dB outage seconds'.split())
        for mode in 'ABC':
            for N in (3,4,7,12):
                for n in (2.5,3,4):
                    start=time.perf_counter()
                    v=radio(N,n,mode=='B')
                    stats=v.mean(),np.percentile(v,5),(v<12).mean()
                    for u in U:
                        c,r,g,m,t,b=plan(mode,N,u)
                        mc=calls(m,.025*u/(c*g))
                        w.writerow([mode,N,n,u,c,r,g,m,t,b,mc,*stats,
                                    time.perf_counter()-start])
    assert abs(10*log10(21**2/6)-18.663)<.01
if __name__=='__main__': run()
