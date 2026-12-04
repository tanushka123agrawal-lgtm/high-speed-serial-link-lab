"""Numerical model for a periodic NRZ link, sampled receiver, and 3-tap FFE."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz
from scipy.special import ndtr

# Offsets are relative to the chosen decision phase. A +1 UI tap needs buffering.
TAP_UI = np.array([-1, 0, 1])
PRBS_PERIOD = 127

@dataclass(frozen=True)
class Config:
    rate_gbps: float = 10.0
    cutoff_ghz: float = 2.5
    order: int = 3
    jitter_ps: float = 1.0
    noise_v: float = 0.040
    samples_per_ui: int = 64
    bits: int = 500_000
    seed: int = 2026
    tail_pct: float = 1.0
    @property
    def ui_ps(self):
        return 1000 / self.rate_gbps
    def validate(self):
        nums = (self.rate_gbps, self.cutoff_ghz, self.jitter_ps, self.noise_v, self.tail_pct)
        if not all(isfinite(x) for x in nums) or self.rate_gbps <= 0:
            raise ValueError("Rate must be positive and model settings finite.")
        if not .03*self.rate_gbps <= self.cutoff_ghz < .5*self.rate_gbps*self.samples_per_ui:
            raise ValueError("Cutoff must be at least 0.03 × bit rate and below model Nyquist.")
        if not 1 <= self.order <= 6 or not 16 <= self.samples_per_ui <= 256:
            raise ValueError("Filter order must be 1–6 and samples/UI must be 16–256.")
        if not 0 <= self.jitter_ps <= .25*self.ui_ps or not 0 <= self.noise_v <= .5:
            raise ValueError("Use 0–0.25 UI RMS jitter and 0–0.5 V RMS noise.")
        if not 1 <= self.bits <= 20_000_000 or self.seed < 0 or not .5 <= self.tail_pct <= 20:
            raise ValueError("Use 1–20,000,000 bits, a nonnegative seed, and 0.5–20% eye tails.")

def prbs7(length=PRBS_PERIOD, seed=0x7f):
    """Right-shift LFSR; bit[n+7] = bit[n+6] XOR bit[n], nonzero 7-bit seed."""
    if not 1 <= seed < 128 or length < 0:
        raise ValueError("PRBS7 needs a nonzero 7-bit seed and a nonnegative length.")
    bits = np.empty(length, dtype=np.uint8)
    for i in range(length):
        bits[i] = seed & 1
        feedback = (seed ^ (seed >> 6)) & 1
        seed = (seed >> 1) | (feedback << 6)
    return bits

class PeriodicChannel:
    def __init__(self, cfg):
        cfg.validate()
        self.cfg = cfg
        self.bits = prbs7()
        self.level = self.bits.astype(float)-.5
        self.fs_ghz = cfg.rate_gbps * cfg.samples_per_ui
        self.sos = butter(cfg.order, cfg.cutoff_ghz, fs=self.fs_ghz, output='sos')
        drive = np.tile(np.repeat(self.level, cfg.samples_per_ui), 12)
        y=sosfilt(self.sos,drive)
        n=PRBS_PERIOD*cfg.samples_per_ui
        if not np.allclose(y[-2*n:-n],y[-n:],rtol=0,atol=1e-10):
            raise RuntimeError("Channel did not settle to a periodic steady state.")
        self.wave=y[-n:].copy()
    def sample(self, time_ui):
        idx=np.remainder(np.asarray(time_ui)*self.cfg.samples_per_ui,len(self.wave))
        # modulo on integral index handles very small negative times rounding to length.
        j=np.floor(idx).astype(np.int64)
        a=idx-j
        return self.wave[j%len(self.wave)]*(1-a)+self.wave[(j+1)%len(self.wave)]*a
    def gain_db(self, freq_ghz):
        _, h=sosfreqz(self.sos, worN=np.atleast_1d(freq_ghz), fs=self.fs_ghz)
        return 20*np.log10(np.maximum(np.abs(h),1e-30))

@dataclass
class Receiver:
    phase_ui: float
    taps: np.ndarray
    offset: float = 0.0
    def noise_rms(self, sigma):
        return float(sigma*np.linalg.norm(self.taps))
    def apply(self, values):
        return np.sum(values*self.taps,axis=-1)+self.offset

def conditional_ber(y, bits, sigma):
    """Expected error using per-pattern noiseless amplitude and Gaussian sample noise."""
    if sigma < 0:
        raise ValueError("Noise deviation cannot be negative.")
    if sigma == 0:
        return float(np.mean((y >= 0) != bits))
    signed=y*np.where(bits,1.,-1.)
    return float(np.mean(ndtr(-signed/sigma)))

def fit_ffe(x,y,noise_v):
    """Noise-aware least squares with an unregularized intercept."""
    x=np.asarray(x).reshape(-1,3)
    y=np.broadcast_to(y,x.shape[0]).reshape(-1)
    mean_x=x.mean(axis=0)
    mean_y=y.mean()
    xc=x-mean_x
    penalty=(noise_v**2+1e-8)*np.eye(3)
    w=np.linalg.solve((xc.T@xc)/len(x)+penalty,(xc.T@(y-mean_y))/len(x))
    return w,float(mean_y-mean_x@w)

def _signals(channel, phase, jitter_ui):
    idx=np.arange(PRBS_PERIOD)[None,:,None]
    return channel.sample(idx+TAP_UI[None,None,:]+phase+jitter_ui)

def calibrate(channel):
    """Separate receiver-time calibration; never use the scored test bits."""
    cfg=channel.cfg
    a,b=np.random.SeedSequence([cfg.seed,0]).spawn(2)
    def draws(seed):
        return np.random.default_rng(seed).normal(0,cfg.jitter_ps/cfg.ui_ps,(24,PRBS_PERIOD,3))
    train,val=draws(a),draws(b)
    phases=np.linspace(.125,4.125,129)
    best_r,best_e=None,None
    b_r,b_e=(np.inf,np.inf),(np.inf,np.inf)
    sign=np.tile(channel.level,train.shape[0])
    for phase in phases:
        v=_signals(channel,phase,val)
        raw=v[:,:,1]
        score=(conditional_ber(raw,channel.bits,cfg.noise_v), np.mean((raw-channel.level)**2))
        if score<b_r:
            best_r=Receiver(float(phase),np.array([0.,1.,0.]))
            b_r=score
        tr=_signals(channel,phase,train)
        w,c=fit_ffe(tr,sign,cfg.noise_v)
        rec=Receiver(float(phase),w,c)
        eq=rec.apply(v)
        score=(conditional_ber(eq,channel.bits,rec.noise_rms(cfg.noise_v)),np.mean((eq-channel.level)**2))
        if score<b_e:
            best_e,b_e=rec,score
    return best_r,best_e

def compare_errors(channel, raw, eq):
    """Sample identical per-UI jitter/noise realizations for both branches."""
    cfg=channel.cfg
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,1]))
    # Convolution uses actual neighbouring symbol samples, not independent copies per tap.
    phase_shift=int(rng.integers(PRBS_PERIOD))
    counts=[0,0]; sum_j=0.; sum_j2=0.
    jprev=nprev=None
    for start in range(0,cfg.bits,100_000):
        n=min(100_000,cfg.bits-start)
        if jprev is None:
            j=rng.normal(0,cfg.jitter_ps,n+2); z=rng.normal(0,cfg.noise_v,n+2)
        else:
            j=np.r_[jprev,rng.normal(0,cfg.jitter_ps,n)]
            z=np.r_[nprev,rng.normal(0,cfg.noise_v,n)]
        jprev,nprev=j[-2:],z[-2:]
        sum_j+=float(j[1:-1].sum())
        sum_j2+=float(np.sum(j[1:-1]**2))
        idx=np.arange(start-1,start+n+1,dtype=np.int64)+phase_shift
        b=channel.bits[idx[1:-1] % PRBS_PERIOD]
        raw_sample=channel.sample(idx[1:-1]+raw.phase_ui+j[1:-1]/cfg.ui_ps)+z[1:-1]
        v=channel.sample(idx+eq.phase_ui+j/cfg.ui_ps)+z
        x=np.lib.stride_tricks.sliding_window_view(v,3)
        counts[0]+=int(np.count_nonzero((raw_sample>=0)!=b))
        counts[1]+=int(np.count_nonzero((eq.apply(x)>=0)!=b))
    mean=sum_j/cfg.bits
    return counts,float(np.sqrt(max(0,sum_j2/cfg.bits-mean**2)))

def aperture_margin(v, bits, pct):
    """Threshold-centered margin, and unconstrained gap between chosen percentiles."""
    lo=np.percentile(v[:,bits==0],100-pct)
    hi=np.percentile(v[:,bits==1],pct)
    return float(min(-lo,hi)),float(hi-lo)

def width_centered(x, margin):
    """Width of contiguous positive margin around x=0, interpolating crossings."""
    mid=int(np.argmin(np.abs(x)))
    if margin[mid] <= 0: return 0.
    left=right=mid
    while left>0 and margin[left-1]>0: left-=1
    while right<len(x)-1 and margin[right+1]>0: right+=1
    l=float(x[left]) if left==0 else float(np.interp(0,margin[left-1:left+1],x[left-1:left+1]))
    r=float(x[right]) if right==len(x)-1 else float(np.interp(0,margin[right:right+2][::-1],x[right:right+2][::-1]))
    return r-l

def eye_metrics(channel, rx, grid=81, draws=32):
    """Metrics and phase profile with fixed taps, no re-training as phase moves."""
    cfg=channel.cfg
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,2]))
    j=rng.normal(0,cfg.jitter_ps/cfg.ui_ps,(draws,PRBS_PERIOD,3))
    s=rx.noise_rms(cfg.noise_v)
    vn=rng.normal(0,s,(draws,PRBS_PERIOD))
    phase_ui=np.linspace(-.5,.5,grid)
    gap,margin,ber=[],[],[]
    for t in phase_ui:
        values=rx.apply(_signals(channel,rx.phase_ui+t,j))
        m,g=aperture_margin(values+vn,channel.bits,cfg.tail_pct)
        gap.append(g)
        margin.append(m)
        ber.append(conditional_ber(values,channel.bits,s))
    mid=grid//2
    return {
        'phase_ps':phase_ui*cfg.ui_ps,'estimated_profile':np.array(ber),
        'height_pct':max(0.,gap[mid])*100, 'signed_gap_pct':gap[mid]*100,
        'width_ps':width_centered(phase_ui*cfg.ui_ps,margin),
        'noise_rms_v':s,'estimated_ber':ber[mid],
    }

def run_case(cfg, *, profile_grid=81):
    c=PeriodicChannel(cfg)
    raw, eq=calibrate(c)
    errs,jit=compare_errors(c,raw,eq)
    branches=[]
    for name,rx,count in zip(['raw','ffe'],(raw,eq),errs):
        m=eye_metrics(c,rx,grid=profile_grid)
        m.update(label=name,phase_ui=rx.phase_ui,taps=rx.taps,offset_v=rx.offset,
                 bit_errors=count,test_bits=cfg.bits,counted_ber=count/cfg.bits)
        branches.append(m)
    return c,branches,jit
