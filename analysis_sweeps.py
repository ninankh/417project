"""
analysis_sweeps.py  -  fill panels A-D with REAL model data.
Same setup as neuron_starter.py. Run ONE analysis at a time via ANALYSIS.

  A = suprathreshold: AP threshold vs carrier frequency      (EXPENSIVE)
  B = suprathreshold: AP threshold vs beat frequency         (EXPENSIVE)
  C = subthreshold:  polarization vs carrier frequency       (cheap)
  D = subthreshold:  response vs amplitude                   (cheap)

Threshold sweeps (A,B) run many kHz simulations - start with the coarse grids
below and short tstop, confirm it works, THEN refine. Each run is one full
2 kHz simulation of a multi-compartment cell, so budget minutes per point.
"""
import numpy as np
from neuron import h
from scipy.interpolate import LinearNDInterpolator
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= CONFIG =================
TEMPLATE = "ActiveModels/model_0603_cell08_cm045.hoc"   # swap to _cm09 for the Cm test
CLASS    = "model_0603_cell08_cm045"
MORPH    = "morphs/2013_03_06_cell08_876_H41_05_Cell2.ASC"
PAIRA, PAIRB = "pairA_volume.csv", "pairB_volume.csv"
TARGET = np.array([0.0, 0.0, 0.0])      # cell location in head frame (m)
R      = np.eye(3)                       # cell orientation
VREST  = -86.0                           # e_pas
h.dt   = 0.005                           # ms (resolve 2 kHz)

ANALYSIS = "D"                           # "A" | "B" | "C" | "D"
# ==========================================

h.load_file("stdlib.hoc"); h.load_file("stdrun.hoc"); h.load_file("import3d.hoc")

# ---- build the active cell ----
h.load_file(TEMPLATE)
cell = getattr(h, CLASS)()
imp = h.Import3d_Neurolucida3(); imp.input(MORPH)
h.Import3d_GUI(imp, 0).instantiate(cell)
cell.geom_nseg(); cell.biophys(); cell.active_biophys()
soma = cell.soma[0]
for sec in h.allsec():
    sec.insert("extracellular")

# ---- segment coords (um, local) -> head frame (m) ----
def seg_coords():
    pts, segs = [], []
    for sec in h.allsec():
        n = sec.n3d()
        if n < 2:
            continue
        arc = np.array([sec.arc3d(i) for i in range(n)])
        xyz = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(n)])
        for seg in sec:
            p = seg.x * arc[-1]
            pts.append([np.interp(p, arc, xyz[:, k]) for k in range(3)]); segs.append(seg)
    return np.array(pts), segs

local_um, segs = seg_coords()
head_m = ((R @ local_um.T).T + TARGET * 1e6) / 1e6

# ---- interpolate COMSOL potential -> mV per mA, per compartment ----
def field(path):
    d = np.loadtxt(path, comments="%", delimiter=",")
    return 1000.0 * LinearNDInterpolator(d[:, :3], d[:, 3])(head_m)

VA = field(PAIRA); VB = field(PAIRB)
if np.isnan(VA).any() or np.isnan(VB).any():
    raise RuntimeError("compartments outside COMSOL volume - enlarge export or check placement")

# ---- one simulation ----
vsoma = h.Vector().record(soma(0.5)._ref_v)
apc = h.APCount(soma(0.5)); apc.thresh = 0.0
h.CVode().active(False)
_players = []

def run_once(IA, IB, t):
    global _players
    for ev in _players:
        ev.play_remove()
    _players = []
    tvec = h.Vector(t)
    for k, seg in enumerate(segs):
        ev = h.Vector(VA[k] * IA + VB[k] * IB)
        ev.play(seg._ref_e_extracellular, tvec, True)
        _players.append(ev)
    h.finitialize(VREST)
    h.continuerun(t[-1])
    v = np.array(vsoma); tt = np.arange(len(v)) * h.dt
    return int(apc.n), v, tt

# ---- waveforms ----
def wav_IF(t, amp, f1, f2):
    return amp*np.sin(2*np.pi*f1*t/1000.), amp*np.sin(2*np.pi*f2*t/1000.)

def wav_IS(t, amp, freq=100., duty=0.5):
    ph = (t % (1000./freq)) / (1000./freq)
    return amp*(ph < duty).astype(float), amp*(ph >= duty).astype(float)

# ---- subthreshold metrics ----
def metrics(v, tt, fcar, fbeat, settle=50.):
    m = tt > settle
    vv = v[m] - v[m].mean()
    F = np.fft.rfft(vv); fr = np.fft.rfftfreq(len(vv), h.dt/1000.)
    amp = lambda f: np.abs(F[np.argmin(np.abs(fr-f))])*2/len(vv)
    return amp(fcar), (amp(fbeat) if fbeat else 0.), v[m].mean()-VREST  # carrier, beat, net depol

# ---- threshold (binary search on amplitude) ----
def threshold(mkwav, tstop, hi=5.0, lo=0.0, it=9):
    t = np.arange(0, tstop+h.dt, h.dt)
    n, _, _ = run_once(*mkwav(t, hi), t)
    if n < 1:
        return np.nan            # never fired; raise hi and retry
    for _ in range(it):
        mid = .5*(lo+hi)
        n, _, _ = run_once(*mkwav(t, mid), t)
        if n >= 1: hi = mid
        else:      lo = mid
    return hi

# ================= ANALYSES =================
if ANALYSIS == "D":        # response vs amplitude (subthreshold)
    f1, f2 = 2000., 2010.
    amps = np.linspace(0.0, 1.0, 9)           # include 0; widen (e.g. 0..10) if rectified stays flat
    t = np.arange(0, 600+h.dt, h.dt)          # ~6 beat cycles
    # no-stim baseline, to isolate FIELD-induced depolarization from the cell's resting offset
    _, v0, tt0 = run_once(*wav_IF(t, 0.0, f1, f2), t)
    base = v0[tt0 > 50.].mean()
    car, net = [], []
    for a in amps:
        _, v, tt = run_once(*wav_IF(t, a, f1, f2), t)
        m = tt > 50.
        vv = v[m] - v[m].mean()
        F = np.fft.rfft(vv); fr = np.fft.rfftfreq(len(vv), h.dt/1000.)
        c = np.abs(F[np.argmin(np.abs(fr-f1))]) * 2/len(vv)   # carrier amplitude
        net_dep = v[m].mean() - base                           # field-induced shift (baseline removed)
        car.append(c); net.append(abs(net_dep))
        print(f"amp={a:.2f}  carrier={c:.5f}  net_depol={net_dep:.5f} mV")
    plt.plot(amps, car, 'o-', label="carrier amplitude (linear)")
    plt.plot(amps, net, 's-', label="net depolarization (rectified)")
    plt.xlabel("amplitude (mA)"); plt.ylabel("mV"); plt.legend()
    plt.title("D: subthreshold response vs amplitude"); plt.savefig("panelD.png", dpi=150)

elif ANALYSIS == "C":      # polarization vs carrier frequency (subthreshold)
    fcs = np.array([250, 500, 1000, 2000, 4000.])
    amp = 0.2
    car = []
    for fc in fcs:
        t = np.arange(0, 600+h.dt, h.dt)
        _, v, tt = run_once(*wav_IF(t, amp, fc, fc+10), t)
        c, _, _ = metrics(v, tt, fc, 10.)
        car.append(c); print(f"fc={fc:.0f} Hz  carrier polarization={c:.4f} mV")
    plt.loglog(fcs, car, 'o-')
    plt.xlabel("carrier frequency (Hz)"); plt.ylabel("carrier polarization (mV)")
    plt.title("C: subthreshold polarization vs carrier frequency"); plt.savefig("panelC.png", dpi=150)

elif ANALYSIS == "A":      # AP threshold vs carrier frequency
    fcs = np.array([1000, 2000, 4000.])
    thr = []
    for fc in fcs:
        th = threshold(lambda t, a: wav_IF(t, a, fc, fc+10), tstop=300.)
        thr.append(th); print(f"fc={fc:.0f} Hz  threshold={th}")
    plt.plot(fcs/1000, thr, 'o-')
    plt.xlabel("carrier frequency (kHz)"); plt.ylabel("threshold amplitude (mA)")
    plt.title("A: AP threshold vs carrier frequency"); plt.savefig("panelA.png", dpi=150)

elif ANALYSIS == "B":      # AP threshold vs beat frequency
    dfs = np.array([2, 5, 10, 20, 40.])
    thr = []
    for df in dfs:
        tstop = max(400., 3000./df)           # ~3 beat cycles
        th = threshold(lambda t, a: wav_IF(t, a, 2000., 2000.+df), tstop=tstop)
        thr.append(th); print(f"beat={df:.0f} Hz  threshold={th}")
    plt.plot(dfs, thr, 'o-')
    plt.xlabel("beat frequency (Hz)"); plt.ylabel("threshold amplitude (mA)")
    plt.title("B: AP threshold vs beat frequency"); plt.savefig("panel" + "B.png", dpi=150)

print("done:", ANALYSIS)