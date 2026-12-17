"""
IF-tACS vs IS-tDCS  —  COMSOL field -> Eyal 2016 human L2/3 pyramidal cell
ModelDB 195667.  Starter: ONE cell, ONE condition, end-to-end.
Validate this (recover the low-pass curve) before adding the sweep / 2nd cell.

Run:  nrnivmodl <model mod folder>   then   python neuron_starter.py
Needs: neuron, numpy, scipy  (matplotlib optional)
"""
import numpy as np
from neuron import h
from scipy.interpolate import LinearNDInterpolator

h.load_file("stdrun.hoc")

# =====================================================================
# 1. BUILD THE ACTIVE CELL  (Eyal 2016, ModelDB 195667)
#    The active (spiking) model is a HOC template for cell08, in two Cm
#    variants. It bakes in Cm/Rm/Ra and the Na/Kv channels; you instantiate
#    the template, import the cell08 morphology INTO it, then call its
#    geom_nseg / biophys / active_biophys.
#    FIRST compile the channels:   nrnivmodl mechansims   (sic - repo's typo)
# =====================================================================
h.load_file("stdlib.hoc")     # provides lambda_f used by geom_nseg
h.load_file("import3d.hoc")

TEMPLATE = "ActiveModels/model_0603_cell08_cm045.hoc"   # Cm~0.45 (human low-Cm)
# TEMPLATE = "ActiveModels/model_0603_cell08_cm09.hoc"  # Cm~0.9  (for the Cm comparison)
CLASS = "model_0603_cell08_cm045"                        # must match the template name
MORPH = "morphs/2013_03_06_cell08_876_H41_05_Cell2.ASC"  # active model is built for cell08

h.load_file(TEMPLATE)
cell = getattr(h, CLASS)()                  # init(): sets Cm/Rm/Ra + channel params

imp = h.Import3d_Neurolucida3()
imp.input(MORPH)
h.Import3d_GUI(imp, 0).instantiate(cell)    # loads morphology into the template sections

cell.geom_nseg()       # d-lambda discretization
cell.biophys()         # passive: Cm, Rm, Ra (+ spine correction on distal dendrites)
cell.active_biophys()  # active: Na + Kv in soma and axon

# Axon handling: the repo's figure scripts decide whether to keep the real
# axon or swap in a synthetic stub. If they replace it, mirror that here
# (axon geometry strongly affects spike threshold):
#   cell.delete_axon(); cell.create_axon(); cell.active_biophys()

soma = cell.soma[0]

# =====================================================================
# 2. PLACE THE CELL IN THE HEAD FRAME  (metres)
# =====================================================================
target = np.array([0.0, 0.0, 0.0])   # deep target = head center
R = np.eye(3)                         # orientation; identity to start, vary later

# =====================================================================
# 3. SEGMENT CENTER COORDINATES  (micrometres, cell-local frame)
# =====================================================================
def segment_coords():
    pts, segs = [], []
    for sec in h.allsec():
        n = sec.n3d()
        if n < 2:
            continue
        arc = np.array([sec.arc3d(i) for i in range(n)])
        xyz = np.array([[sec.x3d(i), sec.y3d(i), sec.z3d(i)] for i in range(n)])
        for seg in sec:
            pos = seg.x * arc[-1]
            pts.append([np.interp(pos, arc, xyz[:, k]) for k in range(3)])
            segs.append(seg)
    return np.array(pts), segs

local_um, segs = segment_coords()
head_um = (R @ local_um.T).T + target * 1e6     # head frame, micrometres
head_m = head_um / 1e6                           # metres, to query COMSOL

# =====================================================================
# 4. INTERPOLATE COMSOL POTENTIAL ONTO COMPARTMENTS  (mV per 1 mA)
#    COMSOL V is in volts for a 1 mA solve -> x1000 gives mV-per-mA.
# =====================================================================
def load_field(path):
    d = np.loadtxt(path, comments="%", delimiter=",")   # cols: x y z V (m,m,m,V)
    return LinearNDInterpolator(d[:, :3], d[:, 3])

fA = load_field("pairA_volume.csv")
fB = load_field("pairB_volume.csv")

VA = 1000.0 * fA(head_m)     # mV per mA, pair A, at each compartment
VB = 1000.0 * fB(head_m)     # pair B
if np.isnan(VA).any() or np.isnan(VB).any():
    raise RuntimeError("Some compartments fell outside the COMSOL volume - "
                       "enlarge the export box or re-check cell placement.")
print(f"sanity: fA(0,0,0)*1000 = {fA([[0,0,0]])[0]*1000:.1f} mV  (expect ~115)")

# =====================================================================
# 5. EXTRACELLULAR MECHANISM
# =====================================================================
for sec in h.allsec():
    sec.insert("extracellular")

# =====================================================================
# 6. TEMPORAL WAVEFORMS   e(seg,t) = VA[seg]*IA(t) + VB[seg]*IB(t)
# =====================================================================
h.dt = 0.005            # ms  (<= ~1/(20*f_carrier); 2 kHz -> 0.005 is safe)
tstop = 200.0           # ms
t = np.arange(0, tstop + h.dt, h.dt)

MODE = "IF"             # "IF" = IF-tACS,  "IS" = IS-tDCS
amp = 1.0               # mA  <-- SWEEP this to find threshold

if MODE == "IF":
    f1, f2 = 2000.0, 2010.0                     # Hz, envelope = f2-f1 = 10 Hz 2000 2010
    IA = amp * np.sin(2 * np.pi * f1 * t / 1000.0)
    IB = amp * np.sin(2 * np.pi * f2 * t / 1000.0)
else:                                            # IS-tDCS: interleaved pulses
    freq, duty = 100.0, 0.5
    period = 1000.0 / freq
    phase = (t % period) / period
    IA = amp * (phase < duty).astype(float)
    IB = amp * (phase >= duty).astype(float)

# =====================================================================
# 7. DRIVE THE FIELD  (Vector.play = C-speed; fixed dt required)
# =====================================================================
tvec = h.Vector(t)
players = []
for k, seg in enumerate(segs):
    evec = h.Vector(VA[k] * IA + VB[k] * IB)     # mV over time at this compartment
    evec.play(seg._ref_e_extracellular, tvec, True)
    players.append(evec)                         # keep refs alive

# =====================================================================
# 8. RECORD
# =====================================================================
vsoma = h.Vector().record(soma(0.5)._ref_v)
trec = h.Vector().record(h._ref_t)
apc = h.APCount(soma(0.5)); apc.thresh = 0.0

# =====================================================================
# 9. RUN
# =====================================================================
h.CVode().active(False)
h.finitialize(-86)          # start at rest (e_pas) so there's no settling transient
h.continuerun(tstop)
print(f"MODE={MODE}  amp={amp} mA  spikes={int(apc.n)}")

# =====================================================================
# 10. QUICK ANALYSIS
#   subthreshold: amplitude of Vm at carrier vs envelope frequency
#   (run with small amp so no spikes; compare active vs passive to see
#    the envelope component appear only with active channels)
# =====================================================================
v = np.array(vsoma)
tt = np.array(trec)

mask = tt > 50.0            # drop any initial settling transient before analyzing
v = v[mask]; tt = tt[mask]

vv = v - v.mean()
F = np.fft.rfft(vv)
fr = np.fft.rfftfreq(len(vv), h.dt / 1000.0)      # Hz
amp_at = lambda f: np.abs(F[np.argmin(np.abs(fr - f))]) * 2 / len(vv)
if MODE == "IF":
    print(f"Vm @carrier {f1:.0f}Hz = {amp_at(f1):.4f} mV   "
          f"@envelope {abs(f2 - f1):.0f}Hz = {amp_at(abs(f2 - f1)):.4f} mV")

try:
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(tt, v, lw=0.6)
    plt.xlabel("t (ms)"); plt.ylabel("Vm at soma (mV)")
    plt.tight_layout(); plt.savefig("vm.png", dpi=150)
    print("saved vm.png")
except Exception as e:
    print("plot skipped:", e)