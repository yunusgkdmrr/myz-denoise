"""Feasibility experiments for MYZ307E speech denoising project.

E1 metric pipeline on real VoiceBank-DEMAND test pairs (p232)
E2 classical Wiener (decision-directed) baseline
E3 pretrained DTLN (ONNX, frame-by-frame streaming) quality + per-frame latency
E4 SNR-bin breakdown + clean-input (no noise) distortion test
E5 out-of-distribution noises mixed at -5..20 dB
"""
import glob, json, os, sys, time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, stft, istft
from pesq import pesq
from pystoi import stoi
import onnxruntime as ort

VB = sys.argv[1]          # .../datasetSamples
NOISE_DIR = sys.argv[2]   # .../data/noise
DTLN = sys.argv[3]        # .../DTLN/pretrained_model
OUT = sys.argv[4]
FS = 16000
rng = np.random.default_rng(0)


def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != FS:
        x = resample_poly(x, FS, sr).astype("float32")
    return x


def si_sdr(ref, est):
    ref = ref - ref.mean(); est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-9)
    t = a * ref; e = est - t
    return 10 * np.log10((t @ t + 1e-9) / (e @ e + 1e-9))


def snr(ref, noisy):
    n = noisy - ref
    return 10 * np.log10((ref @ ref + 1e-9) / (n @ n + 1e-9))


def metrics(ref, est):
    L = min(len(ref), len(est)); ref, est = ref[:L], est[:L]
    try:
        p = pesq(FS, ref, est, "wb")
    except Exception:
        p = np.nan
    return dict(pesq=p, stoi=stoi(ref, est, FS, extended=False), sisdr=si_sdr(ref, est))


# ---------- E2: decision-directed Wiener with minimum-statistics-ish noise tracking
def wiener(x, nfft=512, hop=128, alpha=0.98, gmin=0.1):
    f, t, X = stft(x, FS, nperseg=nfft, noverlap=nfft - hop, window="hann")
    P = np.abs(X) ** 2
    # noise PSD: smoothed periodogram, tracked minimum over ~1.5 s window
    S = np.zeros_like(P); S[:, 0] = P[:, 0]
    for k in range(1, P.shape[1]):
        S[:, k] = 0.8 * S[:, k - 1] + 0.2 * P[:, k]
    W = int(1.5 * FS / hop)
    N = np.stack([S[:, max(0, k - W):k + 1].min(1) for k in range(S.shape[1])], 1) * 1.5
    G = np.ones_like(P); xi_prev = np.ones(P.shape[0])
    A_prev = np.zeros(P.shape[0])
    for k in range(P.shape[1]):
        gamma = P[:, k] / (N[:, k] + 1e-12)
        xi = alpha * (A_prev ** 2) / (N[:, k] + 1e-12) + (1 - alpha) * np.maximum(gamma - 1, 0)
        g = np.maximum(xi / (1 + xi), gmin)
        G[:, k] = g; A_prev = g * np.abs(X[:, k])
    _, y = istft(G * X, FS, nperseg=nfft, noverlap=nfft - hop, window="hann")
    return y[: len(x)].astype("float32")


# ---------- E3: DTLN streaming
s1 = ort.InferenceSession(os.path.join(DTLN, "model_1.onnx"), providers=["CPUExecutionProvider"])
s2 = ort.InferenceSession(os.path.join(DTLN, "model_2.onnx"), providers=["CPUExecutionProvider"])
so = ort.SessionOptions(); so.intra_op_num_threads = 1


def zeros_for(sess):
    return {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], np.float32)
            for i in sess.get_inputs()}


def dtln(x, times=None):
    BL, BS = 512, 128
    n1 = [i.name for i in s1.get_inputs()]; n2 = [i.name for i in s2.get_inputs()]
    in1, in2 = zeros_for(s1), zeros_for(s2)
    x = np.concatenate([np.zeros(BL - BS, np.float32), x, np.zeros(BL, np.float32)])
    out = np.zeros(len(x), np.float32)
    ib = np.zeros(BL, np.float32); ob = np.zeros(BL, np.float32)
    nb = (len(x) - (BL - BS)) // BS
    for i in range(nb):
        t0 = time.perf_counter()
        ib[:-BS] = ib[BS:]; ib[-BS:] = x[i * BS:(i + 1) * BS]
        F = np.fft.rfft(ib); mag = np.abs(F)
        in1[n1[0]] = mag.reshape(1, 1, -1).astype(np.float32)
        o1 = s1.run(None, in1); in1[n1[1]] = o1[1]
        blk = np.fft.irfft(mag * o1[0].squeeze() * np.exp(1j * np.angle(F))).astype(np.float32)
        in2[n2[0]] = blk.reshape(1, 1, -1)
        o2 = s2.run(None, in2); in2[n2[1]] = o2[1]
        ob[:-BS] = ob[BS:]; ob[-BS:] = 0; ob += o2[0].squeeze()
        out[i * BS:(i + 1) * BS] = ob[:BS]
        if times is not None:
            times.append(time.perf_counter() - t0)
    # algorithmic delay = BL - BS samples; remove padding
    # streaming output lags input by BL-BS samples (algorithmic delay = 24 ms); compensate
    n = len(x) - (BL - BS) - BL
    return out[2 * (BL - BS): 2 * (BL - BS) + n]


def mix(clean, noise, snr_db):
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    st = rng.integers(0, len(noise) - len(clean) + 1)
    n = noise[st:st + len(clean)]
    g = np.sqrt((clean @ clean) / (n @ n + 1e-12) / 10 ** (snr_db / 10))
    return (clean + g * n).astype("float32")


systems = {"noisy": lambda x: x, "wiener": wiener, "dtln": dtln}
rows = []

# E1-E4 on real VoiceBank-DEMAND pairs
cf = sorted(glob.glob(os.path.join(VB, "clean_testset_wav", "*.wav")))
for c in cf:
    name = os.path.basename(c)
    cl = load(c); nz = load(os.path.join(VB, "noisy_testset_wav", name))
    L = min(len(cl), len(nz)); cl, nz = cl[:L], nz[:L]
    in_snr = snr(cl, nz)
    for s, fn in systems.items():
        rows.append(dict(set="vbd", file=name, cond="real", in_snr=in_snr, sys=s, **metrics(cl, fn(nz))))
    # E4b: clean passed through (should be ~identity)
    for s in ("wiener", "dtln"):
        rows.append(dict(set="clean_through", file=name, cond="clean", in_snr=99, sys=s, **metrics(cl, systems[s](cl))))
print("vbd done", file=sys.stderr)

# E5: OOD noises (not DEMAND) mixed at fixed SNRs, 30 clean files
noises = {os.path.splitext(os.path.basename(p))[0]: load(p) for p in glob.glob(os.path.join(NOISE_DIR, "*.wav"))}
for c in cf[:15]:
    cl = load(c)
    for nn, nsig in noises.items():
        for sd in (-5, 0, 5, 10, 20):
            nz = mix(cl, nsig, sd)
            for s, fn in systems.items():
                rows.append(dict(set="ood", file=os.path.basename(c), cond=nn, in_snr=sd, sys=s, **metrics(cl, fn(nz))))
print("ood done", file=sys.stderr)

# E3b latency on 1 thread
s1 = ort.InferenceSession(os.path.join(DTLN, "model_1.onnx"), so, providers=["CPUExecutionProvider"])
s2 = ort.InferenceSession(os.path.join(DTLN, "model_2.onnx"), so, providers=["CPUExecutionProvider"])
times = []
for c in cf[:40]:
    dtln(load(c), times)
times = np.array(times[50:]) * 1000
lat = dict(mean_ms=float(times.mean()), p50_ms=float(np.median(times)),
           p99_ms=float(np.percentile(times, 99)), max_ms=float(times.max()),
           budget_ms=128 / FS * 1000, rtf=float(times.mean() / (128 / FS * 1000)), n=len(times))

os.makedirs(OUT, exist_ok=True)
import csv
with open(os.path.join(OUT, "rows.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
json.dump(lat, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
print(json.dumps(lat, indent=1))
