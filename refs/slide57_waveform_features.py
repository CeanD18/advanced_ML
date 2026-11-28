import numpy as np
from scipy.stats import kurtosis, skew

def waveform_features(x):
    """x: một chu kỳ dòng điện (128 mẫu ở 6,4 kHz, lưới 50 Hz)."""
    N = len(x)
    H = np.abs(np.fft.rfft(x)) / (N / 2)   # H[h]: biên độ bậc h
    rms  = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    thd  = np.sqrt(np.sum(H[2:16] ** 2)) / H[1]   # bậc 2–15
    return {"RMS": rms, "đỉnh/RMS": peak / rms, "THD": thd,
            "H3/H1": H[3] / H[1], "H5/H1": H[5] / H[1],
            "H7/H1": H[7] / H[1], "độ lệch|x|": skew(np.abs(x)),
            "độ nhọn": kurtosis(x, fisher=False)}

theta = 2 * np.pi * np.arange(128) / 128
i_xung = 10 * np.sin(theta) - 7.5 * np.sin(3 * theta)   # slide 54
for k, v in waveform_features(i_xung).items():
    print(f"{k:10s} {v:.3f}")
