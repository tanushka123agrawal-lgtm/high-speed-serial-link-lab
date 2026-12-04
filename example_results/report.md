Serial Link Lab | 10 Gbps NRZ PRBS7, 100 ps/UI
2.5 GHz cutoff; 3-pole Butterworth; 1 ps RMS jitter; 40 mV RMS receiver noise.
Eye definition: 1th/99th percentile; normalized to 1 V transmitted swing.
Observed standard deviation of injected timing jitter: 0.9992 ps.

| Receiver | Eye height | Eye width | Counted BER (errors/test bits) | Estimated BER |
|---|---:|---:|---:|---:|
| Unequalized | 0.00% | 0.00 ps | 3.23e-02 (16,146/500,000) | 3.21e-02 |
| 3-tap FFE | 23.98% | 52.21 ps | 2.56e-04 (128/500,000) | 2.61e-04 |

FFE taps at offsets −1, 0, +1 UI: +0.540651, -1.085413, +1.776622.
Estimated BER is conditional on this model and the PRBS7 pattern. It is not a hardware measurement.
Zero observed errors does not establish zero BER. A single error corresponds to 1 / test bits.
