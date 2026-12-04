# High-Speed Serial Link Modelling
**Eye diagrams, receiver jitter, bit error rate and feed-forward equalization in Python**

Serial Link Lab simulates a 10 Gbps non-return-to-zero (NRZ) link. It sends a PRBS7 pattern through a bandwidth-limited channel, models receiver timing jitter and additive noise, then compares an unequalized receiver with a 3-tap feed-forward equalizer (FFE). It also sweeps the channel bandwidth and jitter automatically.

![Eye diagrams at 2.5 GHz](example_results/eye_comparison.webp)

## Run it on Windows

1. Extract the ZIP. Open Command Prompt inside the **Serial-Link-Lab** folder. Install Python 3.11 or newer if needed.
2. Run:

```bat
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
```

On macOS or Linux, use `python3 -m venv .venv` and replace the Windows executable above with `.venv/bin/python`. No hardware, API key or paid service is required. Check **example_results/** first if you just want to view the bundled run. A new run writes to **results/**.

### Try a faster run or change the model

```bat
.venv\Scripts\python.exe run.py --no-sweep --bits 100000 --output quick_run
.venv\Scripts\python.exe run.py --bandwidth-sweep 2,2.5,3,4,5 --jitter-sweep 0,1,2,4 --output custom_run
.venv\Scripts\python.exe run.py --help
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Verified default run

| Model input | Setting |
|---|---|
| Data rate and pattern | 10 Gbps NRZ, PRBS7 (127 bits per cycle); 100 ps per UI |
| Channel | 3rd-order Butterworth low-pass, 2.5 GHz at −3 dB |
| Noise and sampling jitter | 40 mV RMS Gaussian input-referred receiver noise; 1 ps RMS Gaussian receiver sampling jitter |
| Numerical settings | 64 waveform samples per UI; seed 2026; 500,000 scored bits |

| Receiver | Eye height (% of 1 V TX swing) | Eye width | Counted BER | Estimated BER |
|---|---:|---:|---:|---:|
| Unequalized | 0.00% | 0.00 ps | 3.2292 × 10⁻² (16,146 errors) | 3.2137 × 10⁻² |
| 3-tap FFE | 23.98% | 52.21 ps | 2.56 × 10⁻⁴ (128 errors) | 2.61 × 10⁻⁴ |

The counted BER fell about **126×**. The timing jitter realized in the scored run was approximately **0.999 ps RMS**.

In the bundled bandwidth sweep, the 1%/99% eye stays closed at 1.75 and 2.0 GHz even with three taps. At 3.5 GHz the FFE lowers modeled BER while its percentile eye width is narrower than the raw eye. This is why the report shows both metrics.

## Measurement method

1. **Generate and filter.** The PRBS7 LFSR uses `x⁷ + x⁶ + 1`. Map binary levels to ±0.5 V (1 V peak-to-peak) and apply a causal digital Butterworth channel using second-order sections. Repeat the PRBS7 until the channel settles into a periodic steady state. The model verifies that the last two periods agree.
2. **Sample.** Interpolate the channel waveform at the chosen receiver decision phase, plus independent Gaussian jitter for each unit interval (UI). Add independent Gaussian voltage noise to the receiver samples. For before/after evaluation, both receivers see the same underlying jitter and noise draws; their calibrated decision phases can differ.
3. **Equalize.** Fit three symbol-spaced taps and a DC offset using noise-aware least squares on a separate calibration stream. Select the sampling phase using a calibration-only BER objective. Taps at −1, 0 and +1 UI use buffered samples; the +1 UI sample adds one UI of look-ahead relative to the decision phase. The model holds the fitted taps fixed during BER and eye measurements. It recalibrates them per sweep point.
4. **Measure.** Count sign-decision errors over a separate 500,000-bit run. Estimated BER averages the Gaussian error probability for each jittered amplitude and PRBS7 slot; after FFE the modeled noise RMS is the receiver noise RMS multiplied by the tap vector norm. The estimates are model- and pattern-specific, not guarantees for other patterns or real links.
5. **Define the eye.** Eye height is the gap between the 1st percentile of logic-high samples and the 99th percentile of logic-low samples at the nominal decision phase, clipped at zero, divided by the 1 V TX swing. Eye width is the contiguous time interval around the decision phase for which both percentiles stay on their correct side of the zero-volt threshold. These are model-defined percentile metrics, not instrument compliance measurements. Eye traces are illustrative; the metrics are computed separately using the same marginal noise and jitter assumptions.

**Limits:** A short periodic PRBS is not arbitrary traffic. This is a behavioral low-pass channel, not a measured S-parameter or PCB model. No reflections, clock recovery, equalizer quantization/tap limits, or hardware effects are modeled. Eye widths are interpolated from a phase grid and are approximate. Zero counted errors is not proof of zero BER; one observed error is one divided by the bit count. Extremely small estimated tails extrapolate the Gaussian model.

## Output files

The sample plots in this repository are WebP previews. Running the simulation produces full-size PNGs.

- `eye_comparison.png`: two-UI before/after eye plots
- `timing_and_channel.png`: estimated BER bathtub and channel gain response
- `bandwidth_sweep.csv/.png`: cutoff vs BER and eye opening
- `jitter_sweep.csv/.png`: jitter vs BER and eye opening
- `phase_profile.csv`: numerical bathtub data for both receivers
- `report.md`: quick human-readable results; `summary.json`: run parameters, FFE taps, counts and dependency versions

## References

- [SciPy: Butterworth filter and the −3 dB cutoff](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html)
- [Keysight: Eye diagrams and inter-symbol interference](https://helpfiles.keysight.com/csg/89600B/Webhelp/Subsystems/gui/content/dlg_trfmt_eye_digdemod.htm)
- [Keysight: Eye width and crossing statistics](https://helpfiles.keysight.com/scopes/FlexDCA-UG/Content/Topics/Eye-Mask-Mode/NRZ-Measurements/nrz_eye_width.htm)
