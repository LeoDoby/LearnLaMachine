SDR in dB on the 50 test clips (median and mean over clips). sdr = plain SDR, bss_sdr = BSSEval v4 SDR (museval). Higher is better.

| dataset      | model                   | stem         |   sdr median |   sdr mean |   bss_sdr median |   bss_sdr mean |
|:-------------|:------------------------|:-------------|-------------:|-----------:|-----------------:|---------------:|
| musdb7       | mixture                 | Vocals       |        -4.49 |      -5.2  |            -4.61 |          -5.78 |
| musdb7       | mixture                 | Instrumental |         4.49 |       5.2  |             4.61 |           5.78 |
| musdb7_phone | mixture                 | Vocals       |         0.35 |       0.02 |             0.62 |          -0.54 |
| musdb7_phone | mixture                 | Instrumental |        -0.35 |      -0.02 |            -0.62 |           0.54 |
| musdb7       | Benchmark_CentreChannel | Vocals       |        -4.1  |      -4.84 |            -4.09 |          -5.42 |
| musdb7       | Benchmark_CentreChannel | Instrumental |         0.3  |       0.35 |             0.31 |           0.37 |
| musdb7_phone | Benchmark_CentreChannel | Vocals       |         0.6  |       0.04 |             0.57 |          -0.51 |
| musdb7_phone | Benchmark_CentreChannel | Instrumental |         0.04 |       0.02 |             0.18 |           0.07 |
| musdb7       | UVR-MDX-NET-Inst_HQ_3   | Vocals       |        10.15 |       9.61 |            10.39 |           9.47 |
| musdb7       | UVR-MDX-NET-Inst_HQ_3   | Instrumental |        14.64 |      14.81 |            15.06 |          15.29 |
| musdb7_phone | UVR-MDX-NET-Inst_HQ_3   | Vocals       |         9.06 |       8.38 |             9.42 |           8.9  |
| musdb7_phone | UVR-MDX-NET-Inst_HQ_3   | Instrumental |         8.25 |       8.37 |             9.44 |           9.57 |
| musdb7       | SmallNN_UnetMask        | Vocals       |         4.03 |       3.72 |             4.36 |           3.57 |
| musdb7       | SmallNN_UnetMask        | Instrumental |         8.78 |       8.92 |             9.1  |           9.42 |
| musdb7_phone | SmallNN_UnetMask        | Vocals       |         4.51 |       4.34 |             4.75 |           4.09 |
| musdb7_phone | SmallNN_UnetMask        | Instrumental |         4.16 |       4.32 |             4.66 |           4.74 |
