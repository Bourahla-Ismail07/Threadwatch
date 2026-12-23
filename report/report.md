<img src="./media/ddb8a05da658b4996c8807683b97a865c209a938.png" style="width:4.58333in;height:1.4375in" alt="assets/logo_en_light.png" />

**Parallel anomaly detection in long server-metric time series with OpenMP, MPI and hybrid parallelism**

*A controlled evaluation of speedup, scalability and detection quality*

**Final project report (D-10)**

Module: Acceleration of Artificial Intelligence Algorithms by Parallel and Distributed Computing

Project 4: time series

**Ismail Ahmed Abdelaziz Bourahla**

4th-year Computer Science Engineering student, AI specialisation

Claude (Anthropic), AI co-author and co-developer

23 December 2026

https://github.com/Bourahla-Ismail07/Threadwatch

Abstract

Monitoring systems must detect anomalies in server metrics fast enough to keep up with the data they produce. We present Threadwatch, a C software development kit (a Windows DLL called from Python) that computes rolling-window features and four anomaly detectors (rolling z-score, rolling median/MAD, K-Means distance and Isolation Forest), and we run the same kernels in five execution modes: sequential Python, sequential C, OpenMP, MPI and a hybrid MPI+OpenMP scheme. Experiments use labelled synthetic series of 100k to 5M samples on one 12-thread Windows laptop (Intel Core i5-12450HX, 4 performance and 4 efficiency cores), with 194 measured cells of five timed runs each. With 10.1× (z-score, 5M samples), 10.6× (MAD, 2M) and 9.5× (K-Means, 2M) over the one-thread C reference at 12 threads, OpenMP kept an efficiency of 82% to 90% up to 8 threads. Moving from Python to C gave a separate gain of 4.1× (z-score), 5.7× (K-Means) and 1.4× (MAD). Every parallel output was identical to the one-thread output. Contrary to our hypothesis, MPI on one node was faster than OpenMP at equal worker counts in 8 of 8 comparisons at 2M samples and above, by 1.18× to 1.51×, and the hybrid shape 2×4 beat OpenMP with 8 threads; we could not locate the size below which parallelism does not pay, because it lies under 100k samples. Isolation Forest, scored by scikit-learn, reached at most 1.21×. A live dashboard added 0.13% to a run. We state the limits: one machine, a hybrid CPU, synthetic scaling data and a reference time that may be pessimistic.

**Keywords:** anomaly detection; time series; OpenMP; MPI; hybrid parallelism; speedup; Karp-Flatt; performance evaluation

# 1 Introduction

Monitoring tools continuously watch metrics such as processor load, latency or request rate, and must flag abnormal behaviour quickly. Long series, many metrics and repeated re-scoring make detection a computing problem, not only a statistical one: a detector that is accurate but too slow cannot keep up with the data. Parallel computing is the obvious remedy, but its gain depends on the kernel, the series size and the way the work is run, and it is easy to overstate: a speedup measured against a slow Python baseline mixes the effect of the language with the effect of parallelism.

**Research question.** For which series sizes and thread or process counts does parallel anomaly detection pay off, and does it keep the detection quality identical?

**Contribution.** Threadwatch is not a new algorithm. Its contribution is a controlled comparison:

- one C kernel set called by five execution modes, so any difference comes from how the work is run;

- the language effect (Python to C) reported separately from the parallel effect (one C thread to many), so that speedup is never inflated;

- library-level parallelism (scikit-learn) compared with our own OpenMP code on the same data;

- a live view (per-thread lanes, per-core load, throughput) that makes imbalance and saturation visible.

**Hypotheses.** Four falsifiable hypotheses were fixed before the measurements and are reported whatever the outcome.

- **H1 (OpenMP).** Kernels with O(w) work per window (z-score, MAD) keep a parallel efficiency above 70% up to the physical core count.

- **H2 (equivalence).** Parallel outputs are identical to the one-thread output, so F1 does not change with threads or ranks.

- **H3 (size).** Below a threshold size, parallel overhead makes a run slower than one thread; the crossover size is measured.

- **H4 (MPI).** On a single machine MPI does not beat OpenMP, because messages cost time; the hybrid scheme helps only when ranks × threads is tuned.

The rest of the document is organised as follows: related work (Section 2), materials and methods (Section 3), results (Section 4), discussion (Section 5) and conclusion (Section 6). Appendix A maps each project deliverable to what was done and how; Appendices B to E give the experimental details, the reproduction commands and the declaration of AI assistance.

# 2 Related work

**Detector families.** The survey of Blázquez-García et al. \[1\] organises time-series outlier detection along three axes: the input (univariate or multivariate series), the type of outlier (point, subsequence, or whole series) and the nature of the method. For point outliers in a univariate series it distinguishes model-based methods, where a point is flagged when its distance from an expected value exceeds a threshold, density-based methods and histogramming; for multivariate series it adds dissimilarity-based methods \[1\]. In that vocabulary, our rolling z-score and rolling median/MAD are estimation-style model-based scores, and the K-Means distance is a dissimilarity score on window features. Isolation Forest \[2\] isolates a point with random axis-parallel splits on sub-samples; points that need fewer splits get a higher anomaly score. Median and MAD are used next to the mean and standard deviation because a few extreme points move the latter two but barely move the former.

**Benchmarks and data.** The Numenta Anomaly Benchmark \[3\] holds 58 labelled files of 1,000 to 22,000 instances (365,551 points in total); labels are anomaly windows, and its score rewards early detection and penalises false positives and misses. The paper asks for real-time detection without look-ahead and without manual tuning, yet reports that each algorithm's threshold was tuned over the whole dataset \[3\]. We therefore report point-wise precision, recall, F1 and event recall, use one threshold fixed from a fit sample for every execution mode, and do not claim the streaming property for our batch runs. The Server Machine Dataset \[4\] covers 28 machines with 38 metrics each, collected over five weeks, split into equal training and test halves with per-point labels.

**Measuring parallel performance.** Speedup is S(p) = T1/Tp and efficiency is E(p) = S(p)/p. Amdahl's law bounds the speedup by the serial fraction; the Karp-Flatt metric e = (1/S − 1/p)/(1 − 1/p) estimates that fraction from measured speedups, a roughly constant e as p grows pointing to a fixed serial part and a growing e to overhead such as communication or inefficient parallel code \[5\]. The same literature motivates keeping the language effect out of the speedup: T1 must be the one-thread time of the same code.

**Accelerated detection.** Recent work on accelerating time-series anomaly discovery concentrates on GPUs and on specific algorithms. Zhang et al. \[6\] approximate pan matrix profiles on a GPU and evaluate on the UCR Anomaly Archive; they report speed-ups of about 8 to 10 over the exact GPU algorithm and 12 to 434 over the exact CPU algorithm. Those speed-ups come from approximation and from the GPU, not from controlling the execution mode of a fixed kernel.

**Positioning.** To our reading of these sources, published work compares detector accuracy on shared benchmarks \[3, 4\] or accelerates one specific algorithm, often on GPUs \[6\]. Threadwatch adds a controlled benchmark of the same kernels under five execution modes on one Windows machine, in which the language effect is separated from the parallel effect, outputs are checked to be identical across thread and process counts, and speedup, efficiency, serial fraction and F1 are reported together for several series sizes. This is a statement about the six sources we read, not a survey of the whole field.

# 3 Materials and methods

## 3.1 Data

Three sources are used. **NAB** (AWS CloudWatch series, MIT-style licence): 17 series of 1,243 to 4,730 samples, 67,740 samples in total, 5-minute sampling; they are too short for scaling and serve only to look at detection quality on real data. **SMD**: 28 machine series of 23,687 to 28,743 samples (708,420 in total), one metric per machine chosen by a written rule. **Synthetic series** (own generator, seed 7): trend, daily and weekly cycles, AR(1) noise (φ = 0.7) and labelled spikes, level shifts and variance bursts at a target rate of 0.1% anomalous samples. The scaling experiments use only synthetic series, of 100k, 250k, 500k, 1M, 2M and 5M samples, because they give exact ground truth and any length; the F1 values on them measure the generator, not real detection quality.

**Table 1.** The data sets. Sizes and rates are measured from the files.

| **Property**       | **NAB (AWS)**   | **SMD**          | **Synthetic**  |
|--------------------|-----------------|------------------|----------------|
| Series             | 17              | 28               | 5              |
| Total samples      | 67,740          | 708,420          | 38,000,000     |
| Samples per series | 1,243 to 4,730  | 23,687 to 28,743 | 1M to 20M      |
| Sampling interval  | 5 min           | 1 min            | 1 min          |
| Mean anomaly rate  | 9.33%           | 4.21%            | 0.10%          |
| Range of rates     | 0.00% to 10.14% | 0.42% to 15.65%  | 0.10% to 0.11% |
| Disk size          | 0.3 MB          | 3.5 MB           | 190 MB         |
| Licence            | MIT-style       | MIT              | own code       |

**Table 2.** Synthetic series of the data sheet (seed 7). The 100k, 250k and 500k series of the campaign come from the same generator and seed.

| **Name** | **n** | **Events** | **Anomaly rate** |
|----------|-------|------------|------------------|
| syn_1M   | 1M    | 18         | 0.105%           |
| syn_2M   | 2M    | 27         | 0.105%           |
| syn_5M   | 5M    | 69         | 0.102%           |
| syn_10M  | 10M   | 128        | 0.100%           |
| syn_20M  | 20M   | 247        | 0.100%           |

SMD has 38 unnamed metrics per machine; we keep one, the metric that appears in most anomaly segments of the machine’s interpretation file (ties: lowest index), and only the labelled test half. NAB labels are windows: a sample is positive if its timestamp lies inside one. No missing value had to be filled. Figures 1 to 3 show one series of each source with its labelled anomalies.

<img src="./media/58e1c5d8a5a36924511bdd7106ae30c083ab968e.png" style="width:5.94792in;height:1.9375in" alt="figc/data-nab.png" />

**Figure 1.** NAB series ec2_cpu_utilization_24ae8d; the labelled anomaly windows are shaded.

<img src="./media/f662e6b94067caf15ded1f15270a3d2956c6edaf.png" style="width:5.94792in;height:1.9375in" alt="figc/data-smd.png" />

**Figure 2.** SMD machine-1-1, selected metric; anomalies shaded.

<img src="./media/783d314d63a459a7528f7c9dfcf0c982193d0870.png" style="width:5.94792in;height:1.9375in" alt="figc/data-synthetic.png" />

**Figure 3.** Synthetic series syn_1M, zoom on the first anomaly (a variance burst).

## 3.2 Windows and detectors

A series of n samples is cut into nw = ⌊(n − w)/s⌋ + 1 windows of length w = 256 with stride s = 1; the score of window i is attached to its last sample. Four detectors are compared. **Rolling z-score** scores the last sample of a window against the window mean and standard deviation. **Rolling median/MAD** uses the median and the median absolute deviation instead. **K-Means distance**: four window features (mean, standard deviation, minimum, maximum) are computed in C, and the score is the distance to the nearest of k = 8 centroids fitted once on a sample of 100,000 windows with scikit-learn. **Isolation Forest**: the same features, scored by a scikit-learn forest of 100 trees with sub-samples of 256, fitted once on the same kind of sample. A threshold, the (1 − ρ) quantile of the fit-sample scores with ρ = 0.001, turns scores into flags and is identical in every execution mode. Precision, recall, F1 and event recall are computed point-wise against the labels.

## 3.3 Software design

The C library owns all computation, Python orchestrates and JavaScript only displays. The SDK is written in C11 with OpenMP, compiled with GCC from MSYS2 UCRT64 at -O3 without fast-math, and exposes a flat ABI (functions prefixed tw\_) that Python calls through ctypes without copying arrays. Every output slot is written by exactly one thread and there is no reduction across threads, so the result does not depend on the number of threads. Each thread also updates a progress counter (one 64-byte cache line per thread), which the dashboard reads; the number of threads is capped at the number of logical processors. The C output was checked against a NumPy reference (tolerance 10⁻⁵) and found identical on the 1M-sample series.

**Table 3.** The five execution modes. All call the same kernels; only the way the work is run changes.

| **Mode** | **What runs**                                 | **Role**                     |
|----------|-----------------------------------------------|------------------------------|
| PY-SEQ   | NumPy and scikit-learn, one process, n_jobs=1 | language baseline, time T_py |
| C-1      | DLL, 1 thread                                 | reference time T1            |
| OMP-p    | DLL, p threads, shared memory                 | thread parallelism           |
| MPI-q    | q processes of 1 thread (mpiexec -n q)        | message passing              |
| HYB-q×p  | q processes of p threads                      | hybrid                       |

## 3.4 OpenMP, MPI and hybrid execution

**OpenMP.** The windows are divided into equal contiguous blocks (schedule(static)). A dynamic schedule with chunks of 4096 was compared on the MAD kernel because the cost per window depends on the data. **MPI.** Rank r owns windows \[a_r, b_r) and reads the samples a_r·s to (b_r − 1)·s + w − 1, so neighbouring ranks overlap by w − s samples; every window is complete on one rank and the gathered result equals the sequential one. Two input modes separate computation from communication: in *file* mode every rank memory-maps the same file and only the scores travel (MPI_Gatherv); in *scatter* mode rank 0 reads the file and sends each slice (MPI_Scatterv), so the transfer is part of the timing. Phases are timed between two barriers and each reported value is the maximum over ranks. **Hybrid.** q ranks of p threads, with q × p kept within the 12 logical processors. Isolation Forest runs only as C-1 and OpenMP, because its scoring is done by scikit-learn.

## 3.5 Live dashboard

A small web service (FastAPI, server-sent events) starts a run and a monitor thread reads the progress counters of the DLL about ten times per second; the browser (HTML, CSS and JavaScript on a canvas) draws per-thread lanes, per-core load, throughput and a race view that runs several modes one after the other. The dashboard never runs two modes at the same time, and reported numbers come from headless runs. Its cost was measured separately (Section 4.6).

<img src="./media/b0cd3ed86c7de35938ffda1dadeb830998c1e38b.png" style="width:5.01042in;height:3.52083in" alt="figc/run-light.png" />

**Figure 4.** The live dashboard (one OpenMP run with thread lanes, throughput and flagged anomalies). Interface illustration only: the screenshot comes from a one-core test environment, so its timings are not results of this study.

## 3.6 Measurement protocol and indicators

The machine is a Intel Core i5-12450HX laptop: 12 logical processors (4 performance cores with two hardware threads each, plus 4 efficiency cores; 8 physical cores), 11.7 GB of memory, Windows 11, Python 3.13.2, NumPy 2.5.4, scikit-learn 1.9.1, mpi4py 4.1.2 with Microsoft MPI 10.1.12498.52. It was on mains power (on_battery = false) with the Windows power plan “Balanced”. Each cell (dataset, detector, window, stride, mode) has one warm-up run, kept in the raw file but excluded from statistics, and five timed runs, interleaved round by round across the modes of a block, with a 90-second pause between blocks. The timer is Python's high-resolution clock around the whole call, so mapping the input is included (the same interval as the MPI barrier-to-barrier time). Statistics are medians; the spread is the interquartile range (IQR), and two cells differ only if their IQRs do not overlap. Speedup is S = T1/Tp where T1 is the C-1 median of the same dataset, detector, window and stride; efficiency is E = S/(q·p); Karp-Flatt e is computed for more than one worker; throughput is n/Tp; and the language gain is G_lang = T_py/T1, never multiplied into S.

**Table 4.** Cells measured (median of five timed runs each), by kernel and series size.

| **Kernel**       | **100k** | **250k** | **500k** | **1M** | **2M** | **5M** |
|------------------|----------|----------|----------|--------|--------|--------|
| z-score          | 10       | 10       | 10       | 10     | 12     | 9      |
| MAD              | 10       | 10       | 10       | 10     | 11     | 0      |
| K-Means          | 10       | 10       | 10       | 10     | 12     | 0      |
| Isolation Forest | 6        | 6        | 6        | 6      | 6      | 0      |
| Total            | 36       | 36       | 36       | 36     | 41     | 9      |

In total 194 cells and 970 timed runs were analysed. The z-score kernel was measured up to 5M samples; MAD, K-Means and Isolation Forest up to 2M, because the one-thread MAD time (about 12.5 s at 2M) makes a five-run cell at 5M and above too long for the campaign. The 10M and 20M series exist but were not run. The Python baseline was measured up to 1M samples for MAD and up to 2M for the other kernels.

# 4 Results

## 4.1 Equivalence and quality (H2)

All 134 OpenMP, MPI and hybrid cells of the three deterministic kernels were identical to C-1 in every timed run (exact array equality), and so were the 20 Isolation Forest OpenMP cells. Hence F1 does not depend on the number of threads or ranks (Figure 5). This is a design property of the implementation (one writer per output slot, no reduction), checked here, not a finding about the data. **H2 is supported.**

**Table 5.** F1 at the largest size of each kernel (synthetic series). Identical across the modes of a row for the deterministic kernels, by design; “–” = mode not run.

| **Kernel**       | **n** | **PY-SEQ** | **C-1** | **OMP-12** | **MPI-4** | **HYB-2×4** |
|------------------|-------|------------|---------|------------|-----------|-------------|
| z-score          | 5M    | –          | 0.026   | 0.026      | 0.026     | 0.026       |
| MAD              | 2M    | –          | 0.043   | 0.043      | 0.043     | 0.043       |
| K-Means          | 2M    | 0.585      | 0.585   | 0.585      | 0.585     | 0.585       |
| Isolation Forest | 2M    | 0.000      | 0.000   | 0.000      | –         | –           |

The absolute F1 values are low on synthetic data with this threshold rule (0.585 for K-Means, 0.043 for MAD and 0.026 for the z-score at the largest sizes) and Isolation Forest flags nothing at all that overlaps a labelled sample (F1 = 0.000). They say nothing about detection quality on real servers; on the two NAB series of the first baseline, F1 stayed below 0.04 for every detector (event recall up to 1.0). We therefore make no claim about which detector is better, only that parallelism does not change what a detector finds. The Isolation Forest result suggests that the threshold rule (a 0.1% quantile of fit-sample scores) is poorly matched to that detector on this data; we did not tune it, to keep the comparison fixed.

**Table 6.** Point-wise detection quality of the Python baseline on two NAB series and two synthetic series (first measurements of the project).

| **Series** | **Detector**     | **Precision** | **Recall** | **F1** | **Event recall** |
|------------|------------------|---------------|------------|--------|------------------|
| syn_1M     | z-score          | 0.018         | 0.016      | 0.017  | 0.611            |
| syn_1M     | MAD              | 0.029         | 0.024      | 0.026  | 0.611            |
| syn_1M     | K-Means          | 0.399         | 0.390      | 0.394  | 0.278            |
| syn_1M     | Isolation Forest | 0.000         | 0.000      | 0.000  | 0.056            |
| syn_2M     | z-score          | 0.024         | 0.023      | 0.024  | 0.667            |
| syn_2M     | MAD              | 0.043         | 0.044      | 0.043  | 0.519            |
| syn_2M     | K-Means          | 0.662         | 0.524      | 0.585  | 0.296            |
| syn_2M     | Isolation Forest | 0.000         | 0.000      | 0.000  | 0.000            |
| NAB 24ae8d | z-score          | 0.000         | 0.000      | 0.000  | 0.000            |
| NAB 24ae8d | MAD              | 0.000         | 0.000      | 0.000  | 0.500            |
| NAB 24ae8d | K-Means          | 1.000         | 0.015      | 0.029  | 1.000            |
| NAB 24ae8d | Isolation Forest | 1.000         | 0.017      | 0.034  | 1.000            |
| NAB 5f5533 | z-score          | 0.750         | 0.007      | 0.015  | 1.000            |
| NAB 5f5533 | MAD              | 0.250         | 0.002      | 0.005  | 0.500            |
| NAB 5f5533 | K-Means          | 1.000         | 0.010      | 0.020  | 0.500            |
| NAB 5f5533 | Isolation Forest | 0.000         | 0.000      | 0.000  | 0.000            |

<img src="./media/3acf6aee354977ba6c752f53015922ba5c456dfd.png" style="width:5.13542in;height:2.17708in" alt="figc/F10.png" />

**Figure 5.** F1 per execution mode: flat lines show that parallelism leaves the detections unchanged.

## 4.2 Language effect and reference times

**Table 7.** Language gain G_lang = T_py / T1 (seconds, medians).

| **Kernel**       | **n** | **T_py (s)** | **T1 (s)** | **G_lang** |
|------------------|-------|--------------|------------|------------|
| z-score          | 2M    | 3.92         | 0.96       | 4.09       |
| MAD              | 1M    | 7.88         | 5.56       | 1.42       |
| K-Means          | 2M    | 5.42         | 0.95       | 5.71       |
| Isolation Forest | 2M    | 10.50        | 6.94       | 1.51       |

Going from Python to one C thread gives 4.1× for the z-score, 5.7× for K-Means, but only 1.4× for MAD (the median dominates the cost in both languages; not tested separately) and 1.5× for Isolation Forest (scored by the same library in both cases). The two gains answer different questions and are shown side by side, not multiplied (Figure 6).

<img src="./media/39814d89845e5f3c44f9e108cf25dd3a257e0b45.png" style="width:4.88542in;height:2.45833in" alt="figc/F08.png" />

**Figure 6.** Language gain G_lang and best OpenMP speedup S_p at the size shown under each kernel.

## 4.3 OpenMP scaling (H1)

**Table 8.** OpenMP speedup S (efficiency E) against C-1 at the largest size of each kernel. T1 in seconds.

| **Kernel**       | **n** | **T1 (s)** | **p = 2**   | **p = 4**  | **p = 8**  | **p = 12**  |
|------------------|-------|------------|-------------|------------|------------|-------------|
| z-score          | 5M    | 2.31       | 2.05 (102%) | 3.83 (96%) | 6.93 (87%) | 10.09 (84%) |
| MAD              | 2M    | 12.47      | 2.02 (101%) | 3.87 (97%) | 7.24 (90%) | 10.55 (88%) |
| K-Means          | 2M    | 0.95       | 1.85 (93%)  | 3.53 (88%) | 6.54 (82%) | 9.49 (79%)  |
| Isolation Forest | 2M    | 6.94       | 1.11 (55%)  | 1.21 (30%) | 1.17 (15%) | 1.14 (10%)  |

For the three kernels computed in C, efficiency stays at 82% or more up to 8 threads (z-score 87%, MAD 90%, K-Means 82%), above the 70% of H1, and the speedup keeps growing to 12 threads (10.1×, 10.6× and 9.5×), where efficiency is 79% to 88% (Figures 7 and 8). The Karp-Flatt value stays close to zero for the z-score and MAD (between -0.051 and 0.037 at the largest sizes), that is, almost no serial part and no visible growth of overhead (Figure 9). At small sizes the picture is different: the lowest OpenMP efficiency over all cells is 28% for the z-score. **H1 is supported** for z-score at 5M and for MAD at 2M; MAD was not measured at 5M. Two cautions apply: the machine has 8 physical cores but a hybrid design (Section 5.2), and Isolation Forest behaves very differently.

<img src="./media/bb547c3cc25ccdfb0251386b1199742c9da6df25.png" style="width:5.94792in;height:4.30208in" alt="figc/F01.png" />

**Figure 7.** Speedup versus threads against C-1, per kernel and size, with the ideal line and the 8-physical-core mark.

<img src="./media/e579c70421576bfb83656637fcacee41cbaed863.png" style="width:5.94792in;height:4.30208in" alt="figc/F02.png" />

**Figure 8.** Efficiency versus threads; the 70% line of H1 is the threshold of interest.

<img src="./media/1bdf9e8fa641f92b601b42243894f7623becc4d5.png" style="width:5.94792in;height:4.30208in" alt="figc/F05.png" />

**Figure 9.** Karp-Flatt serial fraction e versus threads: a flat curve means a fixed serial part, a rising one growing overhead.

**Isolation Forest.** The library-scored detector reaches at most 1.21× (30% efficiency at 4 threads, 10% at 12), with Karp-Flatt values of 0.77 to 0.86: roughly 80% of the work behaves as serial. The window features are computed by our parallel C code, but the forest is scored by scikit-learn in chunks; the scoring step does not scale with n_jobs on this machine, which is a statement about this pipeline and not about Isolation Forest as an algorithm.

**Table 9.** OpenMP speedup at 12 threads and MPI-4 speedup by series size.

| **Kernel**       | **Mode** | **100k** | **250k** | **500k** | **1M** | **2M** | **5M** |
|------------------|----------|----------|----------|----------|--------|--------|--------|
| z-score          | OMP-12   | 3.97     | 3.34     | 8.18     | 6.47   | 10.03  | 10.09  |
| z-score          | MPI-4    | 1.72     | 4.74     | 4.30     | 3.24   | 5.29   | 5.25   |
| MAD              | OMP-12   | 7.34     | 9.10     | 9.31     | 8.86   | 10.55  | –      |
| MAD              | MPI-4    | 3.77     | 4.03     | 4.81     | 3.89   | 4.89   | –      |
| K-Means          | OMP-12   | 4.37     | 4.52     | 9.36     | 9.09   | 9.49   | –      |
| K-Means          | MPI-4    | 1.92     | 3.01     | 5.24     | 5.00   | 4.92   | –      |
| Isolation Forest | OMP-12   | 1.25     | 1.08     | 1.12     | 1.09   | 1.14   | –      |

**Table 10.** Throughput (million samples per second) of the OpenMP 12-thread runs and of the one-thread C runs.

| **Kernel**       | **Mode** | **100k** | **250k** | **500k** | **1M** | **2M** | **5M** |
|------------------|----------|----------|----------|----------|--------|--------|--------|
| z-score          | C-1      | 2.19     | 1.20     | 1.79     | 2.99   | 2.09   | 2.16   |
| z-score          | OMP-12   | 8.69     | 4.01     | 14.63    | 19.32  | 20.97  | 21.80  |
| MAD              | C-1      | 0.11     | 0.15     | 0.16     | 0.18   | 0.16   | –      |
| MAD              | OMP-12   | 0.78     | 1.36     | 1.46     | 1.59   | 1.69   | –      |
| K-Means          | C-1      | 1.92     | 2.21     | 1.87     | 1.96   | 2.11   | –      |
| K-Means          | OMP-12   | 8.40     | 9.99     | 17.48    | 17.84  | 20.01  | –      |
| Isolation Forest | C-1      | 0.13     | 0.23     | 0.28     | 0.29   | 0.29   | –      |
| Isolation Forest | OMP-12   | 0.16     | 0.25     | 0.32     | 0.31   | 0.33   | –      |

**Table 11.** Karp-Flatt serial fraction of the OpenMP runs at the largest size of each kernel.

| **Kernel**       | **n** | **p = 2** | **p = 4** | **p = 8** | **p = 12** |
|------------------|-------|-----------|-----------|-----------|------------|
| z-score          | 5M    | -0.024    | 0.015     | 0.022     | 0.017      |
| MAD              | 2M    | -0.012    | 0.011     | 0.015     | 0.012      |
| K-Means          | 2M    | 0.080     | 0.045     | 0.032     | 0.024      |
| Isolation Forest | 2M    | 0.808     | 0.765     | 0.831     | 0.865      |

### Static versus dynamic scheduling

**Table 12.** MAD kernel, schedule(static) versus schedule(dynamic, 4096): wall time in seconds (one summary row per setting from the D-05 experiment).

| **p** | **static (s)** | **dynamic (s)** | **dynamic / static** | **spread % (st / dyn)** |
|-------|----------------|-----------------|----------------------|-------------------------|
| 2     | 15.41          | 15.45           | 1.003                | 0.4 / 10.3              |
| 4     | 7.73           | 7.74            | 1.002                | 0.6 / 1.2               |
| 8     | 4.62           | 4.63            | 1.002                | 3.2 / 12.2              |
| 12    | 3.47           | 3.49            | 1.007                | 13.5 / 1.5              |

The dynamic schedule is not faster: the ratio dynamic/static is between 1.002 and 1.007, within the run-to-run spread, so on these data the static blocks are balanced enough and we keep them (Figure 10). This file has one summary row per setting, so no IQR is available for it.

<img src="./media/7e1ff982ce68ce35be9acdd9d122381b683f0994.png" style="width:4.51042in;height:2.39583in" alt="figc/F09.png" />

**Figure 10.** schedule(static) versus schedule(dynamic, 4096) on MAD.

## 4.4 Series size, throughput and the crossover (H3)

Throughput rises with size and then flattens (Figure 11). At 12 threads the z-score reaches 21.8 million samples per second at 5M samples against 2.2 for one C thread, and K-Means 20.0 million at 2M. On a time-versus-size plot (Figure 12), no parallel mode is clearly slower than C-1 at any measured size: of 154 parallel cells, 7 are not clearly faster than C-1 (speedup at most 1, or overlapping IQRs), and none is clearly slower. They are listed in Table 13: mostly Isolation Forest, whose scoring does not scale, plus three 100k-sample cells where the run lasts a few tens of milliseconds and the IQRs are wide.

**Table 13.** Parallel cells that are not clearly faster than C-1.

| **Kernel**       | **n** | **Mode** | **S** | **Versus C-1**           |
|------------------|-------|----------|-------|--------------------------|
| Isolation Forest | 250k  | OMP-4    | 1.18  | no measurable difference |
| Isolation Forest | 250k  | OMP-12   | 1.08  | no measurable difference |
| Isolation Forest | 500k  | OMP-4    | 1.14  | no measurable difference |
| Isolation Forest | 2M    | OMP-2    | 1.11  | no measurable difference |
| K-Means          | 100k  | MPI-4    | 1.92  | no measurable difference |
| K-Means          | 100k  | HYB-2×4  | 1.21  | no measurable difference |
| z-score          | 100k  | HYB-2×2  | 1.17  | no measurable difference |

The smallest series we measured has 100k samples, and even there parallel runs are not slower. The crossover below which overhead dominates, if it exists for these kernels, lies under 100k samples, and **H3 is inconclusive**: we cannot report a crossover size. This is the main open point of the campaign; it needs sizes of 1k to 100k samples, where the whole run takes only microseconds to milliseconds and a different timer protocol.

<img src="./media/5a87359f1d6d08850770630f2ce9cab9d0d72e39.png" style="width:5.94792in;height:4.30208in" alt="figc/F03.png" />

**Figure 11.** Throughput versus series size for every mode (log x axis).

<img src="./media/24d8f135f261df28d625e24add1734cc884e84df.png" style="width:5.94792in;height:4.30208in" alt="figc/F04.png" />

**Figure 12.** Time versus size for C-1 and OpenMP (log axes).

## 4.5 MPI and hybrid versus OpenMP (H4)

**Table 14.** Median time (s) at equal worker counts: OpenMP, MPI (file input) and hybrid. Shorter is better.

| **Kernel** | **n** | **Workers** | **OpenMP** | **MPI** | **Hybrid** |
|------------|-------|-------------|------------|---------|------------|
| z-score    | 5M    | 2           | 1.129      | 0.818   | –          |
| z-score    | 5M    | 4           | 0.604      | 0.441   | 0.437      |
| z-score    | 5M    | 8           | 0.334      | –       | 0.285      |
| MAD        | 2M    | 2           | 6.163      | 5.240   | –          |
| MAD        | 2M    | 4           | 3.222      | 2.551   | 2.543      |
| MAD        | 2M    | 8           | 1.724      | –       | 1.531      |
| K-Means    | 2M    | 2           | 0.512      | 0.340   | –          |
| K-Means    | 2M    | 4           | 0.269      | 0.193   | 0.192      |
| K-Means    | 2M    | 8           | 0.145      | –       | 0.130      |

Against our hypothesis, MPI was faster than OpenMP with the same number of workers in 8 of 8 comparisons at 2M samples and above (non-overlapping IQRs), by a factor of 1.18 to 1.51, and the hybrid shapes were faster than OpenMP in 8 of 8. HYB-2×4 beat OMP-8 for all three kernels (1.12× to 1.17×). At 1M samples MPI is faster only for K-Means; for MAD and the z-score the differences are within the spread. Communication is small: the share of the run spent on input and gather is 3.5% at the median over MPI and hybrid cells and below 10% for every cell at 1M samples and above (Figure 14); scatter input costs about the same as file input. **H4 is rejected as stated** for these sizes (MPI is not beaten by OpenMP), while its hybrid half is supported in the sense that the 2×4 shape was the best configuration at 8 workers. The 141% efficiency of MPI-2 on the z-score (above 100%) is a warning, discussed in Section 5.2: it shows that the T1 reference leaves something on the table, not that two processes do more than twice the work of one.

<img src="./media/2c4d2fb7073ed5156516dda164e4413f9cf811c0.png" style="width:5.94792in;height:3.85417in" alt="figc/F07.png" />

**Figure 13.** OpenMP versus MPI versus hybrid at equal total workers. Hatched bars use scatter input.

<img src="./media/1b63f2933d3e50f3adba3d02fd05f02d171a3ccc.png" style="width:5.94792in;height:3.98958in" alt="figc/F06.png" />

**Figure 14.** Phase breakdown (input, compute, gather, other) for MPI and hybrid runs.

**Table 15.** Phases of the MPI and hybrid runs at the largest size of each kernel (seconds; medians).

| **Kernel** | **n** | **Mode**      | **total** | **input** | **compute** | **gather** | **comm.** |
|------------|-------|---------------|-----------|-----------|-------------|------------|-----------|
| z-score    | 5M    | MPI-2         | 0.818     | 0.0005    | 0.813       | 0.0051     | 0.6%      |
| z-score    | 5M    | MPI-4         | 0.441     | 0.0005    | 0.436       | 0.0164     | 3.7%      |
| z-score    | 5M    | HYB-2×2       | 0.437     | 0.0005    | 0.433       | 0.0063     | 1.4%      |
| z-score    | 5M    | HYB-2×4       | 0.285     | 0.0005    | 0.279       | 0.0117     | 4.1%      |
| MAD        | 2M    | MPI-2         | 5.240     | 0.0004    | 5.236       | 0.1184     | 2.3%      |
| MAD        | 2M    | MPI-4         | 2.551     | 0.0006    | 2.548       | 0.0709     | 2.8%      |
| MAD        | 2M    | MPI-4-scatter | 2.506     | 0.0035    | 2.502       | 0.0745     | 3.1%      |
| MAD        | 2M    | HYB-2×2       | 2.543     | 0.0004    | 2.541       | 0.0521     | 2.1%      |
| MAD        | 2M    | HYB-2×4       | 1.531     | 0.0005    | 1.528       | 0.0120     | 0.8%      |
| K-Means    | 2M    | MPI-2         | 0.340     | 0.0003    | 0.338       | 0.0023     | 0.7%      |
| K-Means    | 2M    | MPI-4         | 0.193     | 0.0005    | 0.192       | 0.0083     | 4.3%      |
| K-Means    | 2M    | MPI-4-scatter | 0.192     | 0.0037    | 0.188       | 0.0065     | 5.3%      |
| K-Means    | 2M    | HYB-2×2       | 0.192     | 0.0003    | 0.189       | 0.0069     | 3.6%      |
| K-Means    | 2M    | HYB-2×4       | 0.130     | 0.0003    | 0.128       | 0.0051     | 3.9%      |

## 4.6 Cost of the live dashboard

The dashboard overhead was measured by alternating headless runs and runs observed by an event-stream client (syn_5M, MAD, OMP-4, 10 runs each). The median was 7.982 s headless and 7.992 s with the dashboard, an overhead of 0.13% against a limit of 2% (IQR 2.6% and 1.8%). The event client ran as a thread in the same process, which is the pessimistic case. The limit is met, for this configuration only.

# 5 Discussion

## 5.1 Outcome of the four hypotheses

**Table 16.** Outcome of the hypotheses, with the evidence and the limit of each.

| **ID** | **Outcome**                         | **Evidence**                                                                         | **Limit**                                                                  |
|--------|-------------------------------------|--------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| H1     | supported                           | E ≥ 82% up to 8 threads for z-score, MAD, K-Means (Fig. 7, 8, 9)                     | one machine; z-score to 5M, MAD to 2M; hybrid CPU; T1 possibly pessimistic |
| H2     | supported                           | all parallel cells identical to C-1 (Fig. 5)                                         | design property, not a data finding; synthetic labels                      |
| H3     | inconclusive                        | no parallel mode clearly slower down to 100k (Fig. 11, 12)                           | crossover lies below the smallest size measured                            |
| H4     | rejected (MPI) / supported (hybrid) | MPI faster than OpenMP in 8/8 comparisons at ≥ 2M; HYB-2×4 beats OMP-8 (Fig. 14, 13) | single node; sizes ≥ 2M only for three kernels; cause not isolated         |

## 5.2 Threats to validity and how to read the speedups

**The reference time may be pessimistic.** Two observations point the same way. First, the z-score reaches 10.1× with 12 threads, more than a 4-performance-core, 4-efficiency-core processor should give over one performance-core thread. Second, MPI efficiency exceeds 100% (up to 155%): two processes cannot do more than twice the work of one, so the one-thread C-1 run is slower than it should be, for example because it ran on a slow core, or because mapping the input and allocating and touching the output costs more in one process than in several. We did not pin C-1 to a performance core in the campaign, and a separate, earlier OpenMP experiment of the same machine (same kernel and size, its own T1) measured 8.5× at 12 threads against 10.1× here, a gap of about 20%, which shows how much the reference time can move between sessions. The ordering of OMP, MPI and hybrid at equal workers is unaffected, because all use the same T1. **The physical-core line is ambiguous.** On this part “8 physical cores” means 4 performance cores with two hardware threads plus 4 slower efficiency cores, so efficiency is expected to bend after 4 threads and again after 8; the 70% criterion of H1 was nevertheless met up to 8. **Untested explanations.** Why MPI beats OpenMP here is not established; candidate causes (page-fault and allocation contention inside one process, cache effects of smaller per-process working sets, the scheduling of threads on hybrid cores) were not isolated by experiment. We therefore report the observation and not a mechanism.

**Other limits.** One machine and one operating system; a laptop on the “Balanced” power plan with background activity not controlled; five timed runs per cell. Scaling data are synthetic and F1 on them measures the generator. The z-score was measured to 5M samples and the other kernels to 2M, so claims about 10M and 20M series are not supported. Isolation Forest scoring belongs to scikit-learn and its quality result (F1 = 0) comes from an untuned threshold rule. No latency was measured, so we make no real-time claim, only throughput. The machine record of the campaign was captured on a working tree with uncommitted changes and without the DLL hash, which weakens exact reproducibility.

## 5.3 Overhead against gain, and when parallelism pays

For the three kernels computed in C, using all 12 threads or the best hybrid shape divides the time by roughly 8 to 11 at sizes of 2M samples and above, and the extra cost (dashboard 0.13%, communication 3.5% of the run at the median) is small. For Isolation Forest the parallel gain is at most 1.21×, smaller than the language gain 1.51× (which comes from the C feature step): there, effort should go to the scoring step, not to more threads. At the other extreme, the language effect dominates for K-Means and the z-score (G_lang 5.7× and 4.1×) and is nearly absent for MAD (1.4×), so claiming a speedup against Python for MAD alone would have understated the parallel effect and for K-Means would have overstated the total. In short: parallelism pays when the work per window is large enough and the scoring is our own code; it does not pay when most of the time is spent in a library call that does not scale.

# 6 Conclusion

On a 12-thread Windows laptop, OpenMP brought the rolling z-score, MAD and K-Means kernels to a speedup of 9.5× to 10.6× over one C thread, with at least 82% efficiency up to 8 threads, and outputs identical to the sequential ones. MPI on one node and the hybrid scheme were faster still at equal workers, contradicting our fourth hypothesis, and the live dashboard cost 0.13% of a run. We could not locate the series size below which parallelism does not pay, because it lies under 100k samples, and Isolation Forest, scored by a library, does not benefit from our thread parallelism. The conclusions hold for one machine, synthetic scaling data and statistical and tree-based detectors only. **Future work:** pin the reference run to a performance core and repeat the campaign to bound the effect of T1; measure sizes from 1k to 100k samples to find the crossover; isolate the cause of the MPI advantage (process-level versus thread-level memory behaviour); extend MAD to 5M and beyond; parallelise the Isolation Forest scoring in C; and, beyond this project, test streaming latency, GPUs and multi-node clusters.

# Appendix A. Deliverables: what was done and how

The project was split into eleven deliverables, each meant to have its own branch, tests, changelog line and merge to the main branch (D-10 and D-11 are still open at the date of this report). The table gives the teacher's expected item, and the sections below say what was done, how, and where the evidence is.

**Table 17.** Deliverables and the item each one answers.

| **ID** | **Title**                             | **Teacher's item**                    |
|--------|---------------------------------------|---------------------------------------|
| D-01   | Project sheet and repository scaffold | Project sheet                         |
| D-02   | State of the art and datasets         | State of the art and data description |
| D-03   | Python sequential baseline            | First working version                 |
| D-04   | C SDK, sequential (T1)                | Sequential results                    |
| D-05   | OpenMP parallel SDK                   | Parallel program                      |
| D-06   | MPI and hybrid driver                 | Parallel program (completes it)       |
| D-07   | Live dashboard                        | Extra, shown in the demonstration     |
| D-08   | Benchmark campaign                    | Results tables                        |
| D-09   | Analysis, graphs, interpretation      | Graphs and interpretation             |
| D-10   | Final report and demonstration        | Final report and demonstration        |
| D-11   | Rust command-line tool (tw)           | Extra, optional                       |

## D-01 — Project sheet and repository scaffold

**What:** a two-page project sheet (problem, objectives, hypotheses H1 to H4, data and method, success metrics), and a repository that builds a hello-world DLL, runs a hello-world MPI program and passes a first test. **How:** the folder layout (sdk, python, apps, experiments, tests, docs, report), a Makefile that builds build/threadwatch.dll with GCC and OpenMP, a Python package installed in editable mode, and a README with the Windows set-up in seven steps. **Evidence:** report/project-sheet.md and its PDF; make build/threadwatch.dll; python -m pytest.

## D-02 — State of the art and datasets

**What:** a literature synthesis of six sources and a data sheet. **How:** each source was retrieved and read for the claims made in the synthesis; sources not read are not cited. NAB and SMD were downloaded with their licences and converted to a common format (float32 values plus one label byte per sample); a labelled synthetic generator makes series of 1M to 20M samples with exact ground truth, deterministic for a given seed. **Evidence:** report/state-of-the-art.md, docs/data.md (sizes, rates, licences and plots).

## D-03 — Python sequential baseline

**What:** the four detectors in NumPy and scikit-learn, metrics, and the first F1 and time table. **How:** window features and detectors written with NumPy and scikit-learn; K-Means and Isolation Forest are fitted once on a sample of 100,000 windows (unsupervised) and scoring is vectorised; the threshold is the (1 − 0.001) quantile of the fit-sample scores; precision, recall, F1 and event recall are computed point-wise. **Evidence:** docs/first-results.md, tests of the detectors and metrics.

## D-04 — C SDK, sequential (T1)

**What:** the same kernels in C behind a flat ABI, a ctypes wrapper and the reference times T1 and G_lang. **How:** C11 kernels (window features, z-score, MAD, K-Means score) behind a flat ABI, error codes mapped to Python exceptions, arrays passed without copy; verification against NumPy with a tolerance of 10⁻⁵, where the observed difference on the 1M series was zero (identical float32 outputs); T1 measured on one thread. **Evidence:** docs/t1-results.md, equivalence tests.

## D-05 — OpenMP parallel SDK

**What:** OpenMP versions of every kernel, progress counters and a determinism proof. **How:** one writer per output slot and no reduction across threads, so output is independent of the thread count (tested for several counts); one padded progress counter per thread; thread count capped at the logical processors; a schedule option (static or dynamic, chunk 4096) for the MAD experiment; first scaling table on the 5M series. **Evidence:** docs/omp-notes.md, determinism tests.

## D-06 — MPI and hybrid driver

**What:** MPI and hybrid drivers whose gathered output equals the C-1 output. **How:** block partition of windows with a w − s overlap, file and scatter input modes, Gatherv to rank 0, timers between barriers (maximum over ranks), refusal of q × p above the logical processors unless explicitly allowed; equivalence tests run with several process counts. **Evidence:** docs/mpi-notes.md, tests/mpi.

## D-07 — Live dashboard

**What:** a browser dashboard that shows a run live. **How:** a FastAPI service with server-sent events, a monitor thread that reads the DLL's progress counters about ten times per second, and a vanilla JavaScript page with thread lanes, core load, throughput curves, a race view and final speedup and efficiency cards; the run directory is deleted at the end of each run. **Evidence:** docs/dashboard.md; overhead of 0.13% measured against a 2% limit; the dashboard was run and tested on the Windows machine.

## D-08 — Benchmark campaign

**What:** the benchmark matrix, protocol and raw results. **How:** a matrix file that defines every cell; a harness that runs one warm-up and five timed runs per cell, interleaved round by round, with a pause between blocks; it writes one row per run to results.csv with status, resumes after an interruption, keeps timeouts and errors as rows, and records the machine in machine.json; the threshold and models are computed once per series so every mode scores identically; each parallel row is compared with the C-1 output (identical flag) and carries F1. **Evidence:** experiments/out/results.csv, machine.json, docs/perf.md; 194 cells and 970 timed runs analysed.

## D-09 — Analysis, graphs, interpretation

**What:** indicators, ten figures, tables and a reading of H1 to H4. **How:** formulas for speedup, efficiency, Karp-Flatt, throughput and G_lang with unit tests (for T1 = 8, Tp = 2 and p = 4 the speedup is 4, the efficiency 1 and the Karp-Flatt value 0); one command regenerates every figure and table from results.csv; verdicts follow written rules (medians, IQR overlap, thresholds) and the text is generated, so no number is copied by hand. **Evidence:** experiments/analysis, tests/python/test_indicators.py, docs/results.md, experiments/out/figures and tables.

## D-10 — Final report and demonstration

**What:** this report, a demonstration script and a release. **How:** the report follows the structure of the course brief (abstract, introduction, related work, materials and methods, results, discussion, conclusion, appendix), with tables generated from the analysis outputs. The planned 10-minute demonstration covers the problem, the Python baseline, the SDK, the live race view on a 5M series, the results and the conclusion. **Status:** the report is delivered; the demonstration script (docs/demo.md), the final Makefile targets and the v1.0.0 release tag are not yet done.

## D-11 — Rust command-line tool (optional)

**What:** an optional terminal tool, tw, that runs doctor, build, test, run, race, bench, results and serve with a live terminal view. **How:** a Rust program that starts the existing build, test and run commands as processes and reads the progress counters read-only; it computes nothing itself and never animates while a benchmark cell is timed. **Status:** written as an extra; at the time of this report it has not been merged into the main branch and its Windows build and cancellation behaviour are not yet validated, so no result in this report depends on it.

# Appendix B. Experimental details

**Table 18.** Machine and software (from machine.json).

| **Item**                    | **Value**                                                                   |
|-----------------------------|-----------------------------------------------------------------------------|
| Processor                   | Intel Core i5-12450HX (Intel64 Family 6 Model 151 Stepping 2, GenuineIntel) |
| Logical / physical cores    | 12 / 8                                                                      |
| RAM                         | 11.7 GB                                                                     |
| Operating system            | Windows-11-10.0.26200-SP0                                                   |
| Python                      | 3.13.2                                                                      |
| NumPy / SciPy / pandas      | 2.5.4 / 1.18.1 / 3.1.1                                                      |
| scikit-learn                | 1.9.1                                                                       |
| MPI                         | Microsoft MPI 10.1.12498.52; mpi4py 4.1.2                                   |
| Power plan / battery        | Balanced / on mains                                                         |
| Machine record captured     | 2026-11-14T08:02:14+00:00                                                   |
| Source commit of the record | ddec98c (uncommitted changes present)                                       |

**Protocol.** Window w = 256, stride s = 1; one warm-up and five timed runs per cell; modes interleaved by round inside each (dataset, detector) block; 90 s pause between blocks; threshold = 0.999 quantile of fit-sample scores (100,000 windows, seed 0) shared by all modes; K-Means with k = 8; Isolation Forest with 100 trees and sub-samples of 256. Speedups are computed with T1 equal to the C-1 median of the same dataset, detector, window and stride.

**Table 19.** Median times (s) at the largest size of each kernel.

| **Kernel**       | **n** | **C-1** | **OMP-2** | **OMP-4** | **OMP-8** | **OMP-12** | **MPI-4** | **HYB-2×4** |
|------------------|-------|---------|-----------|-----------|-----------|------------|-----------|-------------|
| z-score          | 5M    | 2.314   | 1.129     | 0.604     | 0.334     | 0.229      | 0.441     | 0.285       |
| MAD              | 2M    | 12.473  | 6.163     | 3.222     | 1.724     | 1.182      | 2.551     | 1.531       |
| K-Means          | 2M    | 0.948   | 0.512     | 0.269     | 0.145     | 0.100      | 0.193     | 0.130       |
| Isolation Forest | 2M    | 6.937   | 6.272     | 5.716     | 5.912     | 6.078      | –         | –           |

**Table 20.** One-thread C time T1 (s) by series size.

| **Kernel**       | **100k** | **250k** | **500k** | **1M** | **2M** | **5M** |
|------------------|----------|----------|----------|--------|--------|--------|
| z-score          | 0.046    | 0.208    | 0.279    | 0.335  | 0.957  | 2.314  |
| MAD              | 0.939    | 1.679    | 3.194    | 5.559  | 12.473 | –      |
| K-Means          | 0.052    | 0.113    | 0.268    | 0.509  | 0.948  | –      |
| Isolation Forest | 0.763    | 1.070    | 1.758    | 3.493  | 6.937  | –      |

# Appendix C. Reproduction commands

From the repository root, in a PowerShell with the virtual environment active (set-up in the README):

python -m threadwatch.data all \# data (NAB, SMD, synthetic)

make build/threadwatch.dll \# in an MSYS2 UCRT64 shell

python -m pytest tests/python -q \# tests

mpiexec -n 2 python -m pytest tests/mpi -q \# MPI equivalence tests

python experiments/run_matrix.py --dry-run \# list the cells and the time estimate

python experiments/run_matrix.py \# the campaign (resumable)

python experiments/summarize.py \# D-08 tables

python experiments/run_analysis.py \# D-09 figures, tables, docs/results.md

python -m threadwatch.service \# live dashboard

# Appendix D. Limits of the evidence

- The reference time T1 was not pinned to a performance core; MPI efficiency above 100% shows it may be pessimistic (Section 5.2).

- H3 has no result: the sizes below 100k samples were not measured.

- The 10M and 20M series were generated but not benchmarked; MAD, K-Means and Isolation Forest stop at 2M.

- The schedule comparison has one summary row per setting and no IQR.

- The dashboard overhead was measured for one configuration.

- F1 values on synthetic series measure the generator; NAB series are too short for scaling.

- References \[2\], \[4\] and \[5\] were checked through secondary descriptions and the authors' public pages; the original papers should be re-read before submission to a journal.

# Appendix E. Declaration of AI assistance

This project was developed with the assistance of an AI model (Claude Sonnet 5.5 and 5.6, Anthropic). The AI wrote parts of the source code, reviewed, tested and corrected the code of each deliverable, retrieved and summarised the literature, and drafted this report. The author specified the work, ran every build, test and measurement on his own machine, reviewed and validated the results, and takes full responsibility for the content. All numbers in the results sections come from the measured data through generated tables. The author can explain and reproduce the work.

# References

\[1\] J. Blázquez-García, A. Conde, U. Mori, J. A. Lozano. A review on outlier/anomaly detection in time series data. ACM Computing Surveys 54(3), 2021. arXiv:2002.04236.

\[2\] F. T. Liu, K. M. Ting, Z.-H. Zhou. Isolation Forest. IEEE International Conference on Data Mining (ICDM), 2008, pp. 413–422.

\[3\] A. Lavin, S. Ahmad. Evaluating real-time anomaly detection algorithms: the Numenta Anomaly Benchmark. IEEE ICMLA, 2015. arXiv:1510.03336.

\[4\] Y. Su, Y. Zhao, C. Niu, R. Liu, W. Sun, D. Pei. Robust anomaly detection for multivariate time series through stochastic recurrent neural network. ACM SIGKDD, 2019.

\[5\] A. H. Karp, H. P. Flatt. Measuring parallel processor performance. Communications of the ACM 33(5), 1990, pp. 539–543.

\[6\] J. Zhang, D. Nikovski, T. Nakamura. GPU-APUMPEDI: a parallel algorithm for computing approximate pan matrix profiles of time series. International Conference on Time Series and Forecasting, 2023. MERL TR2023-091.
