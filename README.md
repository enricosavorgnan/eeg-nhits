# Automatic epileptic seizure detection and prediction using NHITS
Savorgnan Enrico, 2027  
Computational Neuroscience @ University of Trieste


## 1. Introduction
Epilepsy is a brain disorder characterized by epileptic seizures, associated to neuro-biological, cognitive and social consequences.  
Epilepsy is one of the most common neurological disease, affecting more than 50 million people worldwide [^1]; the disease is due to abnormal neural activities in the brain, and causes loss of consciousness, uncontrolled movements and distorted perception.  
Safety for patients suffering from epilepsy is key; however, constant observation lacks for at least 20% of the patients in the hospital [^2], and the proportion increases dramatically for patients that are not in hospital clinics.  
According to [^3], 55% of reported seizures were unrecognized by patients.   
Thus, the development of tools that can automatically recognize the symptoms of a seizure is of extreme relevance, both in terms of improving the patients life quality and the clinical procedures.

In this project, I would like to adapt an approach called Neural Hierarchical Interpolation Time Series (NHITS) [^4], that shown impressive performances on a variety of time series tasks.  
NHITS not only is able to deal with non-linear and non-stationary time series, common characteristics of both neural activity and EEG signal, but it is natively able to perform both signal reconstruction and signal forecasting, ensuring interpretability and generalization.
Despite these premises, NHITS has never been applied to epileptic seizure detection and prediction.

The overall goal of this project is to train patient-specific NHITS models, for performing both seizure detection and prediction tasks, based solely on a window of EEG signal, in input, and a short-horizon forecasting, in output.

Sec. [2](#2-related-work) presents a brief review of the literature. The dataset used and the preprocessing pipeline are discussed in Sec. [3](#3-dataset). The model implementation is presented in Sec. [4](#4-model), among with some instructions on how to run the code for reproducing the results. Results and discussion are included in Sec. [5](#5-results-and-discussion). Sec. [6](#6-conclusion) summarizes the work done and concludes the project.

## 2. Related Work
Epileptic seizures analysis is almost entirely based on EEG signals. 
From them, researchers can both perform signal *classification*, i.e., label a specific chunk of EEG recording as a seizure or not, and *prediction*, i.e., figure out whether a seizure event is imminent or not.
Clinically, these operations translate into distinguish between **pre-ictal** (immediately before the seizure), **ictal** (i.e., the seizure attack), **post-ictal** (immediately after the seizure) and **inter-ictal** (the "normality") periods.  

Literature focused extensively on the topic, presenting a many different models from both classical machine learning and deep architectures, combined with various feature-extraction techniques involving time-, frequency and time-frequency domains [^5][^6].  
Common deep learning approaches for seizure detection include SVMs, trees  1D and 2D Convolutional Neural Networks (CNNs), Variational Autoencoders (VAEs) and their hierarchical versions, GANs and attention-based models.
Regarding seizure forecasting, the literature mostly adopts RNNs, LSTMs Gated Recurrent Units (GRUs) and Temporal Convolutional Networks (TCNs); this task is considered harder because of the intrinsic variability in the EEG signal, and results are generally not impressive [^6].  

In literature, the most common preprocessing steps and feature extraction techniques include [^5][^6]: Notch and band-pass filters that keep frequencies in the range 0.5 - 60 (usually), discrete and continuous Wavelet transforms, short-time Fourier Transforms (STFT), entropy-based techniques like Sample Entropy, and nonlinear dynamics like Lyapunov coefficients, fractal dimension and more.

Seizure detection has been treated as an anomaly detection task from a variety of works. 
The idea behind this choice is due to the extreme class imbalances in the data collected; generally, a seizure event occurs every 2.5 - 4 hours of recording, and thus it can be considered a "rare event" under the statistical point of view (not from a clinical perspective though).  
In this case, the usual approach consists into training the model over inter-ictal signal windows, and then validate it over both inter-ictal and ictal periods, stressing its behavior in out-of-distribution settings. Again, because of the variability in the data, usually the models are patient-specific, trained and tested solely on data coming from a single patient.  
[^7] performed anomaly detection using GANs: a "generator" architecture $\mathcal G$ is used to build a signal (actually, a PSD image), and a "discriminator" $\mathcal D$ is trained to recognize whether the provided PSD is real or generated by the first model. 
During inference, the anomaly score is a weighted sum of the reconstruction error, the discriminative error, and a similarity term computed as the correlation between feature maps in the network (basically, a Gram matrix):

$$
\begin{align}
\mathcal S &= (1-\lambda ) \mathcal L_\text{res}(z) + \lambda \mathcal L_\text{discr}(z) + \mathcal L_\text{Gram(z)} \\ 
L_\text{res}(z) &= \sum_i^{N^2} |x_i-\mathcal G(z)_i| \\ 
\mathcal L_\text{discr}(z) &= \sum_i^{N^2} |\mathcal D(x)_i - \mathcal D(G(z))_i| \\ 
L_\text{Gram(z)} &= \Big(\text{Gram}\big(\mathcal G(z)\big) - \text{Gram}\big(x\big) \Big)^2
\end{align}
$$

This approach is powerful but computational expensive, and has limited time resolution (32s) due to the EEG's processing pipeline.
The same authors also applied VAEs to the same task [^8] using the same setup. 
Their model is not patient-specific; however, the probabilistic nature of VAEs allows the computation of several samples from the latent space whose median value, $z^\text{cal}$, can be used as a reference value against which to compute similarities. 
The anomaly score thus reads as:

$$
\begin{align}
\mathcal S &= \log \big(p_\theta(x, z) \big) + \mathcal C(z) \\ 
\mathcal C(z) &= \sqrt {\sum_i^{N^2}\frac{ (z_i-z^\text{cal}_i)^2 }{\sigma_i^2}},
\end{align}
$$

where $\sigma_i$ is the standard deviation in the $i$-th dimension.
Moreover, the VAE can be used as a recurrent unit and included into a RNN, a LSTM or a GRU.
Both [^7] and [^8] use behind-the-ear EEG signal dataset, and reach AUROC of around 0.8 in their private dataset.

Seizure prediction is mostly performed via CNN, that can take advantage of their flexibility and can extract different information at each convolutional layer.
In the context of prediction a set of criteria, known as the Epilepsy Prediction Evaluation Criteria [^9], has been introduced. It consists of a set of metrics to measure the performance of the models beyond simple AUROC and MSE. Among the metrics, I highlight: the **Maximum False Positive Rate** (FPR), computed as the highest allowable prediction error rate within a given time interval; the **Seizure Occurrence Period** (SOP), i.e., the timeframe during which a seizure is expected to occur following a prediction; and the **Seizure Prediction Horizon** (SPH), computed as the distance in time between the prediction and the SOP.   
The model's parameters should be tuned to ensure that the false prediction rate for each patient remains within the FPR.  
Among the most relevant results, [^10] stands out for its impressive performances on due of the most common public datasets, namely CHB-MIT and the Bonn dataset (more details in the next section).  
Their pipeline adopts a particular type of transform, called *synchro-extracting transform*, that paired with Single-Value Decomposition and STFT allows for a cleaner and more sensible learning.

## 3. Data
This section discusses the dataset chosen for this project, as well as the preprocessing pipeline operated on data.  
The information on datasets and common pipelines for seizure analysis is taken from [^5] and [^6].

### 3.1 Dataset
There exists a variety of public EEG datasets employed for seizure recognition.  
Among them, I highlight: the **CHB-MIT Scalp EEG** database [^11], including 23 pediatric subjects with a total amount of 844 hours of scalp EEG recordings; the **University of Bonn** database [^12], consisting of 500 single-channel EEG sequences with removed artifacts; the **Bern-Barcelona** dataset [^13], including both focal and non-focal EEG recordings for a total amount of 40 hours.

Because of the large amount of data contained, as well as because of the large number of seizure events included in the recordings (182 overall), the CHB-MIT dataset is utilized here.    
The recordings included are sampled at 256 Hz with 16-bit resolution, with electrodes placed according to the International 10-20 system, with up to 23-channel montages.
Among the 23 channels, 18 are the standard 10-20 *Double Banana* protocol, 3 are extra channels present only in some of the patients, and 2 of them are exact or sign-inverted duplicates of other channels.  
The subjects, 22 in total, are aged between 1 and 22 years; 5 of them are male (3-22 y/o) and 17 are female (1-19 y/o).
All the data has been collected at the Children's Hospital of Boston.

### 3.2 Preprocessing Pipeline
Following some best-practices, I trained several NHITS model instances, each on signals coming from a single patient, different among the instances. 
This choice has been applied because of the intrinsic variability in the patients' recordings, also considering their young age.  
Not only, seizures tend to appear in different way among patients, as noticed in [^6]; thus working with all the patients together would lead the model to learn just some *mean* behavior, useless in this case since seizures warning signs lie in details.
I considered  a small cohort of 3 patients having each one exactly 7 seizures and indexed as `chb01`, `chb03` and `chb10`, with total 120 hours of recordings. I only take into account signal of the classic 18 EEG channels.

Thermal, power-line noise and the interference with ECG and EMG signal are well-known problems in EEG signal recordings. In the case of CHB-MIT, the main noise is the power-line noise at 60Hz (and its 120Hz and 180Hz harmonics).
In order to remove this noise, I have applied a band-pass 0.5-45 Hz, called 4-th order Butterworth, common choice in literature, which removes low-frequency sweat drift and most of the high-frequency EMG muscle  and power-line noises. Since we do not want to leak future information, we use causal filtering through `scipy.signal.sosfilt` package.  
Because of computational resources constraints, I have  downsampled the EEG signal from 256 to 128 Hz, without losses in the common $\delta, \theta, \alpha$, and $\beta$ seizure bands.
I have also clipped signal at very extreme saturation $\pm 500 \mu\text{V}$, and during the inter-ictal training I reject windows having peaks amplitude exceeding $10\times$ the patient's mean IQR, so to avoid NHITS learning movements artifacts as "normal".

Each CHB-MIT 1-hour recording comes with a summary file stating the starting and the ending time of the ictal period, that we indicate as $[t_\text{on}, t_\text{off}]$.   
Following common practices in literature ([^5], [^6]) I considered as a *pre-ictal* the period in $[t_\text{on}- 15 \text{ min}, t_\text{on}]$, as *post-ictal* the period in $[t_\text{off}, t_\text{off}+ 15 \text{ min}]$, and as *inter-ictal* period the range outside $[t_\text{on}- 60 \text{ min}, t_\text{off} + 60 \text{ min}]$, far away from seizures. 
This larger range for the labelling inter-ictal signal allows to catch clustered seizures: if a second seizure occurs within $30 \text { min}$ of the previous one, it is treated as a cluster, and the model is only evaluated on the leading one.   
The inter-ictal signal is used to train NHITS for both reconstruction and forecasting tasks; a mixture of (unseen) inter-ictal and ictal signals is used to evaluate the model's performances in seizure detection, and a mixture of consecutive inter-ictal and pre-ictal signals is used to evaluate the performances in seizure prediction.  

Finally, following [^14], I set as lookback period $L=256$ steps (2.0 s), forecast horizon $H=64$ (0.5 s), and stride between windows $S = 128$ (1.0 s).

## 4. Model
### 4.1 Implementation
### 4.2 Code Reproducibility
All the code is publicly available at this GitHub [repository link](https://github.com/enricosavorgnan/epileptic-seizure-detector) under a 

## 5. Results
### 5.1 Results
### 5.2 Discussion

## 6. Conclusion

## References

[^1]: You 20, 1  

[^2]: You 22, 4

[^3]: You 22, 11

[^4]: NHITS main paper

[^5]: Zhang 24 review

[^6]: Tadesse 26 review

[^7]: You 20

[^8]: You 22

[^9]: zhang 24, maiwald et al 2004

[^10]: Zhang 24, Ra and Li 2023

[^11]: Tadesse 26, 15 CHB-MIT, you can cite also at [this link](https://physionet.org/content/chbmit/1.0.0/)

[^12]: Tadesse 26, Bonn Database

[^13]: Tadesse 26, Bern-Barcelona database

[^14]: Khan 23 
