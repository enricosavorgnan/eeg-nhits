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

The overall goal of this project is to train patient-specific NHITS models, for performing both seizure detection and prediction tasks, based solely on a window of EEG signal.  
Seizure detection is performed as an anomaly detection task, while prediction is basically a problem of time-series forecasting.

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
In the context of prediction a set of criteria, known as the Epilepsy Prediction Evaluation Criteria [^9], has been introduced. It consists of a set of metrics to measure the performance of the models beyond simple AUROC and MSE. Among the metrics, we highlight: the **Maximum False Positive Rate** (FPR), computed as the highest allowable prediction error rate within a given time interval; the **Seizure Onset Period** (SOP), i.e., the timeframe during which a seizure is expected to occur following a prediction; and the **Seizure Prediction Horizon** (SPH), computed as the distance in time between the prediction and the SOP.   
The model's parameters should be tuned to ensure that the false prediction rate for each patient remains within the FPR.  
Among the most relevant results, [^10] stands out for its impressive performances on due of the most common public datasets, namely CHB-MIT and the Bonn dataset (more details in the next section).  
Their pipeline adopts a particular type of transform, called *synchro-extracting transform*, that paired with Single-Value Decomposition and STFT allows for a cleaner and more sensible learning.

## 3. Data
### 3.1 Dataset
### 3.2 Preprocessing Pipeline

## 4. Model
### 4.1 Implementation
### 4.2 Code Reproducibility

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
