# Energy Consumption Anomaly Detection

A time-series anomaly detection project focused on identifying unusual energy consumption patterns in university buildings using deep learning techniques.

This project was conducted as part of a Data Science case study at TU Dortmund University. It explores different deep learning architectures for detecting anomalies in energy consumption data, with a focus on understanding consumption patterns, preprocessing time-series data, and evaluating anomaly detection models.

The project investigates three approaches:

- **LSTM Autoencoder (LSTM-AE):** A recurrent neural network architecture that learns normal consumption patterns and identifies anomalies through reconstruction errors.
- **Temporal Convolutional Autoencoder (TCN-AE):** A convolution-based architecture for learning temporal patterns in energy consumption data.
- **Deep Generative Model with Hierarchical Latent Factors (DGHL):** A deep generative approach for modelling complex time-series behaviour and detecting anomalies.

## Models Implemented

### 1️⃣ LSTM Autoencoder (LSTM-AE)

- **Architecture:** Encoder-Decoder using LSTM layers
- **Anomaly Detection:** Based on reconstruction error
- **Reference:** Malhotra et al. (2016)

### 2️⃣ Temporal Convolutional Network Autoencoder (TCN-AE)

- **Architecture:** Dilated causal convolutions for wide receptive fields
- **Anomaly Detection:** Based on reconstruction error
- **Reference:** Thill et al. (2021)

### 3️⃣ Deep Generative Model with Hierarchical Latent Factors (DGHL)

- **Architecture:** Top-down ConvNet with hierarchical latent factors
- **Training:** MCMC sampling and alternating backpropagation
- **Anomaly Detection:** High reconstruction error indicates anomalies
- **Reference:** Challu et al. (2022)

## Technology Stack

- **Programming Language:** Python
- **Deep Learning:** PyTorch, TensorFlow, Keras
- **Data Processing:** Pandas, NumPy, SciPy
- **Visualisation:** Matplotlib, Plotly
- **Machine Learning:** Scikit-learn
- **Data Storage:** Parquet, PyArrow

## Dataset

**Data Source:** TU Dortmund University – 10 campus buildings

**Note:** The original energy consumption dataset was provided by TU Dortmund University for academic analysis. Due to confidentiality restrictions, it cannot be redistributed and is therefore not included in this repository. A synthetic dataset is provided for demonstration purposes.

## Visualizations

**Sample output plots** are saved in the `outputs/` folder.

## Challenges

### Data Quality

- Real-world sensor data had missing values and noise.

### Labeling Limitations

- True anomaly labels were not always available.
- Public holidays were used as proxy anomalies for validation.

## Learnings & Contributions

- Hands-on experience with deep learning models for time series data.
- Explored trade-offs between recurrent (LSTM) and convolutional (TCN) architectures.
- Implemented advanced generative modeling with DGHL, learning hierarchical representations.
- Team collaboration on large-scale ML pipelines and experimental evaluations.

## My Contributions

My primary contributions to this project included:

- **LSTM Autoencoder Implementation:** Implemented the LSTM Autoencoder model for time-series anomaly detection using reconstruction errors.
- **Exploratory Data Analysis:** Conducted exploratory analysis to investigate energy consumption patterns, identify trends, missing values and relationships between sensor measurements.
- **Model Evaluation:** Evaluated anomaly detection performance using reconstruction-based anomaly scores and classification metrics.

## Case Study Paper

This project was documented in the research paper *Time Series Processing, Anomaly Detection and Explanation*, developed as part of an academic case study at TU Dortmund University.

The paper explores three deep-learning approaches for time-series anomaly detection: LSTM Autoencoder, Temporal Convolutional Autoencoder and Deep Generative Models with Hierarchical Latent Factors.

**Co-author:** Rahul Poovassery

[Read the case study paper (PDF)](./docs/case-study-paper.pdf)

## Authors

**TU Dortmund University – Case Study Team**

- Rahul Poovassery
- Neena Sharon Betti Mol
- Mridul Varghese Koshy
- Akash Chandra Baidya
- Nidhi Patel
- Ashish Saini
- Kübra Turum
- Supritha Palguna
- Akanksha Tanwar

## License

This project is for **educational and academic purposes only**.

---
