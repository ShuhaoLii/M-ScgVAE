## **Between Roads and Lanes: Channel-Based Road Guidance for Lane-Level Traffic Prediction**

This repository provides the official PyTorch code for **McgVAE** and **ScgVAE**, two frameworks that leverage **road-level signals to guide lane-level prediction** via multi-task learning and cross-channel attention. Both models support **road-level prediction, data-quality supervision (missing/noise), and lane-level prediction**; ScgVAE further reduces parameters through a **shared spatio-temporal backbone**.

---

## ✨ Motivation

- **Lane-level matters, data is noisy/sparse.** Lane-level prediction enables tidal-lane management, lane-change guidance, and signal control, but real-world lane data often suffer from **missingness and noise**.
- **Road ↔ Lane temporal linkage.** Road segments and their constituent lanes exhibit **similar temporal variation patterns**; road signals can act as a **global prior** to regularize lane inference and aid imputation.
- **Different scenarios, different needs.** Networks with **irregular lane counts** or **resource limits** benefit from shared-channel designs, whereas **highly heterogeneous** networks sometimes prefer stronger separation between tasks.

---

## 🧩 Framework Overview

![McgVAE and ScgVAE Overview](fig/M-ScgVAE-TKDE.png "Overview of McgVAE and ScgVAE")

### McgVAE (Multi-channel)

- **Three coordinated channels.**  
  - **Road:** road-level forecasting and provision of global context.  
  - **Data-Quality:** noise/missing detection, attention-based imputation, and supervision.  
  - **Lane:** lane-level forecasting under road guidance.  
- **Road-assisted lane prediction** with explicit channel interactions.

### ScgVAE (Shared-channel)
- **Single shared backbone** for road and lane inputs to remove parameter redundancy.  
- **Unidirectional, gated cross-channel attention** (Road → Lane) with stop-gradient to stabilize training.  
- **Adaptive weighted loss** with learnable non-negative weights to balance tasks dynamically.

### When to use which?
- **ScgVAE**: irregular lane counts or limited compute; best error–size trade-off.  
- **McgVAE**: complex, highly heterogeneous settings where stronger channel separation improves robustness.

---

## 📦 Requirements

- Python ≥ 3.8  
- PyTorch ≥ 1.12 (CUDA recommended)  
- numpy, pandas, scipy  
- PyYAML / hydra-core (optional)  
- tqdm, tensorboard (optional)

Install:
```bash
pip install -r requirements.txt
```


## 🔧  Data Preparation

In the Datasets directory, we have stored processed data and raw, unprocessed data for three datasets. The folder naming convention is: 

dataset_name_type_node_count.

If you wish to process data from scratch or need to process your own data, you can run the following commands：

```python
cd Data_process
python generate_training_data.py
```

## 🚀 Train Commands

You can set various experiment hyperparameters in the args.py file.

After configuring, use the following command for training and prediction:

```
python main.py
```

