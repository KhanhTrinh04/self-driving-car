# 🚗 Self-Driving Car 

This project implements a **self-driving car simulation** using **deep learning (CNN)** inspired by the NVIDIA architecture for end-to-end learning.  
It uses the [Udacity Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim) to train and evaluate the model.

---

## 📌 Features
- Data preprocessing and augmentation (`utils.py`):
  - Crop unnecessary parts (sky, car hood)
  - Resize & convert to YUV color space
  - Random flip, translation, shadow, brightness for data augmentation
- Training (`model.py`):
  - CNN based on NVIDIA architecture
  - Custom `Normalize` layer for input normalization
  - Balancing steering angle data (see histograms below)
  - Saves best model to `models/model.h5`
- Driving (`drive.py`):
  - Flask + SocketIO server to communicate with the simulator
  - Real-time prediction of steering angle and throttle
- Visualizations:
  - Before vs After balancing dataset  
    ![Before Balancing](before_balancing.png)  
    ![After Balancing](after_balancing.png)  

---

## 📂 Project Structure
│── drive.py # Run trained model with simulator

│── model.py # Train CNN model

│── utils.py # Data preprocessing & augmentation

│── requirements.txt # Dependencies

│── before_balancing.png

│── after_balancing.png

└── models/


└── model.h5 # Saved model after training


---

## ⚙️ Installation
1. Clone the repo:
   ```bash
   git clone https://github.com/KhanhTrinh04/self-driving-car.git
   cd self-driving-car

2. Install dependencies:
   ```bash
    pip install -r requirements.txt

## 🏋️ Training
Collect driving data with the Udacity simulator in Training Mode.
Place driving_log.csv and IMG/ folder in your data directory (default: D:\data in model.py — update path if needed).

1. Run training:
    ```bash
    python model.py
    
The trained model will be saved at:
```bash
    models/model.h5
``` 
2. 🎮 Driving in Simulator

Launch Udacity Self-Driving Car Simulator in Autonomous Mode.

Run the driving server:
```bash
python drive.py
```
The car should start driving 