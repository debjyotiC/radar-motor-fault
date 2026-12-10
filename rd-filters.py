import numpy as np
import cv2
from os import listdir
from config_parser import parseConfigFile
import matplotlib.pyplot as plt

# --- Load configuration & data ---
data = np.load("data/npz_files/radar-motor.npz", allow_pickle=True)
class_labels = listdir("data/radar-motor")

motor_data, motor_label = data['out_x'], data['out_y']

rangeArray = np.linspace(-1, 1, 128)
dopplerArray = np.linspace(0, 2, 128)

label_pos = 5
pos = 1

motor_data = motor_data[motor_label == label_pos][pos]
motor_label = motor_label[motor_label == label_pos][pos]


# --- Image Processing Pipeline ---
# 1. Upscale the RD image
upscale_img = cv2.resize(motor_data, (128, 128), interpolation=cv2.INTER_CUBIC)

# 2. Grayscale normalisation


# --- Side-by-Side Plotting ---
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
# fig.suptitle(f"Frame no. {pos} - Label: {class_labels[motor_label - 1]}", fontsize=14, fontweight='bold')

# 1. Original Raw Radar Matrix
axes[0].contourf(dopplerArray, rangeArray, upscale_img, levels=100, cmap='seismic')
axes[0].set_title("Original (Raw Matrix)")
axes[0].set_ylabel("Doppler velocity (m/s^2)")
axes[0].set_xlabel("Range (m)")

plt.tight_layout()
plt.savefig(f"images/{class_labels[motor_label - 1]}.jpg", dpi=600)
plt.show()
