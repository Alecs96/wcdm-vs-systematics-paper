"""
Check that TensorFlow sees exactly the GPU that SLURM assigned, and computes on it.
Run inside a job that requested one GPU:

    srun --gres=gpu:1 --time=00:05:00 python tools/check_gpu.py
"""

import os

import tensorflow as tf

print("SLURM assigned GPU:", os.environ.get("CUDA_VISIBLE_DEVICES", "(none)"))
gpus = tf.config.list_physical_devices("GPU")
print("GPUs visible to TensorFlow:", len(gpus))

x = tf.random.normal((4000, 4000))
print("matrix product computed on:", tf.matmul(x, x).device)
