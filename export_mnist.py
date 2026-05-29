import os
import numpy as np
from tensorflow.keras.datasets import mnist
OUT_DIR = "mnist_c"
os.makedirs(OUT_DIR, exist_ok=True)
(x_train , y_train) , (x_test , y_test) = mnist.load_data()
(x_train, y_train), (x_test, y_test) = mnist.load_data()

x_train = x_train.reshape(x_train.shape[0], 28 * 28).astype(np.float64) / 255.0
x_test = x_test.reshape(x_test.shape[0], 28 * 28).astype(np.float64) / 255.0

y_train_onehot = np.eye(10, dtype=np.float64)[y_train]
y_test_onehot = np.eye(10, dtype=np.float64)[y_test]

x_train.tofile(f"{OUT_DIR}/train_x.bin")
y_train_onehot.tofile(f"{OUT_DIR}/train_y.bin")
x_test.tofile(f"{OUT_DIR}/test_x.bin")
y_test_onehot.tofile(f"{OUT_DIR}/test_y.bin")

y_train.astype(np.uint8).tofile(f"{OUT_DIR}/train_labels_u8.bin")
y_test.astype(np.uint8).tofile(f"{OUT_DIR}/test_labels_u8.bin")
with open(f"{OUT_DIR}/mnist_meta.h", "w", encoding="utf-8") as f:
    f.write("""#ifndef MNIST_META_H
#define MNIST_META_H

#define MNIST_TRAIN_COUNT 60000
#define MNIST_TEST_COUNT 10000
#define MNIST_IMAGE_ROWS 28
#define MNIST_IMAGE_COLS 28
#define MNIST_INPUT_SIZE 784
#define MNIST_NUM_CLASSES 10

#endif
""")

print("MNIST exported.")
print("train_x:", x_train.shape)
print("train_y:", y_train_onehot.shape)
print("test_x :", x_test.shape)
print("test_y :", y_test_onehot.shape)