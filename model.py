import os
os.environ["EVENTLET_NO_GREENDNS"] = "yes"

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint
from keras.layers import Layer, Conv2D, Dropout, Dense, Flatten
from utils import INPUT_SHAPE, batch_generator
import keras.backend as K

# ====================
# Layer Normalize thay Lambda
# ====================
class Normalize(Layer):
    def __init__(self, **kwargs):
        super(Normalize, self).__init__(**kwargs)

    def call(self, inputs):
        return inputs / 127.5 - 1.0


# ====================
# MAIN: chỉ chạy khi gọi trực tiếp `python model.py`
# ====================
if __name__ == "__main__":
    # ====================
    # Load dữ liệu
    # ====================
    data_dir = r"D:\data"
    data_df = pd.read_csv(os.path.join(data_dir, 'driving_log.csv'),
        names=['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed'])

    X = data_df[['center', 'left', 'right']].values
    y = data_df['steering'].values

    plt.hist(y)
    plt.title("Before balancing")
    plt.savefig("before_balancing.png")

    pos_zero = np.array(np.where(y==0)).reshape(-1,1)
    pos_non_zero = np.array(np.where(y!=0)).reshape(-1,1)
    np.random.shuffle(pos_zero)
    pos_zero = pos_zero[:1000]
    pos_combined = np.vstack((pos_zero, pos_non_zero))
    pos_combined = list(pos_combined)

    y = y[pos_combined].reshape(len(pos_combined))
    X = X[pos_combined, :].reshape((len(pos_combined),3))

    plt.hist(y)
    plt.title("After balancing")
    plt.savefig("after_balancing.png")   
    plt.close()

    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=0)

    # ====================
    # Model path cố định
    # ====================
    MODEL_PATH = r"models/model.h5"
    os.makedirs("models", exist_ok=True)

    # ====================
    # Load model nếu tồn tại, nếu không tạo mới
    # ====================
    if os.path.exists(MODEL_PATH):
        print(f"Loading model from {MODEL_PATH}")
        model = load_model(MODEL_PATH, custom_objects={'Normalize': Normalize})
    else:
        print("Creating new model...")
        model = Sequential()
        model.add(Normalize(input_shape=INPUT_SHAPE))
        model.add(Conv2D(24, (5,5), activation='elu', strides=(2,2)))
        model.add(Conv2D(36, (5,5), activation='elu', strides=(2,2)))
        model.add(Conv2D(48, (5,5), activation='elu', strides=(2,2)))
        model.add(Conv2D(64, (3,3), activation='elu'))
        model.add(Conv2D(64, (3,3), activation='elu'))
        model.add(Dropout(0.5))
        model.add(Flatten())
        model.add(Dense(100, activation='elu'))
        model.add(Dropout(0.5))
        model.add(Dense(50, activation='elu'))
        model.add(Dense(10, activation='elu'))
        model.add(Dense(1))

    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=1e-4))
    model.summary()

    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_loss', verbose=1, save_best_only=True)

    nb_epoch = 10
    batch_size = 32

    H = model.fit(
        batch_generator(data_dir, X_train, y_train, batch_size, True),
        steps_per_epoch=len(X_train)//batch_size,
        epochs=nb_epoch,
        validation_data=batch_generator(data_dir, X_valid, y_valid, batch_size, False),
        validation_steps=len(X_valid)//batch_size,
        callbacks=[checkpoint],
        verbose=1
    )
