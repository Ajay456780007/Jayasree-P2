import numpy as np
from keras import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from Sub_Functions.Evaluate import main_est_parameters


def CNN1D(x_train, x_test, y_train, y_test, epochs):
    # Reshape CSV data for Conv1D: (samples, features, channels)
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    classes = len(np.unique(y_train))

    model = Sequential()
    model.add(Conv1D(32, kernel_size=3, padding="same", activation="relu",
                     input_shape=(x_train.shape[1], 1)))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(64, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Conv1D(128, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPooling1D(pool_size=2))

    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dense(classes, activation="softmax"))

    model.compile( optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])

    model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test))

    pred = model.predict(x_test)
    pred = np.argmax(pred, axis=1)

    metrics = main_est_parameters(y_test, pred)
    return metrics
