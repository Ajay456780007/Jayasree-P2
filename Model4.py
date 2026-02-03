import numpy as np
from keras import Sequential
from keras.layers import Bidirectional, LSTM, Dense
from Sub_Functions.Evaluate import main_est_parameters

def BiLSTM_Model(x_train, x_test, y_train, y_test, epochs):
    classes = len(np.unique(y_train))

    # Reshape CSV input: (N, 13) → (N, 13, 1)
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    model = Sequential()

    # BiLSTM Layer
    model.add(Bidirectional(LSTM(128, return_sequences=False), input_shape=(13, 1)))

    # Dense Layers
    model.add(Dense(128, activation="relu"))
    model.add(Dense(classes, activation="softmax"))

    # Compile
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    # Train
    model.fit(x_train, y_train, epochs=epochs,
              validation_data=(x_test, y_test),
              verbose=1)

    # Predict
    pred = model.predict(x_test)
    pred = np.argmax(pred, axis=1)

    # Evaluate
    metrics = main_est_parameters(y_test, pred)
    return metrics
