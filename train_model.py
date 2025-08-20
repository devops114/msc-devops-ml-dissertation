

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding

# 1. Load the preprocessed data and labels
print("Loading preprocessed data...")
data = np.load('preprocessed_data.npy')
labels = np.load('labels.npy')

print(f"Data shape: {data.shape}")
print(f"Labels shape: {labels.shape}")

# 2. Define the model (your existing code)
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=64, input_length=100))
model.add(LSTM(64))
model.add(Dense(1, activation='sigmoid')) # Binary classification: error or not

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. TRAIN THE MODEL (This was missing!)
print("Starting training...")
history = model.fit(data, labels, epochs=10, validation_split=0.2, batch_size=32) # Train for 10 epochs, using 20% of data for validation

# 4. SAVE THE TRAINED MODEL
model.save('lstm_model.h5')
print("Training complete! Model saved as 'lstm_model.h5'")

# (Optional) Print final accuracy
val_accuracy = history.history['val_accuracy'][-1]
print(f"Final validation accuracy: {val_accuracy:.4f}")
