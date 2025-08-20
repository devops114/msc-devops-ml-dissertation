
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Read the log file
with open('devops_synthetic.log', 'r') as file:
    logs = file.readlines()

# Simple example: Use the entire log line as input
texts = [log.strip() for log in logs]

# Tokenize the text
tokenizer = Tokenizer(num_words=5000)  # Consider top 5000 words
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)

# Pad sequences to a fixed length
data = pad_sequences(sequences, maxlen=100)

print("Preprocessing complete. Data shape:", data.shape)


import numpy as np

# ... (your existing preprocessing code) ...

# --- NEW CODE: Create Labels and Save Data ---
# Example: Create labels (1 if log contains "ERROR", else 0)
labels = np.array([1 if "ERROR" in log else 0 for log in texts])

# Save the preprocessed data and labels to files
np.save('preprocessed_data.npy', data)
np.save('labels.npy', labels)

print("Data and labels saved to 'preprocessed_data.npy' and 'labels.npy'")
