Dataset
Use a public fake news dataset: Kaggle Fake News Dataset
Two classes: FAKE and REAL
CSV structure: title, text, label


Python Code
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import BertTokenizer, TFBertForSequenceClassification

data = pd.read_csv("FakeNews.csv")  # path to CSV
data = data[['text', 'label']]
data = data.dropna()

data['label'] = data['label'].map({'REAL':0, 'FAKE':1})

X_train, X_test, y_train, y_test = train_test_split(
    data['text'], data['label'], test_size=0.2, random_state=42
)

MAX_NB_WORDS = 5000
MAX_SEQUENCE_LENGTH = 500
EMBEDDING_DIM = 100

tokenizer = Tokenizer(num_words=MAX_NB_WORDS)
tokenizer.fit_on_texts(X_train)
X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_SEQUENCE_LENGTH)
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_SEQUENCE_LENGTH)

lstm_model = Sequential()
lstm_model.add(Embedding(MAX_NB_WORDS, EMBEDDING_DIM, input_length=MAX_SEQUENCE_LENGTH))
lstm_model.add(SpatialDropout1D(0.2))
lstm_model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
lstm_model.add(Dense(1, activation='sigmoid'))

lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
lstm_model.summary()

history = lstm_model.fit(X_train_pad, y_train, epochs=3, batch_size=64, validation_split=0.1)

y_pred = (lstm_model.predict(X_test_pad) > 0.5).astype("int32")
print("LSTM Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = bert_tokenizer(list(X_train), truncation=True, padding=True, max_length=128)
test_encodings = bert_tokenizer(list(X_test), truncation=True, padding=True, max_length=128)

train_dataset = tf.data.Dataset.from_tensor_slices((
    dict(train_encodings),
    y_train.values
)).shuffle(1000).batch(16)

test_dataset = tf.data.Dataset.from_tensor_slices((
    dict(test_encodings),
    y_test.values
)).batch(16)

bert_model = TFBertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
bert_model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
                   loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                   metrics=['accuracy'])

bert_model.fit(train_dataset, epochs=1, validation_data=test_dataset)

bert_eval = bert_model.evaluate(test_dataset)
print("BERT Accuracy:", bert_eval[1])


Quick Prediction
Predict with LSTM
def predict_fake_news_lstm(text):
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)
    pred = lstm_model.predict(pad)
    return "FAKE" if pred[0][0] > 0.5 else "REAL"

print(predict_fake_news_lstm("Breaking news: scientists discover cure for XYZ."))

Predict with BERT
def predict_fake_news_bert(text):
    enc = bert_tokenizer(text, truncation=True, padding=True, max_length=128, return_tensors='tf')
    logits = bert_model(enc)[0]
    pred = tf.argmax(logits, axis=1).numpy()[0]
    return "FAKE" if pred==1 else "REAL"