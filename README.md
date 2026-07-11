# SimpleRNN IMDB Review Sentiment Analysis
 
A sentiment analysis web app that classifies IMDB movie reviews as **Positive** or **Negative** using a Simple Recurrent Neural Network (RNN) built with TensorFlow/Keras, deployed with Streamlit.
 
## Overview
 
This project trains a `SimpleRNN` on the Keras built-in IMDB movie review dataset (50,000 labeled reviews) and serves predictions through an interactive Streamlit interface. Users can type or paste any movie review and get back a sentiment label along with a raw prediction score.
 
## Model Architecture
 
| Layer | Details |
|---|---|
| Embedding | `input_dim=10000` (vocab size), `output_dim=128`, `input_length=500` |
| SimpleRNN | 128 units, ReLU activation |
| Dense | 1 unit, sigmoid activation (binary output) |
 
- **Loss:** binary cross-entropy
- **Optimizer:** Adam
- **Training:** up to 10 epochs, batch size 32, 20% validation split, with `EarlyStopping` (patience=5, restores best weights) on `val_loss`
- **Sequence length:** reviews are padded/truncated to 500 tokens
- **Vocabulary:** limited to the top 10,000 most frequent words
### Training results
 
Validation accuracy improved steadily across epochs, reaching roughly **72-80%** before early stopping intervened. See `simplernn.ipynb` for the full training log.
 
## Project Structure
 
```
.
├── main.py                 # Streamlit app (loads model, runs inference, renders UI)
├── simplernn.ipynb         # Data loading, preprocessing, model training, model saving
├── prediction.ipynb        # Standalone notebook for loading the model and testing predictions
├── simple_rnn_imdb.h5      # Trained Keras model weights
├── requirements.txt        # Python dependencies
├── runtime.txt             # Python version for deployment (Streamlit Cloud)
└── LICENSE                 # GPL-3.0
```
 
## How It Works
 
1. **Preprocessing:** input text is lowercased and split into words. Each word is mapped to its index in the IMDB word index (offset by 3, per Keras convention), and unknown words are mapped to the out-of-vocabulary token.
2. **Padding:** the encoded sequence is padded/truncated to a fixed length of 500 tokens.
3. **Inference:** the padded sequence is passed through the trained model, which outputs a probability between 0 and 1.
4. **Classification:** a score above 0.5 is labeled **Positive**, otherwise **Negative**.
## Setup
 
```bash
git clone https://github.com/Ekansh-Engg/SimpleRNN-imdb-review.git
cd SimpleRNN-imdb-review
pip install -r requirements.txt
```
 
Requires **Python 3.11** (see `runtime.txt`).
 
## Usage
 
Run the Streamlit app locally:
 
```bash
streamlit run main.py
```
 
Then open the local URL Streamlit prints in your browser, enter a movie review, and click **Classify**.
 
## Retraining the Model
 
Open `simplernn.ipynb` in Jupyter and run all cells. This will:
1. Load the IMDB dataset via `tensorflow.keras.datasets.imdb`
2. Pad sequences to length 500
3. Build and train the SimpleRNN model
4. Save the trained model as `simple_rnn_imdb.h5`
## Tech Stack
 
- TensorFlow / Keras (`SimpleRNN`, `Embedding`, `Dense`)
- Streamlit (web UI)
- NumPy
## License
 
This project is licensed under the GNU General Public License v3.0 - see [LICENSE](LICENSE) for details.
 
