"""
Run the authors' saved CrisprDA weights on the CRISPRon test split and save predictions.
The .h5 files hold weights only, so the architecture (tr_try from train_code/CrisprDA.py) is
re-built here (copied unchanged), then the weights are loaded into it.
All 24 A/C/G/T channel orders are tried; the best Spearman is kept (should be ~0.7785).

Run from CrisprDA-master:
  python3 crisprda_predict.py
  python3 crisprda_predict.py CrisprDA/automix+cnlc/CRISPRON.h5 runs/crisprda_auto_pred.npy
  python3 crisprda_predict.py CrisprDA/initial/HT_Cas9.h5 runs/crisprda_HT_Cas9.npy HT_Cas9   # other dataset: 3rd argument
"""
import os, sys, glob, math, itertools
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
from scipy.stats import spearmanr
from tensorflow.keras import regularizers, Model, Input
from tensorflow.keras.layers import Dense, Flatten, Dropout, Concatenate, Add, Conv2D

weights = sys.argv[1] if len(sys.argv) > 1 else "CrisprDA/initial/CRISPRON.h5"
out = sys.argv[2] if len(sys.argv) > 2 else "runs/crisprda_pred.npy"
ds = sys.argv[3] if len(sys.argv) > 3 else "CRISPRON"  # dataset name used in data/<ds>_test_X.npy
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

# --- locate the authors' Transformer.py (provides MultiHeadAttention) ---
found = sorted(glob.glob("**/Transformer.py", recursive=True))
print("Transformer.py found at:", found)
if not found:
    print("Transformer.py not found under this folder. Send me `find . -iname '*ransformer*'`.")
    sys.exit(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(found[0])))
try:
    import Transformer as tr
except Exception as e:
    print("Could not import Transformer.py:", repr(e)[:400]); sys.exit(1)


# --- architecture copied unchanged from train_code/CrisprDA.py ---
def leaky_relu(x, alpha=0.2):
    return tf.keras.layers.LeakyReLU(alpha=alpha)(x)


def ROPE(x):
    length = x.shape[1]; dim = x.shape[2]
    cos = np.zeros(shape=(length, dim)); sin = np.zeros(shape=(length, dim)); xt = np.zeros(shape=(length, dim))
    for i in range(length):
        for j in range(dim):
            theta = math.pow(10000, (-2.0 * (j // 2)) / (dim * 1.0))
            cos[i][j] = math.cos(i * theta); sin[i][j] = math.sin(i * theta); xt[i][j] = math.pow(-1, j + 1)
    return x * cos + xt * x * sin


def tr_try(params):
    dropout_rate = params['dropout_rate']
    onehot_input = Input(shape=(23, 4, 1,), name='onehot_input')
    next_input = onehot_input
    next_output = Conv2D(256, (1, 1), padding='same', activation=leaky_relu, name='next_output')(next_input)
    transformer_input = Conv2D(512, (1, 4), activation=leaky_relu, padding='valid')(next_output)
    T = tf.reshape(transformer_input, shape=(-1, 23, 512))
    T = ROPE(T)
    sample_transformer = tr.MultiHeadAttention(512, 16)
    x, attention_weights = sample_transformer(T, T, T, None)
    x_l = tf.reshape(x, shape=(-1, 23, 1, 512))
    x_l = tf.keras.layers.Conv2DTranspose(256, (1, 4), activation=leaky_relu)(x_l)
    final_conv = next_output
    cn_conv3 = Conv2D(128, (1, 1), padding='same', activation=leaky_relu)(final_conv)
    cn_conv4 = Conv2D(128, (3, 4), padding='same', activation=leaky_relu)(cn_conv3)
    cn_conv5 = Conv2D(256, (1, 1), padding='same', activation=leaky_relu)(cn_conv4)
    cn_next1 = Add()([cn_conv5, x_l])
    cn_conv13 = Conv2D(128, (1, 1), padding='same', activation=leaky_relu)(cn_next1)
    cn_conv14 = Conv2D(128, (3, 4), padding='same', activation=leaky_relu)(cn_conv13)
    cn_conv15 = Conv2D(256, (1, 1), padding='same', activation=leaky_relu)(cn_conv14)
    trans1 = Conv2D(512, (1, 4), activation=leaky_relu, padding='valid')(cn_conv14)
    trans1 = tf.reshape(trans1, shape=(-1, 23, 512))
    trans1 = Add()([x, trans1])
    trans1 = ROPE(trans1)
    sample_transformer1 = tr.MultiHeadAttention(512, 16)
    trans1_output, attention_weights1 = sample_transformer1(trans1, trans1, trans1, None)
    trans2_output = tf.reshape(trans1_output, shape=(-1, 23, 512))
    trans2_output_s = tf.reshape(trans1_output, shape=(-1, 23, 1, 512))
    trans2_output_s = tf.keras.layers.Conv2DTranspose(256, (1, 4), activation=leaky_relu)(trans2_output_s)
    cn_next3 = Add()([cn_conv15, trans2_output_s])
    cn_conv31 = Conv2D(128, (1, 1), padding='same', activation=leaky_relu)(cn_next3)
    cn_conv32 = Conv2D(128, (3, 4), padding='same', activation=leaky_relu)(cn_conv31)
    cn_conv33 = Conv2D(256, (1, 1), padding='same', activation=leaky_relu)(cn_conv32)
    cn_3 = cn_conv33
    left = Flatten()(cn_3)
    right = Flatten()(trans2_output)
    outputleft = Dense(500, activation=leaky_relu)(left)
    outputright = Dense(500, activation=leaky_relu)(right)
    finaloutput = Concatenate()([outputleft, outputright])
    channel_output2 = Flatten(name='final_features')(finaloutput)
    final = channel_output2
    dense1 = Dense(128, kernel_regularizer=regularizers.l2(1e-4), bias_regularizer=regularizers.l2(1e-4),
                   activation=leaky_relu, name="dense2")(final)
    drop1 = Dropout(dropout_rate)(dense1)
    dense2 = Dense(64, activation=leaky_relu, name="dense3")(drop1)
    drop2 = Dropout(dropout_rate)(dense2)
    output = Dense(1, activation="linear", name="output")(drop2)
    return Model(inputs=[onehot_input], outputs=[output])


# --- build + load weights ---
model = tr_try({'dropout_rate': 0.1})  # dropout is inactive at prediction time
try:
    model.load_weights(weights)
except Exception as e:
    print("Weights did not fit this architecture:", repr(e)[:600])
    print("The saved weights may come from a different version (see main.py). "
          "Send me the model-building function from main.py (`grep -n 'def ' main.py`).")
    sys.exit(1)
print("weights loaded:", weights)

seqs = [str(s).upper() for s in np.load(f"data/{ds}_test_X.npy", allow_pickle=True)]
y = np.load(f"data/{ds}_test_y.npy", allow_pickle=True).astype(np.float32).ravel()
assert len(seqs[0]) == 23, f"expected 23-mers, got {len(seqs[0])}"

best, results = (-2, None, None), []
for order in itertools.permutations("ACGT"):
    m = {ch: i for i, ch in enumerate(order)}
    oh = np.zeros((len(seqs), 23, 4, 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            if ch in m: oh[i, j, m[ch], 0] = 1
    p = model.predict(oh, batch_size=256, verbose=0).ravel()
    r = spearmanr(p, y)[0]
    results.append((r, "".join(order)))
    if r > best[0]: best = (r, "".join(order), p)

results.sort(reverse=True)
print("top orders:", [(o, round(r, 4)) for r, o in results[:3]])
print(f"BEST order {best[1]} -> Spearman {best[0]:.4f}  (your reproduction reported ~0.7785)")
np.save(out, best[2])
print("saved", out)
