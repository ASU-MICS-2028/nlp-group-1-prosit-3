"""M1: the consultant's RNN. A bidirectional LSTM trained from scratch with CTC loss on log-mel features.

data.py (features, vocabulary, loaders) -> model.py (BiLSTMCTC, greedy_decode) -> train.py (training loop)
-> predict.py (test-set predictions) -> lm_decode_modal.py (beam search + word 4-gram LM, on Modal).
"""
