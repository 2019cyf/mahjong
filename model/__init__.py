from .cnn_lstm_policy import MahjongCNNLSTMPolicy
from .hybrid_policy import MahjongHybridPolicy
from .token_policy import MahjongTokenPolicy

MODEL_REGISTRY = {
    "hybrid": MahjongHybridPolicy,        # legacy CNN+Transformer (flat obs only)
    "token": MahjongTokenPolicy,          # v3 token-based (obs + action_history)
    "cnn_lstm": MahjongCNNLSTMPolicy,     # CNN(suit-shared) + LSTM(history) + state MLP
}

# Models in this set require `action_history` as an additional input to
# act() / evaluate_actions(). The PPO trainer reads this to thread history
# tensors through the loop only when needed.
MODELS_NEED_HISTORY = {"token", "cnn_lstm"}

__all__ = [
    "MahjongCNNLSTMPolicy",
    "MahjongHybridPolicy",
    "MahjongTokenPolicy",
    "MODEL_REGISTRY",
    "MODELS_NEED_HISTORY",
]
