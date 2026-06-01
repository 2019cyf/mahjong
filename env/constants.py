"""Shared dimension constants. Must match madrona_env/src/consts.hpp byte-for-byte."""
NUM_PLAYERS = 4
NUM_TILE_TYPES = 34
NUM_CHANNELS = 47   # v3.1: +1 winning_tile_max_fan channel
SCALAR_LEN = 40    # v3.1: +3 (is_tenpai, max_winning_fan, shanten)
OBS_LEN = NUM_CHANNELS * NUM_TILE_TYPES + SCALAR_LEN   # 1638
NUM_ACTIONS = 109

# Action-history export (v3 addition).
#   [N, MAX_HISTORY, HISTORY_FIELDS] int32  =  (player_abs, action_kind, tile)
# Empty slots are (player=-1, kind=0, tile=-1).
MAX_HISTORY = 128
HISTORY_FIELDS = 3

# Action-kind ids used inside history records (mirror sim consts::ActionKind).
ACT_PASS = 0
ACT_DISCARD = 1
ACT_PENG = 2
ACT_CHI = 3
ACT_MING_GANG = 4
ACT_AN_GANG = 5
ACT_BU_GANG = 6
ACT_HU = 7
NUM_ACTION_KINDS = 8

# Action layout offsets — mirror env/gpu_legality.py in v1.
IDX_PASS = 0
IDX_HU = 1
IDX_PENG = 2
IDX_CHI_LOW = 3
IDX_CHI_MID = 4
IDX_CHI_HIGH = 5
IDX_MING_GANG = 6
IDX_DISCARD_BASE = 7
IDX_AN_GANG_BASE = IDX_DISCARD_BASE + NUM_TILE_TYPES   # 41
IDX_BU_GANG_BASE = IDX_AN_GANG_BASE + NUM_TILE_TYPES   # 75

assert IDX_BU_GANG_BASE + NUM_TILE_TYPES == NUM_ACTIONS

# Scalar slot offsets (where the v3 additions land inside the 40-d scalar block).
SCALAR_LOCKED_FAN = 32
SCALAR_UNSEEN_MAN = 33
SCALAR_UNSEEN_PIN = 34
SCALAR_UNSEEN_SOU = 35
SCALAR_UNSEEN_HONOR = 36
# v3.1 tenpai-hint scalars.
SCALAR_IS_TENPAI = 37
SCALAR_MAX_WINNING_FAN = 38
SCALAR_SHANTEN = 39

# --------------------------------------------------------------------------
# Channel layout — must match sim.cpp obsSystem byte-for-byte.
# --------------------------------------------------------------------------
# Own (0..8)
CH_OWN_HAND_GE1 = 0
CH_OWN_HAND_GE2 = 1
CH_OWN_HAND_GE3 = 2
CH_OWN_HAND_EQ4 = 3
CH_OWN_AN_GANG = 4
CH_OWN_ANY_MELD = 5       # union: any meld occupies this tile (with CHI = mid±1)
CH_OWN_PENG = 6
CH_OWN_CHI = 7            # CHI mid±1 occupancy (3 spots per CHI meld)
CH_OWN_MING_GANG = 8

# Per-opponent block of 5 channels at base = 9 + (offset-1) * 5.
#   +0  disc_≥1
#   +1  disc_≥2
#   +2  peng
#   +3  chi mid±1
#   +4  open gang
def opp_base(offset: int) -> int:
    """Returns the first channel index of the offset-th opponent's 5-channel block."""
    return 9 + (offset - 1) * 5

# Last-action + shown + static (24..35), unchanged from v1.
CH_LAST_DISCARD = 24
CH_OWN_LAST_DRAWN = 25
CH_PENDING_BU_GANG = 26
CH_SHOWN_EQ1 = 27
CH_SHOWN_EQ2 = 28
CH_SHOWN_EQ3 = 29
CH_STATIC_BASE = 30      # 6 channels: man, pin, sou, term-honor, wind, dragon

# Own disc thermometer (NEW v3 token-model)
CH_OWN_DISC_GE1 = 36
CH_OWN_DISC_GE2 = 37
CH_OWN_DISC_GE3 = 38
CH_OWN_DISC_EQ4 = 39

# Opp disc higher layers (NEW): 2 channels per opponent at high_base = 40 + (off-1)*2
#   +0  disc_≥3
#   +1  disc_=4
def opp_disc_high_base(offset: int) -> int:
    return 40 + (offset - 1) * 2

# v3.1: winning_tile_max_fan channel — per-tile (winning tile id) max ron-fan
# normalized to /24; 0 when not a winning tile or when hand is not tenpai.
CH_WINNING_TILE_MAX_FAN = 46
