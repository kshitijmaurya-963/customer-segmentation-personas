
from .data import generate_synthetic_transactions
from .features import build_customer_features
from .modeling import build_pipeline, select_k_and_fit, evaluate_stability, compare_models
from .persona import make_persona_table, name_segments, segment_rules
