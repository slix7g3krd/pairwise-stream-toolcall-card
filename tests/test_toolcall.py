import pytest
import ai.toolcall as mod

CASES = [
    ("stc_card_by_id", (1,)),
    ("stc_result_owner", (1,)),
    ("stc_retry_replace", (1,)),
    ("stc_cancel_terminal", (1,)),
    ("stc_fold_anchor", (1,)),
    ("stc_state_fsm", (1,)),
    ("load_toolcall", (1,)),
    ("build_toolcall", (1,)),
    ("render_toolcall", (1,)),
    ("validate_toolcall", (1,)),
    ("metrics_toolcall", (1,)),
    ("audit_toolcall", (1,)),
    ("fallback_toolcall", (1,)),
    ("determinism_toolcall", (1,)),
    ("replay_toolcall", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
