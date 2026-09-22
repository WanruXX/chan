"""Feature-list selections used by saved evidence models."""

from chan.utils.utilities import Ft


def get_feature_list_for_type(type_name, task_name):
    if task_name == "if_succ":
        return [
            Ft.dp_l_01_21,
            Ft.dp_l_0_F,
            Ft.dp_s_01_21,
            Ft.dp_l_01,
            Ft.ml,
            Ft.dmq,
            Ft.dt_l_0_F,
            Ft.dml,
            Ft.dp_q_01_21,
            Ft.dp_s_01,
            Ft.dp_s_03,
            Ft.dp_s_0_F,
            Ft.dp_q_01,
            Ft.ms3,
            Ft.M2_dp0,
            Ft.M2_dt0,
            Ft.dist2X_ml,
            Ft.dt_s_0_F,
        ]
    if task_name in {"sig_succ", "big_fail"}:
        return [
            Ft.dp_l_01,
            Ft.dp_s_01,
            Ft.dp_0_cur,
            Ft.M2_dp0,
            Ft.avg_range_s3_cur,
            Ft.dp_l_21,
            Ft.dp_s_21,
            Ft.cur_range,
            Ft.dp_s_03,
            Ft.dmq2,
            Ft.dml2,
            Ft.vol_norm,
            Ft.dp_q_21,
            Ft.d_ml_ms3,
            Ft.s3_slope_right,
            Ft.dp_q_02,
            Ft.dp_l_03,
            Ft.dms,
            Ft.dmq,
            Ft.ml_slope_fx_prev,
            Ft.dp_q_01,
            Ft.ms,
            Ft.dp_q_03,
            Ft.dp_s_02,
            Ft.mq,
            Ft.dp_l_02,
            Ft.ms3,
            Ft.dml,
            Ft.dt_fx_prev,
        ]
    raise ValueError(f"Unsupported feature list: type_name={type_name!r}, task_name={task_name!r}")


def get_feature_lists_for_artifact(transition_type, task_name):
    prev_type, curr_type = transition_type.split("_")
    if task_name == "if_succ" and transition_type in {"t1_t3", "t3_t1"}:
        return {
            "prev2self_top": get_feature_list_for_type(prev_type, "if_succ"),
            "prev2self_bot": get_feature_list_for_type(prev_type, "if_succ"),
            "prev2curr_top": get_feature_list_for_type(prev_type, "if_succ"),
            "prev2curr_bot": get_feature_list_for_type(prev_type, "if_succ"),
            "curr_top": get_feature_list_for_type(curr_type, "if_succ"),
            "curr_bot": get_feature_list_for_type(curr_type, "if_succ"),
        }
    return {
        "prev_top": get_feature_list_for_type(prev_type, task_name),
        "prev_bot": get_feature_list_for_type(prev_type, task_name),
        "curr_top": get_feature_list_for_type(curr_type, task_name),
        "curr_bot": get_feature_list_for_type(curr_type, task_name),
    }
