"""Feature-list selections used by saved evidence models."""

from chan.utils.utilities import Ft


def normalize_task_name(task_name):
    return "if_succ" if task_name in {"if_succ_flip", "if_succ_fail"} else task_name


def get_feature_list_for_type(type_name, task_name):
    task_name = normalize_task_name(task_name)
    if type_name == "t1":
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
            ]
        if task_name == "sig_succ":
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
                Ft.dml_fx_prev,
            ]
        if task_name == "big_fail":
            return [
                Ft.dp_l_01,
                Ft.dp_0_cur,
                Ft.dp_s_01,
                Ft.M2_dp0,
                Ft.cur_range,
                Ft.avg_range_s3_cur,
                Ft.dp_l_21,
                Ft.dmq2,
                Ft.dml2,
                Ft.s3_slope_right,
                Ft.dms,
                Ft.dp_s_21,
                Ft.ml_slope_fx_prev,
                Ft.d_ml_ms3,
                Ft.vol_norm,
                Ft.dp_s_03,
                Ft.dmq,
                Ft.ms,
                Ft.dml,
                Ft.dp_l_02,
                Ft.dp_s_02,
                Ft.dp_l_03,
                Ft.ms3,
                Ft.dp_q_21,
                Ft.dp_q_02,
                Ft.dp_q_01,
                Ft.dml_fx_prev,
                Ft.dp_q_03,
                Ft.mq,
            ]
    if type_name == "t3":
        if task_name == "if_succ":
            return [
                Ft.dp_l_0_F,
                Ft.dmq,
                Ft.dt_l_0_F,
                Ft.ml,
                Ft.dp_s_0_F,
                Ft.dml,
                Ft.M2_dt0,
                Ft.dist2X_ml,
                Ft.dt_s_0_F,
            ]
        if task_name == "sig_succ":
            return [
                Ft.dp_0_cur,
                Ft.dp_l_01,
                Ft.avg_range_s3_cur,
                Ft.dp_s_01,
                Ft.dp_s_03,
                Ft.cur_range,
                Ft.M2_dp0,
                Ft.dp_s_21,
                Ft.ml,
                Ft.dp_q_01,
                Ft.s3_slope_right,
                Ft.dml2,
                Ft.dmq2,
                Ft.dms,
                Ft.dp_l_03,
                Ft.vol_norm,
                Ft.dp_l_21,
                Ft.ml_slope_fx_prev,
                Ft.ms,
                Ft.dp_q_21,
                Ft.dp_l_02,
                Ft.dmq,
                Ft.dp_s_02,
                Ft.dp_q_03,
                Ft.dp_q_02,
                Ft.ms3,
                Ft.d_ml_ms3,
                Ft.mq,
            ]
        if task_name == "big_fail":
            return [
                Ft.dp_0_cur,
                Ft.avg_range_s3_cur,
                Ft.cur_range,
                Ft.dp_s_01,
                Ft.s3_slope_right,
                Ft.dml2,
                Ft.dms,
                Ft.dmq2,
                Ft.dp_l_01,
                Ft.ml_slope_fx_prev,
                Ft.dp_s_03,
                Ft.dp_s_21,
                Ft.ms,
                Ft.vol_norm,
                Ft.M2_dp0,
                Ft.dp_q_01,
                Ft.ml,
                Ft.dp_l_03,
                Ft.ms3,
                Ft.dp_s_02,
                Ft.dp_l_21,
                Ft.dml,
                Ft.dp_l_02,
                Ft.dp_q_21,
                Ft.dp_q_02,
                Ft.dp_q_03,
                Ft.dmq,
                Ft.mq,
            ]
    raise ValueError(f"Unsupported feature list: type_name={type_name!r}, task_name={task_name!r}")


def get_feature_lists_for_artifact(transition_type, task_name):
    prev_type, curr_type = transition_type.split("_")
    if task_name == "if_succ":
        return {
            "encoder_prev": get_feature_list_for_type(prev_type, "if_succ"),
            "encoder_prev_self": get_feature_list_for_type(prev_type, "if_succ"),
            "encoder_curr": get_feature_list_for_type(curr_type, "if_succ"),
        }
    return {
        "encoder": get_feature_list_for_type(curr_type, task_name),
    }
