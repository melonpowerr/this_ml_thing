"""Constants and hyperparameters reproduced from hw1.ipynb."""
from __future__ import annotations

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5

COLUMNS = """ID AGE SEX INF_ANAM STENOK_AN FK_STENOK IBS_POST IBS_NASL GB SIM_GIPERT DLIT_AG ZSN_A nr11 nr01 nr02 nr03 nr04 nr07 nr08 np01 np04 np05 np07 np08 np09 np10 endocr_01 endocr_02 endocr_03 zab_leg_01 zab_leg_02 zab_leg_03 zab_leg_04 zab_leg_06 S_AD_KBRIG D_AD_KBRIG S_AD_ORIT D_AD_ORIT O_L_POST K_SH_POST MP_TP_POST SVT_POST GT_POST FIB_G_POST ant_im lat_im inf_im post_im IM_PG_P ritm_ecg_p_01 ritm_ecg_p_02 ritm_ecg_p_04 ritm_ecg_p_06 ritm_ecg_p_07 ritm_ecg_p_08 n_r_ecg_p_01 n_r_ecg_p_02 n_r_ecg_p_03 n_r_ecg_p_04 n_r_ecg_p_05 n_r_ecg_p_06 n_r_ecg_p_08 n_r_ecg_p_09 n_r_ecg_p_10 n_p_ecg_p_01 n_p_ecg_p_03 n_p_ecg_p_04 n_p_ecg_p_05 n_p_ecg_p_06 n_p_ecg_p_07 n_p_ecg_p_08 n_p_ecg_p_09 n_p_ecg_p_10 n_p_ecg_p_11 n_p_ecg_p_12 fibr_ter_01 fibr_ter_02 fibr_ter_03 fibr_ter_05 fibr_ter_06 fibr_ter_07 fibr_ter_08 GIPO_K K_BLOOD GIPER_Na Na_BLOOD ALT_BLOOD AST_BLOOD KFK_BLOOD L_BLOOD ROE TIME_B_S R_AB_1_n R_AB_2_n R_AB_3_n NA_KB NOT_NA_KB LID_KB NITR_S NA_R_1_n NA_R_2_n NA_R_3_n NOT_NA_1_n NOT_NA_2_n NOT_NA_3_n LID_S_n B_BLOK_S_n ANT_CA_S_n GEPAR_S_n ASP_S_n TIKL_S_n TRENT_S_n FIBR_PREDS PREDS_TAH JELUD_TAH FIBR_JELUD A_V_BLOK OTEK_LANC RAZRIV DRESSLER ZSN REC_IM P_IM_STEN LET_IS""".split()
assert len(COLUMNS) == 124

BP_COLS = ["S_AD_KBRIG", "D_AD_KBRIG", "S_AD_ORIT", "D_AD_ORIT"]
LEAKAGE_COLS = COLUMNS[112:123]
DROP_COLS = ["ID", "KFK_BLOOD", "IBS_NASL", "S_AD_KBRIG", "D_AD_KBRIG"] + LEAKAGE_COLS

REAL_FEATURES = [
    "AGE", "S_AD_ORIT", "D_AD_ORIT", "K_BLOOD", "Na_BLOOD",
    "pulse_pressure", "ALT_BLOOD", "AST_BLOOD", "L_BLOOD", "ROE", "ast_alt_ratio",
]
LOG_FEATURES = ["ALT_BLOOD", "AST_BLOOD", "L_BLOOD", "ROE", "ast_alt_ratio"]
DERIVED_FEATURES = ["pulse_pressure", "ast_alt_ratio"]
BASE_REAL_FEATURES = [c for c in REAL_FEATURES if c not in LOG_FEATURES]

# Best hyperparameters from hw1 RandomizedSearchCV. Full precision values are taken from
# the saved hw1 model (metadata/CSV contain rounded 4-decimal display values).
BEST_PARAMS = {
    "LogReg": {"C": 0.21618942406574443, "class_weight": "balanced"},
    "RandomForest": {
        "class_weight": "balanced_subsample",
        "max_depth": 14,
        "max_features": "sqrt",
        "min_samples_leaf": 7,
        "n_estimators": 306,
    },
    "HistGB": {
        "l2_regularization": 0.40137830238462535,
        "learning_rate": 0.02306260822732321,
        "max_features": 0.8609993861334124,
        "max_iter": 443,
        "max_leaf_nodes": 16,
        "min_samples_leaf": 37,
    },
    "XGBoost": {
        "colsample_bytree": 0.6558555380447055,
        "learning_rate": 0.06623659776144764,
        "max_depth": 3,
        "min_child_weight": 4,
        "n_estimators": 509,
        "reg_lambda": 0.1155118620973099,
        "subsample": 0.9526854323784995,
    },
    "LightGBM": {
        "colsample_bytree": 0.8776807051588262,
        "learning_rate": 0.05323360406829592,
        "max_depth": 4,
        "min_child_samples": 14,
        "n_estimators": 459,
        "num_leaves": 43,
        "reg_lambda": 8.692991511139551,
        "subsample": 0.9325398470083344,
    },
}
ENSEMBLE_COMPONENTS = ["LogReg", "XGBoost", "LightGBM", "HistGB"]
FINAL_MODEL_NAME = "Voting (soft)"
# In hw1 final_model.predict(...) was used for final_metrics, i.e. probability argmax >= 0.5.
DECISION_THRESHOLD = 0.5


def leakage_columns() -> list[str]:
    return list(LEAKAGE_COLS)
