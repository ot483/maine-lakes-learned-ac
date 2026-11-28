"""Band names, input lists and thresholds shared by the whole chain."""
B21 = [f"Oa{i:02d}" for i in range(1, 22)]        # OLCI bands used as top-of-atmosphere inputs (400-1020 nm)
BANDS = [f"Oa{i:02d}" for i in range(1, 17)]      # bands with an Rrs output (400-779 nm)
VIS = BANDS[:11]                                   # Oa01-Oa11, the bands with NIR-difference and NIR-ratio inputs
RHOT = [f"rhot_{b}" for b in B21]
ANC = ["anc_total_ozone", "anc_sea_level_pressure", "anc_total_columnar_water_vapour", "anc_humidity"]
ANC_L1 = {"total_ozone": "anc_total_ozone", "sea_level_pressure": "anc_sea_level_pressure",
          "total_columnar_water_vapour": "anc_total_columnar_water_vapour", "humidity": "anc_humidity"}   # tie_meteo.nc name -> input name
FEATS_AC = RHOT + ANC + ["sza", "airmass"] + [f"d865_{b}" for b in VIS] + [f"r865_{b}" for b in VIS]   # 49 inputs of the correction
I560 = BANDS.index("Oa06")

# clean-pixel screen (Section 2.2): reject pixels with these OLCI L1 quality flags or with rhot(865 nm) > 0.10
REJECT_FLAGS = {"invalid", "cosmetic", "duplicated", "sun_glint_risk", "bright", "saturated"}
NIR_MAX = 0.10

# water-quality model inputs
F22 = BANDS + ["NDCI", "redge_709_665", "FLH_681", "gr_560_665", "bg_490_560", "log_QAA_adg443"]
SECCHI_CHAR = BANDS + ["NDCI", "bg_490_560", "gr_560_665", "redge_709_665", "FLH_681", "Kd_min", "Zsd_Lee2015",
                       "log10_true_color_PtCo", "log10_doc_mgL", "log10_chl_a_ugL", "log10_acdom440_m-1", "log10_pooled_px_plus1"]
F25 = BANDS + ["NDCI", "bg_490_560", "gr_560_665", "redge_709_665", "FLH_681", "Kd_min", "Zsd_Lee2015", "qlat", "qlon"]
SECCHI_SCENE = ([f"scene_{c}" for c in F25] + [f"logratio_{c}" for c in F25] + ["sin_doy", "cos_doy", "log_normal_m"])
SECCHI_SCENE_DROP = ("scene_qlat", "scene_qlon", "logratio_qlat", "logratio_qlon")   # the deployed per-scene model has no coordinates
CHL_CLASS_THRESHOLD = 2.9   # ug/L, close to the Maine median
