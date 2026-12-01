CLASSES: dict[str, tuple[int, str]] = {
    "1_chongkong": (0, "punching_hole"),
    "2_hanfeng": (1, "welding_line"),
    "3_yueyawan": (2, "crescent_gap"),
    "4_shuiban": (3, "water_spot"),
    "5_youban": (4, "oil_spot"),
    "6_siban": (5, "silk_spot"),
    "7_yiwu": (6, "inclusion"),
    "8_yahen": (7, "rolled_pit"),
    "9_zhehen": (8, "crease"),
    "10_yaozhed": (9, "waist_folding"),
}

NAMES: list[str] = [CLASSES[key][1] for key in CLASSES]
