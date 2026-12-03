"""Frozen settings for the PMO 4/20/10 vs 35/20/10 comparison (PREREG_PMO_4_20_10.md). The ONLY difference allowed is len1."""
SETTINGS = {"s35": (35, 20, 10), "s4": (4, 20, 10)}
def check():
    a, b = SETTINGS["s35"], SETTINGS["s4"]
    assert a[0] != b[0] and a[1:] == b[1:] == (20, 10), "settings must differ in len1 only"
    return SETTINGS
check()
