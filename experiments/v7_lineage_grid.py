"""Old development objects only. Reversible coordinates, measurements and map bytes are deliberately excluded."""
SETS={
 "reveal":("rgbd_288","strict_288","joint_288"),
 "route_eval":("protected","enriched","joint_11"),
 "field_h_11":("joint_primary","pooled_primary","outer_primary"),
 "virtual_map":("middle_16","strict_16"),
 "halo_field":("masked","adjacent","full","colour","colour_gain","colour_coverage"),
 "withdrawal":("gain_sensed","gain_barrier","coverage_cover","coupled_cover"),
 "riskblend":("half_thick","strict_binary","neural_binary"),
 "compensation":("gate_stable_raise_only",),
}
for j in (11,29,47):
    SETS[f"aperture_field_{j}"]=("joint_direct","joint_shared","joint_guard","pooled_shared","outer_shared","write")
for j in (11,29):
    SETS[f"observed_field_{j}"]=("joint_direct","joint_calibrated","joint_guard","pooled_calibrated","outer_calibrated")


def items():
    for tag,names in SETS.items():
        for name in names:
            yield tag+"__"+name,tag,name


def valid(bit):
    return bit in (1,2,3)


def status(code):
    return (code&63)==42 and bool(code&64)


def classify(code):
    a,b,c=(code&3,(code>>2)&3,(code>>4)&3)
    if status(code):
        return "hit"
    if b==0:
        return "center_absent"
    if b==1:
        return "center_near"
    if b==3:
        return "center_far"
    if a==0 or c==0:
        return "side_absent"
    if a==1 or c==1:
        return "side_near"
    if a==3 or c==3:
        return "side_far"
    return "low_gap"
