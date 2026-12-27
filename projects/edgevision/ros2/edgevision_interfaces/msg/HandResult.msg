# Original image pixels, xyxy box. Interpret det_score only if has_det_score.
string<=16 hand_id
float64[4] box_px
bool has_det_score
float64 det_score
# 21 interleaved (x, y) pairs. The validity mask is independent of score.
float64[42] keypoints_xy_px
float64[21] keypoint_scores
bool[21] keypoint_valid
