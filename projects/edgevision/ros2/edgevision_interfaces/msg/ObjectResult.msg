uint64 track_id
uint32 class_id
float64[4] box_px
float64[2] anchor_px
bool visible
bool confirmed
bool conflicted
bool identity_known
bool has_score
float64 score
# Optional COCO RLE counts, size is the enclosing frame's (height, width).
string mask_rle
