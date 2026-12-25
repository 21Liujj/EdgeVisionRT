# J07　感知结果契约（草案 v1）

C++ 结构与校验：[perception_result.h](../include/edgevision/perception_result.h)、
[perception_result.cc](../src/perception/perception_result.cc)；离线消费者 `edgevision_perception_consumer`；
测试 `perception_result`（CTest）。生产者目前是 `tools/j05_pipeline.py` 的 `tracks.jsonl`。

    <build>/edgevision_perception_consumer <run>/tracks.jsonl

规则：坐标为原图像素；缺失值用 `null`，不补零；任何字段缺失或越界整行拒绝；
同一 session 内 generation 不回退，同一 generation 内 frame_id 和 t_ns 严格递增；被替换的 session 不再接收。
`tracks.jsonl` 只含已通过流水线门控的帧。离线 t_ns = 帧号/30，接相机时须换成采集单调时间。

2026-12-25 在 J05-r2 `run-c-improved` 上：180/180 行解析，0 行格式错误。

## ROS 2 映射（尚未加入 edgevision_interfaces，未构建未验证）

    # PerceptionResult.msg
    std_msgs/Header header        # 发布 ROS 时间，不是 CLOCK_MONOTONIC（与 FrameMeta 一致）
    uint32 schema_version         # 1
    edgevision_interfaces/FrameMeta frame   # capture_frame_id、generation、单调时间、分辨率
    string<=64 session
    HandResult[<=4] hands
    ObjectResult[<=100] objects

    # HandResult.msg
    string<=16 hand_id
    sensor_msgs/RegionOfInterest box
    bool has_det_score
    float32 det_score
    geometry_msgs/Point32[21] keypoints     # z 不使用
    float32[21] keypoint_scores
    bool[21] keypoint_valid

    # ObjectResult.msg
    uint64 track_id
    uint16 class_id
    sensor_msgs/RegionOfInterest box
    geometry_msgs/Point32 anchor_px
    bool visible
    bool confirmed
    bool conflicted
    bool identity_known
    bool has_score
    float32 score
    string mask_rle               # 空串表示无掩膜；高带宽订阅者另开话题

取舍：`sensor_msgs/RegionOfInterest` 是整数，会丢掉亚像素；若下游要毫米锚点（J02），改用 float32[4]。
QoS 建议沿用 M6 的做法：结果话题 keep-last 浅队列，慢订阅只丢自己的旧帧。
