# 从初版到第二批 ETH3D 的证据索引

[科学审查](IROS_AUDIT_20261228.md) · [唯一现行规划](IROS_SYSTEM.md) · [按失败原因读历史](IROS_EVIDENCE.md) · [实验程序](../experiments/) · [建图源码](../src/splatgain/)

按 [交接提交](https://github.com/kaiwen123-yang/SplatGain/tree/b76a526d09242e8a76ab65a8d6513a0fde500b31) 的文件名归类。结果列补入这次核准的三组表。目录中的旧行动项只供追溯。每个链接指向一个文件或结果目录。测试列统计 Python 源码中以 `test_` 开头的函数定义，运行、跳过和设备状态以日志为准。跨代调用、无同名前缀或多个版本共用的测试应再查导入关系。

## 按日期回查

| 北京日期 | 当日日志中的二级标题数 | 核对重点 |
|---|---:|---|
| [2026-12-15](../logs/2026-12-15.md) | 131 | 射线、流、注意力、B1–B3 与实采 |
| [2026-12-16](../logs/2026-12-16.md) | 176 | 空图建图、反馈、几何与相机、旧 S 系列 |
| [2026-12-17](../logs/2026-12-17.md) | 21 | 七段 TUM、失跟和原生读图 |
| [2026-12-18](../logs/2026-12-18.md) | 5 | 三圈实录与独立外部重放 |
| [2026-12-19](../logs/2026-12-19.md) | 6 | 整圈交叉读出和自主跟踪 |
| [2026-12-20](../logs/2026-12-20.md) | 147 | 历史地图、可撤销来源、物理表面 |
| [2026-12-21](../logs/2026-12-21.md) | 173 | 条件更新、组合值、跨圈与交接 |
| [2026-12-24](../logs/2026-12-24.md) | 0 | D54 数值归档与恢复限制 |
| [2026-12-26](../logs/2026-12-26.md) | 97 | 核对相机、学习、原生时钟与第一次封存 |
| [2026-12-27](../logs/2026-12-27.md) | 97 | 加强基线、联合交付、重访与因果恢复 |
| [2026-12-28](../logs/2026-12-28.md) | 15 | 原生计时、扫描、工作稿及交接后复核 |

日志计数固定在交接时，后续追加内容仍见当天原页。最早的六个单文件结果分别是 [外部重放](../results/gofusion_replay.json)、[注意力](../results/attention_toy.json)、[运动流](../results/flow_toy.json)、[配对场景](../results/paired_scene.json)、[配对学习](../results/paired_learned.json) 和 [VisTa3D 样本](../results/vista_sample.json)。

## 分组查阅

按前缀整理 **264 份历史说明、323 个测试源文件、1,207 个测试函数定义**。分组按版本排序，不用于推断实验先后。无前缀项包括早期工作和通用程序。S0–S9 作为历史实验编号，现行里程碑以规划第 5 节为准。

### 早期基础、数据和审查

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| 早期与通用 | [ATTENTION](ATTENTION.md) · [BASELINE](BASELINE.md) · [EVENT_METRICS](EVENT_METRICS.md) · [EVIDENCE](EVIDENCE.md) · [FLOW_CONTROL](FLOW_CONTROL.md) · [FLOW_TOY](FLOW_TOY.md) · [NOVELTY](NOVELTY.md) · [REAL](REAL.md) · [REAL_PROTOCOL](REAL_PROTOCOL.md) · [THEORY](THEORY.md) | [real_v1](../results/real_v1/) | 80 | [attention](../tests/test_attention.py) · [catalog](../tests/test_catalog.py) · [competition](../tests/test_competition.py) · [dashboard](../tests/test_dashboard.py) · [decision](../tests/test_decision.py) · [event_metrics](../tests/test_event_metrics.py) · [fast_cpu](../tests/test_fast_cpu.py) · [field_evidence](../tests/test_field_evidence.py) · [flow](../tests/test_flow.py) · [geometry](../tests/test_geometry.py) · [inspect_event](../tests/test_inspect_event.py) · [raster](../tests/test_raster.py) · [real_evidence](../tests/test_real_evidence.py) · [real_replay](../tests/test_real_replay.py) · [replay](../tests/test_replay.py) · [round_evidence](../tests/test_round_evidence.py) · [scene](../tests/test_scene.py) · [stream_png](../tests/test_stream_png.py) |
| 输入和外部 | [BONN_INPUT](BONN_INPUT.md) · [ETH_ADDITIONAL](ETH_ADDITIONAL.md) · [ETH_TRANSFER](ETH_TRANSFER.md) · [GOFUSION](GOFUSION.md) · [GO_STRESS](GO_STRESS.md) · [VISTA_INPUT](VISTA_INPUT.md) · [datasets/README](datasets/README.md) · [datasets/VISTA](datasets/VISTA.md) | [eth](../results/eth/) | 14 | [bonn_loader](../tests/test_bonn_loader.py) · [eth_data](../tests/test_eth_data.py) · [vista_loader](../tests/test_vista_loader.py) |
| 审查及交付 | [HANDOFF_20261228](HANDOFF_20261228.md) · [IROS_EVIDENCE](IROS_EVIDENCE.md) · [IROS_PLAN](IROS_PLAN.md) · [IROS_SYSTEM](IROS_SYSTEM.md) · [NATIVE_EXAMPLE](NATIVE_EXAMPLE.md) · [PLAN](PLAN.md) · [ROUND_REVIEW](ROUND_REVIEW.md) · [study/EVIDENCE_A](study/EVIDENCE_A.md) · [study/README](study/README.md) · [study/revision/README](study/revision/README.md) | [reel](../results/reel/) · [review](../results/review/) | 4 | [handoff_v3u](../tests/test_handoff_v3u.py) · [sgnet_check](../tests/test_sgnet_check.py) |
| 旧规划 | [archive/IROS_PLAN](archive/IROS_PLAN.md) · [archive/PLAN](archive/PLAN.md) | — | 0 | — |

### B2 与 B3

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| b2 | [B2_AUDIT](B2_AUDIT.md) · [B2_EXTENSION](B2_EXTENSION.md) · [B2_HOLDOUT](B2_HOLDOUT.md) · [B2_RELATED](B2_RELATED.md) · [B2_REPLAY](B2_REPLAY.md) · [B2_RESULTS](B2_RESULTS.md) · [B2_THEORY](B2_THEORY.md) | [b2](../results/b2/) | 26 | [b2_features](../tests/test_b2_features.py) · [b2_influence](../tests/test_b2_influence.py) · [b2_interactions](../tests/test_b2_interactions.py) · [b2_network](../tests/test_b2_network.py) · [b2_reallocate](../tests/test_b2_reallocate.py) · [b2_receipts](../tests/test_b2_receipts.py) · [b2_timing](../tests/test_b2_timing.py) |
| b3 | [B3_CALIBRATION](B3_CALIBRATION.md) · [B3_HEADS](B3_HEADS.md) · [B3_MEASURE](B3_MEASURE.md) · [B3_RELATED](B3_RELATED.md) · [B3_REPLAY](B3_REPLAY.md) · [B3_RESULTS](B3_RESULTS.md) · [B3_THEORY](B3_THEORY.md) | [b3](../results/b3/) | 26 | [b3_calibration](../tests/test_b3_calibration.py) · [b3_contribution](../tests/test_b3_contribution.py) · [b3_extract](../tests/test_b3_extract.py) · [b3_heads](../tests/test_b3_heads.py) · [b3_measure](../tests/test_b3_measure.py) · [b3_model](../tests/test_b3_model.py) · [b3_receipts](../tests/test_b3_receipts.py) |

### 历史 S 系列

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| s0 | [S0_EXTERNAL](S0_EXTERNAL.md) | [s0](../results/s0/) | 1 | [s0_external](../tests/test_s0_external.py) |
| s1 | [S1_ANISOTROPIC](S1_ANISOTROPIC.md) · [S1_ATTRIBUTION](S1_ATTRIBUTION.md) · [S1_BUFFER](S1_BUFFER.md) · [S1_COST](S1_COST.md) · [S1_DECISION](S1_DECISION.md) · [S1_DELAY](S1_DELAY.md) · [S1_DENSITY](S1_DENSITY.md) · [S1_FEEDBACK](S1_FEEDBACK.md) · [S1_FOOTPRINT](S1_FOOTPRINT.md) · [S1_GATE](S1_GATE.md) · [S1_HIRES](S1_HIRES.md) · [S1_HISTORY](S1_HISTORY.md) · [S1_HISTORY_REAL](S1_HISTORY_REAL.md) · [S1_LATTICE](S1_LATTICE.md) · [S1_METRIC](S1_METRIC.md) · [S1_PATCH](S1_PATCH.md) · [S1_RETRIEVAL](S1_RETRIEVAL.md) · [S1_SCALE_CHECK](S1_SCALE_CHECK.md) · [S1_SCALE_REPLAY](S1_SCALE_REPLAY.md) · [S1_SEEDMAP](S1_SEEDMAP.md) · [S1_STREAM](S1_STREAM.md) · [S1_SUPERVISION](S1_SUPERVISION.md) · [S1_TILED](S1_TILED.md) · [S1_TRACKING](S1_TRACKING.md) · [S1_TRANSFER](S1_TRANSFER.md) · [S1_TRANSFORMER](S1_TRANSFORMER.md) · [S1_VIDEO_AUDIT](S1_VIDEO_AUDIT.md) | [s1](../results/s1/) | 118 | [s1_anisotropic](../tests/test_s1_anisotropic.py) · [s1_attribution](../tests/test_s1_attribution.py) · [s1_buffer](../tests/test_s1_buffer.py) · [s1_cost](../tests/test_s1_cost.py) · [s1_delay](../tests/test_s1_delay.py) · [s1_density](../tests/test_s1_density.py) · [s1_feedback](../tests/test_s1_feedback.py) · [s1_footprint](../tests/test_s1_footprint.py) · [s1_gate](../tests/test_s1_gate.py) · [s1_hires](../tests/test_s1_hires.py) · [s1_history](../tests/test_s1_history.py) · [s1_history_real](../tests/test_s1_history_real.py) · [s1_horizon](../tests/test_s1_horizon.py) · [s1_lattice](../tests/test_s1_lattice.py) · [s1_metric](../tests/test_s1_metric.py) · [s1_odometry](../tests/test_s1_odometry.py) · [s1_patch](../tests/test_s1_patch.py) · [s1_radius](../tests/test_s1_radius.py) · [s1_real](../tests/test_s1_real.py) · [s1_retrieval](../tests/test_s1_retrieval.py) · [s1_scale_check](../tests/test_s1_scale_check.py) · [s1_scale_replay](../tests/test_s1_scale_replay.py) · [s1_section](../tests/test_s1_section.py) · [s1_seedmap](../tests/test_s1_seedmap.py) · [s1_stream](../tests/test_s1_stream.py) · [s1_supervision](../tests/test_s1_supervision.py) · [s1_tiled](../tests/test_s1_tiled.py) · [s1_transfer](../tests/test_s1_transfer.py) · [s1_undo](../tests/test_s1_undo.py) · [s1_visibility](../tests/test_s1_visibility.py) |
| s2 | [S2_ALIGNMENT](S2_ALIGNMENT.md) · [S2_GEOMETRY](S2_GEOMETRY.md) · [S2_LIVE](S2_LIVE.md) · [S2_MODEL](S2_MODEL.md) · [S2_PREFLIGHT](S2_PREFLIGHT.md) · [S2_PROTOCOL](S2_PROTOCOL.md) · [S2_SUPPORT](S2_SUPPORT.md) | [s2](../results/s2/) | 20 | [s2_alignment](../tests/test_s2_alignment.py) · [s2_fit](../tests/test_s2_fit.py) · [s2_geometry](../tests/test_s2_geometry.py) · [s2_inputs](../tests/test_s2_inputs.py) · [s2_live](../tests/test_s2_live.py) · [s2_multidepth](../tests/test_s2_multidepth.py) · [s2_preflight](../tests/test_s2_preflight.py) · [s2_replay](../tests/test_s2_replay.py) · [s2_support](../tests/test_s2_support.py) |
| s3 | [S3_BALANCE](S3_BALANCE.md) · [S3_BRIDGE](S3_BRIDGE.md) · [S3_BUDGET](S3_BUDGET.md) · [S3_FIRST](S3_FIRST.md) · [S3_LIVE](S3_LIVE.md) · [S3_MARGIN](S3_MARGIN.md) · [S3_MODEL](S3_MODEL.md) · [S3_PROTOCOL](S3_PROTOCOL.md) · [S3_SCORES](S3_SCORES.md) · [S3_TRACE](S3_TRACE.md) | [s3](../results/s3/) | 28 | [s3_balance](../tests/test_s3_balance.py) · [s3_bridge](../tests/test_s3_bridge.py) · [s3_budget](../tests/test_s3_budget.py) · [s3_first](../tests/test_s3_first.py) · [s3_interval](../tests/test_s3_interval.py) · [s3_live](../tests/test_s3_live.py) · [s3_margin](../tests/test_s3_margin.py) · [s3_models](../tests/test_s3_models.py) · [s3_scores](../tests/test_s3_scores.py) · [s3_trace](../tests/test_s3_trace.py) |
| s4 | [S4_ACCEPTANCE](S4_ACCEPTANCE.md) · [S4_AUDIT](S4_AUDIT.md) · [S4_BOUNDED](S4_BOUNDED.md) · [S4_DIRECT](S4_DIRECT.md) · [S4_GRAPH](S4_GRAPH.md) · [S4_LINKS](S4_LINKS.md) · [S4_LIVE](S4_LIVE.md) · [S4_PROTOCOL](S4_PROTOCOL.md) · [S4_RISK](S4_RISK.md) · [S4_ROUTES](S4_ROUTES.md) · [S4_TARGETS](S4_TARGETS.md) | [s4](../results/s4/) | 23 | [s4_audit](../tests/test_s4_audit.py) · [s4_direct](../tests/test_s4_direct.py) · [s4_graph](../tests/test_s4_graph.py) · [s4_links](../tests/test_s4_links.py) · [s4_live](../tests/test_s4_live.py) · [s4_risk](../tests/test_s4_risk.py) · [s4_routes](../tests/test_s4_routes.py) · [s4_table](../tests/test_s4_table.py) · [s4_targets](../tests/test_s4_targets.py) |
| s5 | [S5_AUDIT](S5_AUDIT.md) · [S5_BUDGET](S5_BUDGET.md) · [S5_CORRECTION](S5_CORRECTION.md) · [S5_DURATION](S5_DURATION.md) · [S5_EXPERT](S5_EXPERT.md) · [S5_LIVE](S5_LIVE.md) · [S5_OPPORTUNITY](S5_OPPORTUNITY.md) · [S5_PROTOCOL](S5_PROTOCOL.md) · [S5_REVIEW](S5_REVIEW.md) · [S5_SELECTION](S5_SELECTION.md) · [S5_TARGETS](S5_TARGETS.md) | [s5](../results/s5/) | 22 | [s5_duration](../tests/test_s5_duration.py) · [s5_expert](../tests/test_s5_expert.py) · [s5_focus](../tests/test_s5_focus.py) · [s5_live](../tests/test_s5_live.py) · [s5_selection](../tests/test_s5_selection.py) · [s5_targets](../tests/test_s5_targets.py) |
| s6 | [S6_AUDIT](S6_AUDIT.md) · [S6_BUDGET](S6_BUDGET.md) · [S6_CALLS](S6_CALLS.md) · [S6_CEILING](S6_CEILING.md) · [S6_FIXED](S6_FIXED.md) · [S6_LIVE](S6_LIVE.md) · [S6_PROBE](S6_PROBE.md) · [S6_PROTOCOL](S6_PROTOCOL.md) · [S6_RETENTION](S6_RETENTION.md) · [S6_REVIEW](S6_REVIEW.md) | [s6](../results/s6/) | 22 | [s6_calls](../tests/test_s6_calls.py) · [s6_online](../tests/test_s6_online.py) · [s6_probe](../tests/test_s6_probe.py) · [s6_results](../tests/test_s6_results.py) · [s6_retention](../tests/test_s6_retention.py) |
| s7 | [S7_COMPETITION](S7_COMPETITION.md) · [S7_CROSS](S7_CROSS.md) · [S7_DELIVERY](S7_DELIVERY.md) · [S7_PHASE](S7_PHASE.md) · [S7_PROTOCOL](S7_PROTOCOL.md) · [S7_PUBLISH](S7_PUBLISH.md) · [S7_REVIEW](S7_REVIEW.md) · [S7_SENSOR](S7_SENSOR.md) · [S7_VIEWS](S7_VIEWS.md) | [s7](../results/s7/) | 29 | [s7_cross](../tests/test_s7_cross.py) · [s7_delivery](../tests/test_s7_delivery.py) · [s7_phase](../tests/test_s7_phase.py) · [s7_publish](../tests/test_s7_publish.py) · [s7_sensor](../tests/test_s7_sensor.py) · [s7_views](../tests/test_s7_views.py) |
| s8 | [S8_ASYNC](S8_ASYNC.md) · [S8_BRIDGE](S8_BRIDGE.md) · [S8_EXTERNAL](S8_EXTERNAL.md) · [S8_GRID](S8_GRID.md) · [S8_GUARD](S8_GUARD.md) · [S8_HORIZON](S8_HORIZON.md) · [S8_JOINT](S8_JOINT.md) · [S8_LEARNED](S8_LEARNED.md) · [S8_PROTOCOL](S8_PROTOCOL.md) · [S8_REVIEW](S8_REVIEW.md) · [S8_STRUCT](S8_STRUCT.md) | [s8](../results/s8/) | 53 | [s8_async](../tests/test_s8_async.py) · [s8_bridge](../tests/test_s8_bridge.py) · [s8_compare](../tests/test_s8_compare.py) · [s8_external](../tests/test_s8_external.py) · [s8_grid](../tests/test_s8_grid.py) · [s8_guard](../tests/test_s8_guard.py) · [s8_horizon](../tests/test_s8_horizon.py) · [s8_joint](../tests/test_s8_joint.py) · [s8_learn](../tests/test_s8_learn.py) · [s8_struct](../tests/test_s8_struct.py) |
| s9 | [S9_EVIDENCE](S9_EVIDENCE.md) · [S9_REVIEW](S9_REVIEW.md) | [s9](../results/s9/) | 31 | [s9_common](../tests/test_s9_common.py) · [s9_components](../tests/test_s9_components.py) · [s9_coverage](../tests/test_s9_coverage.py) · [s9_delivery](../tests/test_s9_delivery.py) · [s9_factorial](../tests/test_s9_factorial.py) · [s9_learning_audit](../tests/test_s9_learning_audit.py) · [s9_prealign](../tests/test_s9_prealign.py) · [s9_results](../tests/test_s9_results.py) · [s9_transfer_audit](../tests/test_s9_transfer_audit.py) |

### v3 到 v3z

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| v3 | [V3_DELIVERY](V3_DELIVERY.md) · [V3_EXTERNAL](V3_EXTERNAL.md) · [V3_INPUTS](V3_INPUTS.md) · [V3_LEARN](V3_LEARN.md) · [V3_MAP](V3_MAP.md) · [V3_METHODS](V3_METHODS.md) · [V3_REPORT](V3_REPORT.md) · [V3_START](V3_START.md) · [V3_TRACK](V3_TRACK.md) · [V3_VALIDATION](V3_VALIDATION.md) | [v3](../results/v3/) | 110 | [v3_board_run](../tests/test_v3_board_run.py) · [v3_datasets](../tests/test_v3_datasets.py) · [v3_delivery](../tests/test_v3_delivery.py) · [v3_edge](../tests/test_v3_edge.py) · [v3_external](../tests/test_v3_external.py) · [v3_learn](../tests/test_v3_learn.py) · [v3_map](../tests/test_v3_map.py) · [v3_map_count](../tests/test_v3_map_count.py) · [v3_map_joint](../tests/test_v3_map_joint.py) · [v3_map_live](../tests/test_v3_map_live.py) · [v3_map_near](../tests/test_v3_map_near.py) · [v3_map_profile](../tests/test_v3_map_profile.py) · [v3_map_projection](../tests/test_v3_map_projection.py) · [v3_map_seed](../tests/test_v3_map_seed.py) · [v3_map_submap](../tests/test_v3_map_submap.py) · [v3_map_support](../tests/test_v3_map_support.py) · [v3_map_transfer](../tests/test_v3_map_transfer.py) · [v3_metrics](../tests/test_v3_metrics.py) · [v3_systems](../tests/test_v3_systems.py) · [v3_track](../tests/test_v3_track.py) · [v3_track_all](../tests/test_v3_track_all.py) · [v3_track_anchor](../tests/test_v3_track_anchor.py) · [v3_track_common](../tests/test_v3_track_common.py) · [v3_track_cost](../tests/test_v3_track_cost.py) · [v3_track_graph](../tests/test_v3_track_graph.py) · [v3_track_loop](../tests/test_v3_track_loop.py) · [v3_track_pair](../tests/test_v3_track_pair.py) · [v3_track_queue](../tests/test_v3_track_queue.py) · [v3_track_recover](../tests/test_v3_track_recover.py) · [v3_track_stamps](../tests/test_v3_track_stamps.py) · [v3_trajectory](../tests/test_v3_trajectory.py) · [v3_tum](../tests/test_v3_tum.py) |
| v3b | [V3B_LEARN](V3B_LEARN.md) · [V3B_MAP](V3B_MAP.md) · [V3B_REPORT](V3B_REPORT.md) · [V3B_SYSTEM](V3B_SYSTEM.md) · [V3B_TRACK](V3B_TRACK.md) | [v3b](../results/v3b/) | 59 | [v3b_active](../tests/test_v3b_active.py) · [v3b_atlas](../tests/test_v3b_atlas.py) · [v3b_common](../tests/test_v3b_common.py) · [v3b_compact](../tests/test_v3b_compact.py) · [v3b_factorial](../tests/test_v3b_factorial.py) · [v3b_graph](../tests/test_v3b_graph.py) · [v3b_input](../tests/test_v3b_input.py) · [v3b_learn](../tests/test_v3b_learn.py) · [v3b_map_effects](../tests/test_v3b_map_effects.py) · [v3b_map_guard](../tests/test_v3b_map_guard.py) · [v3b_map_projection](../tests/test_v3b_map_projection.py) · [v3b_map_replay](../tests/test_v3b_map_replay.py) · [v3b_map_surface](../tests/test_v3b_map_surface.py) · [v3b_map_trace](../tests/test_v3b_map_trace.py) · [v3b_publish](../tests/test_v3b_publish.py) · [v3b_receipts](../tests/test_v3b_receipts.py) · [v3b_show](../tests/test_v3b_show.py) · [v3b_track](../tests/test_v3b_track.py) · [v3b_track_fast](../tests/test_v3b_track_fast.py) · [v3b_track_pin](../tests/test_v3b_track_pin.py) · [v3b_track_report](../tests/test_v3b_track_report.py) |
| v3c | [V3C_DESK](V3C_DESK.md) · [V3C_SERIES](V3C_SERIES.md) | [v3c](../results/v3c/) | 12 | [v3c_duel](../tests/test_v3c_duel.py) · [v3c_series](../tests/test_v3c_series.py) |
| v3d | [V3D_AUTONOMOUS](V3D_AUTONOMOUS.md) · [V3D_FINDINGS](V3D_FINDINGS.md) | [v3d](../results/v3d/) | 11 | [v3d_auto](../tests/test_v3d_auto.py) · [v3d_view_compare](../tests/test_v3d_view_compare.py) |
| v3e | [V3E_INDOOR](V3E_INDOOR.md) | [v3e](../results/v3e/) | 8 | [v3e_paired](../tests/test_v3e_paired.py) |
| v3f | [V3F_AUTONOMOUS](V3F_AUTONOMOUS.md) | [v3f](../results/v3f/) | 12 | [v3f_indoor](../tests/test_v3f_indoor.py) |
| v3g | [V3G_AUDIT](V3G_AUDIT.md) · [V3G_INDEX](V3G_INDEX.md) | [v3g](../results/v3g/) | 13 | [v3g_actions](../tests/test_v3g_actions.py) · [v3g_retrieval](../tests/test_v3g_retrieval.py) · [v3g_tum](../tests/test_v3g_tum.py) |
| v3h | [V3H_CORRIDOR](V3H_CORRIDOR.md) · [V3H_LEARN](V3H_LEARN.md) | [v3h](../results/v3h/) | 25 | [v3h_corridor](../tests/test_v3h_corridor.py) · [v3h_learn](../tests/test_v3h_learn.py) · [v3h_learn_depth](../tests/test_v3h_learn_depth.py) · [v3h_learn_pair](../tests/test_v3h_learn_pair.py) · [v3h_stream](../tests/test_v3h_stream.py) |
| v3i | [V3I_CORRIDOR](V3I_CORRIDOR.md) · [V3I_LEARN](V3I_LEARN.md) | [v3i](../results/v3i/) | 32 | [v3i_apply](../tests/test_v3i_apply.py) · [v3i_comparison](../tests/test_v3i_comparison.py) · [v3i_fusion](../tests/test_v3i_fusion.py) · [v3i_learn](../tests/test_v3i_learn.py) · [v3i_learn_stream](../tests/test_v3i_learn_stream.py) · [v3i_map](../tests/test_v3i_map.py) · [v3i_revision](../tests/test_v3i_revision.py) |
| v3j | [V3J_CORRIDOR](V3J_CORRIDOR.md) · [V3J_LEARN](V3J_LEARN.md) | [v3j](../results/v3j/) | 33 | [v3j_corridor](../tests/test_v3j_corridor.py) · [v3j_guard](../tests/test_v3j_guard.py) · [v3j_learn](../tests/test_v3j_learn.py) · [v3j_learn_cross](../tests/test_v3j_learn_cross.py) · [v3j_learn_distribution](../tests/test_v3j_learn_distribution.py) · [v3j_learn_hard](../tests/test_v3j_learn_hard.py) · [v3j_learn_results](../tests/test_v3j_learn_results.py) · [v3j_learn_sensitivity](../tests/test_v3j_learn_sensitivity.py) · [v3j_learn_shared](../tests/test_v3j_learn_shared.py) · [v3j_learn_stream](../tests/test_v3j_learn_stream.py) · [v3j_protocol](../tests/test_v3j_protocol.py) · [v3j_report](../tests/test_v3j_report.py) · [v3j_surface](../tests/test_v3j_surface.py) · [v3j_update](../tests/test_v3j_update.py) |
| v3k | [V3K_CORRIDOR](V3K_CORRIDOR.md) · [V3K_LEARN](V3K_LEARN.md) | [v3k](../results/v3k/) | 22 | [v3k_assignment](../tests/test_v3k_assignment.py) · [v3k_evidence](../tests/test_v3k_evidence.py) · [v3k_graph](../tests/test_v3k_graph.py) · [v3k_long](../tests/test_v3k_long.py) · [v3k_report](../tests/test_v3k_report.py) |
| v3l | [V3L](V3L.md) | [v3l](../results/v3l/) | 5 | [v3l](../tests/test_v3l.py) |
| v3m | [V3M](V3M.md) | [v3m](../results/v3m/) | 8 | [v3m](../tests/test_v3m.py) |
| v3n | [V3N](V3N.md) | [v3n](../results/v3n/) | 7 | [v3n](../tests/test_v3n.py) |
| v3o | [V3O](V3O.md) | [v3o](../results/v3o/) | 11 | [v3o](../tests/test_v3o.py) · [v3o_audit](../tests/test_v3o_audit.py) |
| v3p | [V3P](V3P.md) | [v3p](../results/v3p/) | 9 | [v3p](../tests/test_v3p.py) · [v3p_coverage](../tests/test_v3p_coverage.py) |
| v3q | [V3Q](V3Q.md) | [v3q](../results/v3q/) | 15 | [v3q](../tests/test_v3q.py) · [v3q_veto](../tests/test_v3q_veto.py) · [v3q_visibility](../tests/test_v3q_visibility.py) |
| v3r | [V3R](V3R.md) | [v3r](../results/v3r/) | 10 | [v3r](../tests/test_v3r.py) |
| v3s | [V3S](V3S.md) · [V3S_EVIDENCE](V3S_EVIDENCE.md) | [v3s](../results/v3s/) | 4 | [v3s](../tests/test_v3s.py) |
| v3t | [V3T](V3T.md) · [V3T_METHOD](V3T_METHOD.md) | [v3t](../results/v3t/) | 10 | [v3t](../tests/test_v3t.py) · [v3t_contract](../tests/test_v3t_contract.py) · [v3t_extra](../tests/test_v3t_extra.py) |
| v3u | [V3U](V3U.md) · [V3U_HANDOFF](V3U_HANDOFF.md) · [V3U_METHOD](V3U_METHOD.md) | [v3u](../results/v3u/) | 10 | [v3u_clock](../tests/test_v3u_clock.py) · [v3u_contrast](../tests/test_v3u_contrast.py) · [v3u_learning](../tests/test_v3u_learning.py) · [v3u_local](../tests/test_v3u_local.py) |
| v3v | [V3V_DIAGNOSIS](V3V_DIAGNOSIS.md) · [V3V_GRAPH](V3V_GRAPH.md) · [V3V_HISTORY](V3V_HISTORY.md) · [V3V_REVISIT](V3V_REVISIT.md) · [V3V_VALUE](V3V_VALUE.md) | [v3v](../results/v3v/) | 15 | [v3v_forks](../tests/test_v3v_forks.py) · [v3v_graph](../tests/test_v3v_graph.py) · [v3v_smooth](../tests/test_v3v_smooth.py) · [v3v_tube](../tests/test_v3v_tube.py) · [v3v_value](../tests/test_v3v_value.py) |
| v3w | [V3W_METHOD](V3W_METHOD.md) · [V3W_TRANSFER](V3W_TRANSFER.md) | [v3w](../results/v3w/) | 16 | [v3w_dense](../tests/test_v3w_dense.py) · [v3w_direct](../tests/test_v3w_direct.py) · [v3w_field](../tests/test_v3w_field.py) · [v3w_optics](../tests/test_v3w_optics.py) · [v3w_solve](../tests/test_v3w_solve.py) |
| v3x | [V3X_CLOCK](V3X_CLOCK.md) · [V3X_COLOR](V3X_COLOR.md) · [V3X_PRIVATE](V3X_PRIVATE.md) · [V3X_RELATED](V3X_RELATED.md) · [V3X_REPLAY](V3X_REPLAY.md) | [v3x](../results/v3x/) | 12 | [v3x_color](../tests/test_v3x_color.py) · [v3x_compact](../tests/test_v3x_compact.py) · [v3x_floor](../tests/test_v3x_floor.py) · [v3x_register](../tests/test_v3x_register.py) · [v3x_view](../tests/test_v3x_view.py) |
| v3y | [V3Y_FEEDBACK](V3Y_FEEDBACK.md) | [v3y](../results/v3y/) | 10 | [v3y_color](../tests/test_v3y_color.py) · [v3y_field](../tests/test_v3y_field.py) · [v3y_influence](../tests/test_v3y_influence.py) · [v3y_read](../tests/test_v3y_read.py) |
| v3z | [V3Z_ACTIONS](V3Z_ACTIONS.md) · [V3Z_GUARD](V3Z_GUARD.md) · [V3Z_RIDGES](V3Z_RIDGES.md) · [V3Z_STREAM](V3Z_STREAM.md) | [v3z](../results/v3z/) | 20 | [v3z_actions](../tests/test_v3z_actions.py) · [v3z_edges](../tests/test_v3z_edges.py) · [v3z_guard](../tests/test_v3z_guard.py) · [v3z_layer](../tests/test_v3z_layer.py) · [v3z_schur](../tests/test_v3z_schur.py) |

### v3a 系列

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| v3aa | [V3AA](V3AA.md) · [V3AA_REVISIT](V3AA_REVISIT.md) | [v3aa](../results/v3aa/) | 6 | [v3aa_camera](../tests/test_v3aa_camera.py) · [v3aa_interaction](../tests/test_v3aa_interaction.py) |
| v3ab | [V3AB_NATIVE](V3AB_NATIVE.md) | [v3ab](../results/v3ab/) | 7 | [v3ab_bridge](../tests/test_v3ab_bridge.py) · [v3ab_native](../tests/test_v3ab_native.py) |
| v3ac | [V3AC_GEOMETRY](V3AC_GEOMETRY.md) | [v3ac](../results/v3ac/) | 7 | [v3ac_support](../tests/test_v3ac_support.py) · [v3ac_transfer](../tests/test_v3ac_transfer.py) |
| v3ad | [V3AD_SENSOR](V3AD_SENSOR.md) | [v3ad](../results/v3ad/) | 6 | [v3ad_polish](../tests/test_v3ad_polish.py) · [v3ad_sensor](../tests/test_v3ad_sensor.py) |
| v3ae | [V3AE_SOURCE](V3AE_SOURCE.md) | [v3ae](../results/v3ae/) | 4 | [v3ae_source](../tests/test_v3ae_source.py) |
| v3af | [V3AF_CLOCK](V3AF_CLOCK.md) · [V3AF_REVIEW](V3AF_REVIEW.md) · [V3AF_SHAPE](V3AF_SHAPE.md) | [v3af](../results/v3af/) | 7 | [v3af_shape](../tests/test_v3af_shape.py) |
| v3ag | [V3AG_OPTICS](V3AG_OPTICS.md) · [V3AG_RESULT](V3AG_RESULT.md) · [V3AG_TRANSFER](V3AG_TRANSFER.md) | [v3ag](../results/v3ag/) | 3 | [v3ag_visibility](../tests/test_v3ag_visibility.py) |
| v3ah | [V3AH_CHOICES](V3AH_CHOICES.md) | [v3ah](../results/v3ah/) | 9 | [v3ah_choices](../tests/test_v3ah_choices.py) · [v3ah_inputs](../tests/test_v3ah_inputs.py) |
| v3ai | [V3AI_CORRIDOR](V3AI_CORRIDOR.md) | [v3ai](../results/v3ai/) | 4 | [v3ai_aperture](../tests/test_v3ai_aperture.py) |
| v3aj | [V3AJ_INTERVAL](V3AJ_INTERVAL.md) | [v3aj](../results/v3aj/) | 4 | [v3aj_interval](../tests/test_v3aj_interval.py) |
| v3ak | [V3AK_CAMERA](V3AK_CAMERA.md) | [v3ak](../results/v3ak/) | 3 | [v3ak_bundle](../tests/test_v3ak_bundle.py) |
| v3al | [V3AL_CHANGE](V3AL_CHANGE.md) | [v3al](../results/v3al/) | 5 | [v3al_chronology](../tests/test_v3al_chronology.py) |
| v3am | [V3AM_COLOR](V3AM_COLOR.md) | [v3am](../results/v3am/) | 3 | [v3am_consensus](../tests/test_v3am_consensus.py) |
| v3an | [V3AN_BUDGET](V3AN_BUDGET.md) | [v3an](../results/v3an/) | 5 | [v3an_budget](../tests/test_v3an_budget.py) |
| v3ao | [V3AO_REVISIT](V3AO_REVISIT.md) | [v3ao](../results/v3ao/) | 3 | [v3ao_registration](../tests/test_v3ao_registration.py) |
| v3ap | [V3AP_CLOCK](V3AP_CLOCK.md) | [v3ap](../results/v3ap/) | 0 | — |
| v3aq | [V3AQ_INTEGRATED](V3AQ_INTEGRATED.md) | [v3aq](../results/v3aq/) | 3 | [v3aq_input](../tests/test_v3aq_input.py) |
| v3ar | [V3AR_GRAPH](V3AR_GRAPH.md) | [v3ar](../results/v3ar/) | 2 | [v3ar_support](../tests/test_v3ar_support.py) |
| v3as | [V3AS_CORE](V3AS_CORE.md) | [v3as](../results/v3as/) | 4 | [v3as_core](../tests/test_v3as_core.py) |
| v3at | [V3AT_CREDIT](V3AT_CREDIT.md) | [v3at](../results/v3at/) | 3 | [v3at_credit](../tests/test_v3at_credit.py) |
| v3au | [V3AU_RAYS](V3AU_RAYS.md) | [v3au](../results/v3au/) | 10 | [v3au_rays](../tests/test_v3au_rays.py) · [v3au_revision](../tests/test_v3au_revision.py) |
| v3av | [V3AV_ANCHORS](V3AV_ANCHORS.md) | [v3av](../results/v3av/) | 3 | [v3av_anchors](../tests/test_v3av_anchors.py) |
| v3aw | [V3AW_NATIVE](V3AW_NATIVE.md) | [v3aw](../results/v3aw/) | 0 | — |
| v3ax | [V3AX_BYTES](V3AX_BYTES.md) | [v3ax](../results/v3ax/) | 5 | [v3ax_budget](../tests/test_v3ax_budget.py) |
| v3ay | [V3AY_DRIFT](V3AY_DRIFT.md) | [v3ay](../results/v3ay/) | 4 | [v3ay_profile](../tests/test_v3ay_profile.py) |
| v3az | [V3AZ_RESPONSE](V3AZ_RESPONSE.md) | [v3az](../results/v3az/) | 2 | [v3az_response](../tests/test_v3az_response.py) |

### v3b 系列

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| v3ba | [V3BA_CAMERA](V3BA_CAMERA.md) | [v3ba](../results/v3ba/) | 14 | [v3ba_commit](../tests/test_v3ba_commit.py) · [v3ba_marginal](../tests/test_v3ba_marginal.py) · [v3ba_revision](../tests/test_v3ba_revision.py) · [v3ba_scene](../tests/test_v3ba_scene.py) |
| v3bb | [V3BB_BEARING](V3BB_BEARING.md) | [v3bb](../results/v3bb/) | 5 | [v3bb_bearings](../tests/test_v3bb_bearings.py) |
| v3bc | [V3BC_ORDERED](V3BC_ORDERED.md) | [v3bc](../results/v3bc/) | 5 | [v3bc_ordered](../tests/test_v3bc_ordered.py) |
| v3bd | [V3BD_PREDICT](V3BD_PREDICT.md) | [v3bd](../results/v3bd/) | 8 | [v3bd_network](../tests/test_v3bd_network.py) · [v3bd_predict](../tests/test_v3bd_predict.py) |
| v3be | [V3BE_SURFACE](V3BE_SURFACE.md) · [V3BE_WIDTH](V3BE_WIDTH.md) | [v3be](../results/v3be/) | 6 | [v3be_ruler](../tests/test_v3be_ruler.py) · [v3be_surface](../tests/test_v3be_surface.py) |
| v3bf | [V3BF_SENSOR](V3BF_SENSOR.md) | [v3bf](../results/v3bf/) | 5 | [v3bf_censored](../tests/test_v3bf_censored.py) · [v3bf_offsets](../tests/test_v3bf_offsets.py) |
| v3bg | [V3BG_SWEEP](V3BG_SWEEP.md) | [v3bg](../results/v3bg/) | 3 | [v3bg_scene](../tests/test_v3bg_scene.py) |
| v3bh | [V3BH_PIPELINE](V3BH_PIPELINE.md) | [v3bh](../results/v3bh/) | 3 | [v3bh_pipeline](../tests/test_v3bh_pipeline.py) |
| v3bi | [V3BI_TRANSFER](V3BI_TRANSFER.md) | [v3bi](../results/v3bi/) | 0 | — |
| v3bj | [V3BJ_REGISTRATION](V3BJ_REGISTRATION.md) | [v3bj](../results/v3bj/) | 0 | — |
| v3bk | [V3BK_LANDMARK](V3BK_LANDMARK.md) | [v3bk](../results/v3bk/) | 5 | [v3bk_bundle](../tests/test_v3bk_bundle.py) |
| v3bl | [V3BL_CONTACT](V3BL_CONTACT.md) | [v3bl](../results/v3bl/) | 5 | [v3bl_contact](../tests/test_v3bl_contact.py) |
| v3bm | [V3BM_SPARSE](V3BM_SPARSE.md) | [v3bm](../results/v3bm/) | 0 | — |
| v3bn | [V3BN_ORB](V3BN_ORB.md) | [v3bn](../results/v3bn/) | 0 | — |
| v3bo | [V3BO_ANCHOR](V3BO_ANCHOR.md) | [v3bo](../results/v3bo/) | 0 | — |
| v3bp | [V3BP_RANGE](V3BP_RANGE.md) | [v3bp](../results/v3bp/) | 5 | [v3bp_range](../tests/test_v3bp_range.py) |
| v3bq | [V3BQ_PHASE](V3BQ_PHASE.md) | [v3bq](../results/v3bq/) | 4 | [v3bq_phase](../tests/test_v3bq_phase.py) |
| v3br | [V3BR_RELATIVE](V3BR_RELATIVE.md) | [v3br](../results/v3br/) | 4 | [v3br_relative](../tests/test_v3br_relative.py) |
| v3bs | [V3BS_SUBPIXEL](V3BS_SUBPIXEL.md) | [v3bs](../results/v3bs/) | 0 | — |
| v3bt | [V3BT_SYSTEM](V3BT_SYSTEM.md) | [v3bt](../results/v3bt/) | 0 | — |
| v3bu | [V3BU_RADIUS](V3BU_RADIUS.md) | [v3bu](../results/v3bu/) | 5 | [v3bu_radius](../tests/test_v3bu_radius.py) |
| v3bv | [V3BV_EXCHANGE](V3BV_EXCHANGE.md) | [v3bv](../results/v3bv/) | 4 | [v3bv_budget](../tests/test_v3bv_budget.py) |
| v3bw | [V3BW_TRANSFER](V3BW_TRANSFER.md) | [v3bw](../results/v3bw/) | 0 | — |
| v3bx | [V3BX_SCANS](V3BX_SCANS.md) | [v3bx](../results/v3bx/) | 6 | [v3bx_scans](../tests/test_v3bx_scans.py) |
| v3by | [V3BY_MIXED](V3BY_MIXED.md) | [v3by](../results/v3by/) | 6 | [v3by_mixed](../tests/test_v3by_mixed.py) |
| v3bz | [V3BZ_CDF](V3BZ_CDF.md) | [v3bz](../results/v3bz/) | 3 | [v3bz_range](../tests/test_v3bz_range.py) |

### v3c 系列

| 组 | 说明 | 结果 | 测试定义 | 测试文件 |
|---|---|---|---:|---|
| v3ca | [V3CA_OBSERVATION](V3CA_OBSERVATION.md) | [v3ca](../results/v3ca/) | 3 | [v3ca_observation](../tests/test_v3ca_observation.py) |
