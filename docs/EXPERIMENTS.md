# Experiments by report section

[Setup and datasets](../REPRODUCING.md) · [All launchers](../script_index.csv) · [Python files by run](source-map.csv)

Section numbers follow the final paper. CSV filenames retain the original study numbering.

| Report section | Code | Evidence |
| --- | --- | --- |
| 2.1–2.8 Inputs and protocol | [Resources](../scripts/P1a_download.sh), [paced input](../src/paced_tracking.py), [clock interface](../src/clock_stub.py) | [Clips and roles](../tables/Table_1b.csv), [fixed settings](../tables/Table_A1.csv) |
| 3.1 Tracker comparison | [ByteTrack and BoT-SORT](../scripts/P1a_tracker_comparison.sh), [YOLO11m](../scripts/P1a_yolo11m.sh), [Darkmyter](../scripts/P1a_darkmyter.sh), [Eagle](../scripts/P1a_eagle.sh), [image scoring](../scripts/P1a_frozen_tracking_v2.sh) | [Deadline comparison](../tables/Table_2a.csv), [timing](../tables/Table_2b.csv), [test scores](../tables/Table_03.csv) |
| 3.2 Latency and accuracy | [Stride](../scripts/P1a_fast_run.sh), [resolution](../scripts/P1a_intermediate.sh), [scheduling](../scripts/P1a_dev_tradeoff.sh), [GSR](../scripts/P1a_frozen_gsr.sh) | [Early builds](../tables/Table_5b.csv), [Deadline series](../tables/Table_4b.csv) |
| 3.3 Calibration | [Automatic fits](../scripts/P1a_auto_pitch.sh), [flow and periodic fits](../scripts/P1a_hybrid_pitch.sh), [recovery](../scripts/P1a_map_recovery.sh), [drift](../scripts/P1a_map_audit.sh) | [Errors](../tables/Table_06.csv), [map availability](../tables/Table_B3.csv) |
| 3.4 Identity | [Paired validation](../scripts/P1a_live_continuity.sh), [retrospective check](../scripts/P1a_ID_followup.sh), [appearance](../scripts/P1a_reid_dev.sh) | [Scores](../tables/Table_07.csv), [persistence](../tables/Table_08.csv) |
| 3.5 Team and formation | [TrackLab](../scripts/P1a_tracklab.sh), [validation](../scripts/P1a_tracklab_retry.sh), [team](../scripts/P1a_team.sh), [moving formation](../scripts/P1a_orientation.sh), [replication](../scripts/P1a_pair_transfer.sh) | [GS-HOTA](../tables/Table_9a.csv), [team and slot coverage](../tables/Table_11.csv) |
| 3.6 Replays and cutaways | [Gate](../scripts/P1a_broadcast_gate.sh), [cue](../scripts/P1a_replay_cues.sh), [full broadcast](../scripts/P1a_frozen_broadcast.sh), [second match](../scripts/P1a_pair_transfer.sh) | [Camera views](../tables/Table_10.csv), [inserts](../tables/Table_12c.csv) |
| 3.7 Panoramic half | [Tracking](../scripts/P1a_soccertrack_half.sh), [alignment](../scripts/P1a_m7_audit.sh), [sensitivity](../scripts/P1a_m7_sensitivity_cost.sh) | [Foot-point comparisons](../tables/Table_C3.csv), [Persistence series](../tables/Table_C4.csv) |
| 3.8 Ball | [Detector, motion and gap filling](../scripts/P1a_ball_dev.sh) | [Labelled-frame scores](../tables/Table_13.csv) |
| 4–5 Conclusions and future work | [Deadline audit](../scripts/P1a_section9.sh), [coverage gaps](../scripts/P1a_exit_test.sh) | [Timely updates](../tables/Table_B1.csv), [missed seconds](../tables/Table_B2.csv) |
