# P1-a evidence review

The programme brief on pages 7–8 sets the research objectives. Section 9 on page 17 states the project-wide working norms. Instructor guidance permits a clock stub, uses SoccerNet clips as the primary evaluation and accepts fixed-camera footage for supplementary long-term behaviour. The research objectives do not determine the grade individually.

## Findings and scope

| Question | Evidence | Limitation |
| --- | --- | --- |
| Can the system accept 25 fps on one consumer GPU? | Chelsea–Burnley ran for 67,500 inputs at 25 Hz on one RTX 4070 Ti SUPER. Local delay was 69.69 ms at p95 and 205.32 ms at maximum. Zero records exceeded two seconds. Tables 4b and B1 show deadline sensitivity. | The source was a paced file. A record may be empty and the measurement ends at local flush. |
| Can a consumer rely on ten updates every second? | The frozen GSR run reached this level in 1,385/1,470 seconds. On the later Chelsea–Burnley live centre view it reached 1,104/1,125. | The first count missed 85 seconds. The second missed 21. Neither guarantees ten visible players in each update. |
| How well did tracking work? | The 49-clip image evaluation yielded HOTA 50.06 and IDF1 56.26. Equal-clip pitch F1 and IDF1 at two metres were 82.78 and 53.87. Full GS-HOTA was 16.693 with unknown jerseys. | The same footage appears in both benchmarks. They address different measures. Three test games limit generalisation. |
| Were player identities stable? | On 44 further validation clips, player and goalkeeper IDF1 rose from 53.752 to 54.774 using Combo. Agreement after ten seconds rose from 42.592% to 44.359% among matched endpoints. | Both ends had to be matched. The 49-clip follow-up was retrospective. The fixed-camera M7 half showed fragmentation and no eligible re-entry. |
| Did the role change help? | Across 1,320 seconds, the ten-role criterion rose from 735 to 944 seconds. Changes per 100 shared links increased from 2.561 to 2.657. | Broad coverage improved. At least one role was available at the target rate in the same 1,298 seconds for each method. No independent real role annotations were available. |
| Did the replay filter work? | There were no box or position emissions on 4,953 labelled replay frames or 549 staff frames across the two Chelsea–Burnley windows. The later cut detector matched 71/109 reference boundaries. | The graphic came from the same match. Side-view positions survived on only 151/523 development frames. On a second game, 614/1,500 controlled repeated frames emitted positions. Natural replay transfer is unresolved. |
| Did extra map reuse solve outages? | Under shared timing, extending the limit from 50 to 250 frames raised 323/330 to 330/330 seconds with ten player or keeper updates. | One clip supplied every extra frame. The largest frame-median disagreement with a fresh fit in forced outages was 39.94 m. No independent accuracy measurement justified changing the frozen limit. |
| Is the baseline study complete? | A common five-clip detector and tracker comparison and five-clip offline TrackLab comparison explain the speed and quality trade-offs. Tables 2a, 2b and 9a distinguish runtime and accuracy. | Private lab footage and exact replication of the tactical-camera study were unavailable. TrackLab used whole-tracklet information. The real-time and offline tasks have different constraints. |
| What happened to the ball? | The strongest development rule achieved 24.85 F1 on labelled frames. Its longest gap was 19.44 seconds. | Ball positions were excluded from the player stream. Physics-based state estimation remains separate work. |
| Is cost documented? | The paced half used 2,700.010 seconds. Linear projection gives about 1.50 machine-hours per 90 minutes, or 1.50 times the actual hourly price. | No invoice or power measurement was available. |

## Section 9 interpretation

The benchmark labels are external to this project’s predictor but share the source video. They quantify agreement with the published annotations. They do not establish the independent physical validation requested in Section 9. The independent variables in the synthetic experiments were fixed before simulated observations were corrupted. The second-broadcast insert times were fixed before tracking. These controls answer narrow questions and cannot certify real match accuracy.

For causal use from the first frame, the replay cue must already exist before the match starts. Chelsea–Burnley used a graphic extracted from its own minutes 4–7. Crystal Palace–Arsenal reused it unchanged. The latter test removed that look-ahead while retaining uncertainty about natural replay labels.

The full S0.1 service, an annotated broadcast half with verified re-entries, expert tactical labels and an independent player-position source remain unavailable. There is no claim that every objective was met. The primary benchmark values remain unchanged after the follow-up analyses.
