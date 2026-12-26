"""Build infofuse_qa.apkg: Anki cards for the 5-minute Q&A of the radar/lidar/GNSS fusion talk.

Run: <python with genanki> make_deck.py   (writes infofuse_qa.apkg next to this file)
Re-importing after an edit updates the cards (stable IDs and guids).
"""
from pathlib import Path

import genanki

MODEL_ID = 1735012741
DECK_ID = 1735012742

CSS = """
.card { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; font-size: 19px;
        text-align: left; color: #1d1d1f; background: #fff; max-width: 720px; margin: 0 auto; line-height: 1.45; }
.q { font-weight: 600; }
.tag { font-size: 12px; color: #888; text-transform: uppercase; letter-spacing: .05em; margin-bottom: 6px; }
ul { margin: 4px 0; padding-left: 22px; }
.nightMode .card, .night_mode .card { color: #eee; background: #1e1e1e; }
"""

MODEL = genanki.Model(
    MODEL_ID, "InfoFuse Q&A",
    fields=[{"name": "Question"}, {"name": "Answer"}, {"name": "Section"}],
    templates=[{
        "name": "Card 1",
        "qfmt": '<div class="tag">{{Section}}</div><div class="q">{{Question}}</div>',
        "afmt": '{{FrontSide}}<hr id="answer">{{Answer}}',
    }],
    css=CSS,
)

# (section tag, question, answer). Answers: say the first sentence out loud, the rest backs it up.
CARDS = [
    # ---------------------------------------------------------------- overview
    ("overview", "Summarise your project in two sentences.",
     "We fuse <b>8 4D radars, 3 lidars and GNSS</b> (12 sensors, 3 types) on a real campus recording to answer two "
     "questions: where is the vehicle (EKF ego-motion) and what moves around it (GNN + Kalman multi-object tracking). "
     "The tracks are shown as 3D boxes on the camera video."),
    ("overview", "Why do ego-motion and object tracking depend on each other?",
     "When the vehicle turns, every parked car seems to move in the sensor frame. Only with a good ego-motion "
     "estimate can we separate <b>real motion from our own</b>: it gives the expected Doppler of static points and "
     "moves detections into a fixed frame for tracking."),
    ("overview", "How many sensors and sensor types do you use?",
     "<b>12 sensors of 3 types</b>: 8 radars, 3 lidars, 1 GNSS. The camera is a <b>4th type</b>, used to display "
     "and check the results, not as a fusion input. Ego-motion uses radars 1–7, lidars and GNSS; detection uses all "
     "8 radars and the 3 lidars."),
    ("overview", "Why didn't you fuse the camera?",
     "We gave priority to a complete chain from raw data to the video. Fusing the camera would need an image "
     "detector and a careful camera-lidar calibration check (calibration is older than the data). We use it for "
     "<b>validation</b>; the next step would be camera object classes to reject false tracks."),
    ("overview", "What is technically new or non-trivial in your work?",
     "<ul><li>Instantaneous ego-velocity from the <b>Doppler of 7 radars</b> with RANSAC, no scan matching.</li>"
     "<li>One EKF where every sensor can be switched on/off, tuned with <b>NIS</b>.</li>"
     "<li>Tracker that uses the radar <b>radial speed</b> as a measurement and lidar positions in the same track.</li>"
     "<li>Lidar motion detection by a <b>free-space check</b>.</li>"
     "<li>Found real <b>calibration and clock errors</b> by comparing sensors.</li></ul>"),
    ("overview", "Why didn't you use a public dataset such as VoD with ground truth?",
     "We chose the provided recording because it has <b>more sensors</b> (8 radars all around, 3 lidars, GNSS) "
     "and the grading rewards multi-sensor fusion. The price: <b>no ground truth</b>, so we judge by cross-sensor "
     "agreement, NIS consistency and the camera video. VoD would be the next step for accuracy numbers."),
    ("overview", "Without ground truth, how do you know your results are good?",
     "Three checks: <b>sensors against each other</b> (radar vs lidar distance within 2%, filter vs GNSS), "
     "<b>statistical consistency</b> (NIS near its expected value), and <b>visual check</b> of every track on the "
     "camera video. We report agreement, not accuracy."),
    ("overview", "What are your main conclusions?",
     "<ol><li>The full chain works on real data.</li><li>For ego-motion, <b>GNSS brings the main gain</b>: it stops "
     "the drift.</li><li>For tracking, <b>radar and lidar complete each other</b>: the walking person becomes one "
     "52 s track instead of two pieces.</li><li>Checking sensors against each other finds real errors (radar 8 "
     "position, clock offsets).</li></ol>"),

    # ---------------------------------------------------------------- sync
    ("sync", "Which frame do you work in?",
     "The <b>vehicle frame</b>: origin at the centre of the rear axle, x forward, y left, z up. The calibration "
     "file gives each sensor's rotation and translation to it. For tracking we use a fixed <b>start frame</b> "
     "(vehicle pose at t = 0), reached with the EKF pose."),
    ("sync", "Which clock offsets did you find, and how?",
     "Relative to the radar: <b>lidar 0.14 s</b>, <b>GNSS 0.36 s</b>. Found by cross-correlating speed (and yaw "
     "rate for the lidar) curves over lags of ±1 s in 0.01 s steps, taking the peak. We subtract both before the "
     "filter."),
    ("sync", "How sure are you about the 0.36 s GNSS offset?",
     "Less sure than the lidar one: the correlation peak is <b>broad</b> because the speed changes slowly. It is "
     "clearest at the stop at about 62.5 s. The lidar offset is constant over the drive in both speed and yaw rate."),
    ("sync", "Why do 0.36 s matter?",
     "At 1 m/s, 0.36 s is <b>0.36 m</b> along the path, about as large as the final disagreement between the "
     "filter and GNSS. Without it the filter and GNSS would disagree for a reason that is not noise."),
    ("sync", "Could the 0.14 s lidar offset come from your ICP timestamps?",
     "We checked: the ICP velocity is stamped at the mean time of the points it used (~65 ms after the file name). "
     "The scan-time convention explains only about <b>9 ms</b>. The rest is a real clock offset, constant over "
     "the drive."),
    ("sync", "Is the calibration file trustworthy?",
     "Mostly, but it is from 9 Oct 2024 and the data from 5 Dec 2024. We found two errors from the data: "
     "<b>radar 8 x position</b> (1.27 m in the file, ~0.6 m in the data) and radar <b>mounting yaw ~1.4°</b>. "
     "We did not change the calibration; we excluded or modelled the errors."),

    # ---------------------------------------------------------------- radar-ego
    ("radar-ego", r"Explain the Doppler ego-velocity equation.",
     r"For a static point in direction \((d_x, d_y)\) seen by a radar at \((o_x, o_y)\): "
     r"\[D = -\big(d_x v_x + d_y v_y + \omega (d_y o_x - d_x o_y)\big)\]"
     r"The radar moves with \(v + \omega \times o\); a static point seems to move with the opposite velocity, "
     r"and Doppler is its projection on the line of sight. It is <b>linear in \(v_x, v_y, \omega\)</b>, so each "
     r"point gives one linear equation."),
    ("radar-ego", "Why do you need several radars to get the yaw rate?",
     "One radar only measures <b>its own velocity</b> (2 numbers) for 3 unknowns: rotation and sideways motion "
     "look the same. Radars at different positions move differently when the vehicle turns, by ω × (difference in "
     "position), so together they separate ω."),
    ("radar-ego", "How does RANSAC work in your radar ego-velocity?",
     "Take <b>3 random points</b>, solve the 3×3 system, count points whose Doppler agrees within <b>0.1 m/s</b>. "
     "Repeat <b>200 times</b>, keep the best, then refit least squares on the agreeing points (twice). Points on "
     "moving objects and reflections are rejected as outliers."),
    ("radar-ego", "Why 200 RANSAC iterations?",
     "With ~92% inliers a random triple is clean with probability 0.92³ ≈ 0.78. Even at 50% inliers (0.125 per "
     "draw), the chance that all 200 draws are contaminated is 0.875²⁰⁰ ≈ 10⁻¹². So 200 is plenty and cheap."),
    ("radar-ego", "Why RANSAC rather than plain least squares?",
     "Moving objects and multipath reflections do not follow the static-world equation. Least squares would be "
     "<b>pulled by them</b>; RANSAC finds the majority motion (the static world) and ignores the rest. The "
     "outliers are exactly what we later use to detect moving objects."),
    ("radar-ego", "What are your radar ego-velocity results?",
     "All <b>1355</b> radar cycles gave a valid estimate. On average <b>92%</b> inliers with a typical residual of "
     "<b>0.028 m/s</b>. Standing still the noise is <b>0.0015 m/s</b> on speed and <b>0.004 rad/s</b> on yaw rate."),
    ("radar-ego", "Why did you leave radar 8 out, and how did you find the problem?",
     "With radars 1–8 the total yaw was <b>−85°</b>, against <b>−107°</b> from lidar ICP. The data put radar 8 at "
     "x ≈ 0.6 m (like rear-left at 0.63 m), not 1.27 m. The ω term depends on mounting position, so a wrong x "
     "corrupts yaw rate. With radars 1–7: <b>−115°</b>, turn within <b>2°</b> of lidar (16° before); yaw-rate "
     "RMSE vs lidar 0.011 → 0.006 rad/s."),
    ("radar-ego", "Why not just fix radar 8's position in the calibration?",
     "We did not want to fit calibration parameters on the same sequence we evaluate on. Excluding one of 8 "
     "radars is the conservative choice. Re-calibrating positions and mounting yaws from data could do better, "
     "but we did not do it."),
    ("radar-ego", "If radar 8 is wrong, why do you still use it for detection?",
     "It is the only radar that sees well <b>behind the car</b>. Its x error shifts its points by ~0.65 m but "
     "changes the Doppler residual by at most <b>0.1 m/s</b>, below the 0.3 m/s motion threshold. The position "
     "error goes into the detection <b>covariance</b> for tracking."),
    ("radar-ego", "You estimate lateral velocity vy too. What is it for?",
     "A car cannot move sideways, so vy should be ~0. With radars 1–7, |vy| ≤ <b>0.10 m/s</b>. It is a <b>check "
     "of the extrinsics</b>; the EKF itself uses only forward speed and yaw rate."),

    # ---------------------------------------------------------------- lidar-icp
    ("lidar-icp", "How do you prepare the lidar scans for odometry?",
     "Merge the 3 lidars in the vehicle frame, remove the ground (RANSAC plane), keep one point per <b>0.2 m "
     "voxel</b>: ~237,000 → ~42,500 points. For ICP we keep <b>3–30 m</b> and only fairly planar points with "
     "PCA normals (10 neighbours)."),
    ("lidar-icp", "Why a 3 m minimum range for ICP?",
     "A person walks about 1.5 m to the left of the vehicle for most of the drive. A moving object would pull the "
     "alignment; the 3 m minimum removes them (they stay within ~2.1 m)."),
    ("lidar-icp", "Point-to-point vs point-to-plane ICP: why point-to-plane?",
     "The two scans never sample the same physical points. Point-to-plane only penalises distance <b>along the "
     "surface normal</b>, so a point may slide along a wall. It converges in fewer iterations and is less biased "
     "by sampling."),
    ("lidar-icp", "What is the Huber function doing in your ICP?",
     "It is quadratic for small residuals and linear beyond <b>0.05 m</b>, so wrong pairs (moving objects, "
     "new surfaces) have <b>bounded influence</b>. Solved as iteratively reweighted least squares. We also shrink "
     "the pairing distance 1.0 → 0.5 → 0.3 m from coarse to fine."),
    ("lidar-icp", "Why do you estimate only x, y and yaw in ICP?",
     "The car park is <b>flat</b>: z, roll and pitch hardly change and would add noise and cost. The EKF is 2D "
     "anyway."),
    ("lidar-icp", "What are the ICP results?",
     "<b>675</b> scan pairs, none failed, ~<b>0.76 s</b> per scan. Typical residual <b>18 mm</b>, <b>94%</b> of "
     "points within 0.1 m. Path <b>43.9 m</b> vs <b>43.0 m</b> from radar: two independent sensors within "
     "<b>2%</b>."),
    ("lidar-icp", "Why does ICP odometry drift?",
     "Each scan pair gives a small motion with a small error; integrating hundreds of them <b>adds up the "
     "errors</b>, and a heading error turns into a growing position error. Lidar ICP is noisier at 29–35 s and "
     "42–45 s, where the scene has fewer useful surfaces."),
    ("lidar-icp", "Why does the lidar give v and ω to the EKF rather than a pose?",
     "ICP measures the <b>motion between two scans</b>. Dividing by the time step gives speed and yaw rate, the "
     "same kind of measurement as the radar, so both use the same H. An integrated ICP pose would have errors "
     "correlated over time, which a KF assumes it does not have."),
    ("lidar-icp", "How did you choose the ICP parameters?",
     "A sweep on the start and the turn (7–14 s), error against the radar: voxel 0.2 m (0.1 m better but 2.5× "
     "slower), max range 30 m beats 60 m, min range 3 m, curvature filter 0.01 removed a standing speed bias. "
     "Other ICP parameters are typical values. Tuned on the same sequence."),
    ("lidar-icp", "Did you deskew the lidar scans?",
     "No. Each point has its own timestamp and a scan takes ~0.1 s; at ≤1.1 m/s the vehicle moves ≤0.1 m during "
     "a scan. Deskewing with the EKF motion is a possible improvement, but this slow sequence does not need it "
     "much."),

    # ---------------------------------------------------------------- ekf
    ("ekf", "What is the state and motion model of your ego-motion filter?",
     r"\(x = [p_x, p_y, \psi, v, \omega]^T\) with <b>CTRV</b> (constant turn rate and velocity): between two "
     r"measurements the vehicle moves on a <b>circular arc</b>. For \(|\omega| < 10^{-4}\) rad/s we use the "
     r"straight-line formulas to avoid dividing by ω."),
    ("ekf", "Why an EKF and not a linear KF?",
     "The prediction is <b>nonlinear</b>: position depends on heading through sin and cos. The EKF linearises it "
     "with the Jacobian at the current estimate (lectures L4–L5). All three measurement models are <b>linear</b> "
     "(v, ω or x, y), so the update is a standard KF update."),
    ("ekf", "Why not a UKF?",
     "The nonlinearity is mild: radar updates come every 0.05 s and the heading changes by less than half a "
     "degree in that time, so linearisation error is negligible. Measurements are linear anyway. A UKF would give "
     "practically the same result at more cost."),
    ("ekf", "Why CTRV and not a constant-velocity model?",
     "The vehicle turns by more than 90°, and radar and lidar <b>measure ω directly</b>. CTRV has ω in the state, "
     "so those measurements enter linearly; a CV model in x, y has no yaw rate to update."),
    ("ekf", "What noise values does the EKF use?",
     "Measurement (1σ): radar <b>0.025 m/s, 0.012 rad/s</b>; lidar <b>0.055 m/s, 0.012 rad/s</b>; GNSS <b>0.3 m</b> "
     "in x and y. Process: σ<sub>a</sub> 0.2 m/s², σ<sub>α</sub> 0.1 rad/s², plus a small random walk on x, y "
     "(0.015 m/√s)."),
    ("ekf", "How did you choose R and Q?",
     "R for radar and lidar = <b>std of the filter innovations</b>; the per-cycle RANSAC/ICP std is 10–50× "
     "smaller because it ignores model errors. Q from a grid (σ<sub>a</sub> 0.1–0.5, σ<sub>α</sub> 0.05–0.3) so "
     "that mean NIS ≈ 2. Final yaw changed by less than 0.2° over the grid: results are not sensitive to it."),
    ("ekf", "Your sensors run at different rates. How do you synchronise them in the filter?",
     "No resampling: after subtracting the clock offsets, all measurements are put in <b>time order</b>. For each "
     "one we predict to its timestamp and update with that sensor's H and R. Online this would need a short "
     "buffer for late measurements."),
    ("ekf", "How do you bring GNSS into the filter's frame?",
     "Lat/lon → local east/north metres around the first good fix. We drop the first <b>19 s</b> (no fix until "
     "11.4 s, then jumps of metres). The next fixes (≥3 s and ≥2 m of travel) estimate the <b>rotation and "
     "shift</b> between frames with a least-squares rigid fit (Kabsch). From <b>25.2 s</b> on GNSS corrects "
     "the position."),
    ("ekf", "Why don't you use the GNSS heading or speed?",
     "The GNSS heading is about <b>18° off</b> the driving direction on the straight part and unreliable at low "
     "speed; speed is 0 before the first fix. We use only x, y. About 1 in 6 rows repeats the previous position "
     "and is dropped."),
    ("ekf", r"What is NIS and what value do you expect?",
     r"Normalised innovation squared: \(\epsilon = \nu^T S^{-1} \nu\), innovation \(\nu = z - H\hat{x}\), "
     r"\(S = HPH^T + R\). If the filter is consistent it is \(\chi^2\) with <b>dim(z)</b> degrees of freedom, "
     r"so the mean should be <b>2</b> for our 2-D measurements (lecture L3)."),
    ("ekf", "What NIS values did you get, and what do they mean?",
     "Radar <b>1.92</b>, lidar <b>2.09</b>, GNSS <b>1.64</b> (ideal 2). Radar and lidar are consistent; GNSS is "
     "slightly cautious (R a bit large). Caveat: radar and lidar were <b>tuned on this sequence</b>, so this "
     "shows a coherent tuning, not proof of accuracy."),
    ("ekf", "NIS vs NEES: why only NIS?",
     "NEES compares the <b>state error</b> with P and needs the true state, i.e. ground truth, which we do not "
     "have. NIS only needs the measurements, so it is the consistency test available on real data."),
    ("ekf", "Tell us about the bug you found with NIS.",
     "GNSS stayed <b>0.55 m behind</b> the fused track, GNSS NIS <b>5.3</b>. Position uncertainty only grew "
     "through v and yaw, both pinned by the 20 Hz radar, so the filter kept a 3–7 cm position std and "
     "<b>ignored GNSS</b>. A small random walk on x, y (0.015 m/√s) fixed it: GNSS NIS 1.6, gap 0.15 m. "
     "Radar/lidar NIS could not show it: they only see v and ω."),
    ("ekf", "Why do you use the Joseph form of the covariance update?",
     "P = (I − KH) P (I − KH)ᵀ + K R Kᵀ stays <b>symmetric and positive definite</b> despite rounding errors, "
     "which matters with thousands of updates at 20 Hz."),

    # ---------------------------------------------------------------- ego-results
    ("ego-results", "Read your sensor-combination table in one sentence.",
     "<b>GNSS stops the drift</b> (final 2σ along x from ≥1 m to 0.12 m); with GNSS on, <b>one motion sensor is "
     "enough</b>: radar, lidar or both give 0.37–0.38 m RMSE to GNSS. The second motion sensor brings "
     "redundancy, not precision."),
    ("ego-results", "Your fused filter has 0.38 m RMSE. Is that its accuracy?",
     "No, careful: GNSS is an <b>input</b> of that filter, so RMSE to GNSS is not an independent test. It is "
     "<b>agreement with GNSS</b>. GNSS-only has the lowest RMSE (0.15 m) because it is compared with its own "
     "measurements, jumps included."),
    ("ego-results", "What is the difference between your two RMSE columns?",
     "The first uses <b>one GNSS alignment</b>, taken from the all-sensor filter. The second rotates and shifts "
     "GNSS to fit <b>each track</b> separately, so it compares only the <b>shape</b> of the path, not its "
     "orientation."),
    ("ego-results", "Without GNSS, which is better, radar or lidar?",
     "Radar: 0.89 m vs lidar 2.46 m with the common alignment, but that is <b>not fully fair</b>: the alignment "
     "comes from a filter whose heading is close to the radar's. Shape only (fitted column): radar 0.35 m, lidar "
     "0.44 m, radar + lidar 0.34 m."),
    ("ego-results", "Why doesn't adding the lidar to radar + GNSS improve the result?",
     "With GNSS, position is limited by GNSS (0.3 m noise) and the radar already gives v and ω very precisely. "
     "The lidar mostly agrees with the radar, so it brings <b>redundancy</b>: it would carry the filter if the "
     "radar failed."),
    ("ego-results", "Radar says −115°, lidar −107°. Which heading is right?",
     "We <b>cannot tell</b>: GNSS becomes usable only after most of the turn, and GNSS-only heading swings "
     "between −95° and −140°. The fused filter ends at −113°, closer to the radar (smaller R). An inertial "
     "sensor, GNSS from the start, or aligning to a map would settle it."),
    ("ego-results", "Is the filter's covariance realistic without GNSS?",
     "About right for the radar: radar only, final 2σ ±1.1 m vs 0.9 m RMS from GNSS. Still <b>too small for the "
     "lidar</b> (±1.7 m vs 2.5 m): ICP errors are partly systematic, not white. It is a rough check, since GNSS "
     "is placed with the all-sensor alignment."),
    ("ego-results", "What would happen during a GNSS outage?",
     "We did not simulate one. The no-GNSS runs show what to expect: radar only ends <b>0.9 m RMS</b> from GNSS "
     "over the 43 m drive, with a final 2σ of ±1.1 m, so the filter dead-reckons and its covariance grows. "
     "GNSS pulls it back when it returns. A GNSS-outage experiment is on our not-done list."),

    # ---------------------------------------------------------------- detection
    ("detection", "How do you find moving points in the radar data?",
     "<b>Doppler residual</b>: from the ego-velocity we know the Doppler a static point would have. Measured "
     "minus expected = the object's own radial speed. Above <b>0.3 m/s</b> the point is moving. Example: we drive "
     "0.8 m/s towards a point and measure −4.8 m/s; static would be −0.8, so it approaches at 4 m/s."),
    ("detection", "Why 0.3 m/s as the motion threshold?",
     "Well above the ego-velocity residual noise (~0.03 m/s) and the radar 8 Doppler error (≤0.1 m/s), so static "
     "points are rarely flagged. Cost: the walking person (radial 0.3–0.7 m/s) is detected in only <b>~40%</b> of "
     "cycles."),
    ("detection", "How do you find moving points in the lidar data?",
     "A <b>free-space check</b>: for each point we ask whether the scan <b>1 s earlier or later</b> saw "
     "<b>through</b> that place (range image, 0.5° cells, 0.3 m margin), using the EKF pose to align the scans. "
     "If so, the place was empty then, so the object moved. If no scan saw the place, we do not decide."),
    ("detection", "Why ±1 s for the lidar free-space check?",
     "A person at 0.7 m/s must have <b>left its place</b> to be detected; 1 s gives 0.7 m, more than the margin. "
     "Checking both earlier and later catches objects moving into or out of a place."),
    ("detection", "How do the lidar avoid flagging edges of parked cars as moving?",
     "The range image keeps the <b>nearest return over each cell and its neighbours</b>, so small pose or "
     "calibration errors at object edges do not look like free space. Clusters larger than 4 m, flatter than "
     "0.25 m, or less than 70% moving inside their box are dropped: an object moves as a whole."),
    ("detection", "How do you turn moving points into detections?",
     "<b>DBSCAN</b>: radar on (x, y, radial speed) with 1.2 m radius, 4 points; lidar on (x, y) with 0.6 m, "
     "10 points. Each cluster becomes one detection: radar gives x, y and radial speed, lidar x and y. Max range "
     "radar 50 m, lidar 40 m."),
    ("detection", "Why DBSCAN?",
     "No need to know the number of objects, handles any shape, and labels isolated points as <b>noise</b>. "
     "Adding radial speed to the radar features separates two objects at the same place moving differently."),
    ("detection", "What are the radar ghost points and how do you remove them?",
     "A large metal object close by (the cart) creates a <b>tail of multipath points behind it</b>, up to 50 m "
     "long, same line of sight and Doppler. We drop detections behind a close one (<8 m) within 12° and 0.6 m/s "
     "of it."),
    ("detection", "How many detections, and how good are they?",
     "Radar <b>1806</b> in 984 of 1355 cycles, follows scooters and the cart to ~50 m. Lidar <b>1396</b> in 592 "
     "scans, sees the person much more regularly. About <b>13%</b> of lidar detections are false: wall strips, "
     "parked-car edges, bushes."),
    ("detection", "Can your lidar detection run in real time?",
     "No: the free-space check needs a scan from <b>1 s in the future</b>, so it works offline. Fix: check against "
     "a <b>free-space map built from past scans</b> only."),

    # ---------------------------------------------------------------- tracking
    ("tracking", "What model does each tracked object have?",
     "State (x, y, v<sub>x</sub>, v<sub>y</sub>) over the ground in the fixed start frame, <b>constant velocity</b> "
     "with white-noise acceleration (q = 1 m²/s³). A <b>linear KF</b> per track."),
    ("tracking", "Why track in a fixed start frame, not in the vehicle frame?",
     "In the vehicle frame our own turning would make objects swing around and break the constant-velocity "
     "assumption. In the start frame only the <b>objects' own motion</b> remains. The EKF pose moves each "
     "detection there."),
    ("tracking", "The radar measures radial speed. Isn't that a nonlinear measurement?",
     "Strictly vr = u·v with u the unit line of sight, which depends on position. We take <b>u from the detection "
     "itself</b> (the measured direction), so vr is <b>linear in the velocity</b> and the radar measurement "
     "(x, y, vr) is linear. That is why a linear KF suffices."),
    ("tracking", "How do you initialise a new track's velocity?",
     "From a radar detection: velocity = vr·u along the line of sight (σ 0.3 m/s), unknown across it "
     "(σ 3 m/s). From a lidar detection: zero velocity with σ 3 m/s on both axes."),
    ("tracking", "Explain your gating.",
     "A track-detection pair is allowed only if the Mahalanobis distance d² = νᵀS⁻¹ν is below the "
     "<b>χ² 99%</b> threshold (lecture L9): 11.3 for radar (3-D: x, y, vr), 9.2 for lidar (2-D). A true detection "
     "falls outside only 1% of the time."),
    ("tracking", r"Why is your association cost \(d^2 + \ln|S|\) and not just \(d^2\)?",
     r"\(d^2 + \ln|S|\) is (twice) the <b>negative log-likelihood</b> of a Gaussian. With \(d^2\) alone, a very "
     r"uncertain track (large S) gets small distances and steals detections; \(\ln|S|\) penalises uncertain "
     r"tracks."),
    ("tracking", "What is GNN and how do you solve it?",
     "Global nearest neighbour: at each scan pick the <b>set of pairs with the lowest total cost</b>, each "
     "detection to at most one track (lectures L10–L11). Solved exactly with the <b>Hungarian algorithm</b> "
     "(scipy linear_sum_assignment); gated-out pairs get a huge cost."),
    ("tracking", "GNN vs JPDA vs MHT?",
     "<ul><li><b>GNN</b>: one hard best assignment per scan. Cheap; fails when objects are close.</li>"
     "<li><b>JPDA</b>: soft update with all gated detections, weighted by association probabilities. Better in "
     "clutter with close targets.</li><li><b>MHT</b>: keeps several hypotheses over time and decides later. Best "
     "but expensive.</li></ul>Here objects are few and well separated, so GNN works."),
    ("tracking", "What are your track management rules and why?",
     "<ul><li><b>Confirm</b> after 8 detections in 1 s (radar + lidar together): ghosts rarely repeat that "
     "often.</li><li>Only after <b>1 m</b> of travel: false detections on walls do not travel.</li><li>No new "
     "track within <b>3 m</b> of a confirmed one: the 2.7 m cart could create several.</li><li><b>Delete</b> "
     "after 2.5 s without detections: bridges the ~2 s a crossing scooter has no radial speed (1.5 s split it)."
     "</li></ul>"),
    ("tracking", "How exactly are radar and lidar fused in the tracker?",
     "<b>Centralised, detection-level fusion</b>: radar and lidar detections update the <b>same track</b>, one "
     "after the other in time order, each with its own H and R. Radar adds position + radial speed, lidar a more "
     "precise position. No track-to-track fusion, so no cross-covariance problem."),
    ("tracking", "How do known calibration errors enter the tracker?",
     "In the radar measurement covariance: R = 0.3² I + (radar 8 x error × share of radar 8 points)² along x + "
     "(range × 1.5° bearing error)² across the line of sight, plus length²/12 along the line of sight for the "
     "cluster extent. The filter <b>trusts radar less where it is known to be biased</b>."),
    ("tracking", "Your tracker NIS is 0.67 (expected 3) and 0.49 (expected 2). Is that a problem?",
     "It means the tracker is <b>cautious on purpose</b>: we enlarged R to cover <b>constant calibration "
     "errors</b> (bearing offset, radar 8 position), which do not behave like random noise. Lidar σ 0.3 m covers "
     "seeing only the visible side of an object. Price: slightly less smoothing; benefit: robust association."),
    ("tracking", "Why no IMM?",
     "IMM mixes several motion models (e.g. CV and coordinated turn) with switching probabilities, good for "
     "manoeuvring targets. Here a CV model with <b>moderate process noise</b> already followed the turns in this "
     "sequence, so we gave priority to a complete chain. It is our first item for future work."),
    ("tracking", "Do you propagate the ego-pose uncertainty into the tracker?",
     "No. What matters for a track is the pose error over its lifetime (seconds), which is small compared with "
     "the 0.3 m detection noise. For far objects a heading error matters more (1° at 40 m ≈ 0.7 m), so adding "
     "pose uncertainty to R would be a refinement."),
    ("tracking", "What happens when a tracked person stops?",
     "We only detect <b>moving</b> objects: no radial speed and no free space means no detections, so the track "
     "coasts on prediction and is deleted after 2.5 s. Tracking stopped objects would need a static-object "
     "detector, e.g. from the camera."),
    ("tracking", "How did you choose the tracker thresholds? Isn't that overfitting?",
     "They were chosen on <b>this same sequence</b>, there is no second drive, and we say so. Each one has a "
     "physical reason (cart length, scooter crossing time, walking speed), which limits the risk. A second "
     "recording or a labelled dataset is needed to confirm them."),

    # ---------------------------------------------------------------- fusion-results
    ("fusion-results", "Where does fusion clearly help in tracking?",
     "The <b>walking person</b>: radar only gives 2 pieces (21.0–38.5 s, 50.7–63.4 s), lidar only 2 pieces "
     "(11.1–35.6 s, 42.0–62.7 s), radar + lidar <b>one track 11.1–63.4 s</b>. The gaps fall at different times, "
     "so together they keep one ID for 52 s."),
    ("fusion-results", "Give an example where the radar beats the lidar.",
     "The <b>metal cart</b>: the lidar stops at its 40 m limit, the radar follows to ~50 m. Fused: one track "
     "6.4–28.0 s; radar alone also made a duplicate."),
    ("fusion-results", "Overall tracking numbers: radar vs lidar vs fused?",
     "Confirmed tracks <b>11 / 8 / 13</b>; longer than 5 s 9 / 6 / 8; shorter than 2 s 1 / 1 / 3; total tracked "
     "time <b>117 / 107 / 147 s</b>. Fusion gives 25% more tracked time than radar alone."),
    ("fusion-results", "Fusion gives more tracks. Isn't that better?",
     "Not necessarily: fusion also <b>collects the false detections of both sensors</b>. Of 13 fused tracks: "
     "<b>7 real</b> (person, cart, 3 scooters, 2 far objects), <b>3 very probably false</b> (#28 radar ghost, #43 "
     "almost only lidar, #143 radar reflection), <b>3 too short</b> to judge (< 1 s)."),
    ("fusion-results", "How would you reduce the false tracks?",
     "Stricter confirmation (e.g. require both sensors), or <b>object classes from the camera</b>. Also a radar "
     "ghost model for the remaining reflections."),

    # ---------------------------------------------------------------- video
    ("video", "How do you draw a track on the camera image?",
     "<ol><li>Interpolate track position and velocity at the frame time.</li><li>Move it from the start frame to "
     "the current vehicle frame with the EKF pose.</li><li>Box: centre at the position, oriented along the "
     "velocity, length from lidar clusters, width 0.8 m, height 1.7 m fixed.</li><li>Project the 8 corners with "
     "the camera calibration including distortion; draw ID and speed.</li></ol>"),
    ("video", "Which camera and why only one?",
     "The <b>60° front-right</b> camera: a pinhole model (the 120° ones are fisheye), looking forward, ~54° "
     "horizontal view, ~17 Hz, 3840×2160. Each camera is an ~11 GB raw zip, and one forward view is enough to "
     "check the tracks; side and rear objects appear in the view from above."),
    ("video", "Why are some boxes shifted to the left?",
     "The radar mounting yaws in the calibration are ~<b>1.4°</b> off: 0.25 m at 10 m, 0.7 m at 30 m. At 27 s the "
     "box of the distant cart falls almost beside it. We know the error and left it visible on purpose rather "
     "than fit a correction on our only sequence."),
    ("video", "Why do some boxes stay without any measurement?",
     "A track is drawn while the filter only <b>predicts</b>: more than 0.5 s in 16 stretches, at most 2.4 s, "
     "mainly #28 and #143. Coasting is what lets a scooter keep its ID through a gap; the price is that a false "
     "track also lives longer."),

    # ---------------------------------------------------------------- limits
    ("limits", "What are the main limitations?",
     "<ul><li>Radar mounting angles wrong: detections 1.4° too far left.</li><li>~<b>8° heading</b> difference "
     "between radar and lidar.</li><li><b>3 of 13</b> confirmed tracks very probably false.</li><li>Lidar "
     "detection needs a scan 1 s ahead: not real time.</li><li><b>One sequence, no ground truth</b>: thresholds "
     "chosen on the same data, no accuracy figures.</li></ul>"),
    ("limits", "What did you choose not to do?",
     "Compare motion models (CV, coordinated turn, IMM), simulate a GNSS outage, and use JPDA. We gave priority "
     "to a <b>complete chain from raw data to the video</b>."),
    ("limits", "Could your system run in real time?",
     "Radar ego-velocity, the EKF and the tracker are cheap and causal. Not yet: ICP takes ~0.76 s per scan in "
     "Python (scans every 0.1 s) and the lidar free-space check uses a future scan. Fixes: C++/GPU ICP and a "
     "free-space map from past scans."),
    ("limits", "How would you get real accuracy numbers?",
     "Run the same pipeline on a <b>labelled public dataset</b> such as View-of-Delft (4D radar, lidar, camera, "
     "3D boxes) for detection/tracking metrics, or record with an RTK-GNSS/INS reference for ego-motion."),
    ("limits", "Would your tracker work in dense traffic?",
     "Not as is. GNN makes one hard decision per scan; with many close objects <b>JPDA or MHT</b> would be safer, "
     "and the 3 m birth gap would merge neighbouring objects. We cannot claim results for dense traffic."),
    ("limits", "Why not use a deep-learning detector?",
     "No labels for this recording to train or evaluate it, and the course focus is model-based fusion. Our "
     "detections come from physics (Doppler, free space), which needs no training data. A learned detector, "
     "trained e.g. on VoD, could replace the clustering step."),
    ("limits", "With two more weeks, what would you do first?",
     "<ol><li>Recalibrate radar positions and mounting yaws from the data.</li><li>IMM for turning scooters and a "
     "GNSS-outage experiment.</li><li>Camera detections as a fusion input to reject false tracks.</li></ol>"),

    # ---------------------------------------------------------------- numbers
    ("numbers", "Key facts of the recording?",
     "One sequence, <b>~68 s</b>, 5 Dec 2024, SJTU Minhang car park. Stands 3 s, turns right by >90°, drives "
     "straight, stops at ~62 s. <b>~43 m</b>, never above <b>1.1 m/s</b>. Moving: 3 scooters, a metal cart, a "
     "person ~1.5 m to the left, 2 far objects."),
    ("numbers", "Sensor rates and data sizes?",
     "Radar <b>20 Hz</b>, ~1100 points per cycle (radars 1–7). Lidar <b>10 Hz</b>, ~237,000 points per merged "
     "scan. GNSS ~5 Hz, irregular. Camera ~17 Hz, 3840×2160."),
    ("numbers", "Quick numbers: radar cycles, ICP pairs, detections, video frames?",
     "<b>1355</b> radar cycles, <b>675</b> ICP scan pairs, <b>1806</b> radar and <b>1396</b> lidar detections, "
     "<b>13</b> fused tracks, video <b>1126</b> frames / 66 s."),

    # ---------------------------------------------------------------- team
    ("team", "Who did what in your group?",
     "Planned split (README): <b>Person A</b> radar, GNSS, Kalman filter, tracking; <b>Person B</b> lidar, "
     "cameras, videos. Say who is who and how you checked each other's work."),
]


def build(out=Path(__file__).with_name("infofuse_qa.apkg")):
    deck = genanki.Deck(DECK_ID, "InfoFuse Q&A")
    for section, q, a in CARDS:
        deck.add_note(genanki.Note(model=MODEL, fields=[q, a, section], tags=[section],
                                   guid=genanki.guid_for("infofuse-qa", q)))
    genanki.Package(deck).write_to_file(out)
    return out, len(CARDS)


if __name__ == "__main__":
    path, n = build()
    print(f"{n} cards -> {path}")
