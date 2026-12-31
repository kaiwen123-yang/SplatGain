#import "design.typ": *
#show: setup
#block(above:0pt,below:6pt)[
  #set par(justify:false,leading:.34em)
  #text(size:24.5pt,weight:"bold")[Camera and surface competition in\ RGB-D Gaussian mapping]
  #v(5pt)
  #text(font:sans,weight:"bold",size:9.5pt,fill:teal)[An empirical study of speed, surface recovery and damage on revisits]
]
#note[
  *Abstract.* A robot revisiting an object should preserve its boundary and the free space behind it. We study how camera error, an inaccurate Gaussian and a missing surface compete to explain the same RGB-D observation. SplatGain builds two layers of anisotropic Gaussians and learns edits with a six-block Transformer. Across four TUM recordings, a version with shape correction, directional colour and one-recording prefetch improves 10 cm accuracy from 66.00% to 83.37% over retained-frame GOFusion. The ratio of median workstation times is 12.43× in seven screened pairs. Visible-surface F1 within 5 cm rises from 59.30% to 69.91% on those same files. Peak GPU memory rises and SSIM falls. With two-exposure pose refinement a new batch comparison yields 8.65×. A fresh process for each recording gives 4.19× by total time. A new synthetic room exposes a reversal of 2 cm accuracy when depth noise is added. Foreground edits can restore a thin object while blocking its background. Ordinary attention and analytical controls still challenge the specific learned interaction.
]
#grid(columns:(1fr,1fr),gutter:7pt,
  [#image("../../../results/v8/figures/matched_surface.png",width:100%)],
  [#image("../../../results/v8/figures/matched_chair.png",width:100%)])
#caption(1)[Two desk2 views from the first same-resolution run. Top rows show the reference, GOFusion and our protected editor. Below, green marks healed readings and red marks new damage. In each depth panel, blue denotes too far, orange too near, purple missing and muted teal correct. Counts use the original 640 × 480 rendering. #evidence("matched_plates.csv","Position and counts")]
#twin[
  #topic[Why check a map twice?]
  A nearby Gaussian can explain a desk edge while hiding the wall immediately behind it. A camera translation can create the same image residual. Moving every point that disagrees with the sensor may improve the current view while corrupting a later one. A dependable map update must survive the change in viewpoint.

  Figure 1 illustrates both outcomes. At view 15, the protected map repairs 105,793 depth readings and damages 1,448 relative to the external reconstruction. At view 4, it repairs 32,373 and damages 62,842. An average across views conceals both the magnitude and the location of these changes.
][
  #topic[Three empirical questions]
  We ask if a shared pose and map solve improves the delivered map beyond simpler networks, if a complete system improves geometry and appearance under measured resource limits, and if a revisit clears false surfaces while retaining thin structures.

  The same configuration must support a system claim. We distinguish the fast TUM deployment, the offline corridor fit and the object experiment throughout. The measurements support a workload-specific throughput result. They leave single-board operation and deployment on an independently revisited physical site open.
]
#endline[*Reading guide.* Pages 2–15 establish earlier controls. Pages 16–24 test colour, resolution and support. Page 25 pairs timing and 3D metrics. The final experiments test camera error, thin surfaces and transfer. #link(repo+"/releases/tag/iros-v8-film-20261231")[Video of Fig. 1] · #evidence("film_views.csv","Per-view counts")]
#pagebreak()
#title("01")[What a conflicting ray can tell the mapper]
#twin[
  #topic[From a sensor frame to an edit]
  The raw TUM path begins with paired RGB and depth frames. A sparse feature tracker estimates image motion, then refines these estimates with depth correspondences. A compact constructor lifts the registered depth samples, creates anisotropic surface elements and tests their visibility. A second group proposes extra Gaussians from the available writing views. Our system obtains no trajectory, map or proposals from the external reconstruction.

  In a writing camera, one tile can contain both a previously mapped surface and a newly measured one. We select an existing centre and a candidate using depth, projected distance and opacity. We sample the observation near the midpoint of the two projected centres. A pairing is approximate, particularly at a silhouette. Its effect is tested after committing all edits.

  Each group of 64 pairs contains observations from one camera. The 48 input features describe surface orientation, scales, opacity, colour, geometric support in other views, local slope and separation. The model also receives the normalized depth residual, the depth separation of the proposals and six local pose derivatives.

  #topic[Competing explanations]
  Write $r_i$ for the observation minus the old depth and $b_i$ for the candidate minus the old depth. We scale both by 6 cm and clip at ten units in magnitude. A local surface normal and point yield a pose row $J_i$. Translation and rotation units are 4 cm and 0.02 rad.

  For positive weights $w_i$, stiffnesses $lambda_i,mu_i$, candidate prior $p_i$ and positive definite damping $D$, we minimize the following local energy over camera increment $xi$, compliant old surface $y_i$ and coefficient $u_i$ of a competing surface.
][
  #topic[What the model estimates]
  A six-block Transformer with width 768 and 12 heads predicts the weights, priors and damping twice. The first solve returns the camera response, local edits, residual, observation leverage and conditional influence to the network. The second produces the joint state used by the map writer. Site-level errors are not available at inference.

  Set $gamma_i=(w_i^(-1)+lambda_i^(-1)+b_i^2/mu_i)^(-1)$ and $a_i=r_i-b_i p_i$. With $Gamma="diag"(gamma)$, define $H=D+J^top Gamma J$. Eliminating local variables gives
  $ xi = H^(-1) J^top Gamma a, $
  $ q_i = gamma_i (a_i - J_i xi), $
  $ y_i = q_i / lambda_i, quad u_i = p_i + b_i q_i / mu_i. $
  A low-cost alternative weakens a ray's constraint on camera motion. The unconstrained coefficient may leave the unit interval. The writer limits actions before editing physical parameters.

  The damped influence matrix $C=Gamma^(1/2) J H^(-1) J^top Gamma^(1/2)$ gives a conditional deleted residual $(a_i-J_i xi)/(1-C_(i i))$. We test a signed bias proportional to $C_(i j) tanh(b_i) tanh(b_j)$, clipped before entering attention. The bias is a hypothesis about transport between rays. Its importance can be checked by removing only that path.

  #topic[How actions reach the file]
  A bounded head converts motion and competition into centre, tangent-scale, opacity and colour increments. We combine proposals by physical Gaussian ID. Uncovered points remain in the field. The model does not predict a query depth image.
]
#note[
  $ E = 1/2 xi^top D xi + 1/2 sum_i [w_i (r_i-J_i xi-y_i-b_i u_i)^2 + lambda_i y_i^2 + mu_i (u_i-p_i)^2]. $
  The equation linearizes a fixed correspondence. A change in visibility, ordering or association can invalidate the prediction. We therefore score the quantized map again after rendering.
]
#topic[Identifiability]
A single ray gives one constraint on eight variables. For a proposed displacement of the camera, a compensating old-surface change can reproduce the same residual. Positive damping yields a unique numerical solution, but this solution depends on the prior. Independent bearings and cross-view support constrain the ambiguity. We test the actual dependence on those relations by reassigning messages or physical actions while preserving their marginal values.
#endline[#link(repo+"/blob/"+frame+"/src/splatgain/v8_schur.py")[Joint operator] · #link(repo+"/blob/"+frame+"/src/splatgain/v8_rendered.py")[Gaussian writer] · #link(repo+"/blob/"+frame+"/tests/test_v8_schur.py")[Numerical tests]]
#pagebreak()
#title("02")[Which observations can influence a map?]
#twin[
  #topic[Separating a map from its renderer]
  We store each Gaussian as three quantized centre coordinates, a compressed unit quaternion, three half-precision scales, opacity and RGB. Each record occupies 20 bytes. Each group has bounds, a count and a checksum. The two-group container uses a four-byte size field. A reader can render the file from a camera after the mapping process exits.

  The per-ray weight of point $i$ is $w_i=alpha_i product_(j<i)(1-alpha_j)$ in depth order. We compare a single composited expected depth with two separate projections of the same primitives. In the latter, we read the candidate layer when its accumulated opacity reaches 0.5 and retain the base otherwise. In the fast path, switched pixels receive a fixed 35% contribution from the uncovered candidate colour after removing the constant background. We report changes to this rule separately.

  If two surfaces lie $d$ apart and the normalized near contribution is $p$, a weighted average misses both by more than $tau$ when
  $ d>2 tau, quad tau/d < p < 1-tau/d. $
  This failure requires neither a missing primitive nor a registration error. The inequality motivates a matched-file control on a real revisit.

  #topic[Optimizing the exposed surface]
  For opacity $alpha_j$ in layer $j$, let $p_j$ be a logistic relaxation of the 0.5 threshold with width 0.065. Write $w_1=p_1$, $w_0=(1-p_1)p_0$ and $m=(1-p_1)(1-p_0)$. Our offline loss adds $1.75m$ to the weighted sum of the individual depth costs. The control penalizes the average depth instead. Both use the same colour target and update schedule.
][
  #topic[Depth and colour scores]
  A reading is correct at 10 cm when the predicted axial depth is positive and agrees with the reference to within 0.10 m. The remaining valid reference locations are missing, too near or too far. The 2 cm score tests smaller errors. We report corrections and newly damaged readings relative to a named baseline. For any pair with matched support, the difference in correct counts equals repairs minus damage.

  PSNR uses the summed squared error over all output channels of a sequence. SSIM uses an 11-pixel Gaussian window and LPIPS uses SqueezeNet. Colour comparisons include the full image. An output with missing geometry cannot suppress its colour error by dropping pixels.

  #topic[Data and model access]
  We fit the general updater on 60 overlapping windows from three TUM recordings, with 12 writing views and six extra supervisory views per window. Six more windows from those recordings serve as internal diagnostics. The update network sees the writing views. It first learns surface support and controlled residual responses, then receives gradients through quantized rendering with a straight-through approximation.

  Our first phase runs 1,440 AdamW updates of 16 groups. The second runs eight passes of the 60 windows, two randomly drawn supervisory cameras per window. This training stage uses 42,611,050 parameters. We preserve all three matched seeds and their optimizer states.

  The object experiment separately trains on 20 objects. It uses a measured support plane and has a different readout. We evaluate the new models on development material. The original signed comparison of 11 held-out objects remains a historical test.
]
#note[*Exposure cost.* In metres, the robust loss is $L(e)=e^2/(e^2+0.085^2)+0.12 ln(1+(e/0.2)^2)$. During evaluation we return to the hard rule, including every failure to cover an observed surface.]
#topic[Which RGB-D frames are withheld?]
We number matched TUM sensor pairs from zero. The tracker uses indices divisible by four. The mapper can write indices divisible by eight. Scoring uses 39, 79, 119 and so on, when a reference pose exists. These query frames enter neither tracking nor writing. The test cameras are expressed in the map frame using a common sensor anchor. The filenames of the estimated trajectories retain a historical ground-truth label.
#endline[#evidence("training_inputs.csv","Training windows") · #evidence("mapping_inputs.csv","Development inputs") · #evidence("refit.csv","Rendering supervision") · #link(repo+"/blob/"+frame+"/docs/V7_TEST.md")[Earlier protocol]]
#pagebreak()
#title("03")[Throughput and quality of the same files]
#image("speed.svg",width:100%)
#caption(2)[From raw RGB-D to a complete four-sequence delivery. Times are medians of three matched batches. GPU memory is the largest process-tree sample in the same batches. Native support and extra colour fitting are excluded here and require their own clock.]
#head(1)[Quality after decoding the timed TUM outputs. Each scene contributes equally within a repeat. Percentages refer to valid reference depth. Lower values are preferable for the three error classes and LPIPS.]
#matrix((80pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
  ("Method","10 cm","2 cm","Near","Far","Miss","PSNR","SSIM","LPIPS"),
  (("GOFusion","66.09","22.05","6.84","26.65","0.416","14.855",".5528",".4513"),
   ("Coarse","78.41","32.64","19.91","1.65","0.028","15.186",".5603",".4735"),
   ("Short","82.93","37.44","7.94","9.05","0.073","15.106",".5528",".4290"),
   ("All writes","85.20","45.55","9.12","5.66","0.021","14.936",".5506",".4477")))
#v(5pt)
#twin[
  #topic[Matched starts and clocks]
  The four fr1 inputs are desk, desk2, xyz and room. The front end admits 418 writes and the independent evaluator reads 81 distinct cameras. Each fresh process can pipeline work for the next sequence. Tracking, runtime initialization, model loading, map construction and final serialization count toward wall time. The next sequence begins with an empty map.

  The independent all-frame GOFusion control uses the registered configuration with depth and normal supervision. The two front ends are checked for matching sensor identity, admitted frames and poses. All returned keyframes are verified. GOFusion uses a 160 × 120 backend. Coarse uses those samples. Short uses 24 additional full-resolution exposures per sequence, while All uses every admitted 640 × 480 measurement.

  We rotate the order of methods and inputs. In the fourth repeat, GPU sampling found competing clients for both the external and Short processes. We retain that repeat in the public ledger. Excluding it leaves ratios of 11.39, 11.09 and 10.85 for All.
][
  #topic[What the ratio buys]
  For the all-write path, the median of external batch times divided by the median of system batch times is 11.13. The all-write map improves both depth thresholds and reduces missing and too-far predictions in every one of the 12 paired sequence runs. It avoids increasing too-near predictions in only three. PSNR, SSIM and LPIPS are no worse in nine, seven and nine comparisons, respectively.

  The all-write path requires 3,106 MiB peak GPU memory, compared with 1,004 MiB for the external control. Across the four sequences it writes 20.02 MB of map data versus 14.03 MB for the external representation. In the same batches, median sampled GPU energy is 1.15 versus 7.97 kJ. The meter covers the GPU, with host energy excluded.

  Consequently, batch throughput alone cannot establish a same-resource advantage, per-frame latency or sustained operation on a robot.
]
#endline[#evidence("budget.csv","All sampled process receipts") · #evidence("budget_score.csv","Per-file evaluation") · #evidence("figures/README.md","Representative views and counterexamples")]
#pagebreak()
#title("04")[What improved on the corridor?]
#image("corridor.svg",width:100%)
#caption(3)[Left, the horizontal positions are checkpoint categories. The two horizontal lines represent the original map and the unoptimized two-layer map. Right, every valid depth contributes to one outcome. The detailed fit recovers more surfaces but still overestimates depth on a large share of readings.]
#twin[
  #topic[One location, three traversals]
  For each fold, two traversals supply the writes. The third is queried from the previously estimated X1 trajectory. There are 1,158 views and 182,225,898 valid measurements, including six lost camera positions. We aggregate by valid measurement. The folds overlap in training material and do not represent three buildings.

  We compared the old cache against raw acquisition, including 3,474 source and 1,158 query images. The contents agree under the original conversion and synchronization. That check does not calibrate physical extrinsics or establish an independent range reference. Even the old map's own writing cameras yield only 32.49% consistency.

  With the query camera fixed, the original map scores 25.98%. Reintroducing previously inactive points indiscriminately reduces it. A denser, visibility-tested proposal set can occupy the spare capacity. Combining both groups optically yields 26.11%. Separating them in the reader gives 31.48% with the very same file. Thus much of this gain comes from a decision about exposure.
][
  #topic[Writing geometry versus changing the camera]
  We next update centres, scales, opacity and colour on actual writing views. After 768 steps the average-depth objective reaches 36.79%. The separated loss reaches 36.94%. The difference between these two losses is much smaller than the improvement over the unoptimized map.

  With a smaller initial step and bounded corrections to the writing cameras, 2,304 updates yield 38.25%. The three folds score 36.31%, 39.44% and 39.09%. This map repairs 35,071,949 readings and damages 12,709,972 relative to the original. At 4 m and beyond the score is 14.45%. At less than 2 m it is 57.94%.

  Changing only the query pose to a correction transferred from the previous frame brings the same file to 38.86%. This relies on an offline trajectory. The former raw-frame reprojection control reaches 39.20% by retaining source images. It cannot be deployed as the same stand-alone map.

  In the small-step study, optimization alone took 112–127 s per fold under concurrency. The throughput in Fig. 2 belongs to a different configuration.
]
#endline[*Matched initialization test.* Starting from four learned fields and applying identical post-processing gives 38.04–38.07% at the original cameras. The same work on the unedited two-layer field gives 38.25%. #evidence("polish_quality.csv","Paired scores") · #evidence("horizon_bands.csv","Range breakdown")]
#pagebreak()
#title("05")[A centre hit can hide both flanks]
#image("profiles.svg",width:100%)
#caption(4)[Strict cross-section counts from actual decoded fields. The two cohorts have different denominators. Outline and depth fitting use 24 updates. The joint editor starts from the outline field. Its four colour passes preserve every geometry byte.]
#twin[
  #topic[Measuring narrow structures]
  For an object pixel, we test horizontal, vertical and two diagonal cross-sections at offsets of three or seven native pixels. A reference section qualifies if both neighbours lie outside the mask and more than 10 cm behind the centre. All three predicted depths must be correct within 10 cm and preserve this contrast on both sides. At most one hit is counted per centre. Both offsets are image distances.

  A depth gap often separates a foreground rod from the supporting table in a single view. Requiring a valid depth on both sides in that view excludes such locations. We estimate a dominant plane from the writing cameras and aggregate direct support in 14 mm cells. Observed points above the support are proposed separately. Colour contrast against the projected support contributes a foreground cue. A missing depth never counts as a ray passing through a point.

  A distinct foreground layer and a support layer share the additional record budget. A nearby reliable foreground projection permits background recovery at its sides when the base would otherwise be too close. The reader needs the map and camera only.
][
  #topic[Learning to avoid collateral damage]
  We train on 20 object windows. Each has 18 input views and six supervisory views. A soft visibility loss evaluates the alternatives, including coverage and appearance. A separate penalty charges increased error on observations correctly reconstructed by the original map. During training, a soft cross-section event sums over the *same central hypothesis* for both neighbours.

  Candidate updates are averaged per physical Gaussian. We first fit the contour using only writing views. A 42.6 M-parameter editor then adjusts the map. A final linear colour update changes only the three RGB bytes of each record. The geometry, opacity, and hard selection event stay fixed.

  In the four internal objects, the original map has no strict 3 px hit. A colour-based initialization recovers 59. The outline fit recovers 186, but damages 20,404 readings while fixing 12,559. The joint editor reaches 200 hits and repairs 101,491 while damaging 23,955. This changes the net outcome. The four individual counts are 0, 76, 121 and 3.
]
#head(2)[Same-file geometric and appearance results, seed 11. The updated field includes four additional colour passes. Each cohort uses an equal mean over four objects.]
#matrix((107pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Cohort and method","10 cm","2 cm","Near","Miss","3 px","PSNR","SSIM","LPIPS"),
 (("Original / compact","90.84","73.18","2.63","1.25","0","23.08",".819",".362"),
  ("Original / updated","92.39","75.09","2.38","1.13","177","23.24",".829",".296"),
  ("Internal / compact","92.03","76.63","2.19","1.46","0","22.58",".770",".439"),
  ("Internal / updated","93.29","78.75","2.11","1.24","200","22.76",".782",".370")))
#endline[All eight objects improved at 10 cm. Two regressed at 2 cm and three regressed in the too-near rate. #evidence("contact_read.csv","Raw counts") · #evidence("color_read.csv","Geometry-locked colour comparisons")]
#pagebreak()
#title("06")[Does attention explain the gain?]
#image("effects.svg",width:100%)
#caption(5)[The paired unit is a public sequence. We difference matched seeds within each sequence before averaging. The dot marks the mean difference across 16 sequences, the line the range obtained by leaving out one sequence. These are sensitivity ranges. The same-room and repeated-camera dependencies preclude a simple independent-pixel inference.]
#twin[
  #topic[Does the interaction change the file?]
  The first-stage model sees real RGB-D support and candidate effects on other views. The next comparison uses the same training order and a differentiable map writer. Four conditions retain a common width and feature interface. Pooling receives the physical response through a learned gated aggregate. Plain attention receives per-ray solver feedback. The external variant applies the final solve after ordinary attention. The joint model also receives a signed pair bias.

  With direct rendering supervision the joint model exceeds pooling by 0.0206 percentage points on average at 10 cm. Removing the garden sequence leaves 0.00015 points. Its advantage over the external solve is 0.0462 points. Removing one data family can reverse both differences. Relative to plain attention, the mean difference is only 0.00030 points.

  A same-weight intervention is more informative than the training loss. The seed-11 model scores 86.4934% on the public mean. Permuting the assigned updates gives 84.7561%. Removing the pair bias gives 86.4933%, and replacing intermediate feedback gives 86.5438%. Placement matters. These results give no stable attribution to the bias.
][
  #topic[Sharing more physical variables]
  One groupwise solve may estimate different increments for a single camera. We also constrain all groups from that camera to use one increment. A Gaussian seen multiple times shares one signed normal displacement or candidate coefficient. After eliminating the camera block, the reduced system has the form
  $ (G+B^top P B)v = d+B^top P r, $
  $ P=W-W J(J^top W J + D)^(-1)J^top W. $
  Here $G$ contains the accumulated diagonal priors and $d$ the prior-weighted candidate preferences. Matrix-vector products gather point variables and sum observations by identity. Eight preconditioned conjugate gradient steps avoid forming the dense matrix.

  The eight development objects yield 162 distinct writing cameras across 1,296 groups and 82,139 map variables in place of 165,888 per-ray coefficients. Increasing the solver budget from eight to 24 iterations lowers the median second-stage relative residual from about $2.2 times 10^(-5)$ to $2.2 times 10^(-7)$ for the shared model.

  The two cohorts change by roughly one ten-thousandth of a percentage point in 10 cm accuracy. Changing point identities can also leave the mean nearly unchanged. The principal error is unlikely to come from insufficient accuracy of this linear solve.
]
#endline[*Interpretation.* Camera and surface variables interact in the implementation. The additional interaction still needs a measurable advantage on independent real maps. #evidence("sensitivity.csv","Sensitivity") · #evidence("shared_read.csv","Shared solve")]
#pagebreak()
#title("07")[Transferring the update across settings]
#head(3)[Additional previously examined recordings. Entries are 10 cm accuracy percentages. The external fields, compact map and camera sequence were verified against their original records. The three object scans use provided cameras.]
#matrix((138pt,1fr,1fr,1fr,1fr,1fr),("Input","Compact","Two layers","Joint","Pooling","External"),
 (("Bike","99.05","98.09","99.24","99.23","90.98"),
  ("Wing","93.06","89.97","93.10","93.18","76.39"),
  ("Fan","87.22","85.42","88.50","88.63","49.30"),
  ("fr2 / flowerbouquet","52.52","42.97","46.65","46.81","34.90"),
  ("fr3 / structure texture far","95.31","85.82","94.55","94.55","82.76"),
  ("fr3 / teddy","65.94","55.06","62.26","63.21","41.70")))
#v(6pt)
#twin[
  #topic[Separate the deterioration at the start]
  The public checkpoint improves the geometry of all six two-layer inputs in Table 3. Its TUM results remain below the old compact map. The distinction is important for candidate generation. The updater faces two tasks at once when the initial expansion damages a reliable foreground. Repairing some of the expansion does not establish that the entire pipeline should replace its predecessor.

  On the cables sequence, the compact map scores 99.85% and the new starting field scores 77.29%. A check at ten writing cameras finds many new surfaces in front of measured depth. Matching the original track, intrinsics and sampled depth rules out a mismatch in these inputs for the checked frames.

  We used the derivative of a fixed linear colour channel to return the signed difference between the two possible exposure decisions to each Gaussian. The resulting weighted sum reflects where the visible support is harmful. It does not predict the exact counterfactual after deleting the primitive. Two passes recover 99.35% on cables. A single combined update reduces the corridor score to 30.45%, below the 31.48% starting field.
][
  #topic[What if the correction changes the camera?]
  In a separate probe, one group of writing views creates an old surface and the second proposes the additions. We use alternating public frames and separate writing traversals in the corridor. We explicitly apply a left correction to the inverse writing camera and reproject the nominated points before saving the field. We leave the evaluation trajectory fixed.

  On the natural input, the mean over 16 public development sequences is 82.21% for this probe's unedited map. A robust analytic pose step gives 82.57%. A learned pose-only step gives 82.04%, and writing both the new poses and the proposed object-trained edits gives 79.19%. The latter is a distribution transfer from supported objects to general scenes.

  An injected 20 mm translation and 10 mrad rotation test measures response to known perturbations. On the six scan sequences the mean segment RMS translation difference to the unperturbed inputs falls to 16.67 mm. It rises to 37.42 mm on the corridor. The original trajectory has unknown physical error. Thus the response is a controlled diagnostic and cannot establish absolute tracking accuracy.
]
#note[*Development bias.* The 11 objects in the earlier signed test were scored with the earlier system. They remain outside the current development loop. The additional recordings and internal object comparisons are deliberately identified as development evidence. Overlapping windows, repeated seeds and robot traversals are not additional independent sites.]
#endline[#evidence("additional_score.csv","Additional recordings") · #evidence("exposure_map.csv","Visibility test") · #evidence("pose_write.csv","Camera changes") · #evidence("pose_read.csv","Reprojected fields")]
#pagebreak()
#title("08")[Resource limits change the preferred map]
#head(4)[A second sensor-to-file run with deferred computation. The external clock here comes from this second comparison. Reported memory is the maximum sampled per-process-tree GPU use over three matched runs.]
#matrix((102pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","Time s","Ratio","MiB","MB","10 cm","Near","SSIM","LPIPS"),
 (("GOFusion","95.30","1.00","1,004","14.03","65.97","6.82",".5520",".4511"),
  ("Selected","7.00","13.62","1,112","20.02","78.41","19.91",".5603",".4735"),
  ("Capped","8.58","11.11","1,114","9.57","82.46","12.41",".5575",".4678"),
  ("Detail","8.25","11.55","1,052","12.46","83.32","10.00",".5531",".4467")))
#twin[
  #topic[Defer measurements until a point is needed]
  Nomination depends on the projected centres and the initial field. This allows us to find the participating indices first, deduplicate them, and compute the view evidence only for those indices. We also store linear layers in BF16 and process fewer groups at once. On a synthetic input the feature calculation matches the dense path. Final maps are measured again.

  Selected keeps the original 160-wide writing schedule. Capped uses 16 uniformly spaced exposures per sequence for the extra update and limits proposals to 65% of the original count. Detail uses the same reduction with 640-wide secondary views. All still admit 418 initial writes.

  The first repeat of this study included external GPU activity. In the other repeats, Detail has ratios of 9.06, 10.90 and 16.06. The variability matters for a robot with a fixed update deadline. The reported host is shared. A clean GPU sample does not imply exclusive CPU or storage service.
][
  #topic[Suppressing unsupported tangent extent]
  A centre can agree with a measurement while both ends of a Gaussian cross a silhouette. We reproject the centre and the positive and negative ends of each tangent axis at 1.7 standard deviations. A valid return behind the proposed endpoint counts against that extent. A closer return may occlude the proposal. Missing depth casts no vote.

  On the first batch's full-input files, joint opacity and shape protection lowers the mean too-near rate from 9.12% to 5.82% with nearly unchanged 10 cm accuracy. PSNR falls from 14.94 to 14.79 dB. Refitting colour adds computation and changes the delivered appearance. The original process timings do not cover those changes.

  With geometry, layer selection and opacity fixed, predicted colour is affine in the stored channel values. A row of the transport matrix contains nonnegative weights whose sum is at most one. This gives a diagonal upper bound on its weighted normal matrix.
]
#note[
  *Fixed-geometry update.* For measured colour $y$, current parameters $c$, forward operator $R$, offset $b$, original colour $c_0$, nonnegative diagonal weights $W$ and positive diagonal regularizer $Lambda$, define $D="diag"(R^top W bold(1))$. A weighted Cauchy inequality gives $R^top W R ≼ D$. We update
  $ c' = "clip" ( c + 0.95(D+Lambda)^(-1) (R^top W(y-R c-b)+Lambda(c_0-c)) ). $
  The bound concerns writing-view fit before quantization. It provides no guarantee of perceptual improvement at a new camera.
]
#head(5)[Independent four-repeat measurement with equal map input resolution and the protection and colour costs included. Values are means over the four scenes and runs. Time reports the batch median. GPU memory is the largest sample.]
#matrix((98pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","Time s","Ratio","MiB","10 cm","Near","PSNR","SSIM","LPIPS"),
 (("GOFusion","103.10","1.00","1,004","65.94","6.81","14.846",".5525",".4514"),
  ("Protection","9.57","10.77","954","82.79","6.27","14.858",".5509",".4508"),
  ("Depth weights","10.91","9.45","1,130","82.79","6.27","15.025",".5545",".4446"),
  ("Unit weights","10.31","9.996","998","82.79","6.27","15.054",".5538",".4450")))
#small[Each variant matched or improved all eight metrics together in only four of the 16 scene runs. With depth weights, desk and xyz regressed in too-near predictions. Room regressed in all three appearance measures. #evidence("complete.csv","Process times") · #evidence("complete_score.csv","Delivered quality")]
#endline[#evidence("equity.csv","Resource measurements") · #evidence("equity_score.csv","Timed quality") · #evidence("clearance_score.csv","Geometry intervention") · #evidence("light_score.csv","Colour intervention")]
#pagebreak()
#title("09")[What remains after protecting a map?]
#image("retention.svg",width:100%)
#caption(6)[Every public development recording in the protected-input experiment. Each bar averages seeds 11, 29 and 47. The comparison starts with the same protected geometry and the same colours. Green indicates net improvement. Each recording contributes once.]
#twin[
  #topic[An apparent benefit can disappear]
  We fix the actual initial field and all nominated points from the same four TUM recordings. Before protection the earlier joint updater gains 1.387 percentage points at 10 cm over doing nothing. After applying the same geometric protection and colour fit to both files the gain is only 0.00054 points. The ranking against the external solve also reverses.

  To ask what the network adds after these corrections, we protect the input first, fit its colours once, and train on the remaining errors. Each of eight conditions uses 480 additional updates per seed. We penalize mistakes at originally correct pixels during training. Inputs and edit proposals always come from writing views.

  #topic[Constrain the alternative surface]
  Let $S$ and $C$ be measured support and free-space conflict fractions. The new coefficient lies in $[0.6 C_0 S_1,1-0.85 C_1]$. A Huber loss limits the force $q$. After eliminating the local variables, the effective slope $s$ is zero for a saturated force, $(1/w+1/lambda)^(-1)$ at a binding endpoint, and $gamma$ in the interior. We solve a six-variable system with $H = D + J^top "diag"(s) J$.
][
  #topic[Which other constraints will move?]
  Perturb the log odds of ray $j$'s prior and both bounds by the same amount $epsilon_j$. This preserves interval order. Let $v_j$ be the prior for an interior solution and the active endpoint otherwise. For $i != j$ and an unchanged active set,
  $ (partial (b_i q_i))/(partial epsilon_j)
    = b_i s_i J_i H^(-1) J_j^top s_j b_j v_j (1-v_j) . $
  We pass a clipped version of this directed response to the later attention layers. Direct numerical differentiation confirms the local equation. The solve can still be inaccurate in difficult cases.

  #topic[Result and attribution]
  With protection first, the updated maps gain 0.643 points at 10 cm and 5.652 points at 2 cm over the protected input. Leaving out any one recording gives a 10 cm gain between 0.560 and 0.695 points. However, plain attention gives essentially the same result. Relative to the earlier compact map, we lose 2.098 points at 2 cm.

  The general proposals recover zero strict sections among 3,590 annotated 3 px centres. On the corridor the same procedure reaches only 27.47% at 10 cm and sends 40.06% of readings too far. A change that works in the four timed sequences can be harmful on revisits.
]
#endline[#evidence("isolate_score.csv","Frozen start") · #evidence("residual_fit.csv","24 trained models") · #evidence("protected_summary.csv","All 25 recordings and folds") · #evidence("protected_effects.csv","Per-family effects") · #link(repo+"/blob/"+frame+"/src/splatgain/v8_bound.py")[Constrained operator]]
#pagebreak()
#title("10")[Does the result survive a full rerun?]
#image("confirmation.svg",width:100%)
#caption(7)[Eight further pairs of fresh processes. Each of the four sequences starts twice, once with each program first. The horizontal line in A marks 10×. Panel B uses the five pairs in which the GPU monitor saw no unrelated or unclassified client. The timings stop at file delivery.]
#head(6)[One locked 160 × 120 writing pipeline on four fr1 sequences. The two rows use identical admitted observations, trajectories and evaluation views. All percentages average the four sequences equally. Time is a batch median.]
#matrix((88pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","Time s","MiB","10 cm","2 cm","Near","PSNR","SSIM","LPIPS"),
 (("GOFusion","113.24","1,004","66.05","22.12","6.84","14.851",".5523",".4515"),
  ("Protected + odds","8.78","964","83.20","42.39","6.12","14.987",".5530",".4429")))
#twin[
  #topic[What changed since Table 5?]
  We keep all input equations and solve in blocks of 12 frames. The mapper stores per-ray moments only until it has accumulated messages to the actual proposal locations. A position test inverts the sampling rule exactly. For the longest input, peak constructor allocations drop from 284.82 MB to 134.90 MB. The figure excludes the neural runtime, device context and other stages.

  We remove unused full-resolution output buffers. With fixed geometry, a CUDA pass accumulates the three colour residuals and their scalar optical mass directly. Across 8,611,560 channel comparisons to automatic differentiation, 550 outputs differ by one quantization level. The protected editor then acts on the corrected field. The tracker still owns the saved trajectory.

  Each process reads the original input, registers the selected frames and writes a trajectory and map for each of four recordings. All four outputs are scored offline. Each program runs in its own process. The retained RGB-D samples, poses and timestamps match.
][
  #topic[The measurement boundary matters]
  In the five pairs in Table 6, the ratio of median times is 12.89×. The median of the five individual ratios is 12.36×. Their range is 9.84–16.19×. Using all eight pairs gives 12.41× and 11.53× for the two summaries. One of the five clean pairs is slower than the 10× target.

  Peak sampled host memory is 2,184 versus 2,551 MiB. Median CPU work is 51.8 versus 216.5 core seconds. Whole-card energy from the device counter is 863 versus 10,142 J. This excludes host energy. Other CPU activity differs between the two programs. We cannot attribute the ratio solely to the mapper.

  In these five batches all 20 paired scene runs improve at both depth thresholds. Missing depth predictions drop from 0.419% to 0.135%. The too-far rate drops from 26.70% to 10.54%. Only five runs match or improve all eight quality measures. The desk and xyz still have excess foreground. Room regresses on all three appearance measures.
]
#endline[#evidence("native_seed.csv","Constructor checks") · #evidence("adjoint.csv","Colour check") · #evidence("deployment.csv","Initial comparison") · #evidence("validation.csv","All eight pairs") · #evidence("validation_score.csv","Actual fields")]
#pagebreak()
#title("11")[Six recordings selected before scoring]
#image("transfer.svg",width:100%)
#caption(8)[A gives the actual and scheduled writes. B uses the first common reference anchor from the signed protocol. C uses the reference pose of the nearest previous write and the query's reference motion. These diagnostics read the same saved fields. They do not alter the primary results.]
#head(7)[Unweighted recording means from the first scoring pass. Incomplete admissions remain in the six-recording summary. Robot denotes the two previously unused Pioneer recordings.]
#matrix((108pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","10 cm","2 cm","Near","Far","Miss","PSNR","SSIM","LPIPS"),
 (("All / GOFusion","33.02","6.56","40.20","18.59","8.19","13.881",".6021",".4735"),
  ("All / ours","47.99","13.40","19.52","24.21","8.29","13.860",".5844",".4912"),
  ("Robot / GOFusion","15.34","3.16","46.30","34.75","3.61","14.845",".6215",".5114"),
  ("Robot / ours","31.50","7.60","16.30","47.94","4.25","14.775",".5983",".5138")))
#twin[
  #topic[Commitment and attrition]
  We fixed the methods and six recording names before retrieving these sequences. All 234 files, 36 network identities, the writing schedules and the measurement code were checked against a published commit before the reader opened the query frames. Of 169 queries, three unavailable camera references remain as tracking losses. The denominator includes 40,174,439 valid depths.

  The front end admitted 779 of 860 writes. It lost two on floor and 79 on the low-texture sequence. The external program accepted every admitted frame. Across the four complete registrations, depth at 10 cm improves from 26.18% to 40.30%, while all three appearance means regress.

  The first readout gives higher 10 cm accuracy for our files on all six recordings. A simultaneous change of depth estimator gives 45.13% versus 51.29%, with losses on the two incomplete trajectories.
][
  #topic[Why the robot result is still weak]
  In pioneer_slam2, the trajectory has a 0.357 m RMS position discrepancy after optimal unit-scale alignment of the camera centres. The primary depth accuracy is 15.71%. Local reference anchoring increases it to 52.43% with the map unchanged. Even at the original writing cameras it reaches only 60.94%.

  On low-texture structure, the local alignment changes accuracy from 59.14% to 60.06%, whereas the admitted writing-frame score is 98.54%. Restoring a missing view requires better admission and coverage. One rigid transform cannot account for all these effects.

  Across three seeds the protected editor gains 0.203 points over the previous updater. Against ordinary attention the difference is +0.00035 points. Against matched pooling it is −0.106 points, with the same sign for all three seeds. The new recordings remain excluded from training and selection.
]
#endline[#link(repo+"/commit/ec82544fd09aa4eadaf65ea612681d713590b967")[Frozen record] · #evidence("prospective_score.csv","First scoring") · #evidence("prospective_depth.csv","Depth rules") · #evidence("transfer_pose.csv","Pose errors") · #evidence("transfer_read.csv","Read cameras")]
#pagebreak()
#title("12")[What survives in map coordinates?]
#image("surface.svg",width:100%)
#caption(9)[The four recordings in the additional eight pairs. A cell on the right is too near on at least two query images separated by three or more query indices, and its centroid is farther than 10 cm from every reference centroid. Lower is better in B. The two coloured markers are offset vertically to show small differences.]
#head(8)[Measurements on the same timed maps using two depth readers. A separate reader changes no colour or Gaussian. P, R and F are precision, recall and their harmonic mean at 5 cm in percent. The two distances in mm run from prediction to reference and back. N includes zero credit for missing normals.]
#matrix((88pt,69pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","Reader","P","R","F","Pred.","Ref.","N","F at 2"),
 (("GOFusion","Expected","49.91","74.29","59.31","78.11","40.03",".424","31.59"),
  ("SplatGain","Expected","61.19","76.95","68.12","63.01","37.10",".525","38.16"),
  ("GOFusion","Ray band","69.28","68.69","68.94","52.17","43.68",".442","36.33"),
  ("SplatGain","Ray band","83.47","73.75","78.30","29.15","38.34",".536","43.77")))
#twin[
  #topic[Count a surface once]
  We back-project every second row and column on valid evaluation depth rays. We integrate the reference and rendered samples into separate 20 mm grids using identical camera matrices. Each occupied cell contributes its centroid once. A missing prediction adds no point. A missing pose excludes a view from both grids and remains a failure in the primary image metric.

  We cap nearest-neighbour distances at 30 cm. Centred tangent differences require four neighbours within 10 cm of the centre depth. A reference cell with a usable normal receives the absolute dot product at its nearest predicted centroid within 5 cm, or zero if no eligible match exists. These surfaces depend on camera alignment and depth noise.

  At 5 cm all 32 paired scene runs improve under both readers. Leaving out one sequence gives a gain of 6.70–10.90 points for expected depth. A 40 mm grid also favours our files. At 2 cm, however, expected-depth recall drops from 41.30% to 40.83%.
][
  #topic[Repeated errors point the other way]
  For expected depth the stricter foreground count in Fig. 9B rises from 3.46 to 3.67 per 1,000 reference cells. In xyz it rises from 7.76 to 11.74. Across all views the too-near pixel rate falls. These outcomes differ because observations of the same wall or object carry less weight after spatial aggregation.

  For both files we additionally read a 14 cm depth band with high accumulated optical weight, using the depth of peak density on each Gaussian ray. Under this reader the foreground count falls from 2.33 to 0.12. The workstation clocks exclude this extra computation.

  We sample every fourth row and column in the corridor. Extending the 2,304-step fit by 2,304 more steps gives 61.37% F at 5 cm. Switching this map to the ray band reduces F to 52.39% and raises the same foreground count from 0.52 to 2.57. A single reader does not dominate.
]
#endline[#evidence("surface.csv","All 316 spatial measurements") · #evidence("surface_summary.csv","Surface metrics") · #evidence("surface_effect.csv","Paired differences") · #link(repo+"/blob/"+frame+"/src/splatgain/v8_surface.py")[Grid and normals]]
#pagebreak()
#title("13")[When should a new point follow its camera?]
#image("attribution.svg",width:100%)
#caption(10)[A averages the two orders in which camera and surface edits can be installed in the same file. The public mean counts 22 sequences. The corridor has three folds at one site. B uses motion capture. Checked J and U verify joint and unpaired proposals using other pixels in the same writing images.]
#twin[
  #topic[One physical source per point]
  A point lifted from a depth pixel follows its measuring camera. Moving that camera cannot change its own point's measurement. We therefore split exposures into anchors A and active cameras B. Their indices alternate on public sequences. The corridor uses two different writing traversals. Each B camera owns its points.

  For a measured point competing with an older plane the residual after moving only the old plane and camera is $t_i-y_i$, with $t_i=r_i-J_i xi$. Let $u_i$ denote reliance on the newborn. We replace the quadratic data term of page 2 by $w_i (1-u_i)^2 (t_i-y_i)^2$. For a fixed switch the effective stiffness becomes
  $ gamma_i = (1/lambda_i + 1/(w_i (1-u_i)^2))^(-1), $
  with zero at $u_i=1$. Given the motion and surface, the next switch is the clipped ratio
  $ (w_i (t_i-y_i)^2 + mu_i p_i)/(w_i (t_i-y_i)^2+mu_i). $
  Three block updates yield a non-increasing energy. They give no global guarantee. #link("https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf")[Switchable constraints] have a history in pose graphs. Here we feed their shared motion response back to the network.

  We train seven conditions with three seeds and 480 updates each. A consistency loss couples original and perturbed inputs. The injection of 20 mm and 10 mrad is hidden from the network.
][
  #topic[Reconstruction can mask a pose error]
  In 2,000 reconstructions the paired loss reduces the mean positional response to perturbation from 18.97 to 14.86 mm. It lowers natural-input accuracy at 10 cm from 77.66% to 75.95%. Motion capture covers 585 of 588 B cameras. Relative to the nearest preceding A anchor, the mean sequence RMS rises from 16.02 mm at input to 22.11 mm after joint editing. Every sequence degrades.

  We cross camera and surface outputs without requantizing. For a score $F_(a b)$ with camera donor $a$ and surface donor $b$, average the marginal camera contributions
  $ C=(F_(1 0)-F_(0 0)+F_(1 1)-F_(0 1))/2. $
  The remaining diagonal gain is the surface contribution. With 900 new combinations, natural-input joint editing adds 0.715 points through surfaces and loses 0.227 through cameras. Summing these terms recovers the measured gain exactly. The allocation depends on the two selected donors.

  #topic[Accepting only supported steps]
  At each B camera, other native pixels test zero, quarter, half and full moves against four A cameras. This adds sensor work. Of 861 public B cameras, 685 on average keep their input position. The joint model reaches 76.33% and 16.13 mm locally. With the intervention, position error falls from 26.00 to 23.20 mm. Plain attention reaches 23.17 mm. These checks mostly contain damage.
]
#endline[#evidence("joint_motion_score.csv","Actual maps") · #evidence("joint_truth.csv","Motion capture") · #evidence("exchange_effect.csv","Matched swaps") · #evidence("admission_mocap.csv","Camera checks") · #link(repo+"/blob/"+frame+"/docs/study/v8/SOURCES.md")[Related methods]]
#pagebreak()
#title("14")[Which pose gains survive a fresh reconstruction?]
#head(9)[Seven TUM recordings. Each value is a percentage computed on delivered files after reconstructing from the stated trajectories. We average seeds within a recording, then recordings. A separate test perturbs the active writing poses before estimation. The corridor column uses three revisit folds with the original evaluation cameras.]
#matrix((136pt,1fr,1fr,1fr,1fr,1fr),("Pose source","10 cm","2 cm","Perturbed 10","Perturbed 2","Corridor 10"),
 (("Unmodified","80.162","36.035","79.525","34.741","19.418"),
  ("Independent","80.180","36.065","79.799","35.378","19.367"),
  ("Joint","80.183","36.051","79.859","35.400","19.393"),
  ("Joint after step check","80.174","36.019","79.854","35.384","19.334"),
  ("Ordinary attention","80.188","36.051","79.840","35.409","19.378"),
  ("External solution","80.199","36.048","79.843","35.394","19.379"),
  ("Pooling","80.203","36.060","79.859","35.376","19.396"),
  ("Depth alone, seed 11","80.235","36.141","79.940","35.571","19.426"),
  ("Unmodified, no final edit","79.540","33.467","78.963","32.681","18.822")))
#v(5pt)
#twin[
  #topic[Re-using the original measurements]
  Cameras can agree on a locally flat patch while having large errors in directions parallel to that patch. We use additional writing pixels to compare the active exposure against four anchors. Both the depth and brightness residuals use the same low-resolution input as the mapping program. One additive brightness offset per pair accounts for the constant part of an exposure difference.

  For a brightness residual $e$, diagonal weights $W$ and a column of ones $u$, add a penalty of $2 beta^2$ to the weighted squared norm of $e-u beta$. Minimizing over the offset $beta$ gives the reduced weight
  $ W' = W-W u (2 + u^top W u)^(-1) u^top W. $
  A pair with zero support contributes zero information. The penalty leaves a residual sensitivity to a uniform exposure shift. The image gradients can constrain motion in a textured region. A uniform image supplies no such texture constraint.

  The mean local translation RMS falls from 16.02 to 15.55 mm. An independent pose solution reaches 15.50 mm. The latter is a necessary control for attributing any improvement to the learned coupling.
][
  #topic[Following a pose into the actual file]
  We first assess a diagnostic map that preserves point ownership. On the seven natural sequences its 10 cm accuracy rises from 65.706% to 66.704%. We next fuse the observations from scratch with each proposed trajectory. Protection, colour transport and the final seed-11 editor follow identically. This second measurement spans 920 reconstructed maps and 940 evaluation entries.

  After reconstruction, the 10 cm gain over the original poses shrinks to 0.0215 percentage points. Four recordings gain and three lose. With the same poses, removing the final network costs 0.621 points. These two changes act at different stages. Attributing both to motion would overstate its effect.

  The corridor test samples every 32nd position in two writing traversals. The resulting geometry differs from the double-layer reference on page 5. Here the unmodified camera reconstruction reaches only 19.42% at 10 cm. With the joint update, 46.68% of valid rays are too far. Correcting 50 outstanding numerical residuals across this and a synthetic experiment adds just 69 net correct corridor samples.
]
#note[*Camera convention.* Estimate motion relative to the last available anchor. The paired local diagnostic covers 585 moving exposures. It uses motion capture for scoring only. The estimator uses normalized depth and brightness residuals, separate source pixels for the step check and the same camera priors on both sides of the comparison. #reference("2108.10869","DROID-SLAM") is an earlier example of a learned recurrent update with embedded bundle adjustment.]
#endline[#evidence("factor_summary.csv","Pose measurements") · #evidence("reflow_summary.csv","Reconstruction") · #evidence("reflow_effect.csv","Matched differences") · #link(repo+"/blob/"+frame+"/experiments/v8_balance_check.py")[Stationarity tests]]
#pagebreak()
#title("15")[What does directional colour cost?]
#image("directional.svg",width:100%)
#caption(11)[Eight fresh process pairs on the same four office recordings. A uses the ratio of the two times within each pair. B averages sequence accuracy over all eight runs. This figure covers the directional version, after the earlier constant-colour measurements on pages 11–13.]
#head(10)[Actual delivery includes the front end, weight loading, writes, colour fitting, encoding and process exit. Time is the median over eight jobs. The ratio divides the two medians. Peak memory is the largest sample across jobs. Map bytes exclude network weights.]
#matrix((104pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr),("Method","Time (s)","Ratio","MiB","MB","PSNR","SSIM","LPIPS"),
 (("GOFusion","87.388","1.00","1,004","14.03","14.839",".5523",".4513"),
  ("Protected","7.526","11.61","1,010","9.57","14.987",".5530",".4429"),
  ("Constant refit","8.038","10.87","1,010","9.57","15.051",".5523",".4403"),
  ("One slope","8.092","10.80","966","11.00","15.115",".5550",".4391"),
  ("Three slopes","8.370","10.44","1,010","13.87","15.122",".5554",".4383")))
#v(4pt)
#twin[
  #topic[One bounded function per Gaussian]
  Fix visibility. The appearance in a unit direction $d$ is $a + L^top d$. Subtract the weighted mean direction before solving a regularized three-dimensional normal equation. Each channel has its own column of $L$, or all share one. With $\|L_j\|_2 <= min(a_j,1-a_j)$, Cauchy–Schwarz keeps the channel in range for every direction. After rounding, we check the constraint and the predicted change in writing loss.

  Nine signed bytes encode the slopes. On 22 public development recordings, mean PSNR rises by 0.325 dB, SSIM by 0.00403, and LPIPS falls by 0.00614. Reversing directions lowers mean PSNR to 19.266 dB from 19.866. The frozen geometry is identical at every evaluated pixel.
][
  #topic[Where the system comparison holds]
  We observe no foreign or unattributed GPU process in 74,343 samples. The median of the eight paired ratios is 10.18×. Only six reach tenfold. Our worst memory sample exceeds GOFusion by 6 MiB. All eight quality metrics improve together only on desk2.

  The timed files raise visible-surface F1 at 5 cm from 59.24% to 68.12%. Recall at 2 cm falls by 0.43 points. Repeated false foreground rises from 3.55 to 3.67 per thousand reference cells. These are the same eight jobs as Table 10, with the spatial protocol of page 13.

  In a separate replay, seven screened pairs deliver median warm frames to the CPU in 2.86 ms for our map and 1.92 ms for GOFusion. The first frame after initialization takes 925 and 814 ms respectively.
]
#note[*Rounding check.* For 648 camera calls the original grouped and single-view paths differ in 77 out of 597,196,800 integer colour values, each by one level. Computing the direction term separately for each camera removes the discrepancy with identical depth. Grouped scoring and timed playback retain their original outputs.]
#endline[#evidence("color_pairs.csv","Process pairs") · #evidence("color_surface_summary.csv","Timed surfaces") · #evidence("radiance_summary.csv","Direction test") · #evidence("read_summary.csv","Playback") · #evidence("read_pixels.csv","Rounding")]
#pagebreak()
#title("16")[Equal resolution changes the comparison]
#image("resolution.svg",width:100%)
#caption(12)[The same four ICL-NUIM living-room paths with clean and noisy depth at each resolution. A and B use a common 14 cm optical band and ray-based depth. Panel B requires all three samples to be correct at a radius of three native pixels. Panel C uses the full colour image, including pixels with no reference depth.]
#head(11)[The three TUM recordings with completed comparison runs at every resolution. The same 340 writing cameras and 66 evaluation cameras are used throughout. The directional map here has no missing-range colour correction. These are separate reconstructions from Table 10. The final two columns expose errors hidden by the global depth score.]
#matrix((106pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr),("Method","Width","10 cm","2 cm","Miss","PSNR","LPIPS","3 px (%)"),
 (("GOFusion","160","81.51","36.51","0.38","15.228",".4325","0.109"),
  ("Directional","160","88.72","50.95","0.15","15.472",".4315","0.179"),
  ("GOFusion","320","76.88","37.26","1.24","14.972",".3542","1.198"),
  ("Directional","320","88.73","51.59","0.17","15.405",".4243","0.325"),
  ("GOFusion","640","69.77","34.19","6.29","14.073",".3379","0.900"),
  ("Directional","640","88.60","51.45","0.21","15.344",".4170","0.381")))
#v(4pt)
#twin[
  #topic[Control the trajectory and reader]
  The #link("https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html")[ICL-NUIM benchmark] supplies camera motion and a reference mesh. We validate the depth units, vertical orientation and a reflection of the mesh using writing frames. The four trajectories repeat a single room. The full stress test crosses depth noise, errors in motion and a deliberately missing region. The comparison above uses the eight unperturbed, intact conditions only.

  On all 32 low-resolution conditions, the original mean-depth gap is 43.56 points at 10 cm. Applying the ray-band reader on both sides shrinks it to 8.81 points. At width 640 in the eight intact conditions, the corresponding accuracy is 98.97% versus 98.85%. At 2 cm the means differ by just 0.005 points.
][
  #topic[Two distinct failures]
  On clean full-width observations, our 2 cm accuracy is 97.51% versus 89.21%. With noisy depth it falls to 72.26% versus 80.55%. The apparent tie conceals opposite effects. In the real recordings both methods lose most narrow profiles. On xyz, the external map has a much better perceptual score. Higher resolution alone cannot remove pose and association errors.

  Table 11 retains the same three recordings across widths. On the fourth, desk2, both external full-width runs return only 77 of 78 writes. Our own full-width result also contains a stationarity violation. Correcting it in a paired replay changes ten Gaussian records and leaves 10 cm accuracy unchanged. We retain both kinds of failure.
]
#note[*Representation size.* The full-width room files average 95,645 primitives and 23.72 MB for GOFusion versus 276,385 and 8.02 MB for SplatGain. Our shorter record allows more centres. A smaller file therefore does not imply less rendering work. The timing in Table 10 cannot be applied to these high-resolution jobs.]
#endline[#evidence("grid_summary.csv","Synthetic resolution") · #evidence("real_grid_summary.csv","Real resolution") · #evidence("real_grid.csv","Input returns") · #evidence("grid_balance.csv","Numerical replay")]
#pagebreak()
#title("17")[Colour can be observed without a range]
#image("missing.svg",width:100%)
#caption(13)[Four clean trajectories at full input resolution. A counts pixels with neither layer above the visibility threshold. B measures the fraction of the original image squared error on those pixels. C compares full-image PSNR with and without a fitted angular correction. No new depth is produced.]
#head(12)[Mean PSNR in dB over maps. Constant uses a single colour for all unmeasured directions. Mean stores an angular average. Fit uses foreground transmittance. Opposite queries the fitted table in the opposite direction. The last column restricts Fit to reference pixels with valid depth.]
#matrix((116pt,1fr,1fr,1fr,1fr,1fr,1fr),("Setting","Original","Constant","Mean","Fit","Opposite","Valid fit"),
 (("Room, 640 wide","24.35","28.86","29.37","29.46","24.37","29.60"),
  ("Room, clean","23.06","29.07","29.60","29.65","23.05","29.77"),
  ("Room, noise","25.63","28.65","29.13","29.28","25.69","29.42"),
  ("Office, 160 wide","15.12","15.24","15.27","15.25","15.12","15.33"),
  ("Corridor, three folds","18.03","18.26","18.27","18.22","18.19","18.39")))
#v(5pt)
#twin[
  #topic[The window in the living room]
  In trajectory 3, just 2.40% of the pixels lack both layers. They account for 89.65% of the image squared error. At a window the sensor sees bright colour but returns no valid depth. Only 751 of 228,763 uncovered pixels have a usable range. In one view, GOFusion supplies positive depth at all 64,054 missing pixels, whose reference distances are unknown. Their geometry cannot be judged from those reference values.

  For pixel $i$ let $a_i$ be old opacity, $v_i$ indicate a selected supplemental layer and $C_i$ denote the original rendering. The residual transmittance is
  $ t_i = (1-a_i)(1-0.35v_i). $
  For each angular bin, use only writing measurements with invalid depth. Let $I_i$ be the observed RGB. With ridge coefficient 3, the correction to the original 0.05 background is the projection of
  $ (sum_i t_i (I_i-C_i))/(3+sum_i t_i^2) $
  onto the interval $[-0.05,0.95]$ per channel.
][
  #topic[Paying for the new representation]
  Six faces of 32 × 32 cells need 18,476 bytes including a header and checksum. Zero is a representable correction. We check every rounded channel against the unmodified writing cost. A background table restores no physical surface and supplies no evidence that the path is clear.

  The full-resolution room improves by 5.12 dB. On valid depths alone the gain shrinks from that headline value to 0.09 dB. The external map reaches 31.81 dB on valid depths. Simple angular averages account for most of our gain and beat the fitted correction in corridor SSIM and LPIPS on all three folds. Translation changes the objects that a direction intersects.

  #reference("2610.37172","DomeGS") also addresses distant appearance in unbounded scenes. Our question is how missing range affects reported map quality. The comparison grants no novelty to an angular colour table by itself.
]
#endline[#evidence("composite_regions.csv","Support partitions") · #evidence("unranged_summary.csv","Colour results") · #evidence("unranged_effect.csv","Matched controls") · #link(repo+"/blob/"+frame+"/src/splatgain/v8_unranged.py")[Quantized solve]]
#pagebreak()
#title("18")[Can a better choice recover every thin surface?]
#note[
  *A diagnostic upper bound.* Give each pixel a choice between two stored depths. Even an evaluator with the true answer can fail to recover a narrow foreground. We compute the exact limit for each individual centre and direction. Allowing incompatible choices at shared pixels makes the aggregate an optimistic bound.
]
#head(13)[Reference-based diagnosis of the 3 px sections. The reader uses the same per-layer ray-band estimate throughout. The first column of percentages uses the actual supplemental-first rule. Either requires one layer to supply all three samples. Centre and All three allow independent layer choices for depth. Feasible also enforces both contrasts. All percentages are computed per map before averaging.]
#matrix((126pt,1fr,1fr,1fr,1fr,1fr),("Input","Delivered","Either","Centre","All three","Feasible"),
 (("TUM, 160 wide","0.163","0.236","43.656","17.352","5.890"),
  ("TUM, 640 wide","0.351","0.355","37.053","13.612","4.211"),
  ("Corridor","0.045","0.041","13.169","1.609","0.416"),
  ("Room, 160 wide","9.883","26.622","56.666","48.640","37.059"),
  ("Room, 640 wide","27.973","38.369","67.835","57.985","47.876"),
  ("Room, 640 noisy","20.956","27.149","56.048","43.795","34.151")))
#v(7pt)
#twin[
  #topic[Feasibility of one section]
  Consider a centre and the two flanking rays of one reference orientation. For each location $k$ retain every stored candidate with depth between 0.3 and 8 m and absolute error at most 10 cm. Call this set $A_k$. If any set is empty, the section is infeasible.

  Otherwise let $m=min A_0$ be the closest admissible centre and let $l=max A_(-1)$ and $r=max A_1$ be the farthest admissible backgrounds. A valid assignment exists exactly when
  $ min(l-m, r-m)>0.1000001 " m". $
  Both contrasts decrease monotonically with the central depth and increase monotonically with their respective flank depths. These extrema attain both maxima at once. They construct an assignment whenever the test succeeds.

  For each centre we take the union of successful orientations. We check this result against explicit enumeration of all eight assignments. The bound uses the reference only at evaluation time. No mask, depth choice or orientation is returned to the editor.
][
  #topic[The practical consequence]
  At full width in the room, four of eight conditions cannot attain the external measurement even under this favourable relaxation. The mean ceiling is 47.876%, below the observed 48.562% from GOFusion. In the noisy subset, the corresponding independent upper bound on 2 cm depth accuracy is 80.021%, below the control at 80.547%.

  A rule that always takes the closer depth increases room recovery to 30.48% but reduces 2 cm accuracy to 78.84%. Taking the farther depth raises accuracy to 88.85% and lowers recovery to 22.98%. Neither rule reaches all three criteria.

  The corridor is more restrictive. On fewer than two percent of target centres do all three positions even have admissible distances. An improved blend could generate other depths. Changes to Gaussian support, camera association and coverage could alter the candidates themselves. Those mechanisms fall outside this discrete bound. Table 13 therefore narrows the search to changes with a measurable effect on the available geometry.
]
#note[*Example of a failure.* For path 2 with noisy depth, the best independent choice at three pixels reaches only 30.01% versus 56.63% for the external map. For clean path 1 the bound is 59.59% versus 46.05%. A useful selector could improve the latter path and still leave the former far behind. This difference rules out one explanation for the average error.]
#endline[#evidence("layers.csv","Per-map availability") · #evidence("layer_policy.csv","Six causal readouts") · #evidence("layer_summary.csv","Cohort means") · #link(repo+"/blob/"+frame+"/tests/test_v8_alternatives.py")[Enumeration test]]
#pagebreak()
#title("19")[Editing an oriented footprint in free space]
#image("boundary.svg",width:100%)
#caption(14)[A lower near-error rate and higher narrow-profile recovery move a point towards the upper left. Both panels use the ray-band reader. Shape restricts the footprint. Peak changes opacity alone. Compensated combines those operations and keeps the centre fixed. Office and room axes differ.]
#twin[
  #topic[What should a Gaussian cover?]
  Each writing camera tests a selected Gaussian centre. If the depth is locally compatible, we also project endpoints at 1.65 standard deviations along four antipodal pairs of tangent directions. These are the two principal axes and two diagonals. An earlier return can occlude the endpoint, so it supplies no negative vote. An observed surface well behind the endpoint implies measured free space there. Missing observations cast no vote.

  Let $n_k$ denote eligible endpoints, $b_k$ free-space conflicts and $u_k$ unit directions in the original normalized tangent plane. Define
  $ C=4 sum_(k=1)^4 b_k/(n_k+4) u_k u_k^top . $
  Choose a positive definite relative covariance $X$ minimizing
  $ "tr"(X) - log det X - 2 + "tr"(C X). $
  The gradient is $I+C-X^(-1)$. The Hessian is positive on every nonzero symmetric perturbation, so the unique solution is $(I+C)^(-1)$. With the two original scales in diagonal $D$, diagonalize $D X D$ and encode the rotation and new scales. The third axis is unchanged.

  The area ratio is $rho=sqrt(det X)$. Before clipping, changing opacity from $alpha$ to $alpha/rho$ preserves the integral of an isolated Gaussian on its tangent plane. Opacity saturation, composition and quantization can all break this property in a rendered view.
][
  #topic[Changing support in the actual file]
  We use 39 directional maps comprising 8,678,020 Gaussian records. Seven interventions produce 273 additional maps of identical lengths. Signed colour slopes remain fixed. A separate bounded normal displacement minimizes the incidence-weighted disagreement between each point and the measured 3D positions, with a 35 mm trust region.

  In the noisy full-width room, moving centres raises 2 cm accuracy from 72.26% to 77.48%. With the covariance and opacity steps it reaches 77.69%. Applying the actions to different primitive IDs reduces it to 65.93%. Under clean depth, shape with opacity compensation raises 3 px recovery from 34.99% to 38.63%.

  For four real office recordings at 160 pixels, compensated support reduces the too-near rate from 5.14% to 4.58% and raises recovery from 0.163% to 0.552%. It also raises misses from 0.135% to 0.163% and reduces PSNR from 15.12 to 14.99 dB.

  The corridor near rate falls from 30.99% to 30.26% with this same change. Missing geometry increases from 1.71% to 2.15%. Simply increasing the peak gives more depth hits while raising the near rate to 35.39%. Avoiding a false surface by leaving a hole has a measurable cost.
]
#endline[#evidence("support_field.csv","Physical changes") · #evidence("support_field_summary.csv","Rendered results") · #evidence("support_field_effect.csv","Ablations") · #link(repo+"/blob/"+frame+"/src/splatgain/native/v8_support.cu")[Source-view test]]
#pagebreak()
#title("20")[A signed response inside a learned update]
#note[
  *The question.* Can a conditional motion or surface response actually change the values passed between rays? A learned representation alone cannot establish this mechanism. We compare a direct intervention, matched retraining and the real files that result.
]
#twin[
  #topic[Measuring the original interaction]
  The original solver changes the attention scores through its conditional response. For two discrete attention distributions $p$ and $q$ we use total variation $1/2 sum_i |p_i-q_i|$. Across 18,448,128 public rows the mean distance between the original weights and those with zero pair bias is 0.003060. The corridor contributes another 1,928,448 rows with mean 0.01232. The mean public 10 cm difference is below 0.0001 percentage points on the maps themselves.

  A larger coefficient alone fails to give consistent gains. The feedback channels already carry the estimated corrections. A receiver can learn to ignore a redundant relation even if it is mathematically meaningful.

  #topic[Passing differences directly]
  Let $C_(i j)$ be the off-diagonal derivative of $b_i q_i$ with respect to a shift in candidate log odds on ray $j$, as derived for our bounded model. For head scale $s$ and values $V_j$, we add
  $ (tanh s)/2 (sum_(j != i) C_(i j) (V_j-V_i))/(0.001+sum_(j != i) |C_(i j)|) $
  to the ordinary attention output. This changes the final three blocks without increasing parameter count. A simultaneous relabelling of inputs and both matrix axes relabels the result. A common translation of all values cancels. Each head’s additional term is bounded in norm by half the largest pairwise value difference along its row.

  #reference("2310.11025","SignGT") already allows signed attention. The specific question is whether the response of a pose-coupled solver determines a useful direction for map updates. The bound does not predict network sensitivity after subsequent layers.
][
  #topic[A differentiable foreground event]
  For each training view, we sample at most 1,024 valid orientations per radius at 3 and 7 pixels. The training targets supply the centre and two flanks. For each position $i$ the soft opacity gates are $g_(i k)=sigma((a_(i k)-0.5)/0.055)$ for old and new layers $k$. The old-mode weight is $g_(i 0)(1-g_(i 1))$ and the new-mode weight is $g_(i 1)$. The remaining probability contributes no hit.

  Multiply each weight by a smooth 10 cm accuracy gate to form $U_(i k)$. For each centre mode $k$ and flank mode $j$, let $R_(i j k)$ be the sigmoid of the predicted flank-to-centre depth contrast minus 10 cm, divided inside the sigmoid by 0.025 m. The accuracy gate uses the same width. For the two flanks $L$ and $R$,
  $ P=sum_k U_(0 k) product_(i in {L,R}) (sum_j U_(i j) R_(i j k)). $
  Expanding the expression gives eight assignments. We evaluate it in log space and add $0.085 log(1-log P)$ to the earlier loss. The event factorization is a surrogate. It assumes conditional independence of choices along the three rays.

  #topic[Matched training]
  All nine variants start from the same protected checkpoint for each of three seeds. Optimizer state is reset. Each model trains for 480 further steps on the same 60 windows and 488,251 sampled orientations. Six other windows contain 38,349 orientations for diagnostics. Neither set contributes new physical sites. Each network has 42,620,266 parameters. All 27 final checkpoints and their optimizer states pass readback. We also check numerical derivatives, the eight-event expansion and the permutation and zero-response properties.
]
#note[*Scope of the comparison.* A stronger gradient from the structure loss can favour an action that fails after a visibility switch. Reducing the expected penalty is not equivalent to satisfying all three distance gates on an actual new view. We therefore preserve every seed, the optimizer and the separate readout of each encoded map.]
#endline[#evidence("attention_summary.csv","Bias measurements") · #evidence("contrast_fit.csv","All training runs") · #evidence("contrast_weights.csv","Model manifest") · #link(repo+"/blob/"+frame+"/src/splatgain/v8_contrast.py")[Operator and loss]]
#pagebreak()
#title("21")[What survives after the network writes?]
#image("response.svg",width:100%)
#caption(15)[The dot is the mean 10 cm difference in percentage points, signed transport minus each control. The line shows the range after omitting one recording. Each comparison first matches the three seeds within a recording. The 22 recordings are development data. These sensitivity ranges are not confidence intervals.]
#head(14)[Matched exposures, poses and point IDs. Parent is the common checkpoint before continuation. No pairs disables the signed message at inference without changing weights. Last columns sum repeated hits over three seeds. Their denominators are 1,478,082 and 2,735,358 repeated reference centres.]
#matrix((96pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),("Control","10 cm","2 cm","Near","Miss","PSNR","LPIPS","3 px","7 px"),
  (("Parent","85.6049","51.4344","6.270","0.400","19.535",".4026","1,113","12,424"),
   ("Signed","85.5666","51.4579","6.106","0.417","19.530",".4003","790","10,196"),
   ("Ordinary","85.5671","51.4613","6.104","0.417","19.529",".4003","790","10,191"),
   ("External solve","85.5680","51.4485","6.103","0.417","19.530",".4002","815","10,099"),
   ("Pooling","85.5312","51.4594","6.186","0.405","19.516",".4015","701","10,399"),
   ("No profile loss","85.5772","51.4594","6.237","0.399","19.513",".4033","843","10,819"),
   ("No pairs","85.5664","51.4579","6.104","0.417","19.530",".4003","785","10,196")),size:7.8pt)
#v(4pt)
#twin[
  #topic[The weak effect of a relation]
  The 25 recordings and folds produce 1,225 maps. We read the compact reference separately, giving 1,250 rows. Out of 283,008 solves, 49 require a second pass. All final residuals are below 0.001.

  Signed transport improves on pooling by 0.03546 points in the public group. Its difference from ordinary attention is −0.000468 points and its difference from a retrained model with permuted relations is −0.000669 points. Both change sign when a recording is omitted. The external solution leads by 0.00133 points. Removing the pair message at fixed weights costs just 0.000245 points.
][
  #topic[Addressing and survival]
  Moving all actions to different rays costs 0.653 points on average, with 20 losses in 22 comparisons. Correct spatial assignment matters more than the tested form of pairwise communication.

  The profile objective improves its own internal loss from 2.67339 to 2.65972. It reduces actual near errors, yet the old parent retains more strict profiles. On the corridor, the parent, signed model and pooling reach 27.484%, 27.375% and 27.449% respectively. The signed update loses to both on every fold. This version cannot replace the parent on the stated evidence.
]
#note[*An instructive counterexample.* Moving the actions to different points produces 1,343 correct 3 px sections, more than the parent. But it raises the near rate to 6.81% and the miss rate to 0.64%. Recovery alone rewards a rule that also writes false foreground. We keep both sides of the comparison.]
#endline[#evidence("contrast_score.csv","Complete scores") · #evidence("contrast_summary.csv","Per-seed summaries") · #evidence("contrast_effect.csv","Matched interventions") · #evidence("contrast_write.csv","Numerical checks")]
#pagebreak()
#title("22")[Can the network reach the disputed surface?]
#head(15)[Optical contact before editing. The mask is projected with the original visible weights. A ray counts when its active layer assigns at least 0.01 of the accumulated weight to marked points. We average recording percentages or fold percentages for seed 11. No coordinates or point lists enter the published tables.]
#matrix((129pt,1fr,1fr,1fr,1fr,1fr),("Point subset","Valid (%)","Failed (%)","Edge (%)","3 px (%)","7 px (%)"),
 (("Public, selected","93.35","81.60","90.37","87.41","87.82"),
  ("Public, message effect","36.56","30.90","33.28","31.81","30.77"),
  ("Office, selected","88.54","82.72","85.52","83.77","85.21"),
  ("Office, message effect","39.31","28.31","30.40","29.94","26.38"),
  ("Corridor, selected","21.83","22.61","22.98","23.20","23.95"),
  ("Corridor, message effect","2.05","2.18","2.60","2.67","2.55")))
#v(6pt)
#twin[
  #topic[From a point ID to a visible contribution]
  In the joint solve a ray can change only the points to which it is assigned. We tag every nominated point. In a second channel we tag selected points whose centre or a scale changes by more than 1 mm, or whose opacity changes by more than 0.01. In a third channel we compare the physical changes obtained with and without the signed relation. These are the message effects in Table 15.

  Rendering the tags as RGB and subtracting the known background gives the accumulated contribution of each subset without modifying depth. We evaluate the active layer of the original map. This describes optical contact before the edit. It can miss contributions entering the image after a change of visibility.

  Public sets show extensive optical contact even though signed messaging has little net effect. In the corridor only 23.2% of centres at a 3 px radius have contact with nominated points. At 2.67%, even fewer have contact with points showing a substantial message effect. These numbers identify different limitations. Increasing interaction strength is unlikely to fix a lack of accessible geometry.
][
  #topic[The position grid is another intervention]
  The output sets an axis-aligned range per spatial coordinate and encodes 16 bits per coordinate. Moving an extreme point can change the grid for all untouched points. A different file checksum need not imply a significant physical change.

  We reopen the signed, ordinary and message-disabled outputs at all three seeds. For 225 maps, we produce 450 controls. In the first we keep the original bounds, write only selected rows and clip out-of-range positions. In the second we store the unchanged input on the new grid. Re-encoding uses decoded positions. Double rounding can differ from quantizing a floating-point proposal once.

  In 288 of 450 layer records the bounds move. A total of 9,896,654 unselected coordinates counted by point record change after quantization. The largest displacement is 0.2313 mm. Locking the original bounds preserves a 0.60421 point signed improvement over the protected input. Ordinary attention gains 0.60480. Changing only the grid shifts the signed score by −0.000016 points. The small gap between networks survives the control.
]
#note[*Interpreting the optical test.* Reaching a pixel is necessary for many local updates. Reaching it does not identify the responsible surface or the correct action. The diagnostic uses evaluation depths to define failures and narrow centres, never to route the network.]
#endline[#evidence("address_contact.csv","Optical contact") · #evidence("address_write.csv","Position bounds") · #evidence("address_summary.csv","Encoded controls") · #evidence("address_read.csv","700 measurement rows")]
#pagebreak()
#title("23")[Refitting colour on the modified geometry]
#note[
  *A full-process check.* The support experiment on page 20 froze the old colour model. We now revise the Gaussian shapes before fitting colour. We include the additional angular table from page 18, using its simple mean estimator. Timing begins at process creation and covers all four maps through file delivery and exit.
]
#head(16)[All six methods had no observed GPU overlap in four of eight rounds. These are paired results on just those four, using expected depth on both sides. Mass is the designated primary intervention. Accuracy and error rates are percentages. The last column counts strict 3 px recovery per recording before averaging, also in percent.]
#matrix((92pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),("Method","Time (s)","10 cm","2 cm","Near","Miss","PSNR","SSIM","LPIPS","3 px"),
 (("GOFusion","87.406","65.985","22.114","6.859",".423","14.842",".5522",".4513",".006"),
  ("Directional","8.987","83.205","42.390","6.121",".135","15.122",".5554",".4383",".010"),
  ("Add table","8.991","83.205","42.390","6.121",".135","15.266",".5565",".4366",".010"),
  ("Mass","9.956","83.374","43.017","5.341",".163","15.179",".5501",".4206",".046"),
  ("Mild","9.934","83.341","42.731","5.822",".144","15.236",".5549",".4317",".003"),
  ("One slope","9.981","83.374","43.017","5.341",".163","15.173",".5497",".4214",".046")),size:7.55pt)
#v(6pt)
#twin[
  #topic[Controlling representation cost]
  Every new job reads the same 418 registered observations. Mass applies the full penalty on tangent covariance and compensates peak opacity, without moving the centre. Mild uses a quarter of that penalty. The single-slope control changes directional storage while keeping the full geometry revision.

  The mean background table adds 18,476 bytes per map. We use the response of the stored two-layer renderer to apply it at readout. No added point gets a metric depth. The job recomputes all three directional slopes after changing the shape, using only the original writing cameras and colours.

  Compared with the simpler directional map, Mass reduces the near rate by 0.78 points but raises the far rate from 10.54% to 11.12%. The absolute gain in narrow structures remains small. The 3 px percentages here differ from page 20 because the readout here uses the conditional expectation.
][
  #topic[Pairing the two primary programs]
  Five rounds have no observed overlap for both GOFusion and Mass. On these, their median times are 87.532 and 9.855 s, a ratio of 8.882×. The median individual ratio is 9.322× and only one pair reaches 10×. Peak GPU use is 1,004 versus 1,014 MiB. Host peaks are 2,550 and 2,207 MiB. The device counter records 7,945 versus 988 J, excluding host energy.

  Only five of 20 scene comparisons satisfy all eight quality tests, all on desk2. SSIM still trails the control on the mean. The xyz recording retains excess foreground. LPIPS regresses on room.

  In the same campaign, the previous directional implementation yields a ratio of 9.726× on its four screened pairs. The 10.44× in Table 10 refers to a different batch draw. Recording both is essential to assessing the reproducibility of a speed target.
]
#endline[#evidence("context_pairs.csv","48 process records") · #evidence("context_profiles.csv","Per-scene failures") · #evidence("context_structure.csv","Profile tests") · #evidence("context_summary.csv","Pairing policies")]
#pagebreak()
#title("24")[How much time can overlap actually save?]
#note[*A workload boundary.* One process receives four independent recordings. We let it prepare at most one recording while the preceding map is being built. This leaves more than a 10× gap in six of seven screened pairs. A robot supplying a single live stream cannot assume it has a second recording to prepare.]
#head(17)[Cold wall-clock time for the full batch. Each row uses its own GOFusion pairs with no observed overlap with another GPU process. Ratio divides the two medians. Paired is the median of individual ratios. GPU reports the candidate's peak process memory. Quality counts paired recordings passing all eight original tests.]
#matrix((1.4fr, .61fr, .76fr, .80fr, .85fr, .80fr, .72fr, .94fr, .90fr),
 ("Schedule","Pairs","GO, s","Our s","Ratio","Paired","≥10×","MiB","Quality"),
 (("Serial","7","86.341","8.127","10.623","10.360","4","958","7/28"),
  ("Sparse","6","89.978","7.818","11.509","11.110","4","958","6/24"),
  ("Ahead","7","86.341","6.947","12.428","11.448","6","1,114","7/28"),
  ("Moderate","7","86.341","6.942","12.437","11.080","4","1,118","7/28")),size:7.95pt)
#v(6pt)
#twin[
  #topic[Where the speed difference comes from]
  Serial repeats the full shape correction, angular table and directional refit on page 24. Sparse changes how we store rotations. A Gaussian whose orientation survives unchanged keeps its rotation code. Ahead adds preparation of the next recording. The first three methods use the same shape penalty. Moderate reduces its strength to a quarter.

  The preparation remains on the clock. In eight direct comparisons of Ahead to Serial, seven finish sooner and the median saving is 1.337 s. One batch takes 1.209 s longer. The largest change in accuracy is below .00018 percentage points at 10 cm. A compact writer alone already reaches a median-time ratio above 10×.

  #topic[Variation across runs]
  The same Serial method produced 8.882× on a previous draw. For Ahead the paired ratios range from 9.142 to 14.353. Leaving out any pair gives ratios of medians between 12.145 and 13.303. Including the round with a concurrent GPU process gives 12.474×.
][
  #topic[The cost of the extra work]
  For the primary comparison, median host memory falls from 2,550 to 2,212 MiB. CPU use falls from 181.08 to 42.40 core seconds and device energy from 7,925 to 768 J. This counter excludes the CPU. GPU memory rises by 110 MiB. The four output files total 13.949 MB against 14.032 MB for GOFusion.

  Expected-depth accuracy at 10 cm rises from 66.00% to 83.37%. At 2 cm it rises from 22.02% to 43.02%. The fraction too near falls from 6.86% to 5.34%. Missing depth falls from .422% to .163%. PSNR increases from 14.84 to 15.18 dB. LPIPS falls from .4513 to .4206 while SSIM falls from .5522 to .5501.

  All seven passes of the full quality test come from desk2. Moderate has a higher mean SSIM but poorer 3 px recovery. The workstation data do not establish simultaneous superiority under the same memory limit.
]
#image("spatial_timed.svg",width:99%)
#caption(16)[The same seven pairs, evaluation at 20 and 40 mm. All 28 comparisons improve 5 cm F1. The xyz reversal in B occurs on every round. #recent("surface_summary.csv","Spatial counts") · #recent("surface_effect.csv","Sensitivity")]
#endline[#evidence("prefetch_pairs.csv","40 processes") · #evidence("prefetch_summary.csv","Resource comparison") · #evidence("prefetch_internal.csv","Within-round controls") · #evidence("prefetch_stability.csv","Leave-one-out") · #evidence("prefetch_profiles.csv","Per-recording tests")]
#pagebreak()
#title("25")[Which part of a thin surface is observable?]
#head(18)[For each reference peak at radius three, we project the foreground and both flanks into twelve nearby writing frames. All three samples must be distinct, agree within 10 cm and retain both contrasts. Columns show percentages of all reference centres, including those outside the usable cameras. The last column deliberately shifts the projection 24 pixels horizontally before allowing two pixels of matching tolerance.]
#matrix((1.5fr,1fr,1fr,1fr,1fr,1fr,1fr),("Input","Centres","Exact","Within 2","Within 4","Both at 2","Wrong at 2"),
 (("Room, clean","39,060","97.555","99.708","99.772","98.884","—"),
  ("Room, noisy","39,060","53.574","96.313","98.282","88.410","17.929"),
  ("TUM, tracked","16,742","15.369","31.950","43.591","13.380","—"),
  ("Corridor","6,311,228",".819","7.979","17.697",".454","5.665")))
#v(5pt)
#twin[
  #topic[Repetition across observations]
  We use all eligible orientations and count a centre once. For the two-set test one orientation must survive in both sets. The synthetic and TUM sets divide the writes by parity. The corridor uses two separate traversals. An exact hit here means projection without allowing image displacement. It still has a depth tolerance.

  The room keeps identical cameras and reference images in both rows. Changing the writing depths alone removes almost 44 percentage points of single-view support. Restricting attention to one integer coordinate overstates what is missing. Searching a neighbourhood can accept unrelated structures. Table 18 uses the same offset for the three samples in one observation. Different views may choose different offsets.

  The corridor contains 4,872,258 narrow-profile centres at least four metres away. Only 326 centres are supported by both traversals at zero displacement. At two pixels the deliberately misplaced projection also recovers many profiles. This limits what a single depth image can establish about a physical object.
][
  #topic[Writing support and optical support]
  In the clean room, 28,846 of 31,263 proposed three-Gaussian sections have substantial support in other writing views. Adding them to a frozen base reduces mean three-pixel recovery from 38.63% to 9.81%. Even keeping only the foreground in that extra layer gives 9.72%.

  Consider $n$ identical projected Gaussians with peak $p$ and spread $sigma$. Their combined opacity at offset $x$ is $1-(1-p exp(-x^2/(2 sigma^2)))^n$. When the centre reaches half opacity, the positive half-width is
  $ x = sigma sqrt(2 log(p/(1-2^(-1/n)))) . $
  Duplicating a weak response can move a visible boundary even when its centre stays fixed.

  Among 702,687 new near errors in the clean room, 512,049 are pixels where every individual contribution falls below .5. Only 7.31% of new corridor errors are in this class. Requiring the strongest contribution to reach .84 raises clean three-pixel recovery to 58.19% but still adds 11,191 near errors. The noisy and real conditions lose overall accuracy.
]
#note[*Diagnostic boundary.* The observation tests use reference coordinates and depths. They cannot select a camera correction, remove a difficult query or serve as labels for the later foreground experiment. The TUM sensitivity analysis uses the 417 writes shared with both motion-capture clocks. Dashes indicate omitted controls in this table.]
#endline[#recent("observed_summary.csv","Support counts") · #recent("shift_summary.csv","Offset controls") · #recent("strip_summary.csv","Actual overlays") · #recent("peak_overlap.csv","Optical attribution") · #recent("peak_summary.csv","Peak controls")]
#pagebreak()
#title("26")[Two exposures, one shared camera correction]
#note[*A controlled intervention.* Motion capture improves apparent geometry when supplied at depth time. It also changes the evaluation cameras. To test an actual estimator, we fit only to registered writing frames and keep all 81 evaluation cameras fixed. All 418 writes enter the map. One lacks paired motion capture, leaving 417 for the later trajectory check.]
#twin[
  #topic[Two measurements of a moving rig]
  Let $T_i$ transform a colour camera into world coordinates. The depth-to-colour transform $A_i$ uses the signed difference of timestamps and the adjacent tracking estimates. We interpolate translation and the relative rotation vector, with a short extrapolation at the ends. The estimate stays fixed inside the solve. The depth point enters the world as $X=T_i A_i z K^(-1) tilde(u)$.

  For each of six neighbours, we compare predicted range with bilinearly sampled depth, rejecting invalid or discontinuous interpolation. The second residual compares smoothed grey values in the two colour exposures. Each normalized residual has a world gradient $a$. Under left multiplication, its derivative with respect to the relative pose increment has blocks $.03a$ and $.015(X times a)$.

  #topic[One source point, many observers]
  The depth measurement has one shared perturbation $h$ with unit prior precision, scaled by $.012+.0025z^2$ metres. Its derivative $b$ includes the change in sampling position in the source colour exposure. Stacking the camera differences in $delta$, we minimize
  $ 1/2 h^2 + 1/2 norm(r + B delta + b h)^2_W . $
][
  #topic[The coupling that survives elimination]
  Write $c=B^top W b$ and $s=1+b^top W b$. The profiled Hessian and gradient are
  $ H=B^top W B - c c^top/s, $
  $ g=B^top W r - c (b^top W r)/s . $
  The subtraction couples different target cameras. A separate scalar fit for each pair would remove these terms. All pose differences return to world coordinates. We fix the initial colour pose and damp each update. The latent range correction is discarded after each linearization. We resample colour at the measured points and build new maps.

  #topic[What the pose estimates explain]
  Relative to depth-time motion capture, mean sequence RMS falls from 56.92 to 51.68 mm with a fixed first colour anchor, and from 34.30 to 29.69 mm with one rigid alignment. The photometric variant reaches 51.61 and 36.23 mm. It improves several map averages despite less accurate relative motion.

  Keeping the two clocks and eliminating range instead of fixing it improves both depth tolerances and PSNR on each recording. All four lose three-pixel recovery. Denser sampling with twelve iterations makes accuracy at 2 cm worse on all four than the original tracker.
]
#v(10pt)
#head(19)[Four TUM development recordings, 640-pixel-wide maps from the same 160-pixel-wide pose solver, evaluated with the common ray-band reader. Image still uses measured depth to test visibility.]
#matrix((1.4fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),("Update","10 cm","2 cm","Near","Miss","3 px","PSNR","LPIPS"),
 (("Tracker","85.502","44.572","4.037",".204",".680","15.144",".4088"),
  ("Fixed range","86.906","44.100","4.538",".242",".555","15.033",".4067"),
  ("Profile","87.303","45.895","4.565",".245",".356","15.148",".4034"),
  ("Image","87.337","47.548","4.573",".202",".599","15.390",".4054"),
  ("Reversed time","86.523","39.369","4.162",".263",".543","15.023",".4135")))
#endline[#recent("pose_summary.csv","Supplied-camera study") · #recent("motion_summary.csv","Full comparison") · #recent("motion_change.csv","Leave-one-out") · #recent("motion_error.csv","Trajectory checks")]
#pagebreak()
#title("27")[Discrete camera and foreground decisions]
#note[*What changes in the file?* A cell may expose the original map, keep a foreground Gaussian, place a new one or revise an old one. A common small rotation affects all incoming points from one source. We can sum this finite model exactly, then inspect the selected Gaussians after quantization.]
#twin[
  #topic[Competing for the same space]
  Two sets of writing cameras propose thin foregrounds. We retain one point per set per 4 cm cell. The revision keeps the old orientation and averages the two centres and colours. Each tangent scale becomes the geometric mean of the two scales. A cell lacks the revision option if either proposal is absent.

  We perturb the incoming camera about two axes by angles corresponding to zero and ±2 pixels near the principal point. For each action and rotation, a pinhole Jacobian projects the ellipsoid onto eight other writing views. A five-by-five stencil around the projected centre tests coverage. A point with contribution at least .70 can take over a ray unless the base depth is more than 10 cm nearer.

  Relative to the base map, the measured utility rewards correct readings at 10 cm and 2 cm and penalizes added near errors, damaged correct readings and colour discrepancy. The model assigns an additive correction to this utility. Separate supervisory views supply targets. The base map already uses all writing cameras. Excluding the proposing pair from the local test does not exclude their indirect effect on the base.

  #topic[One incoming pose per camera]
  Let $s_(i a)(h)$ be the score of action $a$ in cell $i$ for a rotation $h$. Exposing the base scores zero. An unchanged point scores equally at all rotations. The prior $pi(h)$ is a discretized Gaussian over integer offsets with scale 1.5 pixels. Conditional on rotation, the cells are independent in this model.
][
  The per-cell normalizer and conditional action probabilities are
  $ Z_i(h)=sum_a exp(s_(i a)(h)), $
  $ q_(i a)(h)=exp(s_(i a)(h))/Z_i(h). $
  The marginal rotation distribution satisfies $p(h) prop pi(h) product_i Z_i(h)$. We remove the cell's own factor from this distribution, normalize again and feed the result into the next three attention blocks along with the action marginals.

  #topic[When one edit changes another]
  Let $e_i$ indicate that the cell uses incoming information through birth or revision, and let $m_i(h)=E[e_i ∣ h]$. Increase both incoming scores of cell $j$ by $epsilon_j$. For $i!=j$, holding all other scores fixed,
  $ (partial E[e_i])/(partial epsilon_j)
    = E_p[m_i m_j]-E_p[m_i] E_p[m_j]. $
  This follows by differentiating the normalized finite sum. Conditional independence removes the within-rotation covariance. The diagonal instead has the full Bernoulli variance.

  We divide each off-diagonal response by the geometric mean of the two variances of $m$ after adding .0025 to each. Twice this signed response biases attention. Exhaustive enumeration of a small graph and automatic differentiation reproduce the marginals and off-diagonal derivatives within double-precision tolerance.

  At delivery, we take the marginal rotation mode and choose the best nonempty action if its score exceeds .08. This rule can differ from the joint mode. Nor does exact summation account for occlusion among nearby edited cells. We test the physical output separately.
]
#endline[#link(repo+"/blob/"+frame+"/src/splatgain/v9_partition.py")[Finite solver] · #link(repo+"/blob/"+frame+"/tests/test_v9_partition.py")[Enumeration] · #recent("options_write.csv","Proposals") · #recent("options_label.csv","Supervision") · #recent("partition_models.csv","Model states")]
#pagebreak()
#title("28")[An old foreground can be retained or removed]
#image("tradeoff.svg",width:100%)
#caption(17)[The strongest projected point must reach .70. Each pair compares the unchanged base to the conditional model. The two synthetic rows share a room. The last row uses three leave-one-traversal-out tests at one site. The geometric profile test requires the centre and both flanks to keep the correct range and depth contrast.]
#twin[
  #topic[Training with independent observations]
  We use the original sixty TUM windows, six diagnostic windows and three seeds. The twenty inputs per proposal and pose include coverage, agreement, gain, harm, free-space conflict and colour discrepancy. Six supervision cameras supply separate local utility targets. The 46,219 training cells include 11,933 with both sources present.

  The conditional, ordinary-attention, external-solve and pooling variants have 42,989,678 declared parameters each. We keep every final 600-step checkpoint. Three additional 12-component scale vectors receive gradients only under the conditional bias. Internal loss averages .4024 for the conditional model, .4015 for ordinary attention, .4090 for the external solve and .4010 for pooling.

  All 585 extra files are written before evaluation. Two inactive Gaussians keep the quantizer bounds fixed. A second test uses .84 as a sensitivity check. Neither threshold participates in the clock on page 25.
][
  #topic[The cost of an extra foreground]
  At .70, all 15 conditions recover more three- and seven-pixel profiles. All 15 also yield more surfaces that are too near. Accuracy at 10 cm improves in six and worsens in nine. Mean PSNR and SSIM fall in each condition, while LPIPS improves in 14.

  In the corridor only 179 of 24,576 cells have proposals from both traversals. The model revises about 24 cells per seed. Most decisions concern retention, removal or birth. A reliable match is a prerequisite for a meaningful choice between revising and replacing a surface.

  #topic[Testing the conditional bias directly]
  We suppress only the learned bias at fixed weights. This changes 395 actions. Including changes to the selected rotation of active incoming points raises the count to 491 of 239,334 repeated cells. The live model gains at 10 cm on six conditions and loses on eight, with one tie. Against the purely analytical criterion it wins only three. A benefit of the extra foreground is insufficient to attribute its effect to this interaction.
]
#v(10pt)
#head(20)[Three-pixel recovery in percent by physical controller. Equal uses the analytical ranking with the active count of each corresponding network. All controllers use the same stored parent maps.]
#matrix((1.26fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Condition","Original","Analytic","Equal","Pool","Plain","Conditional"),
 (("Clean","38.634","53.284","53.278","53.034","53.130","52.997"),
  ("Noisy","21.249","23.045","22.982","22.747","22.791","22.695"),
  ("TUM",".680",".918",".925",".927",".874",".894"),
  ("Corridor",".0578",".0581",".0582",".0581",".0582",".0581")),size:7.65pt)
#endline[#recent("partition_write.csv","585 outputs") · #recent("partition_summary.csv","Comparisons") · #recent("partition_changes.csv","Action changes") · #recent("partition_effect.csv","Paired effects") · #recent("partition_receipts.csv","Weights")]
#pagebreak()
#title("29")[A new office reverses the fine-depth ranking]
#image("office.svg",width:100%)
#caption(18)[Same 116 held cameras in one additional ICL-NUIM room. Each line gives one path and sensor condition. Both mappers consume 640 × 480 inputs and the supplied poses. Only the depth used to build the map changes between the two sensor conditions. Values on the right of zero favour the registered Mass method.]
#head(21)[Registered ray-band comparison. Rate columns are percentages and paths receive equal weight. PSNR and SSIM favour larger values. LPIPS and missing depth favour smaller values.]
#matrix((1.58fr,1fr,1fr,.86fr,.86fr,1fr,1fr,.92fr,.92fr,.92fr),
 ("Sensor / method","10 cm","2 cm","Near","Miss","3 px","7 px","PSNR","SSIM","LPIPS"),
 (("Clean / GO","98.661","82.179",".309",".009","48.18","69.85","32.027",".9404",".0838"),
 ("Clean / Mass","99.402","95.893",".235",".020","32.95","59.35","30.924",".9080",".1850"),
 ("Noisy / GO","97.163","70.493","1.588",".025","25.74","51.99","31.640",".9414",".0864"),
 ("Noisy / Mass","98.088","60.459","1.259",".084","11.91","38.80","29.904",".8939",".2167")),size:7.55pt)
#v(4pt)
#twin[
  #topic[What the new room tests]
  Before decoding the first evaluation frame we committed 96 original maps, 16 external files, 312 supplementary foregrounds, 13 weight identities and the input and scoring programs. The four paths share a synthetic room. The 574 writes exclude the 116 query times. All conditions use the same 35,351,092 measured positions.

  At 10 cm, SplatGain improves on each path in both conditions. At 2 cm, it wins on all four clean paths and loses on all four noisy paths. Omitting any one path leaves a clean advantage of 11.72–15.54 points and a noisy deficit of 8.86–10.82 points. The room therefore tests a different limit than a single aggregate depth threshold.

  All eight comparisons lose on missing depth, edge accuracy, both profile widths, SSIM and LPIPS. None passes all nine primary quality criteria. Even on pixels with a valid reference range, PSNR trails by 1.11 and 1.74 dB.
][
  #topic[Capacity and the additional foreground]
  The full-width clean maps occupy 8.19 MB on average against 25.97 MB. The noisy files use 7.99 and 27.73 MB, respectively. At 160 pixels wide, the clean comparison reverses to 5.91 versus 1.36 MB. A common input resolution does not fix storage or cost.

  Adding the conditional foreground raises clean three-pixel accuracy to 46.80%. The analytical selection reaches 47.37%, below GOFusion at 48.18%. With noisy depth the same three rates are 13.59%, 13.93% and 25.74%. The learned addition harms more 10 cm readings than it repairs in the noisy condition.

  #topic[A one-pixel audit]
  A secondary 160-wide result has a threshold discrepancy at 2.475 versus 2.375 m. Reversing the order of two floating subtractions changes one near-error transition. Rerendering reproduces both counts. The archived scores remain unchanged.
]
#endline[#link(repo+"/commit/38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f")[Pre-score commit] · #recent("office_summary.csv","Primary results") · #recent("office_change.csv","Paired effects") · #recent("office_layers.csv","Supplement") · #recent("office_boundary.csv","Boundary audit")]
#pagebreak()
#title("30")[The same view can pass at 10 cm and fail at 2 cm]
#align(center)[#image("../../../results/v9/frames/office_3_10_noise.jpg",width:88%)]
#caption(19)[Synthetic office, noisy depth, path 3, camera 10. Above, the reference, GOFusion and the registered SplatGain map. Below, green and red indicate gains and losses relative to the control. On the right two error maps blue is far and orange near. The lower row uses 2 cm. The film frame serves only for display.]
#twin[
  #topic[What the individual view reveals]
  For the filing cabinet in Fig. 19 both methods pass 98% of observations at 10 cm. With a 2 cm tolerance the control reaches 88.69% and SplatGain 48.82%. The new map recovers 16,072 positions and loses 138,550. The wall and cabinet interiors account for visible disagreement away from the object boundaries.

  The reverse outcome occurs on the ceiling in path 0 at camera 26. At 2 cm the control reaches 11.85% and SplatGain 46.28%. Missing the ceiling in either map would be costly. We show both extrema and release the ordered frames.

  On path 2, camera 9, clean inputs produce a difference of only 285 correct positions out of 307,200. A visible rack and small fittings still lose contrast. The full-frame metric alone cannot describe their quality.
][
  #topic[How many wide-tolerance hits are near?]
  Across the 116 views, SplatGain leads at 2 cm on 115 with clean inputs and on 23 with noisy inputs. With noisy depth, 38.20% of the reference positions produce a prediction more than 2 cm too near. Only 1.26% exceed 10 cm in that direction. The difference is 36.94 percentage points. For GOFusion it is 16.49 points. We compute each percentage by path before averaging.

  This suggests a measurable interaction between noise and depth aggregation. Other explanations include geometry errors, support size and association. The order experiment on page 33 returns to development data. We do not retune on this office.

  #small([Adapted from #link("https://www.doc.ic.ac.uk/~ahanda/VaFRIC/office_room.html")[ICL-NUIM Office Room] by A. Handa, T. Whelan, J. McDonald and A. J. Davison. Scene by Jaime Vives Piqueres. #link("https://creativecommons.org/licenses/by/3.0/")[CC BY 3.0]. We restored the image row convention, rendered both maps, resized panels and added diagnostics.],size:8.1pt)
]
#endline[#link(repo+"/releases/tag/iros-v9-office-20270101")[Full paired video] · #recent("movie_order.csv","Timeline") · #recent("movie_views.csv","Per-view counts") · #recent("movie_bias.csv","Signed errors")]
#pagebreak()
#title("31")[Can we trim just the unsupported side?]
#note[*Intervening on the old map.* The conditional foreground on page 29 adds near errors in all 15 conditions. We now change the two original Gaussian layers. The colour parameters and number of primitives remain fixed. A pixel can change colour because visibility changes.]
#twin[
  #topic[The exact change to a spatial kernel]
  Take a Gaussian with centre $mu$, two tangent directions in $R$ and tangent standard deviations in a diagonal matrix $D$. Let $u$ be the two local tangent coordinates in units of standard deviation. Keep the normal direction fixed. For a normalized triple $(c,v_1,v_2)$, multiply the kernel by
  $ exp(-1/2 eta (c+v^top u)^2), quad eta>=0. $
  Define $k=eta/(1+eta v^top v)$. Completing the square gives a new centre and tangent covariance,
  $ mu'=mu - R D k c v, $
  $ Sigma'=R D (I-k v v^top) D R^top . $
  The peak is multiplied by $exp(-k c^2/2)$. Reversing $c$ reverses the displacement while keeping the peak and covariance. Taking $c=0$ gives a centred contraction. Each continuous density is everywhere bounded by the original. Perspective, quantization and visibility changes can still make a reading worse.

  For the bounded control we solve the displacement formula for the largest strength that moves the centre by at most 2 cm. The quantizer retains the old bounds. An update outside those bounds is rejected in full.
][
  #topic[Choosing a side from actual observations]
  We evaluate projected support at nine points of a product Gauss–Hermite rule. At each point let $S$ count measurements supporting the point, $F$ those passing through it and $A$ those also passing through at all four neighbouring pixels. The local margin is
  $ m=(.65 A + .35 F - .50 S)/(2+S+F). $
  Within each writing set we average $m (c+v^top u)^2$ using the quadrature weights. The smaller of the two means sets the score of a direction. We take the strongest of 57 directions and use 1.2 times its positive score as $eta$. A discontinuous visibility test has no exact quadrature guarantee.

  #topic[The geometric trade-off]
  This edit reduces near errors in all 15 conditions. Missing depth improves in none. In the corridor we remove 2,186,599 near predictions but lose 1,041,418 correct readings and add 287,591 misses.

  Adding the fixed foreground from seed 11 can restore profiles. Even an additional full map for filling lost positions fails the joint condition on the real recordings. We retain this extra-storage variant as an explanatory control.
]
#v(6pt)
#head(22)[Original to one-sided edit alone. Each row reports percentages averaged over recordings or folds. The earlier mass compensation and the additional foreground are separate interventions.]
#matrix((1.05fr,1.44fr,1.41fr,1.32fr,1.48fr),("Condition","10 cm","Too near","Missing","3 px"),
 (("Clean","99.348 → 99.366",".223 → .202",".0151 → .0154","38.634 → 39.373"),
  ("Noisy","98.635 → 98.686",".663 → .598",".0485 → .0502","21.249 → 21.540"),
  ("TUM","85.502 → 85.411","4.037 → 3.872",".2037 → .2118",".680 → .540"),
  ("Corridor","29.551 → 28.979","30.262 → 29.063","2.147 → 2.305",".0578 → .0584")))
#endline[#recent("trim_write.csv","Changed files") · #recent("trim_summary.csv","Joint tests") · #recent("trim_effect.csv","Matched controls") · #recent("trim_boundary.csv","Rounding audit")]
#pagebreak()
#title("32")[When the optical order pulls a surface closer]
#twin[
  #topic[An inequality at a fixed pixel]
  Sort the contributing primitives by increasing centre depth $z_i$. Let $a_i$ denote the projected opacity at the pixel and $T_i=product_(j<i)(1-a_j)$ its incoming transmittance. Set $p_i=a_i/(sum_j a_j)$ on a non-empty support. The composited mean and the opacity-only mean differ by
  $ (E_p[T z])/(E_p[T]) - E_p[z]
    = ("Cov"_p(T,z))/(E_p[T]) . $
  Twice the covariance equals
  $ sum_(i,j) p_i p_j (T_i-T_j)(z_i-z_j). $
  Every term is non-positive. For two equal contributions of opacity $a$ at $z plus.minus d$, the composited estimate is $z - a d/(2-a)$. At $.90$ opacity and $d=3$ cm the displacement toward the camera is 24.55 mm. A direct two-point GPU test reproduces this value.

  This is an ordering property of a fixed list. Multiple objects, a slanted surface or a real discontinuity may require the closest mode. The inequality never identifies the true depth by itself.
][
  #topic[Changing the reader or the stored map]
  We keep the layer chosen by the existing ray-band rule. Collect all projected centres within 10 cm of its readout and retain contributors beyond the original early opacity cutoff. Compute the difference of the two means on this list. Shift adds it to the original depth up to 5 cm. The visibility mask and colour are unchanged.

  For a physical intervention, we compute this shift only at the original writing cameras, restrict it to visible measurements, project the proposed corrections on the stored point normals and move each centre by at most 4 cm. A measured control scales the proposed motion using the residual at that pixel. A second control keeps the smaller displacement only when both writing groups agree in sign.

  All six physical edits preserve the other Gaussian parameters and the original quantizer bounds. The test includes 90 new maps and 180 reads. The office on page 30 never enters this experiment.
]
#head(23)[Accuracy within 2 cm. Shift uses the same map with a different reader. Order moves real points. Reverse negates that displacement. Measured estimates the correction scale. Both requires agreement between the two source groups. All physical edits use the original ray-band reader.]
#matrix((1.25fr,1fr,1fr,1fr,1fr,1fr,1fr),("Condition","Original","Shift","Order","Reverse","Measured","Both"),
 (("Clean","97.803","94.785","97.760","94.062","97.988","97.953"),
 ("Noisy","72.452","89.248","84.909","49.104","82.381","80.248"),
 ("TUM","44.572","29.994","33.377","41.753","41.232","42.248"),
 ("Corridor","6.912","6.416","6.796","6.943","6.886","6.911")))
#v(7pt)
#topic[A mechanism with an informative reversal]
Across the four noisy living-room paths the physical Order intervention improves accuracy by 12.46 points. Leaving out any path gives 10.07–13.58 points. Three-pixel recovery falls from 21.25% to 20.58% and PSNR falls from 25.27 to 25.09 dB. On TUM, Order loses 11.20 points of fine-depth accuracy. Even the measured and two-group controls lose on all four real recordings. In the original TUM files, 28.75% of measured positions are between 2 and 10 cm too far and only 12.18% are too near. A common correction toward the back aggravates the dominant error.
#endline[#recent("order_write.csv","Physical changes") · #recent("order_summary.csv","All readers") · #recent("order_effect.csv","Paired comparisons") · #link(repo+"/blob/"+frame+"/src/splatgain/v9_order.py")[Estimator]]
#pagebreak()
#title("33")[When can a message change a physical decision?]
#note[*A sufficient condition at fixed scores.* We rerun the conditional actor with and without its covariance bias and reproduce 90 stored files byte for byte. A margin calculation identifies the cells that must keep the same geometric choice for every score perturbation inside the observed envelope.]
#twin[
  #topic[How large can the interaction be?]
  In the finite model on page 28 let $R_i$ be the range of conditional usage probabilities across the rotations and let $p_(max)$ be the largest rotation probability. Variance is no larger than mean squared error about any constant. Taking the midpoint of the range, then the response at the most likely rotation, gives
  $ "Var"_p(m_i) <= R_i^2 min(1/4, 1-p_(max)) . $
  Cauchy–Schwarz bounds the magnitude of a cross response by the geometric mean of the corresponding variances.

  Of 160,650 repeated cells with an incoming observation, 8.72% have a peak camera probability of at least .95 at the intermediate stage. A further diagnostic finds a conditional variance below .001 in 55.26% of these cells. Individual cross responses can reach .186 before normalization. A nonzero derivative still needs to change a physical action.

  #topic[Uncertain rotation]
  Let $epsilon_i(h)$ be the largest absolute score difference among actions in cell $i$ at rotation $h$. Bounding each exponential by its multiplicative change implies
  $ abs(log Z_i'(h)-log Z_i(h)) <= epsilon_i(h). $
  The camera log score $L(h)$ can therefore move at most $D(h)=sum_i epsilon_i(h)$.
][
  #topic[From log scores to discrete output]
  Let $h_(max)$ maximize the original log score. Every possible rotation winner lies in
  $ { h ∣ L(h)+D(h) >= L(h_(max))-D(h_(max)) } . $
  If this set contains only one element, the common rotation is stable. We keep the score for exposing the base at zero and subtract .08 from each other action score. If the winner is identical at all remaining rotations and its gap to the runner-up always exceeds $2epsilon_i(h)$, then the class is stable throughout the envelope.

  Exposing the base and retaining an old foreground are independent of the incoming rotation. Birth and revision require a stable rotation as well. We allow an extra numerical margin of one millionth and reject certificates when the two precisions disagree on the winning rotation.

  #topic[The difference between proof and observation]
  The sufficient condition covers 225,722 of 239,334 repeated cells. Of the remaining 13,612 cells, only 491 change action or active rotation. A single changed Gaussian can still affect many pixels. The envelope uses measured changes from two forward passes. It cannot justify skipping inference or establish stability to new scenes, options, training runs or sensor noise.
]
#v(7pt)
#v(9pt)
#head(24)[Conditional geometry stability at three seeds. Repeated cells count the three interventions separately. The final column is the sufficient bound as a fraction of all cells in that row.]
#matrix((1.35fr,1.2fr,1fr,1.25fr,1fr),("Conditions","Cells","Changed","Certified","Share (%)"),
 (("Clean room","15,219","57","13,072","85.893"),
  ("Noisy room","98,304","124","93,647","95.263"),
  ("TUM","52,083","129","47,198","90.621"),
  ("Corridor","73,728","181","71,805","97.392"),
  ("Total","239,334","491","225,722","94.313")))
#endline[#recent("certificate.csv","Replay counts") · #recent("response.csv","Moment checks") · #recent("certificate_summary.csv","Group bounds") · #link(repo+"/blob/"+frame+"/tests/test_v9_certificate.py")[Perturbation tests]]
#pagebreak()
#title("34")[What if the program receives just one recording?]
#note[*A separate workload.* The comparison on page 25 exploits four independent recordings. We now launch a fresh process for every recording and allow no preparation of a subsequent run. This isolates a practical limitation of the batch number. Each recording is still available in full. A live robot may need a map much sooner.]
#head(25)[Eight cold starts per method under shared device occupancy. Times add all eight complete processes, including exit. Ratios use the same two orders for each recording. Depth is the original per-layer conditional expectation. Memory is the observed peak of the program and its descendants.]
#matrix((1.28fr,1fr,.79fr,.75fr,.87fr,.87fr,.78fr,.75fr,.81fr,.81fr),
 ("Method","Sum s","Ratio","MiB","10 cm","2 cm","Near","Miss","SSIM","LPIPS"),
 (("GOFusion","176.048","1.000","1,004","66.080","22.081","6.863",".422",".5516",".4514"),
 ("Original","39.310","4.478","884","83.374","43.017","5.341",".163",".5501",".4206"),
 ("Profile","41.373","4.255","1,002","85.234","44.343","5.813",".195",".5540",".4199")),size:7.5pt)
#v(6pt)
#twin[
  #topic[Which computations are included?]
  All three programs run the original tracking task for each recording. Original uses the compact rotation writer, full support revision and directional refit. Profile estimates relative motion at the two exposure times. We assemble its shared-range system on the CPU before initializing any Gaussians. The geometry and colour updates therefore see the corrected observations. GOFusion receives the original track.

  At each stage, an independent input check compares the sensor content and initial cameras with their historical identities. For Profile, an additional check composes the revised trajectory with the exposure transform. All 418 writing frames survive. After timing we evaluate each file again on the 81 evaluation positions.

  The three methods run twice per recording, reversing the complete order the second time. We observe a separate client at all 21,364 samples. That client holds 1,302 MiB. A further 550 MiB dispatcher context keeps this work separate from the idle-admission queue. Total device energy belongs to the shared GPU.
][
  #topic[What a short clip costs]
  Relative to GOFusion, the speed ratio for Profile has median 3.59 and spans 3.18–6.20 across the eight pairs. None reaches ten. The ratio of total times is 4.26. Original has the faster total time among our two variants. The difference between these observations and the batch comparison includes device load, order, overlap and repeated startup.

  #topic[The same files must also pass on quality]
  Profile has higher mean accuracy at both depth tolerances and improves all eight mean quality criteria relative to GOFusion. PSNR rises from 14.83 to 15.22 dB. Only two paired recordings pass all eight tests together. Both are desk. Relative to Original, mean near and missing rates rise.

  With the ray-band readout on both sides, accuracy within 10 cm is 76.69% for GOFusion and 87.67% for Profile. Profile restores only .52% of three-pixel sections. These numbers limit the case for fine structures even when aggregate depth looks favourable.
]
#image("cold_clips.svg",width:99%)
#caption(20)[Profile against GOFusion. Each bar is a fresh process. Labels average the two individual ratios. On desk both trials pass all eight quality tests, but use 50 MiB more GPU memory. On room, Profile saves 2 MiB and loses on missing depth and LPIPS. No pair satisfies every resource and quality condition.]
#endline[#recent("shared_clip.csv","All 24 processes") · #recent("shared_clip_read.csv","48 reads") · #recent("shared_clip_pairs.csv","Pairing") · #recent("shared_clip_summary.csv","Aggregate cost") · #recent("native.csv","CPU accuracy")]
#pagebreak()
#title("35")[Do the camera gains survive a complete rerun?]
#note[*Eight rounds with seven programs.* Every run starts from the original RGB-D data and writes a fresh set of four map files. The primary comparison places GOFusion and Profile next to each other in the execution order. Rounds 0, 1 and 3 have at least one observed overlapping GPU client in the pair. The five remaining rounds are free of observed GPU overlap across all seven programs. CPU load can still vary.]
#head(26)[Screened pairs from 56 processes. Time is the median over four-recording batches. Ratio divides the external median by the row median. GPU is peak process memory in MiB. Joint counts the 20 paired recordings on which all eight image and depth tests pass. Each method uses its own actual file and expected depth.]
#matrix((1.24fr,.90fr,.84fr,.86fr,.86fr,.84fr,.83fr,.87fr,.89fr,.86fr,.84fr),
 ("Program","Time s","Ratio","GPU","10 cm","2 cm","Near","PSNR","SSIM","LPIPS","Joint"),
 (("GOFusion","92.589","1.000","1,004","65.96","21.97","6.85","14.84",".5523",".4517","—"),
 ("Original","9.865","9.386","966","83.37","43.02","5.34","15.18",".5501",".4206","5/20"),
 ("Profile","10.709","8.646","1,130","85.23","44.34","5.81","15.22",".5540",".4199","5/20"),
 ("Ahead","10.488","8.828","1,166","85.23","44.34","5.81","15.22",".5540",".4199","5/20"),
 ("Quick","10.259","9.026","1,082","85.10","44.21","5.54","15.24",".5536",".4204","2/20"),
 ("Image","10.237","9.045","1,186","84.85","43.58","5.95","15.47",".5587",".4243","5/20"),
 ("Balanced","10.199","9.078","1,170","85.11","44.14","5.43","15.32",".5554",".4192","6/20")),size:7.45pt)
#v(5pt)
#twin[
  #topic[One adjustment changes more than the pose]
  The same tracker supplies the original observations in every program. Profile uses the CPU implementation on page 35 and refits the colours after moving the cameras. Ahead here adds pipelining of the next recording to Profile. The earlier Ahead on page 25 uses the original trajectory. Quick takes three motion steps with wider spacing. Image uses the photometric residual and the depth visibility check. Balanced assigns a quarter weight to geometry and takes four steps.

  The five Profile ratios span 8.04–9.07, with a median of 8.94. None reaches 10×. Omitting one round leaves ratios of medians between 8.52 and 8.94. Including every round gives 8.73×. Both individual ratios above ten occur when there is GPU overlap.

  Relative to Original, both depth thresholds improve, but the near error rate rises and the missing rate goes from .163% to .195%. Comparing only against GOFusion would conceal this cost.

  #topic[What does Profile itself add?]
  On the five common rounds, Profile raises accuracy within 2 cm over Original by 1.326 percentage points. Removing room reduces the gain to 0.015 points. Removing desk reverses all three mean colour comparisons against Original. Near errors rise under every omission. We keep the original choice of method.
][
  #topic[Which resources and scenes improve?]
  The external and Profile maps occupy 14.032 and 13.949 MB. Host peaks are 2,550 and 2,201 MiB. CPU use drops from 200.49 to 58.08 core seconds. The device energy counter falls from 8,353 to 977 J, excluding the host. Peak GPU memory rises by 126 MiB.

  Profile beats the control on all eight means. Only desk clears all tests on each run. On desk2, lower PSNR and SSIM persist. On xyz, the near error rate increases by .58 percentage points. On room, the missing fraction and LPIPS worsen.

  Even with the trajectory fixed, the compact writer changes from 11.51× in the earlier study to 9.39× on this draw. A system can reduce several components of the cost without meeting an absolute speed target across repeated sessions. None of these timings establishes a guaranteed frame deadline.

  #topic[Which gains survive an omitted recording?]
  With each recording omitted in turn, we average the other three equally or pool their valid pixels. The gains over GOFusion remain at least 12.56 points at 10 cm and 17.23 points at 2 cm. After omitting desk, SSIM falls by .00363 with equal weights. With view weighting, both SSIM and LPIPS worsen. These are sensitivity checks within one environment.
]
#endline[#recent("clock_pairs.csv","56 processes") · #recent("clock_score.csv","Per-map results") · #recent("clock_profiles.csv","Recording failures") · #recent("clock_stability.csv","Sensitivity") · #recent("clock_summary.csv","Costs") · #recent("recording_sensitivity.csv","Omissions")]
#pagebreak()
#title("36")[Which resource tests pass on the same run?]
#note[*Check the intersection.* We pair each candidate with GOFusion in its own round. We test a speed ratio of at least ten, no increase in peak GPU memory, peak host memory or total map bytes, and all eight mean quality criteria. The two batch experiments share recordings, and multiple methods share their control. Screening removes pairs with any observed or unclassified GPU overlap. These counts describe repeated runs within one environment.]
#head(27)[The two four-recording experiments on pages 25 and 36. Mean quality compares the four-recording averages within each pair. Budget combines speed, the two memory limits and map size. Joint requires both. The final column requires all four recordings to pass all quality tests individually, irrespective of speed.]
#matrix((1.7fr,1fr,1fr,1fr,1.2fr,1fr,1.3fr),
 ("Pairs","Count","≥10×","Budget","Mean quality","Joint","Every clip"),
 (("All rounds","80","38","11","48","0","0"),
  ("Screened","57","22","9","32","0","0")))
#v(8pt)
#twin[
  #topic[Checking the single-recording result]
  We repeat the single-recording experiment with admission restricted to an idle device. Across 22,951 samples in 24 cold processes we observe no other GPU client. The host remains shared. Every file is reopened with the same two readers. Both SplatGain variants retain every scheduled write.

  GOFusion takes 198.825 seconds over eight cold launches. The original compact writer takes 44.388 seconds, a ratio of 4.48×. Profile takes 47.441 seconds, a ratio of 4.19×. Its individual ratios have median 3.48× and span 3.11–5.99×. These values include starting the runtime for each recording.

  With expected depth, Profile increases mean accuracy within 10 cm from 65.89% to 85.23% and within 2 cm from 22.05% to 44.34%. The colour comparison is 14.84 versus 15.22 dB, .552 versus .554 SSIM and .452 versus .420 LPIPS. Only one pair passes all eight tests. It costs 50 MiB more on the GPU. Taking a single peak over the campaign reverses the sign of that memory difference.
][
  #topic[Reusing one process]
  In two more rounds we let each program handle four recordings. We reverse the order for the second round. GOFusion, Original and Profile must finish a map before loading the next recording. A fourth program may prepare the next input while writing the current map. It uses the same two-exposure correction as Profile.

  Each external call retains its own executable launch. Over the two rounds GOFusion takes 178.148 seconds. Original takes 21.633 seconds. Profile takes 23.460 seconds with the barrier and 16.257 seconds without it. Removing the barrier changes the ratio from 7.59× to 10.96×. Peak GPU memory rises from 1,084 to 1,168 MiB, compared with 1,004 MiB for GOFusion. Both versions of Profile pass all quality tests on two of eight maps.

  #topic[Limits of this comparison]
  All eight processes encounter other GPU clients. We keep them outside the table above. Input preparation can overlap between recordings here. A robot waiting to acquire its next view faces a different constraint. The cost of accepting each frame, maintaining the map and serving a pose under sustained input remains unmeasured on the target board.
]
#endline[#recent("clip_summary.csv","Single launches") · #recent("series_summary.csv","Sequential delivery") · #recent("joint_summary.csv","Joint thresholds") · #recent("joint_budget.csv","Pairwise results")]
#pagebreak()
#title("37")[What the experiments establish]
#twin[
  #topic[Relation to earlier work]
  Gaussian splatting represents a scene with projected anisotropic primitives \[1\]. Gaussian SLAM \[2\] and surface-aligned splatting \[3\] make explicit how tracking and surface orientation affect geometry. We use GOFusion \[4\] as an external process. Its workstation results, outdoor flight setup and lower-resolution onboard demonstration have different resource boundaries.

  Learned 3DGS optimization \[5\], forward gradient refinement \[6\] and loss-aware structural control \[7\] make it insufficient to claim novelty from the presence of a learned updater. ReMemSplat \[8\] already queries prior Gaussian and token memories. HistGeo-SLAM \[9\] tests historical reprojection agreement. SplatAdam \[10\] studies the drift of parameters with zero data gradient. Our local clock tests a simpler alternative. Our narrow question concerns the extra value of competing structural and pose responses under measured visibility.

  #topic[Evidence still required]
  One revisit site cannot separate motion, calibration error and the range dependence of the sensor. A physical target with independently measured distances and clearances is needed. The VisTa3D analysis \[11\] uses the historical 0.256 relative-translation convention, which has not been independently certified. A new site should be reserved before selecting the next model.

  The reported operating point uses an NVIDIA RTX PRO 6000 Blackwell workstation with a 25-core quota. A single Jetson Orin NX still needs paired testing of memory headroom, energy, pose drift, latency, queue growth and repeated passages at several speeds. We make no navigation safety claim.

  #topic[Conclusion]
  Separating competing surfaces and charging for collateral damage improves measurable aspects of the map. Neither an attention bias nor a signed value update gives a robust advantage over the strongest matched controls. Across the 57 screened method–round comparisons in our two recent batch experiments, none combines a tenfold reduction, a matched memory and storage budget and all eight non-inferior means. The practical test remains preserving both thin structures and their adjacent free space across repeated observations.
][
  #topic[References and data]
  #small([
    *\[1\]* B. Kerbl et al. #reference("2308.04079","3D Gaussian Splatting for Real-Time Radiance Field Rendering"). 2023.

    *\[2\]* H. Matsuki et al. #reference("2312.06741","Gaussian Splatting SLAM"). 2024.

    *\[3\]* B. Huang et al. #reference("2403.17888","2D Gaussian Splatting for Geometrically Accurate Radiance Fields"). 2024.

    *\[4\]* B. Bu et al. #reference("2610.25261","GOFusion"). Gaussian-occupancy submap fusion for robot navigation. 2026.

    *\[5\]* N. Pearl et al. #reference("2605.15760","Learn2Splat"). Learned 3DGS optimization. 2026.

    *\[6\]* J. Chen et al. #reference("2610.38951","GradSplat"). Gradient refinement in feed-forward splatting. 2026.

    *\[7\]* T.-Y. Kim et al. #reference("2611.02044","Unified Loss-Aware Density Control for 3D Gaussian Splatting"). 2026.

    *\[8\]* H. An et al. #reference("2612.17335","Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval"). 2026.

    *\[9\]* X. An et al. #reference("2612.34292","HistGeo-SLAM"). Historical geometry fusion for underwater SLAM. 2026.

    *\[10\]* Y. Bao et al. #reference("2612.37051","SplatAdam"). Sparse updates in Gaussian splatting. 2026.

    *\[11\]* S. Guo et al. #reference("2608.20740","VisTa3D"). Thin object reconstruction benchmark. 2026.

    *\[12\]* J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers. #link("https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf")[A Benchmark for the Evaluation of RGB-D SLAM Systems]. IROS, 2012.

    #link("https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html")[ICL-NUIM]. A. Handa et al., ICRA 2014. Synthetic room trajectories and reference surfaces.

    *Data.* Fig. 1 uses the #link("https://cvg.cit.tum.de/data/datasets/rgbd-dataset")[TUM RGB-D benchmark] \[12\] under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]. We resized and juxtaposed images, rendered reconstructions and encoded errors. Other development sources include #link("https://eth3d.ethz.ch/slam_datasets")[ETH3D SLAM], #link("https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/")[Bonn RGB-D] and VisTa3D. The corridor is represented only by aggregate measurements.

    *Data access.* This study includes development data and one separately registered synthetic room. The arXiv identifiers specify the research records used for comparison. No peer-review status is inferred from a preprint.
  ],size:9.2pt)
]
#endline[#link(repo+"/releases/tag/iros-v8-protected-20261231")[Protected weights] · #link(repo+"/blob/"+frame+"/docs/V8_PROTECTED.md")[Reconstruction] · #link(repo+"/blob/"+frame+"/docs/V8_WEIGHTS.md")[Weight index] · #link(repo+"/blob/"+frame+"/docs/V8.md")[Full experimental protocol]]
