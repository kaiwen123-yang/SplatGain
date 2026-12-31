#import "design.typ": repo, frame, evidence, recent, reference, matrix
#let ink=rgb("#172530")
#let accent=rgb("#00685e")
#let sub=rgb("#425763")
#let paper="Libertinus Serif"
#let ui="DejaVu Sans"
#let titletext=[Which RGB-D Gaussian Map Updates\ Survive a Change of View?]
#set document(title:"Which RGB-D Gaussian Map Updates Survive a Change of View?",author:"SplatGain research project")
#set page(paper:"us-letter",margin:(x:18mm,top:18.5mm,bottom:19mm),
  header:context [
    #set text(font:ui,size:7.1pt,fill:sub)
    #text(fill:accent,weight:"bold")[SPLATGAIN] #h(6pt) ROBOTIC MAPPING
    #h(1fr) WORKING PAPER  /  01 JAN 2027
    #v(2pt)
    #line(length:100%,stroke:.45pt+rgb("#bac9c9"))
  ],
  footer:context [
    #line(length:100%,stroke:.45pt+rgb("#bac9c9"))
    #v(2.8pt)
    #set text(font:ui,size:7.1pt,fill:sub)
    #link(repo+"/blob/"+frame+"/docs/V8.md")[SplatGain v8 + v9  /  methods and data]
    #h(1fr) Research draft  ·  #counter(page).display("1")
  ])
#set text(font:paper,size:10.45pt,fill:ink,lang:"en")
#set par(justify:true,leading:.535em,spacing:.68em)
#show math.equation.where(block:true):set text(size:10pt)
#show link:set text(fill:accent)
#let cols(a,b)=grid(columns:(1fr,1fr),gutter:5.4mm,a,b)
#let sect(label)=block(width:100%,above:8pt,below:5pt)[
  #set par(justify:false)
  #align(center,text(size:10.8pt,weight:"bold",label))
]
#let subhead(label)=block(width:100%,above:7pt,below:3pt)[
  #set par(justify:false)
  #text(style:"italic",weight:"bold",size:10.4pt)[#label]
]
#let cap(label)=block(width:100%,above:4pt,below:7pt)[
  #set par(justify:false,leading:.42em)
  #text(size:9.1pt,fill:sub)[#label]
]
#let section(label)=block(width:100%,above:0pt,below:7pt)[
  #text(size:14pt,weight:"bold")[#label]
]
#let tail(label)={
 v(1fr)
 block(width:100%,inset:(x:7pt,y:5pt),stroke:(left:1.3pt+accent),fill:rgb("#edf4f1"),above:7pt,below:0pt)[
   #set par(justify:false,leading:.4em)
   #text(size:9.1pt)[#label]
 ]
}
#let cit(i) = [\[#i\]]

#align(center)[
  #set par(leading:.37em,justify:false)
  #text(size:21pt,weight:"bold")[#titletext]
  #v(4pt)
  #text(size:10pt,style:"italic")[SplatGain research project]
]
#v(2pt)
#cols[
  *Abstract—*A robot can repair depth in one view while writing a false surface in another. We evaluate an RGB-D Gaussian mapper that lets camera motion, old surfaces and new geometry compete for the same rays. Across four TUM recordings, accuracy within 10 cm increases from 66.00% for retained-frame GOFusion to 83.37%. At a 20 mm evaluation grid, visible-surface F1 within 5 cm increases from 59.30% to 69.91%. Repeated false foreground falls on all four recordings, although one comparison reverses on a coarser grid. Seven screened workstation batches give 12.43× by median times, with higher GPU memory and lower SSIM. A two-exposure update gives 8.65× in a later test and 4.19× by total time on singly launched recordings. On six other recordings an earlier model gains depth accuracy but loses on appearance. We also test learned foreground edits. More thin profiles survive in all 15 development conditions, at the cost of more near errors. Ordinary attention remains a competitive control.

  #sect[I. Introduction]
  When a robot maps a chair, a depth measurement can disagree with the map because the camera moved, a surface is misplaced, or a thin structure is missing. These explanations call for different changes. Moving the camera shifts all associated points. Thickening a leg can cover real free space. Keeping a weak foreground contribution can produce an apparent surface between two valid depths.

  In Fig. 1 the blue and orange regions switch extent with viewpoint. An improvement on one part of the desk2 trajectory does not imply a safe boundary at the chair. This is a map evaluation problem even when the estimated pose is held fixed.
][
  #image("../../../results/v8/figures/matched_surface.png",width:100%)
  #v(3pt)
  #image("../../../results/v8/figures/matched_chair.png",width:100%)
  #cap[*Fig. 1.* Two fr1/desk2 views from the earlier constant-colour model. Each upper row runs from the observation through GOFusion to SplatGain. Below, green and red mark repaired and damaged depths, followed by both depth-error maps. Blue is too far, orange too near and purple missing. At the tabletop the net gain is 104,345 correct readings. At the chair the loss is 30,469. #evidence("matched_plates.csv","Image records")]
  We ask three questions. Does a shared learned solver add value beyond simpler controls? Can a complete system improve geometry and colour within a measured resource budget? When a robot revisits a place, does it remove false surfaces while preserving thin objects?
]
#cols[
  #subhead[A. Contributions]
  We test a bounded update for competing observations. We separate camera and surface changes and render the delivered maps from other views. Our comparisons use the same input schedule on each side. We also examine spatially deduplicated surfaces, errors persisting across observations, and centre-and-flank tests on narrow objects.
][
  #subhead[B. Scope]
  We distinguish performance of the complete mapper from the isolated contribution of its learned interaction. The primary system uses a fixed estimated trajectory after tracking. A separate study commits one motion per source camera. It carries its own reconstruction and cost. The evidence concerns map quality on a workstation.
]
#v(6pt)
#block(width:100%,inset:(x:8pt,y:6pt),fill:rgb("#f0f4f3"))[
  #set text(size:9.7pt)
  *How robust is the speed result?* Shape correction and refitting give #evidence("context_summary.csv","8.88×") in an earlier run. The same program later gives #evidence("prefetch_summary.csv","10.62×"). Re-encoding changed rotations and preparing another recording yields 12.43×. In a separate shared-device test with one cold launch per recording the same geometry and colour pipeline reaches #recent("shared_clip_summary.csv","4.48× by total time").
]
#tail[*Reproduction.* #link(repo+"/blob/"+frame+"/docs/V8_COLOR.md")[Raw RGB-D to a deliverable map] · #link(repo+"/releases/tag/iros-v8-film-20261231")[Video of 81 views] · #link(repo+"/blob/"+frame+"/docs/study/v8/SOURCES.md")[Source audit]]
#pagebreak()
#section[II. Competing explanations on a shared ray]
#cols[
  #subhead[A. Relation to prior work]
  Gaussian splatting optimizes continuous, anisotropic primitives #cit(1). Gaussian Splatting SLAM uses their projections to track cameras #cit(2). Surface-oriented disks offer an alternative for more consistent intersections #cit(3). GOFusion anchors Gaussians to occupancy submaps and updates active regions #cit(4). We use it as an independent control.

  A learned update is already possible in Learn2Splat #cit(5), and GradSplat feeds image gradients back into a forward pass #cit(6). DROID-SLAM embeds dense bundle adjustment in a recurrent model #cit(7). Switchable constraints assign a latent reliability to graph edges #cit(8). Recent work also retrieves older Gaussians and tokens #cit(9), checks historical depth #cit(10) and estimates correlated tracking information #cit(11). The unresolved question here is whether the conditional effect of one proposed surface on other rays should direct a learned map edit.

  #subhead[B. The delivered field]
  A calibrated RGB-D tracker uses feature correspondences and direct refinement. The mapper builds a base layer, tests projected support and free-space conflicts, and proposes additional Gaussians in a second layer. At pixels where the new accumulated opacity reaches 0.5, we use its expected depth. Elsewhere we keep the base depth at the same threshold. The candidate contributes 35% of the foreground-corrected colour at switched pixels. An angular table fitted to writing pixels without depth supplies background colour without creating range.

  This choice separates modes. Two surfaces at depths $z$ and $z+d$ with normalized near mass $p$ have mean $z+(1-p)d$. If $d>2 tau$ and $tau/d < p < 1-tau/d$, the mean lies farther than $tau$ from either surface. A plausible primitive can therefore give an incorrect depth without any camera error.

  #subhead[C. A small system inside the network]
  Let $r_i$ denote observed depth minus old depth, $b_i$ the candidate depth gap and $J_i$ a six-dimensional pose derivative. We normalize by 6 cm, with translation units of 4 cm and rotation units of 0.02 rad. Each group contains 64 proposed pairs in one camera. We use an old-surface displacement $y_i$ and candidate fraction $u_i$ in the solve and update features.

  A single ray gives one equation on eight unknowns. The same camera change affects many observations, while an independent surface adjustment can explain each residual separately. Priors determine which solution is preferred. A well-conditioned regularized system alone provides no evidence that this choice is physically correct.
][
  A six-block, 12-head Transformer with width 768 predicts precisions $w_i$, surface stiffnesses $lambda_i,mu_i$, prior $p_i$ and a positive diagonal $D$ twice. Physical support and contradiction fractions set bounds on $u_i$. For the quadratic core we minimize
  $ E=1/2 xi^top D xi + 1/2 sum_i (w_i e_i^2 + lambda_i y_i^2 + mu_i (u_i-p_i)^2), $
  $ e_i=r_i-J_i xi-y_i-b_i u_i . $
  Eliminating $y_i$ and an interior $u_i$ gives the stiffness $gamma_i=(1/w_i+1/lambda_i+b_i^2/mu_i)^(-1)$. The unconstrained camera equation is
  $ (D+J^top Gamma J)xi=J^top Gamma (r-b ⊙ p), $
  with $Gamma="diag"(gamma_i)$ and entrywise product. The profiled force $q_i=gamma_i (r_i-b_i p_i-J_i xi)$ determines $y_i=q_i/lambda_i$ and $u_i=p_i+b_i q_i/mu_i$.

  In the protected variant a Huber loss caps this force. At a binding candidate limit its slope is $(1/w_i+1/lambda_i)^(-1)$, in saturation zero and otherwise $gamma_i$. With slope matrix $S$, the local camera Hessian is $H=D+J^top S J$. A damped Newton solve updates the six camera variables. After the first solve the network receives residuals, support and leverage before producing the final edit.

  #subhead[D. Conditional interaction]
  Shift the log odds of the prior and both bounds of ray $j$ by $epsilon_j$. Write $v_j$ for the active endpoint or the interior prior. In one fixed differentiable region the response for $i!=j$ is
  $ (partial (b_i q_i))/(partial epsilon_j)=b_i s_i J_i H^(-1) J_j^top s_j b_j v_j (1-v_j). $
  Here $s_i$ is the active slope of the profiled force. The solver passes a saturated form of the response to attention. The local derivative is exact within its assumed active set. Changing occlusion, depth ordering or the point association invalidates that assumption.

  The writer aggregates edits by Gaussian ID. Free-space observations at tangent endpoints restrict the ellipse. We offset the reduction in area by raising peak opacity up to one. Each point uses 20 bytes for geometry, opacity and RGB, and nine bytes for directional colour. Tracking poses remain fixed. Local pose increments influence the edit.

  We verify the local derivative numerically. Across 18.45 million public attention rows, removing the bias changes weights by a mean total variation of 0.00306. The small response motivates the direct transfer of signed feature differences examined in the extended study.
]
#tail[#link(repo+"/blob/"+frame+"/src/splatgain/v8_bound.py")[Active-set solve] · #link(repo+"/blob/"+frame+"/src/splatgain/v8_residual.py")[Network and controls] · #link(repo+"/blob/"+frame+"/src/splatgain/v8_deploy.py")[Map writer] · #evidence("attention_summary.csv","Attention audit")]
#pagebreak()
#section[III. From raw input to a delivered map]
#image("prefetch.svg",width:100%)
#cap[*Fig. 2.* Eight counterbalanced batches, each processing four recordings. A shows all eight ratios of external to SplatGain time. The grey bar marks a concurrent GPU process during the external run. B shows per-recording accuracy on the seven pairs with no observed GPU overlap. All four recordings share an office environment.]
#cap[*Table I.* Cold median batch times and peak process GPU memory over the seven screened pairs. Quality uses the same files. Depth entries are percentages of valid reference depths. Missing predictions count as failures. Lower LPIPS and lower error rates are preferable.]
#matrix((70pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Method","Time s","MiB","10 cm","2 cm","Near","Far","Miss","PSNR","SSIM","LPIPS"),
 (("GOFusion","86.341","1,004","66.00","22.02","6.86","26.72","0.42","14.836",".5522",".4513"),
  ("SplatGain","6.947","1,114","83.37","43.02","5.34","11.12","0.16","15.180",".5501",".4206")),size:7.7pt)
#v(6pt)
#cols[
  #subhead[A. Controls and training]
  Both programs track the same raw TUM RGB-D recordings #cit(12). They deliver identical retained inputs and estimated trajectories. The mapping stream contains 418 frames sampled at 160 × 120. Tracking and the 81 evaluation views use 640 × 480. The independent GOFusion process retains all supplied frames and uses depth and normal supervision. This is a controlled comparison at a common input scale. Its numbers cannot be identified with the authors’ full-resolution benchmark.

  We train the general model on 60 overlapping windows from three other TUM recordings. Each window has twelve source and six supervisory cameras. Six additional windows from the same recordings are internal diagnostics. The final configuration uses 42.62 million parameters. It predicts residual edits after conflict protection and one writing-view colour update. We freeze seed 11 for system evaluation.

  We measure sequence depth accuracy at two tolerances, missing and signed errors beyond 10 cm, full-image PSNR, SSIM and SqueezeNet LPIPS. Sequences contribute equally within a repeat. Views at other times provide the evaluation target. The model sees no target images at inference.

  With geometry fixed, each channel uses an intercept and a three-vector dotted with the unit view direction. We bound the slope norm by the distance of the intercept to the nearest colour limit, then check the quantized update against the writing-view loss bound. Each recording leads two batches.
][
  #subhead[B. Timing and resource accounting]
  Each cold process includes tracking, initialization, loading and serialization. The mapper pipelines independent sequences and bounds its working set by accumulating source messages in blocks. It reuses the runtime across recordings and discards scene state between them. Timing stops at file delivery.

  On an RTX PRO 6000 Blackwell workstation with a shared 25-core allowance, the ratio of median times is 12.43×. Individual ratios span 9.14–14.35× with median 11.45×. Six reach 10×. Including all eight gives 12.47×. We prepare at most one subsequent recording within the same process. Scheduling contributes to the gain.

  Sampled host memory peaks at 2,212 versus 2,550 MiB. Median device energy is 768 versus 7,925 J. Four maps occupy 13.95 versus 14.03 MB, excluding weights. Peak GPU memory is 110 MiB higher. Without preparing the next recording, the compact writer uses 958 MiB and gives 11.51× on its six screened pairs.

  Both depth thresholds improve in all 28 scene runs. Only the seven desk2 runs meet all eight quality criteria. SSIM and LPIPS regress on room. An earlier directional version without shape adaptation needs 2.86 versus 1.92 ms for warm view delivery to the CPU. We time reading a completed map separately.
]
#tail[#evidence("prefetch_pairs.csv","Timing and interference") · #evidence("prefetch_clock_score.csv","Per-file results") · #evidence("read_summary.csv","Earlier view delivery") · #evidence("prefetch_summary.csv","Scheduling controls")]
#pagebreak()
#section[IV. Testing the same map across readers and sites]
#image("transfer.svg",width:100%)
#cap[*Fig. 3.* Six TUM recordings named before downloading them. A reports admitted and scheduled frames. B compares the signed first-anchor results. C uses reference motion relative to a previous writing camera. Both panels use the identical underlying files, including the original trajectory errors. The local reference is available only for diagnosis.]
#cap[*Table II.* Six recordings with the earlier constant-colour protected model, before the Table I colour extension. The Pioneer subset comprises two mobile-robot recordings. All three mean appearance metrics regress on both sets.]
#matrix((102pt,1fr,1fr,1fr,1fr,1fr,1fr,1fr,1fr),
 ("Subset / system","10 cm","2 cm","Near","Far","Miss","PSNR","SSIM","LPIPS"),
 (("All / GOFusion","33.02","6.56","40.20","18.59","8.19","13.881",".6021",".4735"),
  ("All / SplatGain","47.99","13.40","19.52","24.21","8.29","13.860",".5844",".4912"),
  ("Robot / GOFusion","15.34","3.16","46.30","34.75","3.61","14.845",".6215",".5114"),
  ("Robot / SplatGain","31.50","7.60","16.30","47.94","4.25","14.775",".5983",".5138")))
#v(5pt)
#cols[
  #subhead[A. Transfer and missing observations]
  Before reading query images, we checked 234 delivered files, 36 model identities, camera schedules and the evaluation programs against a published commit. Three missing poses remain failures among 169 evaluation views and 40,174,439 valid depths. Only 779 of 860 scheduled frames passed the front end. The external process consumed all admitted inputs.

  The four complete sequences improve from 26.18% to 40.30% at 10 cm. The gain holds on all six under the original reader. A simultaneous switch to a 14 cm optical band and a ray-based depth estimate reduces the six-sequence gap to 51.29% against 45.13%. The two partial sequences then favour the control.

  Long-path Pioneer accuracy changes from 15.71% to 52.43% with a local reference anchor. On low-texture structure, where tracking omits 79 observations, local anchoring changes 59.14% to 60.06%. The same field fits its admitted views at 98.54%. The failure modes differ.
][
  #subhead[B. Spatial consistency on the timed maps]
  For each screened pair, we back-project valid query rays every other row and column into two 20 mm grids. Each occupied cell contributes one centroid. At 5 cm, mean F1 improves on all 28 pairs of maps. Removing any one recording leaves a gain of 8.64–12.56 points. At 2 cm recall rises from 41.31% to 42.39% but falls on six pairs.

  Repeated false foreground counts a cell observed over 10 cm too near on two views at least three query indices apart and over 10 cm from all observed centroids. At 20 mm the count falls on all 28 pairs. At 40 mm, xyz changes from 40.41 to 42.96 per thousand, a regression in all seven runs. Aggregation affects the repeat criterion. The reference covers visible surfaces only.
]
#cap[*Table III.* Spatial accuracy on the Table I maps. We compute F1 per recording before averaging. Both methods use the same depth reader. The last column gives repeated false foreground per thousand reference cells.]
#matrix((91pt,82pt,1fr,1fr,1fr,1fr,1fr),("Method","Reader","P at 5","R at 5","F1 at 5","F1 at 2","False"),
  (("GOFusion","Expected","49.89","74.32","59.30","31.57","3.532"),
   ("SplatGain","Expected","62.70","79.21","69.91","39.43","2.075"),
   ("GOFusion","Ray band","69.19","68.69","68.89","36.35","2.389"),
   ("SplatGain","Ray band","83.10","74.99","78.83","44.23","0.178")),size:7.7pt)
#tail[#link(repo+"/commit/ec82544fd09aa4eadaf65ea612681d713590b967")[Pre-score record] · #evidence("prospective_score.csv","First read") · #evidence("transfer_read.csv","Pose controls") · #recent("surface_summary.csv","Surface metrics") · #recent("surface_effect.csv","Sensitivity")]
#pagebreak()
#set text(size:10.25pt)
#section[V. Camera, surface and structure interventions]
#image("attribution.svg",width:100%)
#cap[*Fig. 4.* A decomposes the change from an unedited two-layer field. The 22 public recordings exclude the single corridor. All values are percentage points. B shows the local position error on seven TUM recordings. J and U refer to training with and without paired consistency. Checked proposals use a second set of pixels from the writing images.]
#cols[
  #subhead[A. What a source camera can explain]
  A Gaussian lifted from a depth image follows the pose of its source camera. Moving that camera and its associated point together preserves its own measurement. We therefore build an older layer from exposures A and a new layer from exposures B. Public recordings alternate these exposures. In the corridor each group represents a different writing traversal.

  One shared pose now controls all new points of each B camera. At a proposed match, $u_i$ is the weight assigned to the newborn. We replace the first data term on page 2 by $w_i (1-u_i)^2 (r_i-J_i xi-y_i)^2$. With $u_i$ fixed, older planes determine a six-variable camera system. With the camera and older surface fixed, set $d_i=r_i-J_i xi-y_i$. The optimal bounded switch is the projection of
  $ (w_i d_i^2+mu_i p_i)/(w_i d_i^2+mu_i). $
  Three block updates yield a non-increasing energy. We reproject every B point once through its new camera.

  We train seven settings with three seeds and 480 updates each. Additional consistency supervision compares original poses with inputs perturbed by 20 mm and 10 mrad. It reduces the positional response from 18.97 to 14.86 mm. Yet natural-input accuracy falls from 77.66% to 75.95%. Relative to the preceding valid A camera, mean sequence RMS rises from 16.02 to 22.11 mm on 585 matched B poses. All seven sequences deteriorate.

  We exchange camera and surface outputs between frozen files. Averaging the two replacement orders on 900 additional combinations assigns +0.715 points to surfaces and −0.227 to cameras. Fixing one source of error can increase the other.
][
  #subhead[B. More evidence or a different network?]
  Extra native pixels can veto unsupported moves. The checked model reduces natural position error to 16.13 mm. We also test a single-grid alternative that uses other source pixels to form depth and brightness residuals against four anchors. We eliminate a brightness offset per pair and add the resulting information to the learned camera system. This reduces the mean local error to 15.55 mm. An independent solve reaches 15.50 mm.

  Rebuilding dense maps with the corrected cameras raises natural-input accuracy by only 0.0215 percentage points over the input poses on seven sequences. Pooling leads the joint update by 0.0204 points. Across the six prospective recordings the earlier protected model also trails pooling by 0.106 points.

  #subhead[C. Revisit and boundary tests]
  At one real corridor, two traversals supply the map and the third supplies views. We rotate the test traversal. Across 1,158 views, separating overlapping surfaces improves accuracy from 25.98% to 31.48%. A costly 4,608-step fit reaches 38.50%. Only 14.87% of returns at least 4 m away are accurate. These runs are outside Table I.

  On VisTa3D #cit(13), a strict test requires a correct foreground centre and both background neighbours, each within 10 cm, plus both depth contrasts exceeding 10 cm. A specialized support and outline representation with learned editing recovers 177 of 2,330 and 200 of 1,010 three-pixel-radius sections in two development cohorts. The compact control recovers zero. General proposals fail on a separate set of 3,590 sections. The specialized result has yet to transfer to the timed pipeline.
]
#v(4pt)
#cap[*Optical reach.* For seed 11, selected points contribute at least 0.01 accumulated opacity on 93.35% of valid public rays but only 21.83% of corridor rays. Restricting to substantial changes when disabling signed messages gives 36.56% and 2.05%. #evidence("address_contact.csv","Visibility of assigned points")]
#tail[#evidence("exchange_effect.csv","Contribution of each donor") · #evidence("reflow_effect.csv","Full reconstruction") · #evidence("rangefit_summary.csv","Range study") · #evidence("color_read.csv","Boundary counts")]
#pagebreak()
#set text(size:10.55pt)
#section[VI. Implications for robotic mapping]
#subhead[Why a better selector alone cannot close the gap]
In the ICL-NUIM living room #cit(14), optimal reference-based switching between either of two frozen depths at each pixel can restore at most 47.88% of three-pixel profiles. GOFusion restores 48.56%. In a #link(repo+"/commit/38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f")[separately registered office], both methods receive 640 × 480 inputs and use a common ray-band reader. Across four trajectories our shape-corrected map wins at 10 cm in both sensor conditions. At 2 cm we lead by 13.71 points on clean writes and trail by 10.03 with noisy depth. All eight lose on both profile widths, SSIM and LPIPS. #evidence("layer_summary.csv","Switching bound") · #recent("office_summary.csv","Room test")

#cols[
  #subhead[A. Which claim survives?]
  The timed mapper improves mean geometric accuracy in the office. The constant-colour version also improves it on six prospective recordings. Deduplicating surface observations in 3D preserves a substantial gain. Changing surface representation and protecting free space both affect the measured outcome. The full pipeline also changes work scheduling.

  The evidence for an indispensable learned coupling is weaker. In matched tests, protection can reduce a 1.387-point initial benefit of a learned update to 0.00054 points. Training directly on protected inputs restores a 0.643-point gain over their common starting maps, but conventional attention produces essentially the same gain. In a later matched 27-model study, directly adding signed differences of value vectors offers no clear advantage. On 22 public development recordings, signed and ordinary attention reach 85.5666% and 85.5671%. #evidence("contrast_effect.csv","Matched changes")

  We next allow each new camera to choose among nine rotations for a thin foreground layer. An exact sum over actions and rotations supplies conditional interactions. This additional layer raises three- and seven-pixel accuracy in all 15 development conditions. All 15 also incur more near errors. Suppressing the interaction changes actions or effective rotations in only 491 of 239,334 repeated cells. #recent("partition_summary.csv","Map tests") · #recent("partition_changes.csv","Intervention")

  #subhead[B. Practical limits]
  In the earlier directional implementation, repeated false foreground at 20 mm increases from 3.55 to 3.67 per thousand. The reduction in Table III is specific to its maps. #evidence("color_surface_summary.csv","Earlier comparison")

  For the two-exposure update, #recent("clip_summary.csv","separate processes") give 4.19× on eight pairs without observed GPU overlap. The #recent("clock_summary.csv","four-recording batch") gives 8.65×. Of #recent("joint_summary.csv","57 screened comparisons"), none combines 10× with non-inferior mean quality, memory and storage. #recent("recording_sensitivity.csv","Omitting room") cuts the 2 cm gain over our original mapper from 1.326 to .015 points. Jetson tests remain open.

  #subhead[C. Conclusion]
  A faster mapper can recover more observed surface while leaving persistent false foreground, losing fine support, or degrading colour in another environment. Holding both the reader and input schedule fixed is necessary to identify the source of a gain. The contribution of the learned interaction remains a testable hypothesis.
][
  #sect[References]
  #set text(size:9.65pt)
  #set par(justify:false,leading:.48em,spacing:.79em)
  #cit(1) B. Kerbl et al., #reference("2308.04079","3D Gaussian Splatting for Real-Time Radiance Field Rendering"), 2023.

  #cit(2) H. Matsuki et al., #reference("2312.06741","Gaussian Splatting SLAM"), 2024.

  #cit(3) B. Huang et al., #reference("2403.17888","2D Gaussian Splatting for Geometrically Accurate Radiance Fields"), 2024.

  #cit(4) B. Bu et al., #reference("2610.25261","GOFusion"), Gaussian-occupancy submap fusion for robotic navigation, 2026.

  #cit(5) N. Pearl et al., #reference("2605.15760","Learn2Splat"), extended-horizon learned optimization of Gaussian fields, 2026.

  #cit(6) J. Chen et al., #reference("2610.38951","GradSplat"), gradient-conditioned refinement in feed-forward Gaussian splatting, 2026.

  #cit(7) Z. Teed and J. Deng, #reference("2108.10869","DROID-SLAM"), dense bundle adjustment in a deep SLAM system, 2021.

  #cit(8) N. Sünderhauf and P. Protzel, #link("https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf")[Switchable Constraints for Robust Pose Graph SLAM], IROS, 2012.

  #cit(9) H. An et al., #reference("2612.17335","Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval"), 2026.

  #cit(10) X. An et al., #reference("2612.34292","HistGeo-SLAM"), historical geometry fusion for underwater Gaussian SLAM, 2026.

  #cit(11) G. Borghi et al., #reference("2612.06255","Cluster-Robust Information Fusion for RGB-D Gaussian Splatting SLAM in Degenerate Scenes"), 2026.

  #cit(12) J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, #link("https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf")[A Benchmark for the Evaluation of RGB-D SLAM Systems], IROS, 2012.

  #cit(13) S. Guo et al., #reference("2608.20740","VisTa3D"), a benchmark for thin object reconstruction, 2026.

  #cit(14) A. Handa et al., #link("https://www.doc.ic.ac.uk/~ahanda/VaFRIC/iclnuim.html")[ICL-NUIM RGB-D benchmark], ICRA, 2014.

  #subhead[Data and availability]
  Fig. 1 combines scaled #link("https://cvg.cit.tum.de/data/datasets/rgbd-dataset")[TUM RGB-D images] by Sturm et al. with rendered comparisons and error colours under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]. The broader development set includes ETH3D, Bonn RGB-D and object scans. The corridor is represented by aggregate measurements. The linked preprints establish prior methods without implying acceptance by a venue.
]
#tail[#link(repo+"/blob/"+frame+"/docs/V8_WEIGHTS.md")[Model identifiers] · #evidence("opacity_summary.csv","Opacity controls") · #link(repo+"/blob/"+frame+"/docs/V7_HELD.md")[Earlier object evaluation] · #link(repo+"/blob/"+frame+"/docs/study/v8/SOURCES.md")[Sources and scope]]
