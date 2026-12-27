#import "layout.typ": *
#show: setup

#block(above:0pt,below:7pt,[
  #set par(leading:.31em,justify:false)
  #text(size:25.4pt,weight:"bold")[Joint camera and surface updates for\ RGB-D Gaussian mapping]
  #v(6pt)
  #text(font:sans,size:9.3pt,fill:action,weight:"bold")[SplatGain #h(6pt) / #h(6pt) A study of reconstruction quality, computation and revisits]
])
#block(width:100%,fill:pale,inset:(x:10pt,y:8pt),above:5pt,below:7pt,[
  #set par(leading:.41em)
  #text(fill:action,weight:"bold")[Abstract.] A conflicting RGB-D ray may reflect camera error, a faulty Gaussian or a missing surface. We develop a six-block Transformer that compares paired surface edits after solving for the camera response, and follow its choices into a serialized map. On four TUM development sequences with 418 writes, a common subpixel front end yields 83.93% depth accuracy at 10 cm for our system and 66.03% for all-frame GOFusion. The respective workstation totals are 6.90 and 89.81 s including tracking. Mean appearance improves slightly and varies across scenes. The system comparison does not establish the value of the coupling itself. Increasing the response improves the quadratic objective but lowers held-view accuracy in 93 of 96 steps. We also find that accurate foreground depth can coexist with completely occluded flanks. All 2,330 narrow object sections in a separate scan-based test fail the three-pixel criterion.
])
#row-image(("Scene reference","Prior map","Equal-area circles","Oriented supports"),"sheets.png")
#caption(1)[A simulated revisit after a board moves. Top, the same cropped camera view. Bottom left, target strips in dark blue and the new board in green. The remaining panels mark *correct* depths in light green, *too near* in orange and *too far* in blue. At equal slot count, circular kernels hide real background beyond both sides of each post. Reorienting support narrows this band. The right-hand board still contains errors. #evidence("v3be/simulation.csv","Measurements")]

#twin[
  #topic[1. What should survive a revisit?]
  Consider a robot returning to a table. A camera displacement can shift an entire cluster of depth edges. A moved object instead changes which surface the sensor should see first. Suppressing every conflicting Gaussian can make a depth map look cleaner while erasing the only measurement of a thin foreground.

  A rendered RGB image gives little indication of which explanation the mapper used. The same is true for one scalar depth statistic. Two equally weighted surfaces 0.5 m in front of and behind a measurement have the correct mean depth, even though neither surface is close to the sensor return.

  These ambiguities motivate evaluating the saved scene at a later camera, with the original measurement mask and explicit records of repaired and damaged pixels. We keep camera clocks fixed in each comparison.
][
  #topic[Questions tested here]
  *Joint inference.* Does a camera-conditioned exchange between old and new surfaces contribute beyond ordinary attention, pooling and an external solve? We compare decisions on identical candidates, then recompute the terminal maps.

  *System quality.* Does a complete mapper beat an independent alternative in geometry and appearance at equal or lower cost? We include tracking in one measurement and isolate mapping in another.

  *Surface replacement.* Does a revisit restore the newly visible background while preserving a narrow foreground? We measure the center and both flanks on the same cross section.

  These questions share a decision problem. The individual interventions have different evidence. In particular, the controlled strip construction in Fig. 1 is evaluated separately from the timed network.
]
#topic[Related work and the unresolved question]
Gaussian splatting #cite(1) and Gaussian SLAM #cite(2) provide a differentiable representation for mapping. GOFusion #cite(3) also maintains occupancy for robot navigation. PersistGS #cite(4) and RewriteSLAM #cite(5) address environments that change. A change detector can identify incompatible measurements without establishing which camera or surface decision corrected them. We test that attribution by replacing individual outputs and rereading the same scene. This study makes no claim of priority for learned optimization, persistence or probabilistic visibility.
#pagebreak()

#section("2","A camera response for every feasible surface edit")
#twin[
  #topic[2.1   Sources and actions]
  We initialize an RGB-D Gaussian field from calibrated rays. Each Gaussian retains a source camera and an image tile. A local depth neighborhood provides its normal when the depth variation permits a stable fit. Relative measurements adjust source positions. An interlaced lattice bounds the initial sampling density. The external system is run independently.

  For each $10 times 10$ tile in a $160 times 120$ source, we nominate at most one additional point from a measured pixel outside the old lattice. Low coverage, excessive predicted range and depth discontinuities increase nomination priority. Candidate selection has access only to mapping inputs. Every branch in a paired solve receives the same inventory, including closed slots.

  A tile can attenuate old peaks by 0, 45 or 90%. A candidate can have peak 0, 0.20 or 0.80. We represent the new contribution relative to a nominal peak of 0.20. Its normalized increments are $-0.25$, $0$ and $0.75$. The Cartesian product defines nine alternatives, masked wherever a source lacks the corresponding support. Actions change actual map parameters.

  #topic[2.2   Elimination at fixed visibility]
  Stack the tile variables into $a$ and the six-dimensional source increments into $x$, fixing the first source. A damped local model of ordered RGB-D residuals has the form
  $
    E(x,a) &= 1/2 x^top H x - f^top x + a^top U x \
           &quad + 1/2 a^top D a - d^top a .
  $
  The action term $D$ is diagonal. The approximation retains the coupling to a camera but discards direct terms between distinct optical actions. Positive damping gives $H=L L^top$ with nonsingular $L$. Put $R=U L^(-top)$, $y=L^(-1) f$, and $g=d-R y$.
  $
    x^*(a)&=L^(-top) (y-R^top a), \
    E^*(a)&=1/2 a^top (D-R R^top)a-g^top a + C.
  $
  Any update to one camera transforms its source points and normals with the same rigid motion. Evaluation poses stay fixed.
][
  #topic[2.3   What would replace this tile?]
  Let $R_i$ denote the two rows of a tile. For a possible local action $v$, retain all other actions. Its conditional cost, up to an additive constant, is
  $
    E_i(v)&=1/2 v^top(D_i-R_i R_i^top)v-v^top b_i, \
    b_i&=g_i+R_i(R^top a-R_i^top a_i).
  $
  The subtraction removes the previous action of the same tile. Its self-response already enters through the local quadratic. Each evaluation needs a global reduction and two-row products. It avoids forming a dense action-by-action matrix. These differences are exact for the specified quadratic. Simultaneous changes can reorder occluders, and no descent claim carries over to a rerendered map.

  #topic[2.4   Learned interaction]
  A six-block, 12-head Transformer operates on 192 tokens per source image with width 768. Tokens contain geometry, image statistics, rendering residuals, local curvature and cross-view evidence. Support votes exclude the point's own source view. The first three blocks predict preferences over feasible states. A soft distribution over preference minus scaled cost produces one proposed action per tile.

  Recomputing the conditional energies sends the distribution, the two action coordinates, the nine baseline costs and the nine response terms into the last three blocks. The camera-only exchange uses 29 channels. The optical extension adds 37 channels derived from same-ray alternatives. Hard choices determine the stored field at evaluation.

  We separate training controls from inference interventions. A plain model receives costs without the action-induced camera response in its middle layer. A pooling model uses trainable averaging in place of attention. A separately trained external-solve model suppresses the intermediate physical message. A same-weight intervention switches this message off at inference. These changes test different hypotheses.

  #small[Implementations of the #path("src/splatgain/v3ah_choices.py","conditional update") and the #path("src/splatgain/v3au_revision.py","extended model"). A fixed parameter count does not imply equal arithmetic or equal effective capacity.]
]
#panel[*A separable control.* Setting the response to zero leaves the measurement-only camera solution $H^(-1)f$. Holding every camera at its input pose instead gives $x=0$. These interventions can produce different maps even when the optical actions are identical.]
#twin[
  #topic[Optimization context]
  Learn2Splat #cite(6) studies optimization over longer horizons. BA-T #cite(7) learns iterative bundle adjustment. 3DGS-LM #cite(8) accelerates Gaussian optimization using damped second-order steps. Here the network receives the cost of replacing both surface actions after allowing a response from all other source cameras. We test the contribution of that particular information pathway.
][
  #topic[Why leave a slot closed?]
  Loss-aware density control #cite(9) and leave-many-out pruning #cite(10) address competing contributions. We allow a nominated structure to remain absent. In our finite model the cost of an insertion depends on what would still absorb the same ray after moving or weakening the older surface. The next section makes this dependence explicit.
]
#small[Allowing actions to change the camera precision as well as the right-hand side gives a second mechanism. The supplement derives the exact two-row change and tests the contribution of the shared camera displacement using the same finite actions.]
#pagebreak()

#section("3","Does the camera correction predict other rays?")
#twin[
  #topic[3.1   Support supplied by other surfaces]
  Consider a sensor ray with measured range $d$ along the optical axis. For each action $v$ in tile $i$, let $A_i(v)$ be transmittance to the beginning of a narrow depth interval and $B_i(v)$ transmittance through its end. Each is the product of one minus effective absorption over the relevant Gaussians. We compute a product within a tile before averaging over states. For a distribution $p_i(v)$,
  $
    overline(A) &= product_i sum_v p_i(v) A_i(v), \
    overline(B) &= product_i sum_v p_i(v) B_i(v).
  $
  The difference is expected absorption inside the band under the model's product distribution over tiles. Write $A_(-i)$ and $B_(-i)$ for these products excluding tile $i$. Relative to reference action $v_0$, the predicted change is
  $
    Delta_i(v) &= A_(-i) (A_i(v)-A_i(v_0)) \
        &quad - B_(-i) (B_i(v)-B_i(v_0)).
  $
  This term can reverse the ranking of a point if another tile supports the same depth. It is conditional on fixed projections. We evaluate the actual map after all changes.

  #topic[3.2   A response with a known failure mode]
  Set $x_t=H^(-1)(f-t U^top a)$ for $0 <= t <= 1$. Completing the square gives
  $
    E(x_0,a)-E(x_t,a) = t(1-t/2) norm(R^top a)^2 .
  $
  A larger response always helps this quadratic when $R^top a != 0$. We recover each stored action by enumerating source peak levels, check its floating-point digest, and hold it fixed. For the optical network, 24 action sets cover four sequences, three seeds and two terminal decisions. On each set we vary $t$ in quarter steps. Across 96 adjacent comparisons, 93 reduce the fraction of correct pixels. Twenty-one curves decline at all four steps.
][
  #topic[3.3   Cross-checking by target camera]
  A permissive fit may explain a surface mistake by moving the camera that sees it. We therefore split *target-camera rows* into two alternating sets. Each set doubles its data term and retains the same regularizer. This preserves the mean quadratic. Both sets still share the initial field and source estimates.

  In fold $j$, let $b_j=H_j^(-1)f_j$ and $B_j=U_j H_j^(-1)$. Fit a camera correction there, evaluate it in the other fold $k$, and average the two orders. Denote this average by $⟨ dot ⟩$.
  $
    V(a,t) &= ⟨ E_k(b_j-t B_j^top a,a) ⟩ \
           &= V_0(a)+t p(a)+t^2 r(a)/2 .
  $
  The linear and quadratic terms are
  $
    p(a) &= -⟨ a^top B_j (H_k b_j-f_k) \
         &quad + a^top U_k B_j^top a ⟩ , \
    r(a) &= ⟨ (B_j^top a)^top H_k (B_j^top a) ⟩ .
  $
  Positive damping makes $r$ nonnegative. For $r>0$ the optimum is $-p/r$ clipped to the unit interval. For zero curvature we compare endpoints and break ties at zero.

  Each coefficient is quadratic in the action vector. For a local replacement $delta$, its exact change is the sum of the local gradient product and half the quadratic form of the corresponding two-by-two Hessian block. We recompute the optimal shared strength for each replacement. After hard selection we use one strength and solve on the full graph.

  #topic[3.4   A necessary diagnostic]
  On 144 training windows, the analytic choices always select full response, but that choice improves a separate training-view loss over zero response in only 49 windows. With a previous learned action the mean predicted strength is 0.613. The forecast lowers the loss in 71 windows and barely improves the mean over a constant half step. This provides a reason to keep the fixed control.
]
#small[The two conditional calculations address separate approximations. Surface transmission is exact for the stated distribution at fixed projections. Camera transfer is exact for a fixed quadratic. Neither computation solves the entire nonlinear scene. See the #path("docs/V3BD_PREDICT.md","derivation and checks") and #evidence("v3az/parts.csv","response decomposition").]
#twin[
  #topic[Testing the failure mechanism]
  We separate final structural scoring from action-induced pose motion. In the fixed-camera-input experiment, changing both from sequential to joint lowers 10 cm accuracy by 0.05260 percentage points. Averaging the two orders attributes −0.01497 points to structural choice and −0.03763 to the camera response. The latter is negative in all 12 pairs.
][
  #topic[Correlated evidence]
  A separate estimator uses 79 additional non-query sensor views to choose a response. At the official query positions it beats the fixed sequential endpoint once, ties three times and loses eight times. Correlation between measurements #cite(11) and validity of stored evidence after pose changes #cite(12) matter even when the scoring images themselves are disjoint.
]
#panel[*Full-map test.* We retrained six variants from matched initial weights for 7,776 steps in total. In 520 delivered maps, the network chose a mean response near 0.64 on each track. With the same discrete actions, turning that response off improved 10 cm accuracy in all 24 sequence–seed pairs. The gain was 0.115 points on raw input and 0.024 on the supplied track. The zero setting still solves for the camera using the sensor measurements. #evidence("v3bd/paired.csv","Paired interventions")]
#pagebreak()

#section("4","Do the learned decisions survive map delivery?")
#twin[
  #topic[4.1   Data and readout]
  We train on TUM RGB-D #cite(13) fr2/xyz, fr2/desk and fr3/long\_office\_household. Each supplies 48 overlapping windows with 12 visible writes and six training targets. Three targets are inside the visible time range and three occur later. Pose estimation has access to non-query history beyond a window. The experiment is offline.

  For each seed (11, 29, 47), paired training branches share initialization, examples, ordering and parameter count within a model family. We retain the last of three epochs. AdamW uses a peak learning rate of $3 times 10^(-5)$, a 20-step warm-up and cosine decay. Training reads a floating-point map at target poses. It combines robust RGB error, truncated depth error, smooth 2 and 10 cm hit indicators and increased weight near narrow structures.
][
  #topic[4.2   The comparison unit]
  For the four fr1 development sequences desk, desk2, xyz and room, the raw track runs a common ORB front end and supplies 418 RGB-D writes in total. A second track uses 399 earlier poses and their matching frames. Both retain 81 separate query cameras. Input maps use $160 times 120$ measurements. We read the delivered field at $640 times 480$.

  We render composited color and expected depth, declaring an output missing below 0.5 opacity. All reference depths from 0.30 to 8.00 m contribute to the denominator. Missing predictions fail both thresholds. Edge pixels border a depth jump larger than 10 cm. Error on hits is reported alongside misses. We average per sequence and seed. Adjacent image pixels cannot substitute for scene replication.
]
#tabtitle(1)[Camera-conditioned decisions on the same 418 writes. Three-seed decision models and analytic controls.]
#gridtable("choice",size:8.2pt,accent:("Joint","Sequential last"))
#small[Depth columns are percentages. Edge and center use 10 cm accuracy. Center requires a farther measured background on both sides at a 3-pixel offset. Near is an underestimate beyond tolerance. Lower LPIPS #cite(14) indicates greater perceptual similarity. The sequential-last intervention uses joint weights and changes both final scoring and camera response. #evidence("v3aq/paired.csv","Paired data")]
#twin[
  The joint camera model improves the mean over the analytic sequential decision by 0.683 percentage points. It loses 0.237 points at 2 cm and increases misses. Relative to plain attention, its 10 cm advantage is just 0.021 points and reverses when room is omitted.
][
  Switching the terminal update to a sequential solve improves all 24 scene–seed pairs across the two tracks. All branches share the final optical refinement. Gains over a no-edit map alone cannot identify an independent contribution of the learned camera coupling.
]
#row-image(("Held RGB","Muted","Feedback on","Changed verdict"),"message.png")
#caption(2)[An earlier, separately scored feedback intervention at seed 29. We select the greatest whole-image net loss (desk2, pair 199, −6,998 pixels) and gain (room, pair 319, +7,954). For each, the crop maximizes changed verdicts in a $192 times 144$ area. Blue denotes too far, orange too near, light green correct and violet missing. At right, green marks repairs and orange marks damage. RGB from #link("https://cvg.cit.tum.de/data/datasets/rgbd-dataset")[TUM RGB-D], cropped and annotated under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0].]
#pagebreak()

#section("5","Which part of a revisit actually changed the map?")
#image("visuals/response.svg",width:100%)
#caption(3)[A, mean performance of two frozen action sets as their effect on pose is increased, with a truncated vertical scale. B, the same mapper rebuilt on eight prefixes of ETH3D desk\_changing\_1 #cite(15). Each bar reports the next eight planned views, with seven available at cuts 265 and 370. The strongest source of improvement changes with the prefix. #evidence("v3bb/combined.json","Paired differences")]
#twin[
  #topic[5.1   From poses to a changing field]
  We use the 430 writes common to the sensor and reference trajectories. This controls the input set while conditioning it on reference availability. The test does not measure online coverage. Each prefix is solved using only its non-query history. The first common camera fixes the origin. Later queries stay fixed. Of 64 scheduled views, 62 have a reference pose.

  We compare the original track, a graph with intermediate observations, robust point constraints and an additional bearing model. For an image match with uncertain depths, the latter fits both range corrections and linearizes rotation at the corrected points. A missing range leaves the corresponding viewing line unconstrained along its axis.
  #tabtitle(2)[Pooled future-view measurements]
  #gridtable("motion",size:7.15pt,xs:2pt,ys:2.5pt,accent:("Isotropic",))
  #small[Depth columns in percent. First-camera alignment is fixed before scoring. The reference row is a diagnostic using supplied poses.]
  The bearing model lowers mean anchored position RMSE across prefixes from 21.15 to 13.89 cm relative to isotropic fitting. Yet it loses 65.17 points of depth accuracy at cut 317 and gains 43.99 points at cut 370. The pooled geometric score falls by 5.62 points.
][
  #topic[5.2   One camera explanation per prefix]
  A distinct temporal model tests five camera trajectories on a shared union of early and recent Gaussians. Each source moves all its points. A block can keep its old surface, admit new support, retire contradicted old support or do both. Missing depth and foreground occlusion give no clearance vote.

  We marginalize local actions to select one trajectory. The Transformer receives a camera message that excludes the current block's explicit likelihood factor. Since attention can already pass information across blocks, this operation alone does not ensure independence. We train on 288 perturbed and unperturbed windows with controlled object changes on real RGB-D backgrounds.

  We then cross the chosen camera, old-point retirement and new-point screening in all eight combinations. Each factor receives its average marginal effect over all six orders. This allocates interactions once.
  #tabtitle(3)[Change from union, points]
  #gridtable("factors",size:7.12pt,xs:2.05pt,ys:2.5pt,accent:("Estimated",))
  #small[Equal weights over the eight prefixes or four simulated conditions. Values are rounded individually. #evidence("v3ba/audit.json","Factorial audit")]
  With estimated poses, the camera accounts for nearly the entire improvement. Pooled over measurements, the model reaches 59.07%. Moving the same union by the isotropic solution alone reaches 60.69%. This is a direct counterexample to attributing the full gain to learned surface correction.
]
#panel[*A direction reversal.* With reference poses the learned temporal update scores 86.85% against 86.98% for the muted model. Under estimated poses the order flips to 59.07% against 57.69%. These percentages pool valid depths within a seed, while Table 3 gives equal weight to prefixes. Changing the error source changes the strength and even the direction of the evidence.]
#small[The recent component contains the last 32 writes at each cut. Adjacent prefixes reuse the same room. They diagnose a time-dependent failure and cannot be interpreted as eight independent changes of environment. #evidence("v3ba/summary.csv","Pooled readouts") #h(8pt) #evidence("v3bb/cases.csv","Per-cut data")]
#pagebreak()

#section("6","Recovering both sides of a narrow foreground")
#twin[
  #topic[6.1   Why width alone can fail]
  Suppose a Gaussian with peak $alpha$ and projected scale $s$ lies in front of an opaque wall separated by $Delta$ in depth. With tolerance $epsilon<Delta/2$, its center needs absorption at least $L=1-epsilon/Delta$. Background sampling positions at distance $r$ need absorption at most $U=epsilon/Delta$. If the center may be displaced by $delta$, a robust solution requires
  $
    delta / sqrt(2 ln(alpha / L)) <= s
      <= (r-delta) / sqrt(2 ln(alpha / U)) .
  $
  This assumes $alpha>L$ and a fixed projection. At $alpha=0.98$, $Delta=1$ m, $epsilon=0.10$ m and $r=3$ pixels, the largest feasible displacement is about 0.49 pixels. A pose error can therefore make an isolated width adjustment impossible.

  #topic[6.2   Inferring a common support]
  The RGB-D sensor provides two kinds of ray. A surface hit places an inner bound on the edge. A measured return farther away places an outer bound if the ray first crosses the foreground plane. We group short runs by their three-dimensional direction and spatial support. At least five views must agree sufficiently to fit a finite plane. Measurements on the two sides yield intervals for the edges. We estimate their locations from trimmed endpoints.
][
  #topic[6.3   A fixed inventory of oriented Gaussians]
  We reuse existing Gaussian slots to place columns on the fitted surface. The transverse spacing is $d_x$ and the axial spacing is $d_y$. Scales are $0.60d_x$ and $rho d_y$, respectively. Let $a=0.96$. In a front-facing orthographic model, a point at least three axial intervals from either end is at most $d_x/2$ from a column. Its $k$th nearest sample there is no more than $k d_y/2$ away along that column. The absorption from six samples is bounded below by
  $
    1-product_(k=1)^6 (1-a exp(-1/2
         ((0.5/0.60)^2+(k/(2rho))^2))) .
  $
  We choose $rho$ to reach 0.97. We also bound attenuation past the edge by summing a decreasing lateral series and the axial Gaussian integral. A candidate needs a bound no larger than 0.025 half a sensor pitch beyond the edge. #path("docs/V3BE_SURFACE.md","Full derivation and assumptions")

  Prior work relates line geometry and Gaussians #cite(16), sampling and aliasing #cite(17), and distinct geometry and appearance opacity #cite(18). Our diagnostic fixes the slot count and compares orientation, support width and longitudinal continuity. The bound concerns one surface in a restricted projection.
]
#tabtitle(4)[Foreground and background after a 30 mm camera shift in simulation]
#gridtable("geometry",size:7.8pt,xs:2.7pt,accent:("Interval width","Same area"))
#small[All values in percent. The three metric-width columns require the center and both flanks, sampled 10 mm beyond each true edge, to pass together. Each width has 2,592 section observations. The final two columns use the original fixed-pixel tests. A missing prediction fails. #evidence("v3be/cross_sections.csv","Section records")]
#twin[
  #topic[What improved]
  In the controlled scene, the interval layout retains the foreground while reducing premature hits. The 12 mm strip has 18.35 mm of background classified too near within a 120 mm aperture, down from 53.77 mm. Removing the entire feature scores well on global depth but loses every strip pixel.
][
  #topic[What the construction does not resolve]
  Shortening the longitudinal support improves global accuracy further, and a simpler estimator matches the physical three-point rates. The original 3-pixel score remains zero. A real sensor may return no usable depth on either side of a thin foreground. These plates share a synthetic environment.
]
#topic[6.4   Oblique views and a real counterexample]
#twin[
  We vary four widths, five image angles, two depths and two surface tilts. All 80 configurations per condition remain in the analysis, including unchanged maps. Twelve additional empty controls produce no edits. In the third condition, only the camera poses differ from the second.
  #gridtable("incline",size:7.2pt,xs:1.85pt,ys:2.3pt,accent:("Pose noise",))
  #small[Three-point accuracy (%) using 38,880 sections per row. #evidence("v3bg/summary.csv","Registered sweep")]
][
  In the 205 cases with an edit, weaker longitudinal support beats the full construction on global 10 cm accuracy every time. Its mean three-point accuracy is also higher. On a real object in TUM room, 6,995 of 9,644 fitting measurements agree with the proposed foreground, but none of 3,141 valid held measurements do. Using reference poses for the writes recovers 1,343 of 2,679. The projected region changes with pose. #path("docs/V3BJ_REGISTRATION.md","See the measured crops.")
]
#panel[*Rereading the real field.* With improved multiview poses, 16,742 three-pixel centers across four sequences yield zero complete sections. Reusing closed slots and constraining both sides recovers 167, but loses 305,014 correct depths overall. Limiting how much old support is removed recovers 55 and loses 29,812. #evidence("v3bv/summary.csv","Paired readouts")]
#pagebreak()

#section("7","The cost of producing a map that can be read back")
#twin[
  #topic[7.1   Complete process chain]
  We use one RTX PRO 6000 Blackwell Server Edition GPU and a 25-core CPU allocation on an Intel Xeon Platinum 8470Q. The optical Transformer uses 42,653,202 parameters with BF16 matrix operands and FP32 accumulation. Each new process includes loading, optimization, serialization and exit. The raw track also repeats ORB registration at stride four and writes every eighth pair. Sensor acquisition, prior dataset extraction and scoring fall outside the clock.

  The full profile uses six visibility passes, three ordinary color updates and three consensus updates. In the prepared program, weight and library setup can overlap tracking. No real image or pose enters the mapper before a success signal. We store nonzero incidence rows of $U$ and apply $U H^(-1) U^top$ through two sparse products and a solve.
][
  #topic[7.2   Comparisons within a clock]
  All methods have identical measurement and camera files within each track. GOFusion integrates every scheduled write with depth supervision and 20 final refinement steps. It also maintains occupancy. We interleave processes, rotate the starting method and reverse order in the middle round. The reported ratio divides the sum of per-sequence median external times by the corresponding method total.

  We require higher mean accuracy at 2 and 10 cm, edge accuracy, PSNR and SSIM #cite(19), and lower MAE on hits, missing depth and LPIPS. A separate near-error check detects false foreground. The two tracks below use distinct executions and reference programs. See the paired repetition and timing checks on page 10.
]
#tabtitle(5)[Raw RGB-D with a common tracking front end. Three rounds, seed 11.]
#gridtable("sparse",size:7.14pt,xs:2.65pt,ys:2.7pt,accent:("Prepared","GOFusion"))
#small[The sparse program and the prepared program use the same full profile. The latter also initializes numerical libraries early. Replace removes ordinary color refinement. Five, four and three reduce visibility passes after that change. Time in seconds. Depth rates in percent, MAE in cm, PSNR in dB and sampled GPU peaks in MiB. #evidence("v3bm/paired/raw_summary.csv","All 144 processes")]
#tabtitle(6)[Earlier comparison with 399 existing source cameras. No tracking in this clock.]
#gridtable("clock_fixed",size:7.12pt,xs:2.6pt,ys:2.55pt,accent:("Joint","GOFusion"))
#small[The older implementation with both attention stages is called Joint. The shorter optical profile and higher-density control run on their own outputs. #evidence("v3aw/paired/audit.json","Earlier pair of clocks")]
#twin[
  #topic[Which gains are repeatable?]
  Prepared takes 7.76 s with tracking versus 86.39 s for GOFusion. Whole-round ratios are 10.51, 10.92 and 11.48. We observed GPU co-tenants in 30 of 144 runs. Under perfect external overlap of tracking and mapping the estimated ratio would be 10.68.
][
  #topic[What the average conceals]
  The SSIM margin is only 0.00029, with one reversal in three rounds. Near errors rise by 0.986 percentage points. In room, LPIPS is worse by 0.067. Four passes save time but miss the LPIPS criterion. No power or embedded measurement is available.
]
#panel[*Repeat and stronger front ends.* A second 144-process batch gives 13.45× with the same mean criteria, though two of the six whole rounds miss the SSIM criterion. When both systems instead refine the same ORB tracks, the full learned pipeline reaches 12.10× with direct adjustment and 13.01× with symmetric patch refinement. Both give better mean accuracy and appearance in all three rounds. Excess near errors remain. #evidence("v3bt/symmetric/raw_scores.csv","All executions for the latter comparison")]
#pagebreak()
#section("8","What survives a change of scene?")
#tabtitle(7)[Six ETH3D sequences, same 449 accepted writes and 401 valid query views per method]
#gridtable("outdoor",size:7.8pt,accent:("Joint","GOFusion"))
#small[The recovered pose stream is shared. MB gives mean file size, excluding model and runtime state. The evaluation averages sequences equally. These scenes were already inspected when choosing the recovery strategy. #evidence("v3av/paired/scores.csv","All fields")]
#twin[
  #topic[8.1   Transfer and storage]
  On this development group the joint optical model beats its muted counterpart at 10 cm on all six sequences, yet trails ordinary attention and the earlier model on average. GOFusion obtains a lower LPIPS on average. A separate file-budget experiment keeps the total across six compressed maps to 3.03 MB, below the 3.40 MB external total, while retaining 86.29% depth accuracy. LPIPS rises to 0.414. That intervention introduces extra work.
][
  #topic[8.2   A private repeated route]
  Each map uses two traversals of the same corridor. We evaluate the held traversal with a common localization trajectory, including six pose failures among 1,158 queries. Directional narrowing improves global depth accuracy but reduces correct thin centers in every fold. The direction alone adds only a small fraction of the gain over a same-area control. The absolute results remain sensitive to cross-traversal alignment and the layered reader.
]
#tabtitle(8)[Real corridor, 182,225,898 valid depth samples per intervention]
#gridtable("private",size:7.85pt,accent:("Protected",))
#small[Center is the 3-pixel foreground test. Flanks measure the share of side pixels predicted too near. The last columns require one common direction with both background depths and the foreground center correct. All values are percentages. #evidence("v3as/audit.json","Aggregate verification")]
#panel[*Conclusion.* The clearest gains are in workstation throughput and controlled cross sections. A stronger pose trajectory can outperform an entire temporal update. A less expensive pooling control can match attention closely. A fully supported system claim still needs the learned contribution, real narrow-surface recovery and the resource comparison to hold together on the same device. No robot navigation or embedded test is inferred here.]
#topic[References]
#twin[
  #ref(1,[B. Kerbl et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. 2023.],"https://arxiv.org/abs/2308.04079")
  #ref(2,[H. Matsuki et al. Gaussian Splatting SLAM. CVPR, 2024.],"https://arxiv.org/abs/2312.06741")
  #ref(3,[B. Bu et al. GOFusion. Real-time Gaussian-occupancy submap fusion. arXiv 2610.25261, 2026.],"https://arxiv.org/abs/2610.25261")
  #ref(4,[F. Guo et al. PersistGS. Persistence-aware Gaussian mapping in changing environments. arXiv 2612.01364, 2026.],"https://arxiv.org/abs/2612.01364")
  #ref(5,[C. Sun et al. RewriteSLAM. Rewriting visual memory for a changing world. arXiv 2612.34614, 2026.],"https://arxiv.org/abs/2612.34614")
  #ref(6,[N. Pearl et al. Learn2Splat. Extending the horizon of learned 3DGS optimization. arXiv 2605.15760, 2026.],"https://arxiv.org/abs/2605.15760")
  #ref(7,[G. Zhang et al. BA-T. An iterative Transformer for two-view bundle adjustment. arXiv 2606.03287, 2026.],"https://arxiv.org/abs/2606.03287")
  #ref(8,[L. Höllein et al. 3DGS-LM. Faster Gaussian-splatting optimization with Levenberg–Marquardt. arXiv 2409.12892, 2024.],"https://arxiv.org/abs/2409.12892")
  #ref(9,[T.-Y. Kim et al. Unified Loss-Aware Density Control for 3D Gaussian Splatting. arXiv 2611.02044, 2026.],"https://arxiv.org/abs/2611.02044")
  #ref(10,[S. Jeong et al. LMnOP. Pruning 3D Gaussian splatting via leave-many-out importance. arXiv 2611.30102, 2026.],"https://arxiv.org/abs/2611.30102")
][
  #ref(11,[G. Borghi et al. Cluster-Robust Information Fusion for RGB-D Gaussian Splatting SLAM in Degenerate Scenes. arXiv 2612.06255, 2026.],"https://arxiv.org/abs/2612.06255")
  #ref(12,[M. Gallai et al. Certified Evidence Reuse for 3D Scene Memory Under SLAM Pose Revisions. arXiv 2612.36775, 2026.],"https://arxiv.org/abs/2612.36775")
  #ref(13,[J. Sturm et al. A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS, 2012.],"https://doi.org/10.1109/IROS.2012.6385773")
  #ref(14,[R. Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. CVPR, 2018.],"https://arxiv.org/abs/1801.03924")
  #ref(15,[T. Schöps, T. Sattler and M. Pollefeys. BAD SLAM. Bundle Adjusted Direct RGB-D SLAM. CVPR, 2019.],"https://eth3d.ethz.ch/slam_datasets")
  #ref(16,[C. Yang and Y. Shi. LineGS. 3D line segment representation on 3D Gaussian splatting. arXiv 2412.00477, 2024.],"https://arxiv.org/abs/2412.00477")
  #ref(17,[Y. Li et al. MipSLAM. Alias-free Gaussian splatting SLAM. arXiv 2603.06989, 2026.],"https://arxiv.org/abs/2603.06989")
  #ref(18,[H. Zhou et al. Geometry Gaussians. Decoupling appearance and geometry in Gaussian splatting. arXiv 2606.05124, 2026.],"https://arxiv.org/abs/2606.05124")
  #ref(19,[Z. Wang et al. Image Quality Assessment. From error visibility to structural similarity. IEEE TIP, 2004.],"https://ieeexplore.ieee.org/abstract/document/1284395/")
]

#pagebreak()
#section("S1","Which camera update belongs to the action?")
#twin[
  #topic[A two-row change in camera evidence]
  Give the old and proposed surfaces of each tile one aggregate point-to-plane observation each. Let $G$ be the stacked, scaled camera Jacobian, $e$ the residual at the sensor estimate, and $W$ a diagonal precision determined by the retained strengths. For a displacement $y$, the local cost is
  $ 2 E = y^top y + (e+G y)^top W(e+G y) - gamma "tr"(W). $
  We use $H=I+G^top W G$, $y_* = -H^(-1) G^top W e$ and $Phi = min_y E + (log det H)/2$. The credit $gamma$ compares a unit Gaussian peak to a uniform model with width six. This scoring heuristic does not establish a calibrated measurement density.

  When two precisions change by a signed diagonal matrix $D$, the new information matrix is $H+G_i^top D G_i$. At the old optimum the residual of that pair is $r=e_i+G_i y_*$. A simultaneous change in both rows retains their mutual interaction.
][
  #topic[Computing the finite difference]
  Write $y=y_* + z$. The linear term from the old objective vanishes. Twice the remaining quadratic change is $z^top H z+(r+G_i z)^top D(r+G_i z)$. Minimizing it and applying the determinant identity with $L=G_i H^(-1) G_i^top$ gives
  $ 2 Delta Phi = r^top (I+D L)^(-1)D r \
  -gamma "tr"(D) + log det(I+D L). $
  The identity does not require inverting $D$. Both precision matrices remain nonnegative after their respective actions, so both camera systems are positive definite. Each substitution holds other tiles fixed. It does not justify summing the gains of simultaneous edits.

  We checked signed changes and gradients on small dense systems. Hard decisions are saved once when testing a change in camera submission alone. A first attempt that recomputed the decisions failed this equality check and was excluded before scoring. #path("docs/V3BL_CONTACT.md","Derivation and failed runs")
]
#topic[How much is shared with an unchanged map?]
Let $W_0$ keep all existing geometry and decline new points. To isolate the increment due to a particular action, we submit $x_0+0.35(y(W)-y(W_0))$ in normalized coordinates. Here $x_0$ uses only the sensor constraints. The full update submits $x_0+0.35y(W)$. Both use the same hard surface choices. This subtraction preserves the conditional difference but changes the point at which the nonlinear map is reconstructed.
#tabtitle("S1")[The incremental submission compared with four alternatives]
#gridtable("split",size:7.8pt,ys:3.35pt,accent:("Raw",))
#small[Accuracy differences in percentage points. Each row covers the same four scenes and three seeds. The external control omits the intermediate message. Previous uses an earlier solver with a sequential last step. LPIPS change is relative to the full submission. #evidence("v3br/paired.csv","All paired contrasts")]
#panel[*Interpretation.* Subtracting shared motion improves mean LPIPS against the full correction on all five tracks. It improves 10 cm accuracy against the sensor estimate on only one. The previous final solve still wins on all five means. The complete system results on page 10 use the original timed network, separate from these two-row interventions.]
#topic[What would establish a learned contribution?]
The joint path has to beat strong alternatives on matched data and candidates. Its advantage must survive seed and sequence changes while protecting edges and missing surfaces. The present results do not meet that standard. The new #path("docs/V3BY_MIXED.md","cross-frame feature experiment") tests how the mixed derivatives of these camera and visibility decisions can carry a learned feature. Its training curves alone cannot establish a map improvement.
#pagebreak()
#section("S2","Repeated timing and independent surface checks")
#tabtitle("S2")[From sensor-file decoding and registration to process exit and a serialized field]
#gridtable("common",size:7.1pt,xs:2.6pt,ys:3pt,accent:("Direct / Ours","Symmetric / Ours"))
#small[Four TUM sequences. Sum of per-sequence median seconds, quality averaged over three rounds within each sequence and then across sequences. GPU peaks in MiB. GO denotes all-frame GOFusion. The first two batches use 12 tracking threads. The latter two use 20 for both systems. All four use the same 418 writes and 81 held views. #path("docs/V3BT_SYSTEM.md","Timings and camera identities")]
#twin[
  #topic[Repeated observations]
  Direct refinement uses 3D correspondences. Symmetric refinement also updates both observed image locations before registration. Both systems run their own copy of the same front end. In each batch the learned system passes the eight mean checks and the 10× timing threshold in all 81 combinations of one paired repetition per sequence. The two batches contain 52 and 24 processes with observed GPU co-tenants, respectively.
][
  #topic[Changing the scene mixture]
  Sampling four of the same sequences with replacement gives 256 ordered mixtures, including repeated scenes. Only 146 direct and 142 symmetric mixtures pass both checks. Requiring fewer near errors leaves four mixtures each. These are sensitivity counts. For example, LPIPS with symmetric registration is worse in room by 0.0837. Plain attention also has slightly higher mean 10 cm accuracy than our learned operator on both tracks.
]
#topic[How a good object score can hide a wrong boundary]
We use one #link("https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/")[Bonn] laser-scan projection and five #link("https://arxiv.org/abs/2608.20740")[VisTa3D] sequences with registered object models and reconstructed backgrounds. All are previously inspected development clips. We replay supplied poses with 132 writes and 44 held views. On Bonn we rebuild the depth inputs without the historical motion-capture correction and keep the static calibration. VisTa3D uses the historical relative translation factor 0.256, an unconfirmed unit convention. At 0.25 and 1.0 the learned 10 cm means across those five clips are 90.75% and 51.03%, respectively.
#tabtitle("S3")[Whole-frame accuracy and the outer edge of a registered object]
#gridtable("scanner",size:7.65pt,xs:3pt,ys:3.3pt,accent:("Joint","Plain"))
#small[The first seven metrics use all six clips. Object is 10 cm accuracy inside the object. Rim is the percentage too near on the three-pixel outer ring. Both mask metrics use the five object clips. All reports use the native query resolution. #path("docs/V3BX_SCANS.md","Masks, controls and calibration")]
#panel[*Object interior versus shape.* Relative to the compact field, the joint map gains 900 accurate object measurements but loses 1,049 on the rim. It restores zero of 2,330 three-pixel sections and 64 of 11,599 seven-pixel sections. The compact control restores 87 at seven pixels. With the reference used only to locate corresponding samples, a strict three-pixel match is available in at least one actual write for 5 centers at reduced resolution and 118 at native resolution. This sampling test places no upper bound on a continuous reconstruction. #path("docs/V3CA_OBSERVATION.md","Round-trip test")]
#small[This is a research draft. It has no hardware deployment, robot navigation or independent peer-review result. The data tables and the visual examples are linked to a fixed public revision.]
