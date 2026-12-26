#import "style.typ": *
#show: report

#block(width:100%,below:10pt,[
  #set par(justify:false,leading:.23em)
  #text(size:24pt,weight:"bold")[When Does Joint Camera and Surface Editing Improve RGB-D Gaussian Maps?]
  #v(8pt)
  #text(font:sans,size:9.3pt,fill:secondary)[A controlled study of persistent writes, visibility and pose revision]
])

#block(width:100%,fill:rgb("#f0f4f7"),inset:10pt,[
  #set par(leading:.42em)
  #text(size:10pt)[*Abstract.* A robot can explain a depth residual by correcting its pose, editing an existing surface or adding a missing one. We rerender candidate edits to a persistent Gaussian map. Eliminating a shared camera couples these edits through a low-rank matrix. We constrain pose updates with raw inter-frame evidence and test learned access to intermediate solutions. On four repeatedly used TUM development sequences, revising the input poses raises the fraction of valid reference depths reconstructed within 10 cm from 66.06% to 79.56% with a fixed mapper. In a separate two-step updater, constraining both camera corrections raises this fraction from 73.43% to 80.95%. A simpler sensor-based camera control reaches 81.01%. An advantage from trial-render feedback in short windows reverses during uninterrupted mapping. We further find that foreground coverage can improve while background occlusion worsens. A native analytic mapper takes 1.57 s versus 61.24 s for one GOFusion configuration given the same 399 precomputed poses. Retaining all frames in GOFusion reverses two appearance comparisons. Learned coupling and on-board acceleration remain open.]
])

#v(11pt)
#h1("01","Which update should explain a depth residual?")
#pair([
  A camera looking past a desk can observe a depth discontinuity where the current map predicts a smooth surface. Moving the camera, pulling a nearby Gaussian forward and inserting an opaque patch can all reduce the immediate error. Their effects after the robot moves are different. A camera correction can shift later projections in a tracking loop. A misplaced opaque patch can conceal the background from many poses.
],[
  We separate the decisions at three levels. We freeze the map and change its readout, replay the same sensor stream under competing update policies, and intervene on the source of a geometric discrepancy. The main quantity is accuracy on a delivered map. A successful local fit has value only to the extent that later observations support the edit. This distinction motivates our controls throughout the study.
])

#v(5pt)
#grid(columns:(1fr,)*6,gutter:0pt,..("Held RGB","Initial direct","GOFusion","Revised direct","Compact solver","Attention").map(t=>align(center,text(font:sans,size:7.8pt,weight:"bold",t))))
#v(3pt)
#image("examples.jpg",width:100%)
#cap[*Fig. 1.* Matched readouts. Top to bottom, fr2/desk 1439 is a training-source diagnostic, fr1/room 319 is the largest development gain, and fr1/desk2 199 is the largest loss for attention relative to the compact solver. The first direct reconstruction uses the original poses. The other four maps share revised poses. The first pair of direct maps scores 3.10% and 67.31% on the top row. The bottom row loses 14,872 correct pixels after learning. The extrema illustrate failure modes and do not estimate the mean. TUM RGB-D images adapted from Sturm et al. #cite(1), CC BY 4.0.]

#panel("Scope of evidence",[
  The input poses in the primary comparison were revised offline. All four development sequences have been used repeatedly. A separate RGB-D tracking study retains the failed localizations. No result below measures robot navigation safety or performance on a Jetson Orin NX.
])

#pagebreak()
#h1("02","A shared camera couples local edits")

#pair([
  #h2("What the model can observe")
  A calibrated RGB-D stream provides a measured color, a depth when valid and a nominal camera-to-world transform. The persistent map stores means, rotations, spatial scales, opacity and color for anisotropic Gaussians #cite(2). A renderer produces RGB, expected camera-axis depth and accumulated opacity. We obtain the current prediction before deciding which old Gaussians to edit. Evaluation images never enter the policy.

  Prior work has established dense RGB-D tracking and incremental Gaussian mapping #cite(3), joint learned updates and differentiable dense bundle adjustment #cite(4), and iterative Transformer propagation for two-view geometry #cite(5). A learned optimizer can be trained for extended Gaussian reconstruction horizons #cite(6). These results motivate an explicit distinction between the value of the solver, access to its outputs and the particular communication operator.

  #h2("Two physical alternatives")
  We construct a *repair* by projecting existing centers into the incoming camera. The update can move a visible, compatible center along the observed ray. An old foreground in front of a measured surface may lose opacity. A surface behind a closer measurement can be occluded, so the intervening object alone cannot refute it.

  We construct an *addition* by proposing Gaussians at valid sensor samples on a phased two-pixel grid. A new center takes the observed depth, an estimate of the surface normal and sensor color. A camera change affects its final world position. The shared first emission initializes an empty map. Subsequent updates can add at most 1,200 Gaussians each.

  #h2("Finite response")
  We rerender each complete alternative. Let $r$ stack a robust normal-depth residual, three premultiplied color residuals and a coverage residual per pixel. For trial $j$, the corresponding column is the finite change $B_j=r-r_j$. We group pixels into 192 nonoverlapping tiles of $10 times 10$. A tile gets one repair and one addition coefficient. Restricting the two dense response images to tile interiors is an approximation. A footprint can affect adjacent tiles and change depth ordering.
],[
  #h2("Linearization and conditional value")
  Let $x in RR^6$ describe the local pose increment, $a in [0,1]^(384)$ the two actions per tile, $J$ the local pose Jacobian and $W$ nonnegative observation weights. We use meters for geometry, scaling each translational unit by 4 cm and each rotation unit by 0.02 rad. With positive pose damping $Lambda$, positive diagonal action damping $D$ and prices $c$, minimize
  $ E = 1/2 norm(r-J x-B a)_W^2 + 1/2 x^T Lambda x
         + 1/2 a^T D a + c^T a . $
  Define the normal equations by
  $ H &= Lambda + J^T W J, & f &= J^T W r, \
    L &= D+B^T W B, & d &= B^T W r-c, \
    U &= B^T W J . $
  For fixed $a$, the unconstrained camera correction is
  $ x(a) = H^(-1) (f-U^T a). $
  Substitution leaves the profiled local objective, up to a constant,
  $ 1/2 a^T Q a - s^T a, $
  $ Q = L-U H^(-1) U^T, quad s = d - U H^(-1) f . $

  Each diagonal block of $L$ is only $2 times 2$. The shared term has rank at most six, with both positive and negative entries. An action can reduce the need for its neighbor or make that neighbor more useful. The signs are determined by the residual geometry.

  #h2("Selecting a bounded set")
  We rank positive marginal terms by the squared positive part of $s_i$ divided by a positive curvature estimate and keep at most 48 tiles of each action type. Seven projected steps set the amplitudes. Selection is discrete. We then solve for the common camera and commit the resulting physical edits. The full map is rendered again during evaluation, so a failure of the linearized prediction remains observable.

  #h2("A control that can win")
  The sequential control computes one shared camera estimate, uses the same conditionally reduced linear term and holds that pose while choosing edits. The joint variant allows the actions to change the final pose. Both use the same inputs and limits. Different accepted edits change later candidates.
])

#v(7pt)
#align(center)[
  #set text(font:sans,size:8.8pt,weight:"bold",fill:accent)
  RGB-D + old map #h(4pt) $arrow.r$ #h(4pt) finite trials #h(4pt) $arrow.r$ #h(4pt) pose response #h(4pt) $arrow.r$ #h(4pt) selected edits #h(4pt) $arrow.r$ #h(4pt) next map
]
#cap[*Fig. 2.* Only the committed edits change the next map. We can replace the pose solution or the messages used to select edits while retaining the input clock and the candidate rule.]
#panel("Evidence boundary",[
  The branch comparison isolates an algorithmic choice in a particular implementation. It does not equate feature costs, guarantee the optimal subset of locations, or prove that a realized change in compositing agrees with the linearization. For this reason we also retain a direct fusion baseline and an independently executed external system #cite(7).
])

#pagebreak()
#h1("03","A camera constraint from unedited observations")

#pair([
  #h2("A second source of evidence")
  A persistent map can carry a pose-induced error into the next camera estimate. We also compare the incoming depth with three earlier sensor frames at offsets 1, 3 and 7 and a spatially nearby frame at least 12 writes old. For each supported correspondence we form a normal-direction residual and its pose Jacobian. Source weights depend on depth agreement, image color and normal compatibility. We divide a pixel’s weights by one plus their sum.

  Let $J_s,r_s,W_s$ denote these weighted sensor equations in the same camera units. With correspondences fixed, we require the camera update to satisfy
  $ q(x) &= 1/2 x^T S x - t^T x <= 0, \
    S &= J_s^T W_s J_s + 45 I, quad t=J_s^T W_s r_s . $
  The nominal camera is always feasible. If $t=0$, positive definiteness of $S$ leaves zero as the only feasible point. This is a conservative local restriction. The map and the raw correspondences share inputs. We do not assume statistical independence.

  #h2("Solving the restricted camera problem")
  For $b=f-U^T a$ we first check the unconstrained update $H^(-1)b$. If it violates the inequality and $t != 0$, the unique minimizer satisfies
  $ x_lambda &= (H+lambda S)^(-1)(b+lambda t), \
     q(x_lambda) &= 0, quad lambda > 0 . $
  The Lagrangian is strictly convex in $x$. The center $S^(-1)t$ is strictly feasible. Differentiating through stationarity gives, with $A=H+lambda S$ and $w=S x_lambda-t$,
  $ (dif q(x_lambda))/(dif lambda) = -w^T A^(-1) w . $
  The derivative is strictly negative at the boundary. Whitening by $H$ and diagonalizing $S$ reduces the multiplier search to six scalar terms. The implementation uses 42 bisections and retains the feasible endpoint. We finally scale the entire increment by a common factor if translation exceeds 10 cm or rotation exceeds 0.06 rad. Convexity and feasibility of zero preserve the constraint under this scaling.
],[
  #h2("What propagates between distant tiles")
  On a regular active boundary the differential response of the optimum to its right-hand side is
  $ R = A^(-1) - (A^(-1) w w^T A^(-1))/(w^T A^(-1) w) . $
  In the interior $R=H^(-1)$. On the boundary, conjugating by the square root of $A$ reveals an orthogonal projector onto a five-dimensional tangent space. For a singleton feasible set we use zero. A change in action $j$ changes the marginal force available to action $i$ via
  $ C_(i j) = U_i R U_j^T . $
  This signed term has rank at most five on a regular active boundary. The remaining direct term is local. The rank statement applies to the response matrix before any entrywise normalization or nonlinear attention operation.

  #h2("Why the surrogate decreases")
  For fixed admitted tiles, let $phi(a)=min_(q(x)<=0) E(x,a)$ and let $x_a$ attain the minimum. For a new action $a'$ the old camera remains feasible. Therefore
  $ phi(a') <= E(x_a,a') . $
  At $a$ the two values agree. With $M_(i i)=sum_j abs(L_(i j))$, symmetry and diagonal dominance imply $M-L$ is positive semidefinite. The gradient of the upper model is $g=L a+U x_a-d$. Its separable quadratic bound is minimized by
  $ a' = op("clip")(a-M^(-1) g, 0,1) . $
  Inactive coordinates remain zero. Reoptimizing the camera cannot increase $phi$. The argument uses a fixed candidate set, fixed weights and exact inner solves. It does not cover the final step limit or nonlinear changes in surface visibility.

  #h2("Verification")
  We compared the six-variable solution with a generic constrained optimizer, checked stationarity and complementarity and differentiated the active equation implicitly. Double-precision tests include a rank-five example, an interior case, an empty observation set and a sequence of decreasing profiled costs. The experiments check the actual pose sent to the writer separately.
])

#panel("Where the proof ends",[
  Two scenes can have the same local camera normal equations and require different edits. A foreground occlusion and a new persistent obstacle are particularly difficult to tell apart in a single frame. Establishing the correct interpretation requires additional viewpoints or later observations.
])

#v(4pt)
#h2("A failure of identifiability")
For three serial quadratic penalties with positive inverse precisions $u_1, u_2, u_3$ and residual components summing to $r_0$, the minimum weighted cost is $r_0^2 / (u_1+u_2+u_3)$. The allocations for $(1,1,1)$ and $(0.5,1,1.5)$ differ despite identical reduced costs. A correct camera solution can therefore conceal an incorrect assignment of surface changes.

#pagebreak()
#h1("04","Does a trial rendering help the learned updater?")

#pair([
  #h2("Information and supervision")
  Our trial-render model has six layers, width 768 and 12 heads. Each tile receives local normal-equation statistics, image evidence and the effect of full edits. After three layers, positive predicted coefficients set observation reliability, camera damping and the two actions’ prices and damping. The inner solver proposes a pose and a bounded set of edits.

  We apply these proposals to a temporary copy, rerender it at the updated camera, and compare measured and predicted residuals. The last three layers receive the discrepancy, visibility changes, action gradients and pose increments. They predict coefficients for the final solve. Only its actions are committed. Discrete matching, selection and the intermediate rerender are detached. The final update receives gradients through the continuous solve and the rasterized map.

  We compare a matched pooled network, a network trained with all intermediate messages masked and interventions on one set of trained weights. All compute the preview. Suppressing the preview channels removes both realized and predicted error features. No experiment here isolates a single scalar channel.
],[
  #h2("Controlled causes on sensor data")
  Each of 72 starts uses a six-write submap, a current RGB-D image and later views at write offsets 1 and 3. We perturb the current camera by 4 cm and 0.025 rad and independently remove a populated $40 times 30$ patch from the submap. Two additional cases move the old patch 14 cm toward the sensor, with or without a camera perturbation. The policy has no access to the corruption mask.

  The fixed-world score renders at the original future poses. A second score transports both views using the corrected current camera and the original relative motion. Only the former separates permanent map changes from moving the scoring cameras. The inputs are real. The interventions are synthetic and the local readout resolution is $160 times 120$.

  We train on fr2/desk, fr2/xyz and fr3/long_office_household from TUM #cite(1). Each model sees 36 starts per sequence and six conditions for two passes. For each seed (11, 29, 47), three communication variants share initialization and order. We retain every run. The four fr1 development sequences are distinct from the training streams.
])

#h2("Local action comparison")
#tab((1.7fr,1fr,1fr,1fr,1fr,1fr,1fr),
  ([Fixed-world score],[Clean],[Pose],[Hole],[Both],[Shifted],[Shift + pose]),
  [Unedited map],[65.11],[65.11],[62.44],[62.44],[60.69],[60.69],
  [Repair only],[66.29],[65.94],[63.54],[63.18],[64.23],[63.59],
  [Addition only],[70.55],[69.28],[70.41],[68.77],[66.22],[65.07],
  [Single sequential],[71.76],[71.07],[71.52],[70.71],[69.80],[68.80],
  [Single joint],[71.74],[70.86],[71.52],[70.51],[69.78],[68.66],
  [Reproject + joint],[71.05],[71.10],[70.82],[70.76],[69.09],[68.92],
  [Learned + preview],[71.30],[71.45],[71.00],[71.03],[69.41],[69.32],
  [Learned + pooling],[71.35],[71.50],[71.05],[71.09],[69.44],[69.35],
)
#cap[*Table 1.* Percent of valid depth samples reconstructed within 10 cm, with misses counted as errors. Four sequences contribute equally. “Both” combines the pose offset and the hole. “Shifted” refers to the old surface. A single solve uses the original correspondences. Reprojection recomputes the visible surface before a second solve. Sources are #evidence("v3z/factorial.csv") and #evidence("v3z/controlled.csv").]

#pair([
  #h2("Partial support for feedback")
  Averaging over six cases, the trial-render estimator reaches 70.583%. It gains 0.057 percentage points over zeroing its messages and 0.112 over spatially shifting them. All four sequence means and all three seed means are positive. Removing just the preview-related channels costs 0.038 points. Six of eight fixed-world comparisons satisfy the combined breadth and clean-edge criteria.
],[
  #h2("Controls that survive")
  Pooling reaches 70.630%. Disabling the action-induced camera adjustment also gives a slightly higher mean of 70.587%. A single sequential solution already reaches 70.609%. Under transported scoring cameras only one of eight comparisons passes. The results motivate a continuous replay test before attributing a system-level gain to feedback.
])

#panel("How a comparison passes",[
  We require a positive mean difference in 10 cm accuracy, improvement on at least three of the four sequence means and on all three seed means, and no worse edge accuracy or miss rate in the clean condition. This is a decision rule for these development data. It does not provide a population confidence interval. We compare the two reprojected solvers, pooling, masked training and four same-weight interventions.
])
#pagebreak()
#h1("05","Persistent histories change the ranking")

#pair([
  #h2("A full map instead of a reset")
  We process every available write on fr1/desk, desk2, xyz and room. Every policy starts with the same first observation. It commits to its own state after each edit. Nominal poses come from a sensor-only graph that has access to the complete sequence of non-query observations. We retain 399 localized writes, including only 59 of 78 scheduled desk2 writes. No local correction is fed back into the global estimator.

  The 81 held-out cameras do not change across methods. They use the reference trajectory with the established anchor convention. We rasterize stored fields at $640 times 480$ and accept a predicted depth if accumulated opacity is at least 0.5. Valid reference depth lies between 0.30 and 8.00 m. A missing prediction is an error at every threshold. We report mean absolute error (MAE) over hits alongside the miss rate.
],[
  #h2("The short-window advantage reverses")
  Attention improves the 10 cm score over the reprojected sequential method by 1.701 percentage points, with 12 wins in 12 sequence–seed comparisons. It beats pooled communication by 0.316 points. Yet removing preview-related channels now improves the mean by 0.296 points. The original single-step sequential rule beats attention in all 12 comparisons.

  The temporal gap is substantial. Reprojecting a second time changes the pose used for births and the allocation of repair. Placing births at the nominal camera with reprojected proposals gives 80.67%. Placing them at the twice-corrected camera gives 77.71%. The same switch with the original proposals moves from 80.84% to 80.45%. Each variant evolves its own history. These contrasts measure whole-policy effects.
])

#h2("Uninterrupted updates at a common clock")
#tab((1.7fr,.8fr,.8fr,.8fr,.75fr,.75fr,.75fr,.72fr),
  ([Update],[Acc. 2],[Acc. 10],[Edge 10],[MAE],[Miss],[SSIM],[LPIPS]),
  [One sequential],[42.52],[80.67],[41.63],[8.97],[2.36],[.526],[.520],
  [One joint],[42.51],[80.50],[41.51],[9.06],[2.31],[.525],[.521],
  [Reproject + sequential],[23.88],[77.71],[38.72],[10.48],[2.66],[.521],[.527],
  [Reproject + joint],[19.72],[77.04],[38.36],[10.91],[2.61],[.520],[.531],
  [Learned + pooling],[29.83],[79.10],[39.80],[9.87],[2.46],[.523],[.527],
  [Learned + attention],[31.10],[79.41],[40.19],[9.63],[2.45],[.523],[.528],
  [Without preview features],[34.25],[79.71],[40.75],[9.49],[2.31],[.525],[.528],
)
#cap[*Table 2.* Equal-weight sequence means after three common sensor-color updates. Accuracy and misses are percentages. Thresholds and hit-only MAE are in cm. Edges are adjacent valid references separated by more than 10 cm. Lower LPIPS is better. The 104 geometry outputs were each read in two color conditions. Source #evidence("v3z/continuous_summary.csv").]

#h2("A controlled change to the pose solver")
#tab((1.68fr,.95fr,.95fr,.88fr,.85fr,.85fr,.85fr),
  ([Constraint timing],[Violations],[Pose RMSE],[Acc. 2],[Acc. 10],[Edge 10],[MAE]),
  [Neither],[378],[6.855],[15.49],[73.425],[36.06],[12.088],
  [Before commit only],[0],[5.553],[42.34],[80.559],[41.32],[8.966],
  [Before reprojection only],[375],[5.435],[41.70],[80.370],[41.18],[9.155],
  [Both],[0],[5.593],[42.72],[80.948],[42.01],[8.856],
)
#cap[*Table 3.* Same two-pass implementation for all rows, with pose changes expressed about the original camera and a common increment limit. These two details differ from Table 2. A violation is a positive normalized sensor cost above $2 times 10^(-6)$ at one of 395 non-initial commits. Position RMSE in cm uses the first common anchor. Source #evidence("v3z/paired_guard/guard_analytic_summary.csv").]

#panel("Interpretation",[
  With both constraints on, all four sequences improve over the same implementation without them. The gains are 4.60, 2.43, 15.91 and 7.16 points. A simpler solver that estimates the camera from raw correspondences alone reaches 81.01%. It has higher 10 cm accuracy and lower 2 cm accuracy than the doubly constrained method.
])

#h2("What happened to the fitted estimator?")
With its learned weights frozen, constraining both pose updates raises the attention variant to 80.79%. Masked-message training gives 80.89%, pooling 80.88% and removing preview channels 80.89%. Across the six learned variants, three seeds and four sequences, all 7,110 committed increments satisfy the local check. Constraining geometry addresses one instability without establishing the need for the learned communication operator.

#pagebreak()
#h1("06","Separating pose, optical support and cost")

#pair([
  #h2("Controlled camera inputs")
  We keep the write times and the original image pairs fixed. Across seven TUM streams, a sensor-only graph uses 17,280 accepted image pairs and about 3.42 million 3D correspondences. The four development sequences supply 81 evaluation views. The other three are sources for learning. Their 206 views are reported separately. Eighteen scheduled fr2/desk views lack an eligible reference pose.

  Revising poses improves the direct geometry baseline from 66.06% to 79.56% on the four development streams. Ordinary fusion with those same cameras reaches 79.47%. A method tested only against the old camera trajectory would inherit most of this gain even if its update decisions were ineffective.

  #h2("A compact analytic control")
  The control computes a local pose and two surface offsets, revises older contributions by source identity and estimates projected coverage from up to 48 nearby write cameras. It shrinks footprints under repeated support and attenuates Gaussians contradicted by observed free space. It uses the full write set and is an offline control.
],[
  #h2("Keeping geometry fixed during color fitting")
  Freeze the compositing weights $W_(r i)$ for each ray $r$ and Gaussian $i$. For a scalar color direction $v$, nonnegative weights and row sums at most one give
  $ sum_r (sum_i W_(r i) v_i)^2 <= sum_i (sum_r W_(r i)) v_i^2 . $
  A diagonal upper model therefore permits a constrained color update toward measured RGB. We add a small quadratic penalty with coefficient 0.025 around the starting color. We evaluate one and three such updates. This is a control for appearance, closely related to existing visibility-based color fitting #cite(8).

  The delivery file stores center coordinates, an axisymmetric orientation, two scales, opacity and RGB in 16 bytes per Gaussian plus 72 bytes per map. It omits training state, trajectories and the indices needed for reversible updates. The standalone renderer reproduces every RGB8 and floating-point depth value in 243 reference readouts. Disk size is distinct from active memory.
])

#h2("The same 399 incoming frames across four sequences")
#tab((1.6fr,.8fr,.79fr,.76fr,.76fr,.76fr,.75fr,.75fr,.75fr),
  ([Path],[Proc. s],[Int. s],[Acc. 10],[MAE],[PSNR],[SSIM],[LPIPS],[MB]),
  [Ordinary fusion],[27.16],[17.40],[79.47],[9.89],[13.61],[.457],[.422],[20.99],
  [Stride 3, three steps],[20.40],[8.53],[81.71],[9.14],[14.47],[.515],[.429],[2.57],
  [Stride 4, one step],[17.80],[6.38],[81.10],[9.40],[14.56],[.521],[.495],[1.45],
  [Stride 4, three steps],[21.66],[10.12],[81.10],[9.40],[14.59],[.528],[.475],[1.45],
  [Stride 4, attention],[22.44],[8.42],[81.55],[9.07],[14.49],[.492],[.445],[1.45],
  [Stride 5, three steps],[18.75],[7.28],[80.37],[9.59],[14.67],[.534],[.518],[.93],
  [GOFusion],[81.99],[72.89],[56.11],[16.46],[14.11],[.516],[.514],[3.45],
)
#cap[*Table 4.* Third timing batch, 84 fresh processes, three repetitions of every sequence and method. Times are summed per-sequence medians. “Proc.” spans process startup through exit. “Int.” uses each program’s internal clock. The attention row uses the compact ray solver with seed 11 and three color steps, separately from the persistent editor in Table 2. Source #evidence("v3z/clock_spacing_summary.csv").]

#pair([
  #h2("Checking the external baseline")
  We use an independent GOFusion executable with the common camera stream and its own Gaussian optimization. The experiment uses $160 times 120$ input and independent full-resolution readouts. For the first 55 external maps, all 8,835 exported integration timestamps agree with the supplied camera schedule. The maximum translation discrepancy is below 0.3 micrometers. This checks coordinate transfer. Sensor accuracy requires a separate test.
],[
  #h2("What the speed ratio means")
  The one-step stride-4 control improves all tabulated quality means over GOFusion. Its process ratio is 4.61, compared with 11.43 on the internal clocks. It still has worse appearance in room, a larger file in xyz and higher sampled GPU memory. All runs share a workstation GPU. The clocks exclude camera estimation. None establish an embedded tenfold speedup.
])

#panel("Resource caveat",[
  The tested system was an RTX PRO 6000 Blackwell workstation with a shared GPU. Other workloads occupied up to 49,440 MiB in this timing batch. The one-step analytic path reached a sampled 1,186 MiB versus 996 MiB for the external process. Two earlier batches gave process ratios of 5.90 and 3.34 for a different stride-3 learned configuration. These runs do not estimate energy.
])
#pagebreak()
#h1("07","A thin foreground can survive as a wide artifact")

#pair([
  #h2("The two-sided test")
  We choose a reference pixel if both opposite samples at an offset of three pixels along a horizontal, vertical or diagonal direction have valid depth and are over 10 cm farther away. We record its center and its two background flanks. An extra check repeats the test with offset seven. A flank is a false foreground if the prediction hits more than 10 cm too close. These are geometric proxies. They can also respond to occlusions and sensor noise.

  On the four TUM development sequences only 16,742 out of 18,773,723 valid samples satisfy the three-pixel condition. A large relative loss on those samples can almost disappear in overall accuracy. A same-view diagnostic decimates the reference to the write resolution and reads the nearest depth back. Its overall accuracy is 98.08%, but center accuracy is 65.28%. It cannot serve as an achievable mapping result.
],[
  #h2("Why the footprint matters")
  With foreground and background opacity $a_f$ and $a_b$, and a depth separation $Delta$, the bias of expected hit depth relative to the foreground is
  $ ((1-a_f) a_b Delta)/(a_f+(1-a_f) a_b) . $
  For $a_b=1$ and $Delta=0.5$ m, a 2 cm tolerance requires $a_f >= 0.96$. Raising foreground opacity by broadening a Gaussian can then spoil a neighboring background pixel. Compact filters and projection-aware sampling are natural controls #cite(9).

  We test this effect with raw-resolution sensor candidates. To match estimated and reference trajectories we use their intersection of 398 available writes. We add up to 256 candidates per write. Each variant receives the same count and byte size. This diagnostic uses additional native-resolution pixels.
])

#h2("The foreground–background tradeoff")
#tab((1.8fr,.9fr,.93fr,.9fr,.95fr,.8fr,.8fr),
  ([Estimated pose],[All 10],[Center 10],[Spill],[Edge 10],[SSIM],[LPIPS]),
  [Uniform additions],[81.11],[51.20],[68.63],[41.89],[.524],[.427],
  [Targeted, 0.9 px],[80.53],[55.14],[74.55],[41.02],[.520],[.446],
  [Targeted, 2.4 px],[79.48],[58.53],[80.51],[39.82],[.519],[.459],
  [Narrow old, add new],[80.66],[54.52],[73.70],[41.07],[.520],[.446],
)
#cap[*Table 5.* Equal-count controls on the stride-4 analytic field, about 1.83 MB per delivered map. Center 10 is accuracy at the three-pixel foreground candidates. Spill measures false foreground on their flanks, so lower is better. With supplied reference poses, switching from uniform to 0.9 px targeted additions raises center accuracy from 60.32% to 64.24% but spill from 79.41% to 85.84%. Source #evidence("v3z/detail_summary.csv").]

#h2("Whole-traversal holdout on an indoor robot route")
#tab((1.7fr,.93fr,.93fr,.8fr,.82fr,.85fr,.79fr),
  ([Fixed map / readout],[All 10],[Center 10],[Spill],[MAE],[SSIM],[LPIPS]),
  [Direct / original],[34.55],[13.29],[60.30],[48.77],[.760],[.515],
  [Direct / nine views],[37.95],[14.68],[59.61],[45.53],[.769],[.421],
  [Refold / original],[34.82],[13.35],[60.63],[48.76],[.761],[.517],
  [Refold / nine views],[38.05],[14.75],[60.04],[45.56],[.770],[.424],
  [Learned / original],[26.96],[10.62],[46.73],[57.55],[.731],[.462],
)
#cap[*Table 6.* Three folds of the same private route, two traversals used for mapping and one for localization and evaluation per fold. The 1,158 evaluation times include six failures. Each map is capped at 1.25 million Gaussians including color-only background. The learned row transfers the TUM model at seed 11. The aggregation denominator is 182,225,898 valid samples. Sources #evidence("v3y/local.csv") and #evidence("v3z/ridge_private.csv"), with appearance for the transfer row from #evidence("v3x/private_quality.csv").]

#h2("How much can a new pose explain on a fixed map?")
#pair([
  Selecting nine nearby source views for a depth estimate raises the refolded map’s accuracy by 3.23 percentage points. Replacing direct updates by full recomputation at this readout gives only 0.09 points. Both changes use the same three traversals. The readout requires retained source information that a compact file alone does not provide.
],[
  We also fit pose corrections on two earlier non-query frames and require support from both source traversals. A denser registration replaced 378 of 1,152 localized query poses. Refolded nine-view accuracy rose from 38.048% to 38.117%. One fold lost 118,048 correct depths. On the original readout the aggregate change was negative.
])
#cap[The six missing poses remain counted. The change in camera precision is a separate intervention from changing stored geometry. Source #evidence("v3aa/denser/view_quality.csv").]

#pagebreak()
#h1("08","Coverage and alignment fail in different ways")
#pair([
  #h2("An additional RGB-D benchmark")
  We evaluated four ETH3D SLAM sequences #cite(10) after fitting on TUM. We used every eighth associated frame for mapping and held out every frame four indices later. Camera intrinsics follow the supplied calibration and pixel-center convention. The evaluation uses the native image grid. We interpolated a reference pose only across gaps of at most 30 ms.
],[
  #h2("Two input clocks")
  One track uses the available reference poses. A second is estimated from non-query RGB-D alone. Missing input poses reduce coverage. Missing evaluation poses are reported separately. All methods on a given track receive the same localized frames. The two tracks can have different write counts, so their difference combines pose and coverage effects.
])
#v(4pt)
#tab((1.35fr,1.15fr,.85fr,.76fr,.78fr,.78fr,.80fr,.81fr,.82fr),
 ([Sequence],[Poses],[Writes],[Views],[10 cm],[2 cm],[Miss],[PSNR],[GO 10]),
 [Cables 3],[Given],[33/40],[30],[97.67],[82.26],[0.32],[18.89],[23.10],
 [Shake 1],[Given],[40/40],[40],[95.71],[86.56],[1.30],[21.10],[89.48],
 [Planar 2],[Given],[78/79],[79],[99.94],[99.93],[0.06],[17.37],[85.60],
 [Loop 1],[Given],[90/189],[89],[96.08],[66.25],[0.21],[23.78],[38.65],
 [Cables 3],[Estimated],[40/40],[30],[94.18],[75.40],[0.51],[13.79],[20.91],
 [Shake 1],[Estimated],[13/40],[40],[65.47],[34.55],[14.60],[12.36],[7.53],
 [Planar 2],[Estimated],[79/79],[79],[99.80],[91.32],[0.20],[13.90],[81.38],
 [Loop 1],[Estimated],[28/189],[89],[57.22],[17.20],[34.09],[16.03],[36.97],
)
#cap[*Table 7.* The compact stride-3 solver and the independently run GOFusion application on matched inputs. Percentages are pooled over valid depths in a sequence. GO 10 is the latter’s 10 cm accuracy. Its first two given-pose runs required a lower initialization threshold after failure. The other six used the primary configuration. The 238 valid and 109 missing evaluation poses per track are the same across methods. Source #evidence("eth/summary.csv").]

#h2("Hold the write set fixed, then increase coverage")
#tab((1.9fr,.69fr,.84fr,.78fr,.78fr,.78fr,.78fr,.79fr),
 ([Sequence and poses],[Writes],[RMSE],[10 cm],[2 cm],[Edge],[Miss],[LPIPS]),
 [Shake / original subset],[10],[31.53],[66.93],[36.78],[36.35],[14.66],[.501],
 [Shake / revised subset],[10],[3.01],[82.97],[64.54],[44.55],[11.29],[.321],
 [Shake / revised full],[23],[2.62],[88.74],[72.09],[43.70],[5.53],[.289],
 [Loop / original subset],[28],[4.97],[57.22],[17.20],[25.87],[34.09],[.364],
 [Loop / revised subset],[28],[2.51],[60.90],[41.44],[20.81],[34.92],[.351],
 [Loop / revised full],[53],[3.94],[67.41],[42.92],[22.93],[27.49],[.333],
)
#cap[*Table 8.* After observing the failures, we added metric visual correspondences, retrieval and pose-graph revision. The subset rows share identical input images. RMSE is camera position error in cm after a single anchor alignment at the first common pose. Full uses all successfully recovered writes. Source #evidence("eth/recovery/comparison.csv") and the corresponding pose tables.]
#pair([
  #h2("When additional poses hurt")
  On Shake, sparse recovery alone increases the input count from 13 to 23 but reduces accuracy from 65.47% to 63.80%. Revising the same 23 poses lifts it to 88.74%. The fixed ten-frame comparison attributes a large gain to alignment even with no new images.
],[
  #h2("The residual failure")
  On Loop, the revised reconstruction still misses more than one in four valid reference depths. Edge accuracy falls on the matched subset. A hundred planned views lack a reference pose. A small error on the observed ends says little about localization during the missing interval.
])

#v(10pt)
#h2("Where did the missing geometry occur?")
#let clocks = csv("../../results/eth/reverse/availability.csv").slice(1).filter(row=>row.first()=="large_loop_1")
#let strip(field,name,color) = {
  grid(columns:(96pt,1fr,48pt), align:(left+horizon, left+horizon, right+horizon), gutter:5pt,
    text(font:sans,size:8pt)[#name],
    grid(columns:(1fr,)*clocks.len(),gutter:0pt,..clocks.map(row=>rect(width:100%,height:8pt,fill:if row.at(field)=="1" {color} else {rgb("#e3e9ee")},stroke:none))),
    text(font:sans,size:8pt,fill:secondary)[#clocks.filter(row=>row.at(field)=="1").len() / #clocks.len()])
  v(2pt)
}
#strip(2,"Reference",secondary)
#strip(3,"Initial RGB-D",warm)
#strip(4,"Sparse recovery",accent)
#strip(5,"Later anchors",sea)
#cap[*Fig. 3.* Availability on the 189 scheduled Loop writes, ordered from frame 0 to 1504. The shaded gaps mark unavailable poses. Reverse tracking from later non-query anchors reduces missing depth from 27.49% to 0.84%, with 83.83% accuracy. Only 87 of the 161 recovered writes have reference poses. A second graph optimization lowers accuracy to 76.49%. This is an offline diagnostic. Source #evidence("eth/reverse/availability.csv") and #evidence("eth/reverse/comparison.csv").]

#pagebreak()
#h1("09","Does the network use the shared-camera response?")
#pair([
  #h2("A signed interaction")
  Let $s_i = d_i - U_i x^*$ denote the local descent incentive for edit $i$. An edit $a_j$ changes the shared camera right-hand side $b=f-U^top a$. With a fixed active set, $R = frac(partial x^*, partial b)$ gives
  $ frac(partial s_i, partial a_j) = U_i R U_j^top . $
  The scaling $P = "diag"(L)$ yields the dimensionless matrix $C = P^(-1/2) U R U^top P^(-1/2)$. It can have negative off-diagonal entries even though it is positive semidefinite. This is only the component transmitted through the camera. Direct local competition also contributes $-L_(i j)$ to the derivative of the full incentive.
],[
  #h2("Models matched in parameter count")
  We separate old-to-old, old-to-new, new-to-old and new-to-new interactions. In the final three blocks, four attention heads receive the clipped inverse hyperbolic sine of $64 C$, four its negative and four zero. Ordinary attention sees the same intermediate solution without the bias. The external-solve control masks the solution messages as well.

  Each of five models has 42.67 million parameters. For each of three seeds, we trained 216 steps with a fixed analytic trajectory and 216 more on the frozen first-stage policy’s trajectories. The fixed-history control uses analytic trajectories throughout. All 15 runs share training scenes and use no reference poses as training labels.
])
#h2("Continuous trajectories")
#tab((1.85fr,.8fr,.82fr,.76fr,.76fr,.8fr,.72fr,.78fr),
  ([Estimator],[10 cm],[2 cm],[Edge],[Miss],[MAE],[SSIM],[LPIPS]),
  [Signed response],[80.633],[41.599],[41.663],[2.353],[8.985],[.526],[.516],
  [Plain attention],[80.655],[41.579],[41.627],[2.337],[8.979],[.525],[.515],
  [Pooled communication],[80.640],[41.401],[41.645],[2.353],[8.964],[.525],[.517],
  [External solve],[80.658],[41.693],[41.666],[2.364],[8.975],[.526],[.516],
  [Fixed history],[80.690],[41.627],[41.672],[2.332],[8.963],[.526],[.516],
  [Zero bias, same weights],[80.643],[41.689],[41.603],[2.376],[8.992],[.525],[.516],
  [Direct analytic solve],[80.670],[41.818],[41.713],[2.278],[9.010],[.526],[.514],
  [Sensor camera only],[81.010],[41.163],[42.396],[2.360],[8.864],[.524],[.513],
)
#cap[*Table 9.* Four TUM development sequences, 140 stored fields including additional controls. Each learned row uses all three seeds. The analytic controls are evaluated once per sequence. All 13,825 non-initial commits pass the local constraint check. The signed model trails the sensor-camera control in all 12 pairings. Source #evidence("v3aa/summary.csv") and #evidence("v3aa/paired.csv").]

#pair([
  #h2("A single decision on an identical prefix")
  For the last update before each of 81 evaluation frames, we let twelve policies see the same signed-policy history and physical proposals. We performed 2,916 readouts across three seeds. Setting the bias to zero never changed the selected tile set. At 10 cm, three depth samples crossed into the correct set and three left it. Removing all intermediate feedback changed the selected set in 102 of 243 decisions.
],[
  #h2("An upper bound for choosing a whole update")
  For each query, take the highest correct count after inspecting the outcomes of all candidate actions. Divide summed counts by the same number of valid samples in a sequence. Any selector restricted to those actions on those histories must score at most that high. The bound allows a different choice for every query. It does not cover spatial mixtures, earlier changes or new families of actions.
])
#panel("The limited value of a better selector",[
  Even a selector given the answer gains only 0.027 percentage points at 10 cm across the five trained policies. Allowing all twelve actions raises the gain to 0.191 points but reduces 2 cm accuracy by 0.067 points. A useful intervention must affect past errors that survive the current edit. See #evidence("v3aa/choices_summary.csv").
])

#v(6pt)
#h2("Paired changes in final 10 cm accuracy")
#let delta-rows = csv("../../results/v3aa/paired.csv").slice(1)
#let contrast-arm(key,label) = {
  let rec = delta-rows.find(r=>r.at(1)==key)
  let delta = float(rec.at(2))
  let k = calc.abs(delta)*625pt
  grid(columns:(108pt,250pt,68pt,50pt,42pt),gutter:0pt,align:(left+horizon,right+horizon,left+horizon,right+horizon,right+horizon),
    text(font:sans,size:7.7pt)[#label],
    block(width:100%,height:7pt,fill:rgb("#f8ece5"))[ #if delta < 0 {align(right,rect(width:k,height:7pt,fill:warm,stroke:none))} ],
    block(width:100%,height:7pt,fill:rgb("#e5f0ed"))[ #if delta > 0 {rect(width:k,height:7pt,fill:sea,stroke:none)} ],
    text(size:8pt)[#if delta > 0 { "+" }#calc.round(delta,digits:3)],
    text(size:8pt)[#rec.at(6) / 12])
  v(3pt)
}
#contrast-arm("sensor","Sensor camera")
#contrast-arm("fixed","Fixed history")
#contrast-arm("sequential","Sequential")
#contrast-arm("direct","Direct")
#contrast-arm("plain","Plain attention")
#contrast-arm("first","First checkpoint")
#cap[*Fig. 4.* Signed minus comparator in percentage points. Left bars indicate lower accuracy. The right-hand count is the number of wins across shared sequence and seed pairs. Analytic controls are reused across the three seeds. See #evidence("v3aa/paired.csv").]

#pagebreak()
#h1("10","A fast mapping stage and a stronger comparator")
#pair([
  #h2("Exactly what was timed")
  A native C++ and CUDA implementation takes registered 160 × 120 PNG pairs, the common estimated camera table and calibration. It updates geometry, fits color and writes the same compact SG16 representation as the analytic path in Table 4. The process closes after verifying the file. It uses no learned parameters. A separate renderer reopens each map, outside the timing interval.
],[
  #h2("What must stay the same")
  The primary configuration uses stride four and one color update. In sixteen preliminary comparisons, maximum per-sequence accuracy deviation from Python was below 0.001 percentage points. Across both timing batches all 120 applicable parity checks passed. The external integrator exported poses at all 2,394 requested write times. Rendering uses 81 common held-out views.
])
#h2("Two repetitions of the full timing protocol")
#tab((1.9fr,.9fr,.92fr,.93fr,.94fr,.92fr,.75fr),
  ([Path],[Batch 1 s],[Batch 2 s],[CPU s],[GPU MiB],[MB],[10 cm]),
  [Native four, one step],[2.965],[1.566],[1.671],[832],[1.446],[81.10],
  [Same solver in Python],[19.163],[15.954],[15.465],[1186],[1.446],[81.10],
  [Native four, three steps],[3.528],[1.934],[1.998],[832],[1.446],[81.10],
  [Native three, three steps],[4.672],[1.872],[1.945],[838],[2.570],[81.71],
  [Ordinary fusion],[27.380],[26.552],[26.184],[0],[20.987],[79.47],
  [GOFusion],[160.796],[61.243],[112.959],[996],[3.450],[56.00],
)
#cap[*Table 10.* Four sequences, three interleaved repeats per setting and sequence. There were seven settings per batch, including an additional stride-five run. Process times sum the four separate sequence medians. CPU time, peak sampled per-process GPU allocation, mean file size and quality are from batch 2. Other GPU work was observed in 84 of 84 and 44 of 84 processes. Sources #evidence("v3ab/clock_timed_summary.csv"), #evidence("v3ab/clock_repeated_summary.csv") and #evidence("v3ab/repeated_cpu.csv").]

#h2("A change of configuration reverses the appearance ranking")
#tab((1.85fr,.74fr,.75fr,.73fr,.70fr,.68fr,.74fr,.66fr,.72fr),
 ([Method],[Width],[10 cm],[Edge],[MAE],[Miss],[PSNR],[SSIM],[LPIPS]),
 [Native four, one step],[160],[81.10],[42.12],[9.40],[0.68],[14.56],[.521],[.495],
 [GOFusion, timed],[160],[56.00],[30.06],[16.44],[2.04],[14.12],[.516],[.513],
 [Retain every frame],[160],[64.52],[34.27],[13.65],[1.30],[14.56],[.549],[.465],
 [Lower keyframe gate],[160],[62.67],[33.08],[14.05],[1.33],[14.51],[.545],[.475],
 [Denser proposals],[160],[63.29],[34.03],[13.97],[1.54],[14.45],[.537],[.464],
 [Half resolution],[320],[49.18],[28.01],[28.14],[7.13],[13.10],[.480],[.436],
 [Full resolution],[640],[52.34],[30.43],[20.68],[10.20],[12.81],[.483],[.414],
)
#cap[*Table 11.* Additional GOFusion configurations each have one independent run per sequence. Camera times and evaluation grids stay fixed. The last two rows use four and sixteen times as many input pixels. Mean PSNR for the primary native and retained-frame methods is 14.564 and 14.555 dB. The latter wins on SSIM and LPIPS. See #evidence("v3ad/control/summary.csv").]
#pair([
  #h2("A sensitivity calculation")
  The batch-2 process ratio is 39.11 with poses provided. Adding a shared serial cost $F$ yields $(61.243+F)/(1.566+F)$. To retain a factor of ten, $F$ must stay below about 5.07 seconds for all four sequences. The earlier graph revision alone accumulated 73.16 seconds of work. Parallelism can change elapsed time.
],[
  #h2("Scope of the speed claim")
  In the first round of batch 2, neither of the two primary processes saw other GPU jobs on any sequence. Their total ratio was 37.61. The machine was shared, and no power measurements were made. The ratio excludes obtaining poses. It cannot be transferred to the stronger retained-frame system, the learned mapper or a robot.
])

#v(7pt)
#h2("Auditing the comparator at its own sensor views")
#pair([
  For the 38 extra runs we checked 3,330 camera returns. Across these runs and five original controls, we transformed each saved submap into its exported world frame and checked 1,385,734 center positions. The largest discrepancy was 1.09 micrometers. The check rules out a particular coordinate-assembly error. It cannot validate coverage.
],[
  On desk2, the 320- and 640-wide variants use a submap origin coinciding with input 54 of 59, indexed from zero. Reprojection at the fitted cameras also fails, with 2.82% and 17.75% accuracy. We cannot infer skipped integration from this origin. Initialization and depth support remain potential confounders.
])
#cap[The 3,752 write views serve as diagnostics. All principal map scores use held-out views. Sources #evidence("v3ad/control/world.csv") and #evidence("v3ad/control/sensors.csv").]

#pagebreak()
#h1("11","Keeping the source camera attached to its surface")
#pair([
  #h2("Why a source matters")
  Moving an observing camera past a fixed Gaussian changes its image. Moving both through the same rigid transformation preserves their relative pose. We use that identity to tie a center and its orientation to their source camera. The optical evidence is evaluated in all fitting views. A primitive cannot constrain its own camera by observing itself.

  Consider a ray in view $t$. Its ordered contributions have absorption $a_i$, incoming transmittance $T_i$ and feature $h_i$ containing color and the difference between projected and measured depth. With total composite $Y$ and prefix $P_i$, the derivative with respect to log absorption is
  $ b_i = frac(a_i,1-a_i)(P_i+T_i h_i-Y). $
  The background contributes through $Y$. The analogous derivative of final transmittance is $-T_("end") a_i/(1-a_i)$. We differentiate projected center, covariance and depth, holding the visible ordering fixed.
],[
  #h2("Coupling optical edits to relative motion")
  Let $A_i$ collect the resulting motion derivatives for a source $s_i$. With left increments in world coordinates, a linearized contribution takes the form
  $ v_i = A_i (x_(s_i)-x_t) + B_i u_(m(i)). $
  Each source tile shares two actions. An old primitive can lose opacity. A proposed surface starts at one quarter of its admissible opacity, so it can be turned off or strengthened. Their response columns are $-b_i$ and $4 b_i$.

  For fixed positive weights $lambda_i$ proportional to $T_i a_i$ with unit sum, convexity gives
  $ norm(r+sum_i v_i)_W^2 <= sum_i lambda_i norm(r+v_i/lambda_i)_W^2. $
  The bound is tight to first order at zero action. Its normal equations have a camera graph, a diagonal action block and signed cross terms. We anchor the first camera and alternate a damped linear camera solve with a box-constrained update. This bound applies to the linearized rays.
])

#h2("Joint optimization against its own sequential baseline")
#tab((1.63fr,.8fr,.8fr,.76fr,.78fr,.88fr,.75fr,.9fr),
 ([Policy],[10 cm],[2 cm],[Miss],[Edge],[Center],[Spill],[Net]),
 [No additions],[81.097],[39.858],[.681],[42.118],[50.99],[67.87],[0],
 [All at maximum],[79.778],[40.670],[.603],[40.728],[58.55],[79.21],[−249009],
 [Optical edits only],[81.572],[39.592],[.703],[42.525],[52.27],[68.32],[103428],
 [One sequential solve],[81.608],[39.676],[.704],[42.531],[52.30],[68.40],[114268],
 [Joint, five steps],[81.585],[39.645],[.704],[42.540],[52.25],[68.36],[107233],
 [Joint, 24 steps],[81.585],[39.645],[.704],[42.540],[52.25],[68.36],[107225],
)
#cap[*Table 12.* Forty maps use the same proposal rule. Across the four sequences, 361,602 old splats compete with 33,403 reserved positions. Zero-opacity slots remain in the file. Net is the total number of newly correct depths minus newly wrong ones at 10 cm, relative to no additions. All rates are equal-weight sequence means. Sources #evidence("v3ae/summary.csv") and #evidence("v3ae/scores.csv").]

#pair([
  #h2("Evidence for editing")
  Releasing old opacity and changing the admission of new surfaces improves global accuracy over a fixed map. A separate intervention removed exactly 452 old primitives from the optical calculation without changing file size or color. Allowing pose uncertainty in the removal rule recovered 9,200 more net correct pixels than a matched-count ranking. The opacity sums differed slightly.
],[
  #h2("Evidence against a stronger claim")
  Joint feedback trails a sequential update on three of four sequences. More iterations barely change the outcome. Foreground accuracy improves but false foreground on the flanks also increases. The analytic update was evaluated without any new network training. It cannot establish a learned contribution.
])
#panel("Implementation check",[
  We checked the CUDA derivatives by independent double-precision differences and verified the rigid-motion null direction. After correcting a low-resolution filter mismatch, per-sequence mean channel error stayed below 0.000002. Individual color errors reached 0.135 on the unit scale. Sources #evidence("v3ae/initial_wrong_grid.csv") and #evidence("v3ae/agreement.csv").
])

#h2("Did the method actually reject proposed surfaces?")
The serialized five-step map retains a nonzero opacity byte for 33,045 of 33,403 proposed additions (98.93%). Their mean peak opacity, including zeros, is 0.165. The sequential solution retains 33,053. A nonzero byte need not yield a visible splat, but these counts give little support for selective rejection. Removing room changes the 10 cm accuracy difference between the joint and sequential solves from −0.0226 to +0.0012 percentage points. The difference is small and sensitive to the sequence mix.

#pagebreak()
#h1("12","What changes when cameras must be estimated?")
#pair([
  #h2("A separate raw-sensor pipeline")
  We start from the registered RGB and depth files and exclude all evaluation frames. The CPU front end extracts depth-supported features, tests rigid correspondences, connects frames to the first camera and optimizes a robust graph. The mapper then uses the corresponding subset of 160 × 120 observations. This pipeline is offline. It can use later non-query images to place an earlier one.
],[
  #h2("The sampling clock is part of the method")
  Each variant writes every eighth paired frame. Decreasing the registration interval adds images for pose estimation alone. All five variants recover 418 of 418 scheduled writes, including nineteen desk2 frames absent from the 399-frame protocol. For that reason the absolute quality differences with Table 10 combine pose estimation and coverage.
])
#h2("Measured time from the original image files to a readable map")
#tab((1.58fr,.70fr,.7fr,.69fr,.7fr,.75fr,.7fr,.72fr,.78fr),
 ([Features / interval],[Pose s],[Total s],[ATE],[10 cm],[Miss],[SSIM],[GO 10],[GO SSIM]),
 [ORB 512 / 8],[1.89],[6.14],[9.37],[75.38],[1.409],[.496],[52.56],[.505],
 [ORB 512 / 4],[3.35],[8.62],[3.77],[78.40],[.339],[.500],[54.29],[.508],
 [ORB 512 / 2],[6.24],[12.00],[3.55],[77.00],[.427],[.501],[54.68],[.509],
 [ORB 960 / 8],[2.43],[6.69],[5.21],[76.96],[.470],[.501],[53.90],[.510],
 [RootSIFT 640 / 8],[18.19],[22.46],[4.44],[78.06],[.370],[.513],[56.30],[.518],
)
#cap[*Table 13.* Each timing is one exploratory pass, summing four sequence runs on the shared workstation. ATE in cm uses rigid alignment without scale. GOFusion receives each estimated trajectory and the same 418 RGB-D observations. Its quality columns correspond to those new cameras. Its execution times are outside this measurement. Source #evidence("v3ad/panel.csv").]

#pair([
  #h2("A smaller trajectory error can yield a worse map")
  Changing the ORB 512 interval from four to two reduces mean aligned ATE. At the first-camera anchor the position error rises from 6.67 to 6.80 cm. Accuracy drops by 1.40 percentage points. On room the two-frame variant even falls below GOFusion, 51.88% against 54.01%.
],[
  #h2("A further control for pose quality")
  Adding depth and brightness constraints to ORB 960 takes about one extra second and improves accuracy to 79.15%. Restricting those matches to local frames reduces it to 70.63%. The same mixed update applied to the earlier 399-pose stream also reduces accuracy, from 81.10% to 80.12%. See #evidence("v3ad/polish/summary.csv").
])

#h2("Five additional ETH3D recordings")
#tab((1.43fr,.79fr,.86fr,.82fr,.93fr,.82fr,.79fr,.84fr),
 ([Scene],[Views],[Given n],[Given 10],[Tracked n],[Track 10],[Signed],[GO 10]),
 [Plant 3],[22],[23/24],[86.52],[6/24],[44.69],[37.07],[failed],
 [Mannequin 7],[70],[72/80],[96.08],[20/80],[69.39],[56.15],[23.92],
 [Kidnap 1],[80],[79/111],[90.73],[26/111],[72.67],[69.19],[18.34],
 [Einstein 1],[34],[33/61],[95.03],[61/61],[91.76],[93.70],[20.96],
 [Changing desk],[436],[430/492],[86.80],[492/492],[39.92],[16.18],[25.54],
)
#cap[*Table 14.* The first native column uses supplied reference poses. The second uses only RGB-D tracking. Counts are admitted over scheduled writes. The final two columns are the signed model at seed 11 and the external program under the same estimated poses. Percentages are 10 cm accuracy. Failure indicates that no complete external integration was available. Source #evidence("eth/additional/scores.csv").]
#pair([
  #h2("Missing poses are evidence")
  The estimates write only 6 of 24 frames on Plant and 26 of 111 on Kidnap. On Plant, each external retry accepted only five of the six submitted times. With supplied poses, the external method returned all 23 timestamps but produced only 401 Gaussians and one keyframe. That failure limits what the comparison can establish.
],[
  #h2("A moving desk scene")
  On the changing scene, the sensor track writes all 492 scheduled frames but has 29.38 cm anchored position RMSE where a reference is available. Only 436 of 491 evaluation views have reference poses. Reading a single final map at older views conflates physical changes with registration and reconstruction error.
])

#panel("The last transfer exposes a large failure",[
  Under the supplied cameras, the signed model reaches 89.43% on the changing scene, 0.065 percentage points above plain attention. It has lower edge accuracy. With estimated poses, its 16.18% falls below both the native control and GOFusion. The two pose tracks also use different inputs. This observation does not identify a unique cause or measure how long a displaced object remains in the map.
])
#cap[The second ETH3D panel includes 642 available and 122 missing evaluation poses per trajectory type. Nine of ten external integrations completed. There were 99 scored maps and 12,818 evaluated map–view pairs. See #evidence("eth/additional/summary.csv").]

#pagebreak()
#h1("13","Limits, attribution and reproducibility")
#pair([
  #h2("Interpretation")
  A camera correction can make a weak mapper look stronger. A second feedback step can make a strong local update worse. Repeated observations constrain some of those corrections, yet our strongest analytic controls still explain or exceed much of the apparent learned benefit. The most defensible contribution of this study is a set of controlled tests that separate these effects.

  Geometry is evaluated against registered sensor depth. Missing predictions are charged to accuracy and reported separately from error on hits. PSNR pools squared RGB8 error within each sequence. SSIM and LPIPS #cite(11) average over its views. Reported sequence means use equal weights except for explicitly pooled private traversals. An edge or a narrow depth discontinuity is a proxy for structure. It is not a surveyed object surface.

  #h2("What remains unproven")
  Four repeatedly inspected TUM sequences, three seeds and three overlapping route folds do not provide independent evidence from many environments. A new trajectory label does not guarantee an unseen physical space. Configuration selection followed observations on the development data. Reported signs and paired counts characterize those trials. Deployment would require hardware, power, latency and map maintenance measurements on the target board.
],[
  #h2("Relation to concurrent work")
  Certified reuse under revised poses #cite(12) motivates testing the effect of changes to old evidence. Cluster-robust fusion #cite(13) addresses correlated information in degenerate scenes. Hybrid visual-inertial systems #cite(14) combine external geometric information with Gaussian mapping. PersistGS #cite(15) already distinguishes transient from persistent change and protects occluded geometry. These results limit the scope of novelty claims based on reuse, filtering or merely combining a network with an optimizer.

  The narrower question is whether learning inside the camera and surface elimination improves a lasting map at a matched resource budget. Our controlled results do not yet establish that claim. An analytic map and its timing are reported separately from network results.

  #h2("Evidence and access")
  The #link("https://github.com/kaiwen123-yang/SplatGain")[repository] contains methods, configurations, daily records, failed controls and per-sequence summaries. Public per-view counts are indexed in #link("https://github.com/kaiwen123-yang/SplatGain/releases")[release assets]. The private robot route is reported as aggregates. No raw private frames, trajectories or trained checkpoints are included. Figure 1 uses cropped frames and reconstructions from #link("https://cvg.cit.tum.de/data/datasets/rgbd-dataset")[TUM RGB-D] under #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0].
])

#v(6pt)
#h2("References")
#let entry(id,url,body) = block(width:100%,above:0pt,below:4pt,[
  #set par(justify:false,leading:.31em)
  #set text(size:8.8pt)
  #grid(columns:(18pt,1fr),gutter:1pt,cite(id),link(url,body))
])
#let ax(id,tag,body) = entry(id,"https://arxiv.org/abs/"+tag,[#body #text(fill:secondary)[arXiv #tag.]])
#pair([
  #entry(1,"https://cvg.cit.tum.de/data/datasets/rgbd-dataset")[J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers. A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS, 2012.]
  #ax(2,"2308.04079")[B. Kerbl, G. Kopanas, T. Leimkühler and G. Drettakis. 3D Gaussian Splatting for Real-Time Radiance Field Rendering.]
  #ax(3,"2312.02126")[N. Keetha et al. SplaTAM: Splat, Track & Map 3D Gaussians for Dense RGB-D SLAM.]
  #ax(4,"2108.10869")[Z. Teed and J. Deng. DROID-SLAM: Deep Visual SLAM for Monocular, Stereo, and RGB-D Cameras.]
  #ax(5,"2606.03287")[G. Zhang, W. Chen, D. Cremers and X. Wang. BA-T: An Iterative Transformer for Two-View Bundle Adjustment.]
  #ax(6,"2605.15760")[N. Pearl et al. Learn2Splat: Extending the Horizon of Learned 3DGS Optimization.]
  #ax(7,"2610.25261")[B. Bu et al. GOFusion: Real-Time Gaussian-Occupancy Submap Fusion for Fisher-Informed Autonomous Robot Navigation.]
  #ax(8,"2604.17155")[D. Lieber, A. Mock and N. Wandel. Instant Colorization of Gaussian Splats.]
],[
  #ax(9,"2612.12680")[D. Ye et al. GS-Filter: Neural Filtering for Anti-Aliased 3D Gaussian Splatting.]
  #entry(10,"https://eth3d.ethz.ch/slam_documentation")[T. Schöps, T. Sattler and M. Pollefeys. BAD SLAM: Bundle Adjusted Direct RGB-D SLAM. CVPR, 2019. ETH3D SLAM benchmark.]
  #ax(11,"1801.03924")[R. Zhang et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.]
  #ax(12,"2612.36775")[M. Gallai, A.-U.-R. Nasir and A. Elhadad. Certified Evidence Reuse for 3D Scene Memory Under SLAM Pose Revisions.]
  #ax(13,"2612.06255")[G. Borghi, J. C. V. Soares and C. Semini. Cluster-Robust Information Fusion for RGB-D Gaussian Splatting SLAM in Degenerate Scenes.]
  #ax(14,"2612.41122")[J. Pang and L. Zhou. HyViGS-SLAM: Hybrid Gaussian Splatting SLAM with Classical Visual-Inertial Estimation and Geometric Foundation Model.]
  #ax(15,"2612.01364")[F. Guo, Y. Lin, X. Zeng and X. Ma. PersistGS: Persistence-Aware Gaussian Mapping in Changing Environments.]
])
#cap[Preprints are identified by their archive records. This working paper is a technical report for research review. It has not been submitted or accepted.]
