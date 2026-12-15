# Literature Review for VISOR

**Manuscript context:** *VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control* (SpaceOps 2027, Track 10).  
**Corpus:** All 28 PDFs in `References/`. BibTeX keys match `References/references.bib`.

---

## 1. Overview & Thematic Synthesis

The VISOR literature corpus clusters into four themes that map cleanly onto the paper’s Related Work structure:

| Theme | Core idea for VISOR | Representative keys |
| --- | --- | --- |
| **Predictive teleoperation & XR interfaces** | Delay compensation via predicted robot state, ghost avatars, corridors, path/envelope overlays | `mchenry2021predictive`, `ferreira2026avatar`, `cardinaels2026every`, `graf2020predictive`, `nieto2010mobile`, `musicant2026safety`, `rakita2018autonomous` |
| **Time-series forecasting & digital twins** | Multivariate forecasting, closed-loop DT decision-making, collision anticipation | `kumar2026hybrid`, `elkalach2026digital`, `chen2025realtime`, `agishev2025fusionforce` |
| **Physics-informed neural networks** | Physically bounded dynamics, wheel–terrain / suspension priors, nonholonomic control | `liu2024physics`, `haddout2025advanced`, `xu2025vibration`, `bayat2025terrain` |
| **Multi-robot lunar / planetary operations & collaborative decision-making** | Supervisory ConOps, heterogeneous fleets, IVA/Earth roles, multimodal alerts & trust | `podnar2006fleet`, `podnar2007heterogeneous`, `podnar2010telesupervised`, `wedler2021preliminary`, `kaufmann2024symbiotic`, `mostafavi2026rolequorum`, `landis2003robots`, `gage2010robots`, `fang2026review`, `plotzke2026sonification`, `souza2018evaluation`, `wu2026enhancing`, `biyik2022learning` |

Across themes, prior work strongly supports **prediction under delay**, **physics-constrained learning**, and **supervisory multi-robot ConOps**, but rarely combines (i) At-GRU-class multivariate forecasting, (ii) PINN physical bounding of trajectories/torques/thermal state, and (iii) uncertainty-driven **exocentric 3D spatial affordances** for Earth + IVA multi-robot construction tasks in one supervisory stack—the gap VISOR targets.

---

## 2. Per-Paper Breakdown

### 2.1 Predictive Teleoperation & XR Interfaces

#### McHenry et al. (2021) — `\cite{mchenry2021predictive}`
- **Citation:** Neil McHenry, Jason Spencer, Patrick Zhong, Jeremy Cox, Michael Amiscaray, K. C. Wong, Gregory Chamitoff. *Predictive XR Telepresence for Robotic Operations in Space.* 2021 IEEE Aerospace Conference. DOI: [10.1109/aero50100.2021.9438161](https://doi.org/10.1109/aero50100.2021.9438161).
- **Summary & Core Contributions:** Presents a SpaceCRAFT-based XR teleoperation interface that renders three robot states—Virtual Command State (VCS), Predicted Current State (PCS), and Time Delayed State (TDS)—while fusing LiDAR/RGB into a live point-cloud scene model. A delayed teleoperation experiment with a 3D-printed manipulator under Earth–Moon-like latency showed that the predictive XR approach supported successful task completion despite large round-trip delay.
- **Relevance to VISOR:** This is the closest conceptual ancestor for VISOR’s predictive overlays and multi-state robot representation. If applied to the VISOR pipeline, the VCS/PCS/TDS separation would usefully inform how Space Teams PRO (STP) and ROS 2 distinguish commanded, forecast, and delayed-telemetry avatars for dual-rover construction tasks.

#### Ferreira, Silva & Ventura (2026) — `\cite{ferreira2026avatar}`
- **Citation:** Diogo Ferreira, José Luís Silva, Rodrigo Ventura. *Avatar-Aided Interface with Transparent Autonomy for Effective Multi-Second-Latency Teleoperation of Free-Flyers.* IEEE Access, 14, 2026. DOI: [10.1109/ACCESS.2026.3753556](https://doi.org/10.1109/ACCESS.2026.3753556).
- **Summary & Core Contributions:** SpaceBotLink lets operators steer a local zero-latency avatar over delayed video for SE(3) free-flyers, with Goal and Follow semi-autonomous modes, planned-path ribbons, avatar colouring for pose validity, and Monte Carlo path-quality heatmaps. In an *N*=30 study with 3 s RTT, assisted modes eliminated a 20% timeout rate, roughly halved completion time, cut collisions up to ~30×, and reduced NASA-TLX by 53%.
- **Relevance to VISOR:** Transparency mechanisms (validity colouring, uncertainty heatmaps on path ribbons) would be useful for VISOR’s green-gradient trajectory ribbons and link-stress overlays—especially for communicating when forecasts remain actionable under multi-second Earth–Moon delay.

#### Cardinaels et al. (2026) — `\cite{cardinaels2026every}`
- **Citation:** Dries Cardinaels et al. *Every Move You Make: Visualizing Near-Future Motion Under Delay for Telerobotics.* CHI ’26. DOI: [10.1145/3772318.3791452](https://doi.org/10.1145/3772318.3791452).
- **Summary & Core Contributions:** Frames delay as three operator uncertainties (communication timing, trajectory mapping, environmental disturbance) and externalizes them as Network, Path, and Envelope visualizations. In an *N*=24 study under fixed 2.56 s RTT, Path significantly shortened task time and reduced cognitive load and “move-and-wait” behaviour; Envelope reduced load without clear performance gains; Network showed no measurable effect.
- **Relevance to VISOR:** Empirically prioritizes trajectory-path overlays over pure timing cues—supporting VISOR’s emphasis on ghosted future avatars and uncertainty keep-out zones rather than only delay clocks. The Envelope construct aligns with dynamically scaling keep-out volumes around forecast uncertainty.

#### Graf et al. (2020) — `\cite{graf2020predictive}`
- **Citation:** G. Graf et al. *The Predictive Corridor: A Virtual Augmented Driving Assistance System for Teleoperated Autonomous Vehicles.* ICAT-EGVE 2020. DOI: [10.2312/egve.20201260](https://doi.org/10.2312/egve.20201260).
- **Summary & Core Contributions:** Introduces a Predictive Corridor (PC) overlay showing predicted vehicle pose, full-braking path, and vehicle-width corridor for teleoperated AVs. A user study (*N*=32) found lower cognitive demand, better operational performance, and visual compensation for teleoperation latency.
- **Relevance to VISOR:** Corridor-style spatial affordances would be useful for VISOR berm-formation and dual-rover hauling paths, where a width-aware predicted corridor could encode both kinematics and uncertainty bounds in STP.

#### Nieto et al. (2010) — `\cite{nieto2010mobile}`
- **Citation:** Jorge Nieto, Emanuel Slawinski, Vicente Mut, Bernardo Wagner. *Mobile Robot Teleoperation Augmented with Prediction and Path-Planning.* IFAC Proceedings Volumes, 43(23):53–58, 2010. DOI: [10.3182/20100831-4-FR-2021.00011](https://doi.org/10.3182/20100831-4-FR-2021.00011).
- **Summary & Core Contributions:** Places a predictor and path planner on the remote side to convert delayed operator commands into collision-free references for a stable remote controller, with variable command sampling that emulates move-and-wait. Stability analysis and experiments demonstrate delayed teleoperation of mobile robots with unknown goals/environments.
- **Relevance to VISOR:** Suggests a complementary architecture where prediction lives near the robots (surface/edge) while VISOR’s At-GRU+PINN forecasts feed Earth/IVA spatial overlays—useful when designing multi-tier ConOps with local shared autonomy.

#### Musicant, Kuperman & Barachman (2026) — `\cite{musicant2026safety}`
- **Citation:** Oren Musicant, Alexander Kuperman, Rotem Barachman. *Safety, Efficiency, and Mental Workload of Predictive Display in Simulated Teledriving.* Sensors, 26(1):221, 2026. DOI: [10.3390/s26010221](https://doi.org/10.3390/s26010221).
- **Summary & Core Contributions:** Evaluates predictive displays under 50 ms vs. 150 ms teledriving delay (*N*=29). Neither the 150 ms delay nor the PD significantly degraded/improved performance or workload relative to baseline—operators tolerated typical 4G/5G latencies, leaving little headroom for PD benefit.
- **Relevance to VISOR:** Provides a cautionary bound: predictive displays matter most when delay is *operationally large* (multi-second lunar/Martian), not terrestrial cellular scales. This strengthens VISOR’s framing around ~2.6 s Earth–Moon RTT rather than sub-200 ms networks.

#### Rakita, Mutlu & Gleicher (2018) — `\cite{rakita2018autonomous}`
- **Citation:** Daniel Rakita, Bilge Mutlu, Michael Gleicher. *An Autonomous Dynamic Camera Method for Effective Remote Teleoperation.* HRI ’18. DOI: [10.1145/3171221.3171279](https://doi.org/10.1145/3171221.3171279).
- **Summary & Core Contributions:** A second camera-in-hand arm autonomously servos to maintain occlusion-aware, context-rich viewpoints of a teleoperated manipulator, using motion prediction of the user’s next actions. Two user studies showed improved teleoperation performance over alternative viewpoint strategies.
- **Relevance to VISOR:** Viewpoint management is orthogonal but complementary: if applied alongside VISOR overlays, autonomous exocentric camera framing could reduce reliance on delayed onboard video while spatial affordances carry predictive intent.

---

### 2.2 Time-Series Forecasting & Digital Twins

#### Kumar et al. (2026) — `\cite{kumar2026hybrid}`
- **Citation:** Deepak Kumar, Santosh Reddy Addula, Mary Lind, Steven Brown, Segun Odion. *AI-Driven Hybrid Deep Learning and Swarm Intelligence for Predictive Maintenance of Smart Manufacturing Robots in Industry 4.0.* Electronics, 15(3):715, 2026. DOI: [10.3390/electronics15030715](https://doi.org/10.3390/electronics15030715).
- **Summary & Core Contributions:** Proposes a Hybrid Attention-Gated Recurrent Unit (At-GRU) with Sand Cat Optimization for fault identification and predictive maintenance from multivariate IoT robot sensor streams. Reports strong predictive performance with relatively low compute cost from the GRU+attention design, plus SCO-based motion optimization reducing energy, delay, and trajectory deviation.
- **Relevance to VISOR:** Direct methodological relevance: VISOR’s At-GRU forecasting engine for trajectories, currents, torques, and thermal accumulation is aligned with this hybrid attention-GRU temporal feature extractor. The industrial multivariate-sensor framing would be useful when adapting At-GRU inputs to planetary rover/arm telemetry under bandwidth limits.

#### El Kalach et al. (2026) — `\cite{elkalach2026digital}`
- **Citation:** Fadi El Kalach, Mojtaba A. Farahani, Philip Samaha, Thorsten Wuest, Ramy Harik. *Digital Twin Enabled Robot Collision Detection Using Time Series Forecasting.* Journal of Intelligent Manufacturing, 2026. DOI: [10.1007/s10845-026-02803-9](https://doi.org/10.1007/s10845-026-02803-9).
- **Summary & Core Contributions:** Unifies time-series forecasting with digital twins for early detection of potential collisions among manufacturing assets, demonstrated on a robotic assembly line as a generalizable TSF–DT closed-loop proof-of-concept.
- **Relevance to VISOR:** Forecast-driven collision anticipation inside a digital twin would be useful for VISOR keep-out zones and dual-rover hauling, where predicted inter-robot or robot–habitat proximity could trigger visual/audio alerts before delayed video confirms risk.

#### Chen et al. (2025) — `\cite{chen2025realtime}`
- **Citation:** Yi-Ping Chen et al. *Real-Time Decision-Making for Digital Twin in Additive Manufacturing with Model Predictive Control Using Time-Series Deep Neural Networks.* Journal of Manufacturing Systems, 80:412–424, 2025. DOI: [10.1016/j.jmsy.2025.03.009](https://doi.org/10.1016/j.jmsy.2025.03.009).
- **Summary & Core Contributions:** Couples a Time-Series Dense Encoder (TiDE) multi-step forecaster with simultaneous multi-step MPC for digital-twin control of directed energy deposition (melt-pool temperature/depth). Shows accurate multi-step prediction and smoother laser-power profiles than PID while respecting dilution constraints.
- **Relevance to VISOR:** Demonstrates how multi-step time-series DNNs can drive proactive control under a digital twin—analogous to using VISOR forecasts not only for displays but potentially for supervisory MPC suggestions (e.g., throttle/arm-rate recommendations) under latency.

#### Agishev & Zimmermann (2025) — `\cite{agishev2025fusionforce}`
- **Citation:** Ruslan Agishev, Karel Zimmermann. *FusionForce: End-to-end Differentiable Neural-Symbolic Layer for Trajectory Prediction.* arXiv:2502.10156v4, 2025.
- **Summary & Core Contributions:** End-to-end differentiable model predicting off-road trajectories from camera/LiDAR by learning robot–terrain interaction forces and enforcing classical mechanics via a neural-symbolic physics engine (~10⁴ trajectories/s). Claims improved OOD generalization and reduced sim-to-real gap versus black-box predictors.
- **Relevance to VISOR:** Differentiable physics layers for wheel–terrain contact would be useful if applied to VISOR’s PINN branch, tightening physically bounded trajectory ribbons on regolith and reducing unsafe forecasts in excavation/berm scenarios.

---

### 2.3 Physics-Informed Neural Networks

#### Liu, Borja & Della Santina (2024) — `\cite{liu2024physics}`
- **Citation:** Jingyue Liu, Pablo Borja, Cosimo Della Santina. *Physics-Informed Neural Networks to Model and Control Robots: A Theoretical and Experimental Investigation.* Advanced Intelligent Systems, 6(5):2300385, 2024. DOI: [10.1002/aisy.202300385](https://doi.org/10.1002/aisy.202300385).
- **Summary & Core Contributions:** Extends Lagrangian/Hamiltonian PINNs to nonconservative effects and couples learned models with model-based controllers under stability arguments. Real experiments include soft-robot motion prediction and Franka Emika Panda trajectory tracking; physics-informed models need fewer samples and support longer-horizon prediction than black-box baselines.
- **Relevance to VISOR:** Foundational support for VISOR’s PINN constraints on rigid-body kinematics and actuator dynamics. The sample-efficiency and long-horizon prediction arguments motivate PINN bounding of At-GRU outputs for joint torques and thermal accumulation.

#### Haddout et al. (2025) — `\cite{haddout2025advanced}`
- **Citation:** Youssef Haddout, Soufiane Haddout, Mourad El Ouali, Abdelbasset Boukdir. *Advanced Modeling and Adaptive Control of a Nonholonomic Differential-Drive Mobile Robot Using Deep Physics-Informed Neural Networks.* Automation and Remote Control, 86(9–12):333–348, 2025. DOI: [10.1134/S0005117925600715](https://doi.org/10.1134/S0005117925600715).
- **Summary & Core Contributions:** Fuses deep PINNs with Krupková geometrical mechanics for nonholonomic differential-drive robots under time-varying payload and friction. Reports 36–60% lower RMSE and 25–30% faster computation versus RK4 across nominal, high-payload, and high-friction cases, with planetary-exploration applications noted.
- **Relevance to VISOR:** Directly relevant to rover mobility under changing loads (habitat module hauling, regolith fill). Deep PINN nonholonomic priors would be useful for VISOR trajectory forecasts that must remain kinematically feasible on lunar/Martian surfaces.

#### Xu et al. (2025) — `\cite{xu2025vibration}`
- **Citation:** Aochun Xu, Andong Yang, Wei Li, Yu Hu. *Vibration-Aware Trajectory Optimization for Mobile Robots in Wild Environments via Physics-Informed Neural Network.* IROS 2025. DOI: [10.1109/IROS60139.2025.11246622](https://doi.org/10.1109/IROS60139.2025.11246622).
- **Summary & Core Contributions:** PINN-inspired planning that models nonlinear suspension effects so terrain undulations do not map 1:1 to body vibration. Hardware evaluation reports a 15.38% reduction in hazardous planning versus SOTA baselines in wild environments.
- **Relevance to VISOR:** Suspension-aware vibration prediction would be useful for VISOR thermal/actuator and structural stress overlays during berm formation and excavation on rough planetary terrain—linking PINN forecasts to link-stress heatmaps.

#### Bayat, Azimi & Taghvaeipour (2025) — `\cite{bayat2025terrain}`
- **Citation:** Amir Bayat, Ali Azimi, Afshin Taghvaeipour. *Terrain Parameter Identification for Wheeled Mobile Robots Using Deep Neural Networks.* Mechanics Based Design of Structures and Machines, 53(5):3278–3303, 2025. DOI: [10.1080/15397734.2024.2423764](https://doi.org/10.1080/15397734.2024.2423764).
- **Summary & Core Contributions:** Trains deep ANNs on large simulated single-wheel terramechanics datasets to estimate soil parameters, highlighting errors from semi-empirical simplifications; validates on single-wheel and Mars-rover motion simulations.
- **Relevance to VISOR:** Terrain-parameter estimates could condition VISOR’s wheel–terrain PINN constraints and uncertainty keep-out scaling when surface properties (loose regolith vs. compacted berm) change mid-task.

---

### 2.4 Multi-Robot Lunar / Planetary Operations & Collaborative Decision-Making

#### Podnar et al. (2006) — `\cite{podnar2006fleet}`
- **Citation:** Gregg Podnar et al. *Human Telesupervision of a Fleet of Autonomous Robots for Safe and Efficient Space Exploration.* HRI ’06, pp. 325–326. DOI: [10.1145/1121241.1121298](https://doi.org/10.1145/1121241.1121298).
- **Summary & Core Contributions:** Early Robot Supervision Architecture (RSA) for human supervision of largely autonomous fleets, emphasizing stereoscopic telepresence, a planning/monitoring workstation, and low-bandwidth “Dashboard” telemetry for multi-robot context.
- **Relevance to VISOR:** Establishes the supervisory (vs. continuous teleoperation) paradigm VISOR inherits. Dashboard-style telemetry is what VISOR seeks to replace/augment with spatial predictive overlays to cut attention splitting.

#### Podnar et al. (2007) — `\cite{podnar2007heterogeneous}`
- **Citation:** Gregg Podnar, John Dolan, Alberto Elfes, Marcel Bergerman. *Human Telesupervision of Very Heterogeneous Planetary Robot Teams.* AIAA SPACE 2007, AIAA 2007-6165. DOI: [10.2514/6.2007-6165](https://doi.org/10.2514/6.2007-6165).
- **Summary & Core Contributions:** Introduces MARTA for multilevel telesupervision of heterogeneous assets (rovers, ISRU plants, construction robots, etc.), arguing for telemetry plus high-fidelity telepresence *and* replayable history of autonomous behaviour preceding intervention.
- **Relevance to VISOR:** Heterogeneous multi-robot ConOps and history/context for intervention map to VISOR multi-tier Earth/IVA supervision. Predictive overlays could serve as a forward-looking complement to MARTA-style historical playback.

#### Podnar, Dolan & Elfes (2010) — `\cite{podnar2010telesupervised}`
- **Citation:** Gregg Podnar, John Dolan, Alberto Elfes. *Telesupervised Robotic Systems and the Human Exploration of Mars.* Journal of Cosmology, 12:4058–4067, 2010.
- **Summary & Core Contributions:** Argues for integrating manned and unmanned systems so telesupervised robotics extend human exploration reach on Mars while keeping astronauts safer and more efficient.
- **Relevance to VISOR:** Mission-level justification for Earth/habitat-based supervisory control of surface robots—the operational niche VISOR’s multi-tier ConOps addresses for lunar/Martian construction.

#### Gage (2010) — `\cite{gage2010robots}`
- **Citation:** Douglas W. Gage. *Robots on Mars: From Exploration to Base Operations.* Journal of Cosmology, 12:4051–4057, 2010.
- **Summary & Core Contributions:** Surveys roles for stronger, higher-power robots in Mars base operations (site survey, ISRU, construction, logistics), noting that human presence enables maintenance and teleoperation/supervision distinct from pure exploration rovers.
- **Relevance to VISOR:** Motivates VISOR’s construction-oriented scenarios (habitat hauling, excavation, berms) beyond science-rover teleoperation.

#### Landis (2003) — `\cite{landis2003robots}`
- **Citation:** Geoffrey A. Landis. *Robots and Humans: Synergy in Planetary Exploration.* STAIF / Conference on Human Space Exploration, 2003 (NASA NTRS 20150012254).
- **Summary & Core Contributions:** Advocates synergistic human–robot exploration via telerobotics (including habitat- and orbit-based telepresence), robotic assistants/mules, and risk reduction for extreme sites; distinguishes latency-limited true teleoperation from higher-level remote operation.
- **Relevance to VISOR:** Provides classical ConOps rationale for local IVA low-latency supervision versus Earth delayed supervision—the multi-tier architecture VISOR explicitly supports.

#### Wedler et al. (2021) — `\cite{wedler2021preliminary}`
- **Citation:** Armin Wedler et al. *Preliminary Results for the Multi-Robot, Multi-Partner, Multi-Mission, Planetary Exploration Analogue Campaign on Mount Etna.* IAC-21,A3,2A,3,x64452, 2021.
- **Summary & Core Contributions:** ARCHES analogue campaign concept for multi-robot (rovers + flying asset) geological exploration under Earth-delayed shared autonomy and later Gateway-era short-latency teleoperation, including cooperative sample workflows and communication-relay placement.
- **Relevance to VISOR:** Closest analogue-mission framing for multi-robot planetary ops with dual latency regimes. VISOR’s Earth vs. IVA tiers echo ARCHES Geological Mission I vs. II operational modes.

#### Kaufmann (2024) — `\cite{kaufmann2024symbiotic}`
- **Citation:** Marcel Kaufmann. *Symbiotic Human and Multi-Robot Planetary Exploration Systems.* PhD thesis, Polytechnique Montréal, 2024. [PolyPublie](https://publications.polymtl.ca/59046/).
- **Summary & Core Contributions:** Dissertation on human–multi-robot collaboration for planetary exploration/SAR, including Copilot MIKE for situational awareness, mission monitoring, task planning support, and communication-network deployment; aims to reduce single-supervisor workload with intuitive interfaces validated in realistic exercises.
- **Relevance to VISOR:** Aligns with single-supervisor multi-robot workload reduction. Copilot-style SA and task-support concepts would be useful for deciding which VISOR overlays/alerts escalate to Earth vs. IVA operators.

#### Mostafavi et al. (2026) — `\cite{mostafavi2026rolequorum}`
- **Citation:** Armin Mostafavi et al. *RoleQuorum VR: A Role-Based System for Collaborative Decision-Making in Simulated Lunar Rover Missions.* Computers in Human Behavior, 2026, 109297. DOI: [10.1016/j.chb.2026.109297](https://doi.org/10.1016/j.chb.2026.109297).
- **Summary & Core Contributions:** VR collaborative lunar-rover platform evaluating shared views, symmetric immersion, and quorum voting (*N*=72, 36 teams). Usability and coordination were generally good; adding quorum voting increased workload without significant gains in success/damage/coordination—showing feature complexity tradeoffs for Artemis-relevant teaming.
- **Relevance to VISOR:** Informs multi-operator Earth/IVA collaboration design: structured roles help, but heavy decision protocols can hurt. VISOR spatial affordances could supply shared SA without imposing quorum-like friction on time-critical supervisory interventions.

#### Fang et al. (2026) — `\cite{fang2026review}`
- **Citation:** Liping Fang, Jun Zhang, Liang Tang, Quan Hu. *Review of Humanoid Robotic Astronauts for Space Missions.* Applied Sciences, 16(10):5032, 2026. DOI: [10.3390/app16105032](https://doi.org/10.3390/app16105032).
- **Summary & Core Contributions:** Mission-oriented review of humanoid robotic astronauts across IVA, EVA/OOS, and surface contexts, highlighting delayed supervision, authority handoff, contact-rich whole-body control, and benchmarking gaps from sim to mission demos.
- **Relevance to VISOR:** Reinforces delay-tolerant supervised autonomy and explicit authority handoff as cross-cutting needs—useful when VISOR extends from wheeled/arm assets toward mixed humanoid+rover supervisory displays.

#### Plotzke, Mohammadi & Cheung (2026) — `\cite{plotzke2026sonification}`
- **Citation:** Zachary R. Plotzke, Alireza Mohammadi, Calvin M. Cheung. *AI-Driven Predictive Sonification for Human-on-the-Loop Ground Vehicle Autonomy.* GVSETS 2026.
- **Summary & Core Contributions:** Architecture that forecasts platoon interaction risk and maps risk magnitude/trajectory into pitch, loudness, modulation, and spatial panning for HOTL supervisors overloaded by visual dashboards; includes planned human-subject evaluation.
- **Relevance to VISOR:** Strong precedent for VISOR’s directional audio alerts driven by short-horizon forecasts—especially when operators’ eyes are on 3D spatial overlays rather than tabular telemetry.

#### de Souza et al. (2018) — `\cite{souza2018evaluation}`
- **Citation:** Gabrielle Almeida de Souza et al. *Evaluation of Visual, Auditory and Vibro-Tactile Alerts in Supervised Interfaces.* SVR 2018. DOI: [10.1109/SVR.2018.00033](https://doi.org/10.1109/SVR.2018.00033).
- **Summary & Core Contributions:** Compares haptic, visual, and auditory pre-attention alerts for long-duration camera-based supervisory interfaces; finds haptic alerts more effective than auditory/visual for capturing attention under prolonged supervision.
- **Relevance to VISOR:** Suggests multimodal (not vision-only) alerting for long supervisory shifts. Combined with Plotzke-style predictive sonification, this would be useful when designing VISOR alert escalation without further visual clutter.

#### Wu et al. (2026) — `\cite{wu2026enhancing}`
- **Citation:** Jiahao Wu, Bowen Sun, Tianyu Zhou, Fang Xu, Jing Du. *Enhancing Human-AI Trust through Multimodal Feedback: A Study of Visual, Haptic, and Auditory Augmentation in Drone Shared Autonomy.* Computers in Human Behavior Reports, 21:100959, 2026. DOI: [10.1016/j.chbr.2026.100959](https://doi.org/10.1016/j.chbr.2026.100959).
- **Summary & Core Contributions:** Multimodal feedback (visual wind arrows, wearable haptics, audio) with selectable AI agent styles in drone shared autonomy. Visual+haptic improved responsiveness, confidence, and trust vs. baseline; adding all three modalities sometimes raised workload and slightly hurt performance.
- **Relevance to VISOR:** Calibrated multimodal transparency—and the warning against modality overload—would be useful for VISOR’s mix of heatmaps, keep-out zones, and directional audio so trust rises without inflating NASA-TLX.

#### Bıyık et al. (2022) — `\cite{biyik2022learning}`
- **Citation:** Erdem Bıyık et al. *Learning Reward Functions from Diverse Sources of Human Feedback: Optimally Integrating Demonstrations and Preferences.* IJRR, 41(1):45–67, 2022. DOI: [10.1177/02783649211041652](https://doi.org/10.1177/02783649211041652).
- **Summary & Core Contributions:** Framework that initializes reward beliefs from demonstrations then actively queries preferences, accounting for human query difficulty; validated in simulation and Fetch user studies.
- **Relevance to VISOR:** Longer-term opportunity: operator corrections under VISOR overlays could be logged as preference/demo data to adapt forecast-alert thresholds or assisted-autonomy costs without hand-tuning every supervisory policy.

---

## 3. Identified Research Gaps & VISOR’s Positioning

| Capability | Covered by corpus (examples) | Still largely open | VISOR positioning |
| --- | --- | --- | --- |
| Predictive XR / avatar under multi-second delay | `mchenry2021predictive`, `ferreira2026avatar`, `cardinaels2026every`, `graf2020predictive` | Multi-robot *construction* tasks; uncertainty keep-outs tied to learned forecasts | Ghost avatars + ribbons + keep-outs in STP/ROS 2 for dual-rover/habitat work |
| When predictive displays help | Strong benefit at ~2.5–3 s (`cardinaels2026every`, `ferreira2026avatar`); little benefit at ~150 ms (`musicant2026safety`) | Planetary multi-robot supervisory metrics (idle wait, commanding bottlenecks) | Targets Earth–Moon-class delay; benchmarks 2D console vs. VISOR |
| At-GRU / multivariate TSF | `kumar2026hybrid`; DT+TSF collision (`elkalach2026digital`); multi-step MPC (`chen2025realtime`) | Coupling forecasts to *spatial* HRI affordances for space ops | At-GRU drives overlays, not only maintenance/fault labels |
| PINN / physics-bounded robot models | `liu2024physics`, `haddout2025advanced`, `xu2025vibration`, `agishev2025fusionforce`, `bayat2025terrain` | PINN-constrained *operator-facing* uncertainty visualization | PINNs bound At-GRU outputs for kinematics, contact, electro-thermal limits |
| Multi-robot planetary ConOps | `podnar2006fleet`, `podnar2007heterogeneous`, `wedler2021preliminary`, `kaufmann2024symbiotic`, `landis2003robots` | Unified Earth + IVA tiers with shared predictive spatial SA | Multi-tier ConOps with common overlay language |
| Collaborative / multimodal SA | `mostafavi2026rolequorum`, `plotzke2026sonification`, `souza2018evaluation`, `wu2026enhancing` | Predictive *directional* audio + 3D stress/trajectory overlays under bandwidth limits | Spatial affordances + directional audio; avoid modality overload |
| Hardware / HITL under injected latency | Several sim studies; limited planetary-construction HITL | Physical dual-rover/arm construction under injected delay | Preliminary HITL with physical rovers/arms |

### Bottom line

The corpus shows that **prediction under delay works**, **PINNs improve physical plausibility**, and **planetary multi-robot supervision is a recognized ConOps need**—but these threads are usually studied separately (XR teleoperation *or* forecasting *or* analogue multi-robot ops *or* multimodal alerts). **VISOR bridges the gap** by combining At-GRU multivariate forecasting with PINN physical bounds and rendering uncertainty as exocentric 3D spatial affordances for multi-robot planetary supervisory control across high-latency Earth and low-latency IVA tiers.

---

*Generated from PDF metadata/text extraction of all files in `References/`. Cite via `References/references.bib`.*
