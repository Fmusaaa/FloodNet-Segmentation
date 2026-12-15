---
title: "U-Net Versus DeepLabV3+ for Multi-Class Semantic Segmentation of Post-Flood UAV Imagery on FloodNet"
running_title: "U-Net Versus DeepLabV3+ on FloodNet"
authors: "[First Author Name]^1^, [Second Author Name]^1,*^"
affiliations:
  - "¹ [Department Name, University Name, City, Postal Code, Country]"
contact: "E-mail: [first.author@university.edu]  |  *[corresponding.author@university.edu]"
dateline: "Received: DD Month YYYY | Revised: DD Month YYYY | Accepted: DD Month YYYY | Published: DD Month YYYY"
keywords: [deep learning, DeepLabV3+, flood mapping, FloodNet, semantic segmentation, U-Net, unmanned aerial vehicle]
abstract: >-
  Unmanned aerial vehicle (UAV) imagery acquired after a flood supports rapid damage assessment, yet studies that
  compare segmentation architectures on such data usually rely on a single training run and unequal protocols, so
  the reported gaps may partly reflect chance. This study compares U-Net with a ResNet-34 encoder against DeepLabV3+
  with a ResNet-50 encoder for {{C.classes.num_classes|int}}-class semantic segmentation on FloodNet and separates the
  effect of the decoder from that of the encoder with a DeepLabV3+ ResNet-34 control. All models were trained under
  one protocol (cross-entropy plus Dice loss, AdamW, official
  {{T6.n_images.pixel_fraction_train|int}}/{{T6.n_images.pixel_fraction_val|int}}/{{T6.n_images.pixel_fraction_test|int}}
  split, three seeds each); checkpoints were selected on validation data only and the test set was used once.
  Differences were tested per image with Wilcoxon signed-rank tests, Holm correction, and paired bootstrap confidence
  intervals. DeepLabV3+ ResNet-50 reached a test mIoU of {{T1.M2.miou_mean|pct2}}% against
  {{T1.M1.miou_mean|pct2}}% for U-Net ({{T3.M2-M1.miou_diff|spct2}} points, 95% CI {{T3.M2-M1.ci_low|pct2}} to
  {{T3.M2-M1.ci_high|pct2}}; better on {{T3.M2-M1.wins_b|int}} of {{T6.n_images.pixel_fraction_test|int}} images;
  Holm-adjusted p {{T3.M2-M1.p_holm|p}}). The decoder accounted for about {{X.decoder_share|pct0}}% of this gap and the
  encoder for {{X.encoder_share|pct0}}%. Excluding the noisily labelled Background class reduced the gap to
  {{X.diff9.M2-M1|pct2}} points, and vehicles and pools remained difficult for every model. DeepLabV3+ ResNet-50 was
  {{X.ratio_M2_M1.accel_ms_median|x2}} slower than U-Net on the GPU, while the ResNet-34 control was the fastest. Under
  a controlled protocol, the decoder choice mattered more than encoder depth.
---

# 1. INTRODUCTION

Floods are among the most frequent and damaging natural hazards, and their impact falls hardest on regions with
little monitoring infrastructure [@nearing]. Satellite-based deep learning now maps flood extent at a global scale
[@misra], and artificial intelligence is increasingly embedded in early-warning and multi-hazard risk systems
[@reichstein]. Satellite observations, however, are often blocked by cloud during the event itself, and their
spatial resolution is too coarse to tell a flooded road from an intact one [@tao; @zhangm]. Machine-learning
alternatives to expensive hydrodynamic models have therefore attracted attention for inundation mapping [@silwal].

Unmanned aerial vehicles (UAVs) close this gap by acquiring centimetre-level imagery shortly after a disaster
[@munawar]. Convolutional neural networks (CNNs) for semantic segmentation are the most practical way to turn such
imagery into maps of water, damaged buildings, and blocked roads [@adikari], and the operational setting favours
models that can run close to the sensor, where cloud infrastructure may be unavailable [@hernandez]. FloodNet, a
post-Hurricane Harvey UAV dataset with pixel-level labels for flooded and non-flooded buildings and roads, water,
vehicles, pools, trees, and grass, has become the reference benchmark for this task [@rahnemoonfar], complemented by
datasets such as RescueNet [@rescuenet].

U-Net [@ronneberger] and DeepLabV3+ [@chen2018] are the two most common baselines on FloodNet and on flood imagery in
general, but published comparisons disagree sharply. On FloodNet alone, reported gaps between the two range from a
few points to about thirty points of mean intersection over union (mIoU), with different input sizes, splits,
numbers of classes, and evaluation sets. Most comparisons also change two things at once, the decoder and the
encoder, so it is unclear which component is responsible for any difference. In addition, nearly all of them report
one training run per model, although random effects during training alone can reorder segmentation models
[@akesson].

The most closely related work illustrates both problems. A conference study compared U-Net and DeepLabV3+ on FloodNet
with the same ResNet-50 encoder but reported a single run and validation scores only [@ic2sda2025]. A recent
controlled comparison with a shared encoder, three seeds, and Wilcoxon tests found no significant difference between
U-Net and DeepLabV3+ on agricultural UAV tiles [@controlled2026], which raises the question of whether the large gaps
reported on FloodNet survive a controlled protocol on post-flood scenes. This paper addresses that question with a
pre-registered comparison on the official FloodNet split, in which every model shares the same data pipeline, loss,
optimiser, schedule, and checkpoint rule, and the test set is used once. Five hypotheses were fixed before training
and are answered in Section 4:

- **H1.** DeepLabV3+ with ResNet-50 reaches at least the mIoU of U-Net with ResNet-34, owing to the multi-scale context
  of ASPP and the larger encoder (M2 versus M1).
- **H2.** With the same ResNet-34 encoder, the decoder difference (M3 versus M1) is smaller than the full difference
  between M2 and M1.
- **H3.** U-Net is better on small or thin objects, namely vehicles and pools, because of its multi-scale skip
  connections; road edges, also named when the hypothesis was written, have no dedicated metric and are not assessed.
- **H4.** The hardest classes are vehicles, pools, and the flooded classes that must be told apart from their
  non-flooded counterparts (Building Flooded and Road Flooded).
- **H5.** DeepLabV3+ with ResNet-50 is heavier and slower than U-Net with ResNet-34.

Testing these hypotheses under a controlled protocol leads to the following contributions.

- A controlled, multi-seed comparison of U-Net with ResNet-34 and DeepLabV3+ with ResNet-50 for
  {{C.classes.num_classes|int}}-class segmentation of the official FloodNet test set, with per-image paired Wilcoxon
  tests, Holm correction, and paired bootstrap confidence intervals.
- A decomposition of the overall gap into a decoder effect and an encoder effect, obtained with a DeepLabV3+ ResNet-34
  control that shares its encoder with U-Net and its decoder with DeepLabV3+ ResNet-50.
- A per-class and error analysis that separates genuine model differences from the effect of noisy labels,
  together with an accuracy–efficiency comparison (parameters, GFLOPs, and GPU and CPU latency).

The rest of the paper is organised as follows. Section 2 reviews related work and states the research gap. Section 3
describes the framework, loss and metrics, dataset, statistical analysis, and setup. Section 4 reports and discusses
the results, and Section 5 concludes.

# 2. RELATED WORK

## 2.1 Flood Segmentation from UAV Imagery and FloodNet

FloodNet provides high-resolution UAV images captured after Hurricane Harvey with pixel-level annotations, and its
original baselines reported test mIoU values of 42.61%, 61.53%, and 79.69% for ENet, DeepLabV3+, and PSPNet on nine
classes [@rahnemoonfar]. Other post-disaster UAV datasets have since appeared, including RescueNet [@rescuenet],
AIFloodSense, which spans flood events in many countries and shows that cross-domain generalisation remains limited
[@aifloodsense2026], DeepFlood, which combines aerial and SAR data and highlights flooded vegetation as one of the
hardest categories [@fawakherji], BlessemFlood21 for river flood water [@polushko], and aerial imagery collected after
Hurricane Helene for debris estimation [@debris2025]. FloodNet has also been used for image-level classification of
flooded scenes [@floodclass2023] and for multi-class building damage prediction with semi-supervised transformers
[@semisupdamage2023].

For semantic segmentation on FloodNet, a multi-scale U-shaped model was compared with U-Net, DeepLabV3+, and PSPNet on
nine classes with a custom split [@khan], and SegFormer outperformed UNet, SegNet, PSPNet, and DeepLabV3+ on FloodNet
and RescueNet [@icrai2023]. Transformer-based models have reported validation mIoU of 75.1% (SwinSegFormer)
[@shaheen] and 84.1% (a Swin Transformer with DenseCRF and test-time augmentation at 224 × 224 pixels) [@preetha],
while a semi-supervised UNet++ reached about 77% validation mIoU on the ten-class task [@floodlens2026]. Metaheuristic
hyperparameter optimisation of U-Net still left small objects missed and flooded and non-flooded classes confused
[@ingarss2025], and the comparison of U-Net and DeepLabV3+ with a ResNet-50 encoder reported validation mIoU of 37.7%
and 67.8% from a single run [@ic2sda2025]. Related UAV flood studies address unsupervised colour-based segmentation
[@simantiris], prompt-based interactive segmentation when annotations are scarce [@shi], segmentation of affected
objects such as flooded roads and buildings [@sui], multi-scale transformer attention for cluttered scenes
[@charandabi], and binary flood segmentation with attention U-Net [@aini]. A SAR–DEM fusion network that is also named
FloodNet [@lgrsfloodnet2025] is unrelated to the dataset used here.

## 2.2 U-Net and DeepLab Families on Flood and Water Data

U-Net is an encoder–decoder network whose skip connections pass high-resolution features to the decoder
[@ronneberger], and its modular design has made it the most widely used segmentation architecture [@azad2024].
DeepLab introduced atrous convolution and atrous spatial pyramid pooling (ASPP) to capture multi-scale context
[@chen2017deeplab], and DeepLabV3+ adds a light decoder with separable convolutions [@chen2018]. In aerial imagery,
DeepLabV3+ benefits from ASPP but loses detail during upsampling [@lgrsdlv3], which motivates attention-based
variants [@wangyan]. Both families usually rely on residual encoders [@he2016], and ensembles of U-Nets with different
backbones have been applied to remote-sensing data including UAV images [@unetensemble2024]. UAV scenes contain
objects at very different scales, so naive fusion of low- and high-level features reduces precision [@uavseg2025];
class imbalance, small objects, and complex boundaries make the task harder [@mambauav2024], and downsampling or
cropping high-resolution images sacrifices either detail or global context [@ovssuav2025]. Real-time designs such as a
UNet-ResNet18 with global–local attention target deployment on UAV platforms [@glia2025]. Broader surveys and
comparisons cover remote-sensing segmentation [@huang], learning from few labelled samples [@yua], transformers versus
CNNs for land cover [@chenm], and CNNs versus vision transformers for crop mapping [@ricecomp2023].

Direct comparisons on flood and water data do not agree on a winner. UNet with an EfficientNet encoder outperformed
SegNet and DeepLabV3+ for flood segmentation [@karci], DeepLabV3 with ResNet-50 was compared against other backbones
for flood areas [@chandio], and ResNet-50 was the best DeepLabV3+ backbone for UAS flood delineation [@nhres2025]. With
a shared ResNet-34 encoder and identical protocols, DeepLabV3+ was the best of four architectures for water-body
segmentation [@mahmoudnia]. River-water segmentation is complicated by sky reflections and varied water colour
[@moghimi]; fine-tuned SAM has outperformed U-Net on aerial flood mapping [@shokati]; and geospatial foundation models
differed from U-Net and DeepLabV3+ by only a few percent in inundation mapping [@kaushik]. U-Net, PSPNet, DeepLabV3,
and Mask R-CNN have also been compared on Sentinel-1 SAR data [@andrew; @toma]. The closest design to ours is a
controlled comparison of U-Net, DeepLabV3, and DeepLabV3+ with the same ResNet-34 encoder, a fixed split, three seeds,
and Wilcoxon tests on agricultural UAV tiles; it found no significant difference between architectures under
cross-entropy and reported U-Net as the least stable across seeds [@controlled2026].

## 2.3 Class Imbalance and Evaluation Practice

Segmentation losses are mostly based on cross-entropy, Dice, or their combination, and they differ in robustness to
class imbalance [@yeung2022]. The Dice loss was introduced to counter the imbalance between foreground and background
[@milletari], and recent surveys pair losses with metrics and multi-loss designs for imbalanced data [@terven2025].
In remote sensing, class imbalance and incomplete annotation, where unlabelled objects become negatives, damage
training [@imbalancers2026], and pixel-level annotations inevitably contain noise, especially at class boundaries
[@noisyann2025]. On evaluation, consensus recommendations favour IoU and Dice for semantic segmentation and call for
confidence intervals on metrics [@maierhein2024], a Delphi study catalogues pitfalls in metric choice [@reinke2024],
and guidelines describe how to choose statistical tests when comparing models [@rainio]. Training randomness alone,
studied over 50 seeds of nnU-Net, makes single-run comparisons unreliable [@akesson], and benchmarking of lightweight
segmentation models has started to report several seeds together with latency [@edgebench2026].

## 2.4 Research Gap

Three gaps follow from this review. First, U-Net versus DeepLabV3+ comparisons on FloodNet use different splits,
class sets, input sizes, and evaluation sets, and none reports multiple seeds or a paired statistical test on the
official test set. Second, these comparisons change the decoder and the encoder together, so the source of any
difference is unknown. Third, accuracy is rarely reported together with model cost, although deployment near the
sensor is a stated goal. To the best of our knowledge, this is the first FloodNet study to combine a multi-seed
paired comparison on the official test set, a decoder-versus-encoder decomposition, and an efficiency analysis.

# 3. METHODOLOGY

## 3.1 Framework Overview

Fig. {fig:pipeline} summarises the framework. Images and masks from the official FloodNet split are resized once and
cached, the training images are augmented on the fly, and each model is trained three times with different seeds.
The checkpoint with the highest validation mIoU is kept, and only these checkpoints are evaluated once on the full
test images. The bottom part of Fig. {fig:pipeline} shows the comparison design. M1 (U-Net with ResNet-34) and M2
(DeepLabV3+ with ResNet-50) are the two main models. M3 (DeepLabV3+ with ResNet-34) is a control that shares its
encoder with M1 and its decoder with M2, so M3 − M1 isolates the decoder effect and M2 − M3 isolates the encoder
effect, and the two add up to the main difference M2 − M1.

@fig pipeline G1 full: Overview of the study. (a) Data, training, and evaluation pipeline; all values are read from
the configuration files. (b) Controlled comparison design: the M3 control shares its encoder with M1 and its decoder
with M2.

All three models were built with the segmentation-models-pytorch library [@smp] on PyTorch [@paszke], with encoders
initialised from ImageNet weights [@deng2009]. The U-Net decoder has five upsampling stages with channel widths of
{{C.models.m1_unet_r34.arch_params.decoder_channels|list}} and skip connections at every scale. Both DeepLabV3+ models use
an output stride of {{C.models.m2_deeplab_r50.arch_params.encoder_output_stride|int}}, a separable ASPP with
{{C.models.m2_deeplab_r50.arch_params.decoder_channels|int}} channels and dilation rates of
{{C.models.m2_deeplab_r50.arch_params.decoder_atrous_rates|list}}, which are the library defaults, rather than the rates
of 6, 12, and 18 used in the original DeepLabV3 for this output stride [@chen2017deeplab], one low-level skip at stride
4, and a final ×{{C.models.m2_deeplab_r50.arch_params.upsampling|int}} upsampling. M2 and M3 differ only in the encoder.

## 3.2 Loss Function and Metric Formulation

All models minimise the sum of a pixel-wise cross-entropy term and a soft Dice term, as given in {eq:loss}, with
λ_{CE} = {{C.base.train.loss.ce_weight|f0}} and λ_{Dice} = {{C.base.train.loss.dice_weight|f0}} and no class weights.

@eq loss: L = λ_{CE} L_{CE} + λ_{Dice} L_{Dice}

The cross-entropy term in {eq:ce} averages over the N valid pixels of a batch, where p_{i,c} is the softmax
probability of class c at pixel i and yᵢ is the true class of pixel i; pixels outside the image after augmentation are
ignored.

@eq ce: L_{CE} = −(1/N) Σ_{i} log p_{i,yᵢ}

The Dice term in {eq:dice} is computed per class over the whole batch and averaged over the set Cₚ of classes present
in the batch, where g_{i,c} is the one-hot label and s = {{C.base.train.loss.dice_smooth|f0}} is a smoothing constant.
Because every class contributes equally to this average, the Dice term counterbalances the dominance of large classes
in the cross-entropy term.

@eq dice: L_{Dice} = 1 − (1/|Cₚ|) Σ_{c ∈ Cₚ} (2 Σ_{i} p_{i,c} g_{i,c} + s) / (Σ_{i} p_{i,c} + Σ_{i} g_{i,c} + s)

Evaluation follows {eq:iou} and {eq:miou}, where TP_{c}, FP_{c}, and FN_{c} are the true-positive, false-positive, and
false-negative pixel counts of class c accumulated over all test images and C = {{C.classes.num_classes|int}} is the
number of classes. The Dice score per class is 2TP_{c} / (2TP_{c} + FP_{c} + FN_{c}), and mDice is its average over classes.

@eq iou: IoU_{c} = TP_{c} / (TP_{c} + FP_{c} + FN_{c})

@eq miou: mIoU = (1/C) Σ_{c=1}^{C} IoU_{c}

## 3.3 Dataset

FloodNet-Supervised v1.0 contains UAV images of 4000 × 3000 pixels with {{C.classes.num_classes|int}} classes. The
official split, which was kept unchanged, has {{T6.n_images.pixel_fraction_train|int}} training,
{{T6.n_images.pixel_fraction_val|int}} validation, and {{T6.n_images.pixel_fraction_test|int}} test images. Class
identifiers were verified against the official colour masks rather than taken from the documentation, which lists the
classes without their numeric codes. The data are strongly imbalanced (Fig. {fig:classes}): Grass covers
{{T6.Grass.pixel_fraction_test|pct1}}% of the test pixels, whereas Vehicle and Pool cover only
{{T6.Vehicle.pixel_fraction_test|pct2}}% and {{T6.Pool.pixel_fraction_test|pct2}}%.

@fig classes G2 full: Pixel share of each class in the training, validation, and test splits (log scale).

Three properties of the data matter for interpretation. First, parts of the official Background class are in fact
flood water; the labels were not corrected so that the results remain comparable with the literature, and the
Background IoU is interpreted with care. Second, some images carry an EXIF orientation tag, and their masks align with
the images only after the rotation is applied, so every image is read with EXIF rotation. Third, a few consecutive
drone frames fall into different splits; the official split was nevertheless kept, and this is reported as a possible
minor leakage. Images were resized to {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
pixels with area interpolation and masks with nearest-neighbour interpolation, and all metrics are computed at this
resolution against the resized masks.

## 3.4 Evaluation Metrics and Statistical Analysis

The primary metric is test mIoU, computed per run from the confusion matrix pooled over all test images and then
averaged over the three seeds (reported as mean ± standard deviation). Secondary metrics are mDice, pixel accuracy,
mean class accuracy, and per-class IoU, consistent with current recommendations [@maierhein2024; @reinke2024]. For each
model, a 95% confidence interval (CI) of mIoU was obtained with a percentile bootstrap over test images
({{C.base.stats.bootstrap_resamples|int}} resamples). The same resamples were used for all models, so the CI of a
difference is paired.

Models were compared per image. For each test image, the mIoU of the image was averaged over seeds, and the paired
differences were tested with the two-sided Wilcoxon signed-rank test [@wilcoxon], dropping zero differences. The three
planned comparisons (M2 − M1, M3 − M1, and M2 − M3) were corrected with the Holm procedure [@holm] at
α = {{C.base.stats.alpha|f2}}. The effect size is the matched-pairs rank-biserial correlation in {eq:rb}, where W^{+} and
W^{−} are the rank sums of positive and negative differences [@rainio].

@eq rb: r = (W^{+} − W^{−}) / (W^{+} + W^{−})

Efficiency was measured as the number of parameters, GFLOPs (one multiply–accumulate counted as two FLOPs), and median
latency for one {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} image
({{S.warmup_iters|int}} warm-up and {{S.timed_iters|int}} timed iterations) on the GPU with mixed precision and on the
CPU in single precision with {{S.cpu_threads|int}} threads. The hypotheses H1–H5 stated in Section 1, together with the
rules for answering them, were fixed before training and before the test set was evaluated.

## 3.5 Experimental Setup

Table {tab:setup} lists the hardware, software, and hyperparameters, which are identical for all models. Training used
random {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}} crops from rescaled images with flips, 90°
rotations, colour jitter, and Gaussian blur. The optimiser was AdamW [@loshchilov] with a linear warm-up followed by
cosine annealing, and training stopped after {{C.base.train.max_epochs|int}} epochs or when validation mIoU had not
improved for {{C.base.train.early_stopping.patience|int}} epochs. Seeds {{C.base.experiment.seeds|list}} were used for
every model, giving nine runs and a total training time of {{T0.total_train_hours|f1}} hours.

@table setup: Hardware, software, and training configuration (identical for M1, M2, and M3).

# 4. RESULTS AND DISCUSSION

## 4.1 Main Comparison

Table {tab:main} reports the test results. M2 achieved the highest mIoU, {{T1.M2.miou_mean|pct2}} ± {{T1.M2.miou_sd|pct2}}%,
followed by the M3 control with {{T1.M3.miou_mean|pct2}} ± {{T1.M3.miou_sd|pct2}}% and M1 with
{{T1.M1.miou_mean|pct2}} ± {{T1.M1.miou_sd|pct2}}%. The same order holds for mDice, pixel accuracy, and mean class
accuracy, and the standard deviations across seeds are about one point for every model. Test mIoU was
{{X.M1.val_minus_test|pct1}}, {{X.M2.val_minus_test|pct1}}, and {{X.M3.val_minus_test|pct1}} points below the best
validation mIoU for M1, M2, and M3, respectively, with the same model ranking on both splits. The training curves in
Fig. {fig:curves} show that all runs converged; early stopping ended {{T0.M1.early_stopped|int}},
{{T0.M2.early_stopped|int}}, and {{T0.M3.early_stopped|int}} of the three runs of M1, M2, and M3.

@table main: Test results on FloodNet ({{T6.n_images.pixel_fraction_test|int}} images, {{C.classes.num_classes|int}}
classes; mean ± sd over three seeds; CI = 95% paired bootstrap). Best model highlighted.

@fig curves G5 full: Training loss, validation loss, and validation mIoU per epoch for every run; markers show the
selected (best validation mIoU) epoch.

The statistical tests in Table {tab:stats} confirm that the differences are not due to chance. M2 improved on M1 by
{{T3.M2-M1.miou_diff|spct2}} points (95% CI {{T3.M2-M1.ci_low|spct2}} to {{T3.M2-M1.ci_high|spct2}}) and had a higher
mIoU on {{T3.M2-M1.wins_b|int}} of the {{T6.n_images.pixel_fraction_test|int}} test images, against
{{T3.M2-M1.wins_a|int}} where M1 was better (Holm-adjusted p {{T3.M2-M1.p_holm|p}}, r = {{T3.M2-M1.rank_biserial|f2}}).
H1, which predicted that DeepLabV3+ with ResNet-50 would match or exceed U-Net with ResNet-34, is therefore supported.

@table stats: Paired comparisons on the test images (Wilcoxon signed-rank test on per-image mIoU averaged over seeds,
Holm correction over three comparisons; CI = 95% paired bootstrap of the mIoU difference; pp = percentage points).

## 4.2 Per-Class Performance and Confusion

Table {tab:perclass} and Fig. {fig:classiou} break the result down by class. The largest gain of M2 over M1 is in
Background ({{T2.Background.M2_minus_M1_diff|spct1}} points), followed by Road Flooded
({{T2.Road Flooded.M2_minus_M1_diff|spct1}}) and Water ({{T2.Water.M2_minus_M1_diff|spct1}}). Vehicle improved slightly
({{T2.Vehicle.M2_minus_M1_diff|spct1}}), whereas U-Net was slightly better on Pool
({{T2.Pool.M2_minus_M1_diff|spct1}}). For the large and well-defined classes, Building Flooded, Building Non-Flooded,
Road Non-Flooded, Tree, and Grass, the three models are within about one point of each other. H3, which expected U-Net
to be better on small objects because of its multi-scale skip connections, is therefore only partly supported: the
advantage appears for Pool but not for Vehicle, and both differences are small.

@table perclass: Per-class test IoU (mean over three seeds), test pixel share, and the M2 − M1 difference with its 95%
paired bootstrap CI. The best model per class is in bold.

@fig classiou G3 full: Per-class test IoU of the three models (mean of three seeds ± sd).

The confusion matrices in Fig. {fig:confusion} explain the Background gap. M1 assigned
{{T2b.M1.Background.Water|pct0}}% of the Background pixels to Water and {{T2b.M1.Background.Grass|pct0}}% to Grass,
against {{T2b.M2.Background.Water|pct0}}% and {{T2b.M2.Background.Grass|pct0}}% for M2. Since part of the official
Background label is actually flood water, many of these "errors" are visually plausible, and the Background IoU of M1
({{T2.Background.M1_iou_mean|pct1}}%) mostly reflects label noise rather than a failure to see the scene. M1 also
labelled {{T2b.M1.Road Flooded.Water|pct0}}% of flooded-road pixels as Water. Leakage between the flooded and
non-flooded groups was small for all models: {{L.M1.f2n|pct1}}% of flooded pixels were predicted as non-flooded by M1,
{{L.M2.f2n|pct1}}% by M2, and {{L.M3.f2n|pct1}}% by M3. With Background, Road Flooded, Vehicle, and Pool as the four
hardest classes, H4 is partly supported: Building Flooded was not among the hardest classes.

@fig confusion G4 full: Row-normalised test confusion matrices (seed 42) for M1, M2, and M3.

## 4.3 Decoder Versus Encoder

The control model separates the two components of the main gap (Table {tab:stats}). Replacing the U-Net decoder with
DeepLabV3+ while keeping ResNet-34 (M3 − M1) raised mIoU by {{T3.M3-M1.miou_diff|spct2}} points (95% CI
{{T3.M3-M1.ci_low|spct2}} to {{T3.M3-M1.ci_high|spct2}}; r = {{T3.M3-M1.rank_biserial|f2}}). Replacing ResNet-34 with
ResNet-50 under the same DeepLabV3+ decoder (M2 − M3) added {{T3.M2-M3.miou_diff|spct2}} points (95% CI
{{T3.M2-M3.ci_low|spct2}} to {{T3.M2-M3.ci_high|spct2}}; r = {{T3.M2-M3.rank_biserial|f2}}). Both effects are
significant after Holm correction, but the decoder accounts for about {{X.decoder_share|pct0}}% of the total gap and the
encoder for about {{X.encoder_share|pct0}}%, and the encoder effect is small in size. H2, which stated that the
decoder difference would be smaller than the full M1–M2 difference, is formally supported; because both effects are
positive, the decomposition itself is the more informative result.

A post hoc analysis, performed after the test results were seen and therefore exploratory, removes the noisy
Background class. Over the remaining nine classes, mIoU was {{X.M1.miou9|pct2}}%, {{X.M2.miou9|pct2}}%, and
{{X.M3.miou9|pct2}}% for M1, M2, and M3, so the M2 − M1 gap shrinks from {{T3.M2-M1.miou_diff|pct2}} to
{{X.diff9.M2-M1|pct2}} points and the decoder effect from {{T3.M3-M1.miou_diff|pct2}} to {{X.diff9.M3-M1|pct2}} points.
DeepLabV3+ therefore remains better without Background, mainly through Road Flooded and Water, but about half of its
headline advantage depends on how the models handle a class whose labels are unreliable.

## 4.4 Computational Efficiency

Table {tab:efficiency} and Fig. {fig:latency} compare the cost of the models. Relative to M1, M2 has
{{X.ratio_M2_M1.parameters_million|x2}} the parameters and {{X.ratio_M2_M1.gflops|x2}} the GFLOPs and is
{{X.ratio_M2_M1.accel_ms_median|x2}} slower on the GPU and {{X.ratio_M2_M1.cpu_ms_median|x2}} slower on the CPU, so H5
is supported. The largest relative cost appears on the CPU, which matters for edge deployment. The M3 control was the
fastest model on the GPU ({{T4.M3.accel_ms_median|f1}} ms, about {{X.M3.fps_accel|f0}} images per second) even though
its GFLOPs are almost identical to those of M1 ({{T4.M3.gflops|f1}} versus {{T4.M1.gflops|f1}}). A plausible
explanation is that the U-Net decoder runs several convolutions at high resolution and is therefore limited by memory
traffic rather than arithmetic, but this was not tested. In this study, M3 offered the best balance of accuracy and
speed, while M2 was the most accurate.

@table efficiency: Model cost (input {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}},
batch 1; median latency; GPU with mixed precision, CPU in single precision; training time mean ± sd over three seeds).
Fastest model highlighted.

@fig latency G7 full: Test mIoU (mean ± sd over seeds) against median GPU and CPU latency.

## 4.5 Qualitative Results and Failure Cases

Fig. {fig:examples} shows predictions for test images chosen automatically at evenly spaced ranks of per-image mIoU.
All models recover the overall layout of buildings, roads, trees, and water, and the differences concentrate on water
boundaries, flooded roads, and small objects. Fig. {fig:failures} shows the five lowest-scoring test images for M2.
Inspection of all failure cases at full resolution showed recurring causes: dense shrubs labelled Grass but predicted
as Tree, because FloodNet has no shrub class; dark, muddy soil predicted as Water; flood water labelled Background;
and one image labelled almost entirely as Water although part of it is lawn, where sun glint on the water surface was
also predicted as Background. Several of these errors are annotation problems rather than model errors, in line with
reports that pixel-level remote-sensing labels are inevitably noisy at class boundaries [@noisyann2025].

@fig examples G6 full: Example test predictions (seed 42) of M1, M2, and M3 with the per-image mIoU.

@fig failures G8_M2 full: The five test images with the lowest mIoU for M2 (seed 42), with the per-image mIoU and its
mean over seeds.

## 4.6 Discussion and Comparison with the Literature

Table {tab:literature} places the results next to published FloodNet numbers. Direct comparison is not possible: the
studies use nine or ten classes, their own or the official split, validation or test images, and input sizes from
224 × 224 to 713 × 713 pixels, and all report a single run. Our ten-class scores on the official test set at
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} pixels are lower than several reported
validation scores, but they are measured on the harder, held-out set with the noisy Background class included. Our
U-Net and DeepLabV3+ results differ by far less than in the single-run comparisons, in which the U-Net baselines were
lower by about eight [@khan] or thirty [@ic2sda2025] points, which suggests that part of the large gaps in earlier
studies comes from protocol differences and run-to-run variation rather than from the architectures themselves
[@akesson].

@table literature: Published FloodNet segmentation results and this study. Numbers are not directly comparable because
classes, splits, evaluation sets, and input sizes differ; the nine-class rows of this study exclude Background
(exploratory, Section 4.3); n/r = not reported.

The contrast with the controlled agricultural study, which found no significant difference between U-Net and
DeepLabV3+ with a shared ResNet-34 encoder [@controlled2026], is informative. Both studies use a shared encoder, three
seeds, and Wilcoxon tests, but the present study tests {{T6.n_images.pixel_fraction_test|int}} paired test images
rather than a small set of tiles, and post-flood scenes contain large water bodies with ambiguous boundaries, where the
multi-scale context of ASPP appears to help. The per-class results support this interpretation, because the gains
concentrate on Water, Road Flooded, and the water-like part of Background, whereas small objects did not benefit from
either architecture. The findings agree with reports that DeepLabV3+ performs well on water segmentation with a fixed
encoder [@mahmoudnia] and that a ResNet-50 backbone is a strong choice for UAS flood delineation [@nhres2025], while the
small encoder effect matches the modest differences reported between architectures in inundation mapping [@kaushik].

The study has limitations. Only two decoders and two encoders were compared, under one loss and one set of
hyperparameters that were not tuned per model. The official labels contain noise, especially in Background, and were
not corrected. Evaluation was done at {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
pixels rather than at the original resolution, latency was measured on a single laptop GPU, and the analysis without
Background is post hoc. Finally, the results cover a single flood event, and cross-domain generalisation remains an
open problem [@aifloodsense2026].

# 5. CONCLUSION

This study compared U-Net with ResNet-34 and DeepLabV3+ with ResNet-50 for {{C.classes.num_classes|int}}-class
segmentation of post-flood UAV imagery under a controlled protocol on the official FloodNet split, with three seeds per
model, a single use of the test set, and paired per-image statistics. DeepLabV3+ with ResNet-50 reached
{{T1.M2.miou_mean|pct2}}% test mIoU against {{T1.M1.miou_mean|pct2}}% for U-Net, a significant gain of
{{T3.M2-M1.miou_diff|pct2}} points. A DeepLabV3+ ResNet-34 control showed that about {{X.decoder_share|pct0}}% of the gain
comes from the decoder and about {{X.encoder_share|pct0}}% from the deeper encoder, and that about half of the headline
gain depends on the noisily labelled Background class.

For practitioners, the DeepLabV3+ decoder is the more valuable choice, and the ResNet-34 variant gives almost the same
accuracy as ResNet-50 at the lowest GPU latency of the three models. Vehicles and pools remained difficult for every
model, which points to small-object handling and cleaner labels as the main levers for further improvement. Future
work should test more architectures and losses under the same protocol, evaluate at full resolution and on other
flood events, and measure latency on embedded UAV hardware.

#! ACKNOWLEDGMENT

The authors thank the creators of the FloodNet dataset for making the images and annotations publicly available.

#! CONFLICTS OF INTEREST

The authors declare no conflicts of interest.

#! DATA AVAILABILITY STATEMENT

The FloodNet-Supervised v1.0 dataset is available from its original providers. The code, configuration files,
per-run results, and the scripts that generate every table and figure in this paper will be made publicly available
on GitHub upon publication.

#! REFERENCES
