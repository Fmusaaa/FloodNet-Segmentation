---
title: "U-Net Versus DeepLabV3+ for Multi-Class Semantic Segmentation of Post-Flood UAV Imagery on FloodNet"
running_title: "U-Net Versus DeepLabV3+ on FloodNet"
authors: "[First Author Name]^1^, [Second Author Name]^1,*^"
affiliations:
  - "¹ [Department Name, University Name, City, Postal Code, Country]"
contact: "E-mail: [first.author@university.edu]  |  *[corresponding.author@university.edu]"
dateline: "Manuscript date: 31 December 2026"
keywords: [DeepLabV3+, FloodNet, semantic segmentation, U-Net, unmanned aerial vehicle]
abstract: >-
  Unmanned aerial vehicle (UAV) imagery acquired after a flood supports rapid damage assessment, but comparisons of
  segmentation architectures on such data usually rely on single training runs and unequal protocols. This study aimed
  to determine whether DeepLabV3+ outperforms U-Net for {{C.classes.num_classes|int}}-class semantic segmentation of
  post-flood imagery and how much of the difference comes from its head rather than its encoder. U-Net ResNet-34,
  DeepLabV3+ ResNet-50, and a DeepLabV3+ ResNet-34 control were trained under one protocol with three seeds each on
  FloodNet ({{E.data.n_total|int}} images; official split of {{T6.n_images.pixel_fraction_train|int}} training,
  {{T6.n_images.pixel_fraction_val|int}} validation, and {{T6.n_images.pixel_fraction_test|int}} test images).
  Differences were tested per image with Wilcoxon signed-rank tests, Holm correction, and bootstrap confidence
  intervals (CIs). DeepLabV3+ ResNet-50 reached a test mean intersection over union (mIoU) of
  {{T1.M2.miou_mean|pct2}}% against {{T1.M1.miou_mean|pct2}}% for U-Net ({{T3.M2-M1.miou_diff|spct2}} points, 95% CI
  {{T3.M2-M1.ci_low|pct2}} to {{T3.M2-M1.ci_high|pct2}}; Holm-adjusted p {{T3.M2-M1.p_holm|p}}). Along the path through
  the control, the head accounted for about {{X.decoder_share|pct0}}% of this gap. In post hoc analyses, the encoder
  effect could not be separated from seed-to-seed variability, and excluding the noisily labelled Background class
  reduced the gap to {{X.diff9.M2-M1|pct2}} points. Median inference time per image on a laptop graphics processing unit
  was {{T4.M1.accel_ms_median|f1}} ms for U-Net, {{T4.M2.accel_ms_median|f1}} ms for DeepLabV3+ ResNet-50, and
  {{T4.M3.accel_ms_median|f1}} ms for the control. On this dataset, the DeepLabV3+ head, not encoder depth, gave the
  robust benefit. The results are limited to one flood event and one official split, so generalisation to other floods
  remains untested.
---

# 1. INTRODUCTION

Floods are among the most frequent and damaging natural hazards, and their impact falls hardest on regions with
little monitoring infrastructure [@nearing]. Satellite-based deep learning now maps flood extent at a global scale
[@misra], and artificial intelligence is increasingly embedded in early-warning and multi-hazard risk systems
[@reichstein]. Satellite observations, however, are often blocked by cloud during the event itself, and their
spatial resolution is too coarse to tell a flooded road from an intact one [@tao; @zhangm]. Machine-learning
alternatives to expensive hydrodynamic models have therefore attracted attention for inundation mapping [@silwal].

Unmanned aerial vehicles (UAVs) close this gap by acquiring centimetre-level imagery shortly after a disaster
[@munawar]. Semantic segmentation labels every pixel, so the flooded area can be measured and located rather than only
detected. Convolutional neural networks (CNNs) for semantic segmentation are the most practical way to turn such
imagery into maps of water, damaged buildings, and blocked roads [@adikari], and the operational setting favours
models that can run close to the sensor, where cloud infrastructure may be unavailable [@hernandez]. FloodNet, a
post-Hurricane Harvey UAV dataset with pixel-level labels for flooded and non-flooded buildings and roads, water,
vehicles, pools, trees, and grass, has become the reference benchmark for this task [@rahnemoonfar], complemented by
datasets such as RescueNet [@rescuenet].

U-Net [@ronneberger] and DeepLabV3+ [@chen2018] are the two most common baselines on FloodNet and on flood imagery in
general, but published comparisons disagree sharply. On FloodNet alone, reported gaps between the two range from about
eight [@khan] to about thirty [@ic2sda2025] points of mean intersection over union (mIoU), with different input sizes, splits,
numbers of classes, and evaluation sets. Some comparisons do not state the encoder [@rahnemoonfar], and those that
hold it constant do not test how much each component contributes, so it is unclear which one is responsible for any
difference. In addition, nearly all of them report
one training run per model, although random effects during training alone can reorder segmentation models
[@akesson].

The most closely related work illustrates both problems. A conference study compared U-Net and DeepLabV3+ on FloodNet
with the same ResNet-50 encoder but reported a single run and validation scores only [@ic2sda2025]. Another trained the
three configurations studied here, U-Net with ResNet-34 and DeepLabV3+ with ResNet-34 and ResNet-50, but on a random
split and without repeated runs or statistical tests [@aydin2026]. A recent
controlled comparison with a shared encoder, three seeds, and Wilcoxon tests found no significant difference between
U-Net and DeepLabV3+ on agricultural UAV tiles [@controlled2026]. On FloodNet, three seeds [@wutao2026] and paired tests
[@preetha] have been reported only separately and for other models. The gap is therefore specific: we found no FloodNet
comparison that combines repeated training, a paired statistical test on the official test set, and a control that separates
the segmentation head from the encoder. The objective of this study is to close this gap by measuring whether, and
through which component, DeepLabV3+ outperforms U-Net on post-flood UAV imagery when every model shares the same data
pipeline, loss, optimiser, schedule, and checkpoint rule, and the test set is used once. Five research questions (RQ1–RQ5) and five
hypotheses (H1–H5) were written in a dated, version-controlled protocol before training and are answered in Section 4:

- **RQ1.** How accurately do U-Net with ResNet-34 (M1) and DeepLabV3+ with ResNet-50 (M2) segment the
  {{C.classes.num_classes|int}} FloodNet classes? This question is descriptive and has no hypothesis.
- **RQ2.** Is the difference between the two models statistically significant? **H1:** M2 reaches at least the mIoU of
  M1, owing to the multi-scale context of atrous spatial pyramid pooling (ASPP) and the larger encoder.
- **RQ3.** How much of the difference comes from the DeepLabV3+ head and how much from the encoder? **H2:** with the same
  ResNet-34 encoder, the head difference (control model M3 versus M1) is smaller than the full difference between M2 and M1.
- **RQ4.** Which classes are the hardest, and which errors are the most frequent? **H3:** U-Net is better on small or thin
  objects, namely vehicles and pools, because of its multi-scale skip connections (road edges, also named when the
  hypothesis was written, have no dedicated metric and are not assessed). **H4:** the hardest classes are vehicles, pools,
  and the flooded classes that must be told apart from their non-flooded counterparts (Building Flooded and Road Flooded).
- **RQ5.** What is the trade-off between accuracy and speed? **H5:** M2 is heavier and slower than M1.

Answering these questions leads to the following contributions.

- A controlled, multi-seed comparison of U-Net with ResNet-34 and DeepLabV3+ with ResNet-50 for
  {{C.classes.num_classes|int}}-class segmentation of the official FloodNet test set, with per-image paired Wilcoxon
  tests, Holm correction, and paired bootstrap confidence intervals.
- A decomposition of the overall gap into a head effect and an encoder effect, obtained with a DeepLabV3+ ResNet-34
  control that starts from the same ImageNet encoder weights as U-Net and uses the same head as DeepLabV3+ ResNet-50.
- A per-class and error analysis that examines how much of the model differences depends on a noisily labelled class,
  together with an accuracy–efficiency comparison (parameters, giga floating-point operations (GFLOPs), and GPU and CPU latency).

The scope is deliberately narrow. The study covers one dataset from one flood event, two decoders, two encoders, and RGB
images at {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} pixels; it proposes no new
architecture and does not test other floods, sensors, or embedded hardware. Section 2 reviews related work and states
the research gap, Section 3 describes the method, Section 4 reports and discusses the results, and Section 5 concludes.

# 2. RELATED WORK

## 2.1 Flood Segmentation from UAV Imagery and FloodNet

FloodNet provides high-resolution UAV images captured after Hurricane Harvey with pixel-level annotations, and its
original baselines reported test mIoU values of 42.61%, 61.53%, and 79.69% for ENet, DeepLabV3+, and PSPNet on nine
classes [@rahnemoonfar]. Other post-disaster UAV datasets have since appeared, including RescueNet [@rescuenet],
AIFloodSense, which covers flood events in many countries to address the limited geographic diversity of earlier
datasets [@aifloodsense2026], DeepFlood, which combines aerial and synthetic aperture radar (SAR) data and highlights flooded vegetation as one of the
hardest categories [@fawakherji], BlessemFlood21 for river flood water [@polushko], and aerial imagery collected after
Hurricane Helene for debris estimation [@debris2025]. FloodNet has also been used for image-level classification of
flooded scenes [@floodclass2023] and for multi-class building damage prediction with semi-supervised transformers
[@semisupdamage2023].

For semantic segmentation on FloodNet, Khan and Basalamah compared a multi-scale U-shaped model with U-Net, DeepLabV3+,
and PSPNet on nine classes with a 70/30 train/validation split [@khan], and SegFormer outperformed UNet, SegNet, PSPNet, and DeepLabV3+ on FloodNet
and RescueNet [@icrai2023]. Transformer-based models have reported validation mIoU of 75.1% (SwinSegFormer)
[@shaheen] and 84.1% (a Swin Transformer with DenseCRF and test-time augmentation at 224 × 224 pixels) [@preetha],
while a semi-supervised UNet++ reached about 77% validation mIoU on the ten-class task [@floodlens2026]. Metaheuristic
hyperparameter optimisation of a hybrid U-Net has been proposed to reduce missed small objects and confusion between
flooded and non-flooded classes [@ingarss2025], and the comparison of U-Net and DeepLabV3+ with a ResNet-50 encoder reported validation mIoU of 37.7%
and 67.8% from a single run [@ic2sda2025]. Hernández et al. compared PSPNet, DeepLabV3, and U-Net with the same three
encoders and measured inference on edge devices [@hernandez]. Aydin et al. obtained mIoU of 54.99% for U-Net with
ResNet-34, 68.87% for DeepLabV3+ with ResNet-34, and 64.46% for DeepLabV3+ with ResNet-50 on a random 70/15/15 split
[@aydin2026]. Wu and Tao evaluated a rotation-robust transformer on the official test set with three seeds and reported no
significance tests [@wutao2026]. Related UAV flood studies address unsupervised colour-based segmentation
[@simantiris], prompt-based interactive segmentation when annotations are scarce [@shi], segmentation of affected
objects such as flooded roads and buildings [@sui], multi-scale transformer attention for cluttered scenes
[@charandabi], and binary flood segmentation with attention U-Net [@aini]. A fusion network for SAR and digital elevation model (DEM)
data that is also named FloodNet [@lgrsfloodnet2025] is unrelated to the dataset used here.

## 2.2 U-Net and DeepLab Families on Flood and Water Data

U-Net is an encoder–decoder network whose skip connections pass high-resolution features to the decoder
[@ronneberger], and its modular design has made it the most widely used segmentation architecture [@azad2024].
DeepLab introduced atrous convolution, which spaces the filter taps apart to enlarge the receptive field without
reducing resolution, and ASPP, which applies several atrous rates in parallel to capture multi-scale context
[@chen2017deeplab]; DeepLabV3+ adds a light decoder with separable convolutions [@chen2018]. In aerial imagery,
DeepLabV3+ benefits from ASPP but loses detail during upsampling [@lgrsdlv3], which motivates attention-based
variants [@wangyan]. Both families usually rely on residual encoders [@he2016], and ensembles of U-Nets with different
backbones have been applied to remote-sensing data including UAV images [@unetensemble2024]. UAV scenes contain
objects at very different scales, so naive fusion of low- and high-level features reduces precision [@uavseg2025];
class imbalance, small objects, and complex boundaries make the task harder [@mambauav2024], and downsampling or
cropping high-resolution images sacrifices either detail or global context [@ovssuav2025]. Real-time designs such as a
UNet-ResNet18 with global–local attention target deployment on UAV platforms [@glia2025]. Broader surveys and
comparisons cover remote-sensing segmentation [@huang], learning from few labelled samples [@yua], and transformers
versus CNNs for land cover [@chenm].

Direct comparisons on flood and water data do not agree on a winner. UNet with an EfficientNet encoder outperformed
SegNet and DeepLabV3+ for flood segmentation [@karci], and ResNet-50 was the best DeepLabV3+ backbone for flood delineation from unmanned aerial
system (UAS) imagery [@nhres2025]. With
a shared ResNet-34 encoder and identical protocols, DeepLabV3+ was the best of four architectures for water-body
segmentation [@mahmoudnia]. River-water segmentation is complicated by sky reflections and varied water colour
[@moghimi]; a fine-tuned Segment Anything Model (SAM) has outperformed U-Net on aerial flood mapping [@shokati]; and in inundation mapping the best
geospatial foundation model improved on U-Net by only about 4% in cross-validation [@kaushik]. On Sentinel-2 rice mapping,
DeepLabV3 was more accurate than U-Net and a Swin Transformer was best [@ricecomp2023], whereas on NovaSAR-1 and Sentinel-1
SAR flood data U-Net slightly outperformed PSPNet and DeepLabV3 [@andrew] and outperformed DeepLabV3 and Mask R-CNN [@toma],
although SAR backscatter differs from RGB drone imagery. The closest protocol to ours is a
controlled comparison of U-Net, DeepLabV3, and DeepLabV3+ with the same ResNet-34 encoder, a fixed split, three seeds,
and Wilcoxon tests on agricultural UAV tiles; it found no significant difference between architectures under
cross-entropy, and U-Net was the least stable across seeds when class rebalancing was applied [@controlled2026].

## 2.3 Class Imbalance and Evaluation Practice

Segmentation losses are mostly based on cross-entropy, Dice, or their combination, and they differ in robustness to
class imbalance [@yeung2022]. The Dice loss was introduced to counter the imbalance between foreground and background
[@milletari], and recent surveys pair losses with metrics and multi-loss designs for imbalanced data [@terven2025].
In remote sensing, class imbalance and incomplete annotation, where unlabelled objects become negatives, damage
training [@imbalancers2026], and pixel-level annotations inevitably contain noise, especially at class boundaries
[@noisyann2025]. On evaluation, consensus recommendations favour intersection over union (IoU) and Dice for semantic segmentation and call for
confidence intervals on metrics [@maierhein2024] (the formulas used here are given in Section 3.2), a Delphi study catalogues pitfalls in metric choice [@reinke2024],
and guidelines describe how to choose statistical tests when comparing models [@rainio]. Training randomness alone,
studied over 50 seeds of nnU-Net, makes single-run comparisons unreliable [@akesson], and benchmarking of lightweight
segmentation models has started to report several seeds together with latency [@edgebench2026].

## 2.4 Research Gap

Table {tab:prior} summarises the studies closest to this one: ten that report segmentation results on FloodNet and two
controlled comparisons with a shared encoder on other imagery.

@table prior: Closest previous studies: method, data, main result, and limitation. For studies of which only the abstract
could be read, the limitation is restricted to what the abstract shows. Scores are not directly comparable because
classes, splits, and input sizes differ.

Three gaps follow from Table {tab:prior} and the review above. First, U-Net versus DeepLabV3+ comparisons on FloodNet use different splits,
class sets, input sizes, and evaluation sets, and none reports multiple seeds or a paired statistical test on the
official test set. Both elements exist on FloodNet, but separately and for other models: three seeds for a rotation-robust
transformer [@wutao2026], and paired per-image tests for a Swin Transformer on the validation set, where the baseline scores
were taken from other papers [@preetha]. Second, several comparisons hold the encoder constant
[@hernandez; @ic2sda2025; @aydin2026], and one of them includes the three configurations studied here [@aydin2026], but
none quantifies how much of the difference comes from the head and how much from the encoder, or whether either part exceeds
the variability between training runs. Third, some studies report model cost [@hernandez; @wutao2026], but not together with
a statistically tested comparison of U-Net and DeepLabV3+ on the official split. The present study addresses these gaps by combining a
shared encoder and an identical protocol with repeated seeds, paired tests on the official test set, and model cost. Its
novelty lies in this combination, not in any single element. To the best of our knowledge, it is the first FloodNet study
to combine a multi-seed
paired comparison on the official test set, a head-versus-encoder decomposition, and an efficiency analysis.

# 3. METHODOLOGY

## 3.1 Framework Overview

Fig. {fig:pipeline} summarises the framework. Images and masks from the official FloodNet split are resized once and
cached, the training images are augmented on the fly, and each model is trained three times with different seeds.
The checkpoint with the highest validation mIoU is kept, and only these checkpoints are evaluated once on the full
test images. The bottom part of Fig. {fig:pipeline} shows the comparison design. M1 (U-Net with ResNet-34) and M2
(DeepLabV3+ with ResNet-50) are the two main models. M3 (DeepLabV3+ with ResNet-34) is a control that shares its
encoder weights with M1 and its head with M2. M3 − M1 therefore estimates the effect of replacing the U-Net decoder
with the DeepLabV3+ head, M2 − M3 the effect of the deeper encoder, and the two sum to M2 − M1 by construction. This
decomposition follows one path (M1 → M3 → M2): because no U-Net with ResNet-50 was trained, the interaction between
decoder and encoder is not estimated, and the shares could differ along the other path.

@fig pipeline G1 full: Overview of the study. (a) Data, training, and evaluation pipeline; all values are read from
the configuration files. (b) Controlled comparison design: the M3 control shares its encoder weights with M1 and its
head with M2.

All three models were built with the segmentation-models-pytorch library [@smp] on PyTorch [@paszke], with encoders
initialised from ImageNet weights [@deng2009]. The U-Net decoder has five upsampling stages with channel widths of
{{C.models.m1_unet_r34.arch_params.decoder_channels|list}} and skip connections from the four encoder stages at strides 2 to 16.
Both DeepLabV3+ models use an output stride of {{C.models.m2_deeplab_r50.arch_params.encoder_output_stride|int}}, a
separable ASPP with {{C.models.m2_deeplab_r50.arch_params.decoder_channels|int}} channels, one low-level skip at stride
4, and a final ×{{C.models.m2_deeplab_r50.arch_params.upsampling|int}} upsampling. The ASPP dilation rates are the
library defaults ({{C.models.m2_deeplab_r50.arch_params.decoder_atrous_rates|list}}) rather than the rates of 6, 12, and
18 used by DeepLabV3+ at this output stride [@chen2018]. To reach this output stride, the last
ResNet stage of the DeepLabV3+ models uses dilated convolutions instead of a stride of 2, so M3 starts from the same
ImageNet weights as M1 but its encoder needs {{E.latency.M3.gflops_encoder|f0}} instead of
{{E.latency.M1.gflops_encoder|f0}} GFLOPs. The M3 − M1 contrast therefore covers the whole DeepLabV3+ head (output
stride, separable ASPP, and a single low-level skip) rather than the decoder layers alone. This head is smaller than
the U-Net decoder (M3 has {{T4.M3.parameters_million|f2}} M parameters in total against {{T4.M1.parameters_million|f2}} M for M1,
whose encoder weights are identical), so its gain does not come from additional parameters, although the contrast includes the
higher-resolution deep features of the dilated encoder. M2 and M3 share all head settings and differ
only in the encoder; the ASPP input width follows the encoder. The ASPP rates also interact with the training crop:
with {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}} crops the ASPP input during training was only
{{E.aspp_taps.feature_train_h|int}} × {{E.aspp_taps.feature_train_w|int}}, so every off-centre tap of the
rate-{{E.aspp_taps.max_rate|int}} branch fell into zero padding, the branch acted as a 1 × 1 convolution, and its
off-centre weights kept their initial values (correlation with the initialisation, rounded:
{{E.aspp_zeroed_val.corr_min_all|f3}}). At the evaluation size (an ASPP input of {{E.aspp_taps.feature_eval_w|int}} ×
{{E.aspp_taps.feature_eval_h|int}}), {{E.aspp_taps.eval_rmax|pct0}}% of these taps cover image content.

## 3.2 Loss Function and Metric Formulation

All models minimise the sum of a pixel-wise cross-entropy (CE) term and a soft Dice term, as given in {eq:loss}, with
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

Evaluation follows {eq:iou} to {eq:pa}, where TP_{c}, FP_{c}, and FN_{c} are the true-positive, false-positive, and
false-negative pixel counts of class c accumulated over all test images and C = {{C.classes.num_classes|int}} is the
number of classes. The primary metric is the mean IoU in {eq:miou}.

@eq iou: IoU_{c} = TP_{c} / (TP_{c} + FP_{c} + FN_{c})

@eq miou: mIoU = (1/C) Σ_{c=1}^{C} IoU_{c}

Precision in {eq:prec} is the share of pixels predicted as class c that are correct, recall in {eq:rec} is the share of
the pixels of class c that are found, and the F1 score in {eq:f1} is their harmonic mean.

@eq prec: Precision_{c} = TP_{c} / (TP_{c} + FP_{c})

@eq rec: Recall_{c} = TP_{c} / (TP_{c} + FN_{c})

@eq f1: F1_{c} = 2 Precision_{c} Recall_{c} / (Precision_{c} + Recall_{c}) = 2TP_{c} / (2TP_{c} + FP_{c} + FN_{c})

For segmentation, F1 is identical to the Dice score, so the macro-averaged F1 equals mDice, and the macro-averaged recall
equals the mean class accuracy. All averages over classes are unweighted (macro). Pixel accuracy is given in {eq:pa},
where N_{px} is the number of labelled test pixels.

@eq pa: PA = (Σ_{c=1}^{C} TP_{c}) / N_{px}

## 3.3 Dataset

FloodNet-Supervised v1.0 [@rahnemoonfar] (https://github.com/BinaLab/FloodNet-Supervised_v1.0) contains
{{E.data.n_total|int}} UAV images with {{C.classes.num_classes|int}} classes,
{{E.data.n_main|int}} of {{E.data.main_size|str}} pixels and {{E.data.n_other|int}} of {{E.data.other_size|str}}
pixels. According to the dataset paper, the images were collected by emergency responders with DJI Mavic Pro
quadcopters between 30 August and 4 September 2017, after Hurricane Harvey, over Fort Bend County, Texas, and other
affected areas, and all flights were flown at 200 feet (about 61 m) above ground level [@rahnemoonfar]. The official split, which was kept unchanged, has {{T6.n_images.pixel_fraction_train|int}} training,
{{T6.n_images.pixel_fraction_val|int}} validation, and {{T6.n_images.pixel_fraction_test|int}} test images. Class
identifiers were verified against the official colour masks rather than taken from the documentation, which lists the
classes without their numeric codes. The data are strongly imbalanced (Fig. {fig:classes}): Grass covers
{{T6.Grass.pixel_fraction_test|pct1}}% of the test pixels, whereas Vehicle and Pool cover only
{{T6.Vehicle.pixel_fraction_test|pct2}}% and {{T6.Pool.pixel_fraction_test|pct2}}%.

@fig classes G2 full: Pixel share of each class in the training, validation, and test splits (log scale).

The ground truth is the set of masks released with the dataset; no label was created or changed in this study. The masks
were annotated on the V7 Darwin platform in an iterative process with a two-level quality check over each class, which
took about one hour per image on average, and a building counts as flooded when at least one of its sides touches flood
water [@rahnemoonfar]. The paper does not state who the annotators were or report an inter-annotator agreement. It
describes 3,200 images with nine classes, whereas the supervised release used here contains {{E.data.n_total|int}} images
and adds Background as a tenth label without defining it.

The dataset is publicly released under the Community Data License Agreement (Permissive). This study collected no new
images and involved no human participants, so informed consent did not apply, and no attempt was made to identify persons,
vehicles, or properties in the images.

Three properties of the data matter for interpretation. First, visual inspection during data checking found regions
labelled Background that appear to be flood water. The labels were neither audited systematically nor corrected, so
that the results remain comparable with the literature, and the Background IoU is interpreted with care; Background
occurs in only {{E.no_bg.n_test_images_with_class|int}} of the {{T6.n_images.pixel_fraction_test|int}} test images. Second, some images carry an exchangeable image file format (EXIF) orientation tag, and their masks align with
the images only after the rotation is applied, so every image is read with EXIF rotation. Third, the official split
assigns individual frames rather than flights, so neighbouring frames of one flight fall into different splits:
{{E.leakage.n_adjacent|int}} of the {{T6.n_images.pixel_fraction_test|int}} test images have a training image whose
frame number differs by {{E.leakage.frame_adjacency|int}}. A {{E.leakage.hash_bits|int}}-bit perceptual hash finds
{{E.leakage.thresholds.t1.n_removed|int}} test images with a training near-duplicate at a Hamming distance of at most
{{E.leakage.thresholds.t1.bits|int}} bits and {{E.leakage.thresholds.t2.n_removed|int}} at most
{{E.leakage.thresholds.t2.bits|int}} bits. The official split was kept for comparability, and both issues are examined
in Section 4.5. Images were resized to {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
pixels with area interpolation and masks with nearest-neighbour interpolation, which trades fine detail for global
context and memory [@ovssuav2025]; for the {{E.data.other_size|str}} images this also compresses the width by
{{E.data.width_compression_other|pct0}}% relative to the height, identically for all models. All metrics are computed at
this resolution against the resized masks, and a check at the original resolution is given in Section 4.5.

## 3.4 Evaluation Metrics and Statistical Analysis

The primary metric is test mIoU, computed per run from the confusion matrix pooled over all test images and then
averaged over the three seeds (reported as mean ± standard deviation). Secondary metrics are macro-averaged precision,
recall, and F1 (mDice), pixel accuracy, and the per-class IoU, precision, recall, and F1, consistent with current recommendations [@maierhein2024; @reinke2024]. Precision was
added to the report after the test evaluation, without a second evaluation, because it follows from the stored
confusion matrices; no hypothesis or model choice depends on it. For each
model, a 95% confidence interval (CI) of mIoU was obtained with a percentile bootstrap over test images
({{C.base.stats.bootstrap_resamples|int}} resamples). The same resamples were used for all models, so the CI of a
difference is paired. The mIoU of a single image averages the IoU over the classes that occur in its ground truth or
in its prediction, so a class predicted but absent from the ground truth counts as an IoU of zero, and classes absent
from both are skipped. The pooled and per-image mIoU are therefore different quantities: the bootstrap CI refers to the
pooled mIoU of Table {tab:main}, whereas the Wilcoxon test asks whether one model scores higher on a typical test
image.

Models were compared per image. For each test image, the mIoU of the image was averaged over seeds, and the paired
differences were tested with the two-sided Wilcoxon signed-rank test [@wilcoxon], dropping zero differences. The three
planned comparisons (M2 − M1, M3 − M1, and M2 − M3) were corrected with the Holm procedure [@holm] at
α = {{C.base.stats.alpha|f2}}. K-fold cross-validation was not used, because the official split is fixed and shared with
the literature; the uncertainty was instead estimated by repeating the training with three seeds and by resampling the
test images. The effect size is the matched-pairs rank-biserial correlation in {eq:rb}, where W^{+} and
W^{−} are the rank sums of positive and negative differences [@kerby]. Because scores were averaged over seeds before
testing, the Wilcoxon tests and the image bootstrap treat the trained networks as fixed and generalise over test
images, not over training runs; seed-to-seed variation is examined separately in Section 4.3.

@eq rb: r = (W^{+} − W^{−}) / (W^{+} + W^{−})

Efficiency was measured as the number of parameters, GFLOPs (one multiply–accumulate counted as two FLOPs), and median
latency for one {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} image
({{S.warmup_iters|int}} warm-up and {{S.timed_iters|int}} timed iterations) on the GPU with mixed precision and on the
CPU in single precision with {{S.cpu_threads|int}} threads. Only the forward pass was timed: loading the model, reading
and normalising the image, and saving the prediction are excluded. The number of frames per second (FPS) is 1,000 divided
by the median latency in milliseconds. The research questions and hypotheses stated in Section 1 and the statistical
plan were recorded in the project protocol before training (repository commit 585d596, 14 December 2026). The
operational rule for answering each hypothesis was written after training, when validation scores were known, but
before the test set was first evaluated (commit e3c0fd1, 15 December 2026). The protocol was not lodged with an
external registry.

## 3.5 Experimental Setup

Table {tab:setup} lists the hardware, software, and hyperparameters, which are identical for all models. Training used
random {{C.base.train.crop_size|f0}} × {{C.base.train.crop_size|f0}} crops from rescaled images with flips, 90°
rotations, colour jitter, and Gaussian blur; validation and test images were not augmented, and all images were
normalised with the ImageNet channel statistics of the pretrained encoders. All layers, including the encoders, were
fine-tuned. The optimiser was AdamW [@loshchilov] with a linear warm-up followed by
cosine annealing, and training stopped after {{C.base.train.max_epochs|int}} epochs or when validation mIoU had not
improved for {{C.base.train.early_stopping.patience|int}} epochs. Seeds {{C.base.experiment.seeds|list}} were used for
every model, giving nine runs and a total training time of {{T0.total_train_hours|f1}} hours. Because of limited GPU
memory, each batch held {{C.base.train.batch_size|int}} crops without gradient accumulation, and all BatchNorm layers
were trained with these small-batch statistics. At inference, each pixel was assigned the class with the highest softmax
probability, without a confidence threshold, test-time augmentation, or post-processing.

The models were compared in five test scenarios, each with the same images, seeds, and settings for every model: (i) the
main comparison on the {{T6.n_images.pixel_fraction_test|int}} test images (Section 4.1); (ii) the per-class comparison
and confusion analysis (Section 4.2); (iii) the control comparison that separates head and encoder (Section 4.3); (iv)
computational efficiency on GPU and CPU (Section 4.4); and (v) exploratory checks of sensitivity to near-duplicate images,
image resolution, and the ASPP configuration (Section 4.5).

@table setup: Hardware, software, and training configuration (identical for M1, M2, and M3).

# 4. RESULTS AND DISCUSSION

## 4.1 Main Comparison

Table {tab:main} reports the test results. M2 achieved the highest mIoU, {{T1.M2.miou_mean|pct2}} ± {{T1.M2.miou_sd|pct2}}%,
followed by the M3 control with {{T1.M3.miou_mean|pct2}} ± {{T1.M3.miou_sd|pct2}}% and M1 with
{{T1.M1.miou_mean|pct2}} ± {{T1.M1.miou_sd|pct2}}%. The same order holds for precision, recall, F1 (mDice), and pixel
accuracy, and the standard deviations of mIoU across seeds are about one point for every model. Test mIoU was
{{X.M1.val_minus_test|pct1}}, {{X.M2.val_minus_test|pct1}}, and {{X.M3.val_minus_test|pct1}} points below the best
validation mIoU for M1, M2, and M3, respectively, with the same model ranking on both splits. M2 gained more in recall ({{P.M1.recall_mean|pct2}}% to
{{P.M2.recall_mean|pct2}}%) than in precision ({{P.M1.precision_mean|pct2}}% to {{P.M2.precision_mean|pct2}}%), so it mainly
missed fewer pixels of each class. The training curves in
Fig. {fig:curves} show that all runs reached a plateau: in every run, the best validation mIoU rose by at most
{{E.convergence.max_gain|pct2}} points over the last {{E.convergence.window|int}} epochs; early stopping ended {{T0.M1.early_stopped|int}},
{{T0.M2.early_stopped|int}}, and {{T0.M3.early_stopped|int}} of the three runs of M1, M2, and M3.

@table main: Test results on FloodNet ({{T6.n_images.pixel_fraction_test|int}} images, {{C.classes.num_classes|int}}
classes; mean ± sd over three seeds; CI = 95% paired bootstrap; precision, recall, and F1 are macro averages). Best model
highlighted.

@fig curves G5 full: Training loss, validation loss, and validation mIoU per epoch for every run; markers show the
selected (best validation mIoU) epoch.

The statistical tests in Table {tab:stats} show that the differences are unlikely to arise from the particular test
images. M2 improved on M1 by
{{T3.M2-M1.miou_diff|spct2}} points (95% CI {{T3.M2-M1.ci_low|spct2}} to {{T3.M2-M1.ci_high|spct2}}) and had a higher
mIoU on {{T3.M2-M1.wins_b|int}} of the {{T6.n_images.pixel_fraction_test|int}} test images, against
{{T3.M2-M1.wins_a|int}} where M1 was better (Holm-adjusted p {{T3.M2-M1.p_holm|p}}, r = {{T3.M2-M1.rank_biserial|f2}}).
H1, which predicted that DeepLabV3+ with ResNet-50 would match or exceed U-Net with ResNet-34, is therefore supported.
When seed-to-seed variation is resampled as well (post hoc, Section 4.3), the CI of M2 − M1 widens to
{{E.hierarchical.M2-M1.ci_low|spct2}} to {{E.hierarchical.M2-M1.ci_high|spct2}} points but still excludes zero.

@table stats: Paired comparisons on the test images. Δ mIoU and its CI (95% paired bootstrap) refer to the pooled mIoU
of Table {tab:main}; wins/losses/ties, p (Wilcoxon signed-rank test, Holm correction over three comparisons), and r
refer to per-image mIoU averaged over seeds; pp = percentage points. Differences are computed from unrounded values
and may differ by 0.01 from differences of the rounded entries in Table {tab:main}.

## 4.2 Per-Class Performance and Confusion

Table {tab:perclass} and Fig. {fig:classiou} break the result down by class. The largest gain of M2 over M1 is in
Background ({{T2.Background.M2_minus_M1_diff|spct1}} points), followed by Road Flooded
({{T2.Road Flooded.M2_minus_M1_diff|spct1}}) and Water ({{T2.Water.M2_minus_M1_diff|spct1}}). Vehicle improved slightly
({{T2.Vehicle.M2_minus_M1_diff|spct1}}), whereas U-Net was slightly better on Pool
({{T2.Pool.M2_minus_M1_diff|spct1}}). For the remaining well-defined classes, Building Flooded, Building Non-Flooded,
Road Non-Flooded, Tree, and Grass, the three models are within two points of each other. H3, which expected U-Net
to be better on small objects because of its multi-scale skip connections, is therefore only partly supported: the
advantage appears for Pool but not for Vehicle, and both differences are small. With the encoder held constant
(M3 − M1), Pool again favours U-Net ({{T2.Pool.M3_minus_M1_diff|spct1}} points, 95% CI
{{T2.Pool.M3_minus_M1_ci_low|spct1}} to {{T2.Pool.M3_minus_M1_ci_high|spct1}}) and Vehicle shows no clear difference
({{T2.Vehicle.M3_minus_M1_diff|spct1}}, CI {{T2.Vehicle.M3_minus_M1_ci_low|spct1}} to
{{T2.Vehicle.M3_minus_M1_ci_high|spct1}}).

@table perclass: Per-class test IoU (mean over three seeds), test pixel share, and the M2 − M1 and M3 − M1 differences
with their 95% paired bootstrap CIs (descriptive, not corrected for multiplicity). The best model per class is in
bold.

@fig classiou G3 full: Per-class test IoU of the three models (mean of three seeds ± sd).

Table {tab:prf} separates the two kinds of error. For Road Flooded, the gain of M2 comes from recall
({{P.M1.Road Flooded.recall|pct1}}% to {{P.M2.Road Flooded.recall|pct1}}%), while precision is almost unchanged
({{P.M1.Road Flooded.precision|pct1}}% versus {{P.M2.Road Flooded.precision|pct1}}%): M1 misses flooded road pixels that both
DeepLabV3+ models find. Vehicle shows the opposite pattern within every model, with a recall of about
{{P.M3.Vehicle.recall|pct0}}% but a precision of only {{P.M1.Vehicle.precision|pct0}}–{{P.M2.Vehicle.precision|pct0}}%, so
the models find most vehicle pixels but also label other pixels as vehicle. Background is low on both measures
for every model, and M1 finds only {{P.M1.Background.recall|pct1}}% of its pixels.

@table prf: Per-class test precision (P), recall (R), and F1 in percent for the three models (mean over three seeds).

The confusion matrices in Fig. {fig:confusion} show where the Background gap comes from. M1 assigned
{{T2b.M1.Background.Water|pct0}}% of the Background pixels to Water and {{T2b.M1.Background.Grass|pct0}}% to Grass,
against {{T2b.M2.Background.Water|pct0}}% and {{T2b.M2.Background.Grass|pct0}}% for M2. Some regions labelled
Background look like flood water, so part of the Water assignments is plausibly label noise. Label noise does not
explain the assignments to Grass, however, and because the Background labels were not audited, the share of the low
Background IoU of M1 ({{T2.Background.M1_iou_mean|pct1}}%) that is caused by label noise is unknown. M1 also
labelled {{T2b.M1.Road Flooded.Water|pct0}}% of flooded-road pixels as Water. Leakage between the flooded and
non-flooded groups was small for all models: {{L.M1.f2n|pct1}}% of flooded pixels were predicted as non-flooded by M1,
{{L.M2.f2n|pct1}}% by M2, and {{L.M3.f2n|pct1}}% by M3. With Background, Road Flooded, Vehicle, and Pool as the four
hardest classes, H4 is partly supported: Building Flooded was not among the hardest classes.

@fig confusion G4 full: Row-normalised test confusion matrices for M1, M2, and M3 (pixel counts summed over the three
seeds).

## 4.3 DeepLabV3+ Head Versus Encoder Depth

The control model separates the two components of the main gap (Table {tab:stats}). Replacing the U-Net decoder with
the DeepLabV3+ head while keeping ResNet-34 (M3 − M1) raised mIoU by {{T3.M3-M1.miou_diff|spct2}} points (95% CI
{{T3.M3-M1.ci_low|spct2}} to {{T3.M3-M1.ci_high|spct2}}; r = {{T3.M3-M1.rank_biserial|f2}}). Replacing ResNet-34 with
ResNet-50 under the same DeepLabV3+ head (M2 − M3) added {{T3.M2-M3.miou_diff|spct2}} points (95% CI
{{T3.M2-M3.ci_low|spct2}} to {{T3.M2-M3.ci_high|spct2}}; r = {{T3.M2-M3.rank_biserial|f2}}). Over test images both
effects are significant after Holm correction; along this path the head accounts for about {{X.decoder_share|pct0}}%
of the total gap (95% CI {{E.hierarchical.decoder_share_image_only.ci_low|pct0}}% to
{{E.hierarchical.decoder_share_image_only.ci_high|pct0}}% over test images; {{E.hierarchical.decoder_share.ci_low|pct0}}% to
{{E.hierarchical.decoder_share.ci_high|pct0}}% when seeds are also resampled) and the encoder for about {{X.encoder_share|pct0}}%. H2,
which stated that the decoder difference would be smaller than the full M1–M2 difference, is supported under its
pre-specified rule; because the head effect is positive, however, H2 is equivalent to a positive encoder effect and
adds no information beyond the M2 − M3 comparison.

Three exploratory analyses, performed after the test results were seen, qualify this picture. First, when the three
seeds of each model are resampled together with the test images (hierarchical bootstrap), the head effect remains
clearly positive (95% CI {{E.hierarchical.M3-M1.ci_low|spct2}} to {{E.hierarchical.M3-M1.ci_high|spct2}} points), but
the encoder effect does not ({{E.hierarchical.M2-M3.ci_low|spct2}} to {{E.hierarchical.M2-M3.ci_high|spct2}}), so with
three seeds the encoder gain cannot be separated from training variability. Second, the per-image head advantage
depends on the per-image class rule. When per-image mIoU is restricted to the classes present in the ground truth,
M2 − M1 and M2 − M3 remain significant (both Holm-adjusted p {{E.gt_only.tests.M2-M1.p_holm|p}}), but M3 − M1 does not (p {{E.gt_only.tests.M3-M1.p_holm|p}}). M1 predicted at least
one class absent from the image in {{E.gt_only.images_with_spurious_class.M1|f0}} test images on average, against
{{E.gt_only.images_with_spurious_class.M3|f0}} for M3, so on a typical image the head helps mainly by avoiding such
spurious classes.

Third, removing the noisy Background class leaves nine classes. Over the remaining nine classes, mIoU was {{X.M1.miou9|pct2}}%, {{X.M2.miou9|pct2}}%, and
{{X.M3.miou9|pct2}}% for M1, M2, and M3, so the M2 − M1 gap shrinks from {{T3.M2-M1.miou_diff|pct2}} to
{{X.diff9.M2-M1|pct2}} points (95% CI {{E.no_bg.pooled.M2-M1.ci_low|spct2}} to {{E.no_bg.pooled.M2-M1.ci_high|spct2}})
and the head effect from {{T3.M3-M1.miou_diff|pct2}} to {{X.diff9.M3-M1|pct2}} points (CI
{{E.no_bg.pooled.M3-M1.ci_low|spct2}} to {{E.no_bg.pooled.M3-M1.ci_high|spct2}}). All three per-image comparisons
remain significant without Background (all Holm-adjusted p {{E.no_bg.tests.M2-M3.p_holm|p}}). DeepLabV3+
therefore remains better without Background, mainly through Water (head effect {{T2.Water.M3_minus_M1_diff|spct1}}
points, 95% CI {{T2.Water.M3_minus_M1_ci_low|spct1}} to {{T2.Water.M3_minus_M1_ci_high|spct1}}) and, less certainly,
Road Flooded ({{T2.Road Flooded.M3_minus_M1_diff|spct1}}, CI {{T2.Road Flooded.M3_minus_M1_ci_low|spct1}} to
{{T2.Road Flooded.M3_minus_M1_ci_high|spct1}}), but more than half of its headline advantage is tied to Background:
removing the class shrinks the M2 − M1 gap by {{X.bg_share_of_gain|pct0}}%.

## 4.4 Computational Efficiency

Table {tab:efficiency} and Fig. {fig:latency} compare the cost of the models. Relative to M1, M2 has
{{X.ratio_M2_M1.parameters_million|x2}} the parameters and {{X.ratio_M2_M1.gflops|x2}} the GFLOPs and is
{{X.ratio_M2_M1.accel_ms_median|x2}} slower on the GPU and {{X.ratio_M2_M1.cpu_ms_median|x2}} slower on the CPU, so H5
is supported. The largest relative cost appears on the CPU, which matters for edge deployment: M2 processes
{{X.M2.fps_cpu|f1}} images per second there, against {{X.M1.fps_cpu|f1}} for M1 and {{X.M3.fps_cpu|f1}} for M3. The M3 control was the
fastest model on the GPU ({{T4.M3.accel_ms_median|f1}} ms, about {{X.M3.fps_accel|f0}} images per second) even though
its GFLOPs are almost identical to those of M1 ({{T4.M3.gflops|f1}} versus {{T4.M1.gflops|f1}}). An exploratory
profile (random weights, batch 1, mixed precision) shows that the equal totals are a coincidence. The dilated
encoder of M3 needs {{E.latency.M3.gflops_encoder|f0}} GFLOPs against {{E.latency.M1.gflops_encoder|f0}} for the
encoder of M1 and took {{E.latency.M3.encoder_ms|f1}} against {{E.latency.M1.encoder_ms|f1}} ms, whereas the DeepLabV3+
head needs {{E.latency.M3.gflops_decoder|f0}} GFLOPs against {{E.latency.M1.gflops_decoder|f0}} for the U-Net decoder.
The U-Net decoder accounted for {{E.latency.M1.decoder_share|pct0}}% of the M1 inference time but only
{{E.latency.M1.gflops_decoder_share|pct0}}% of its GFLOPs; since its final stages apply narrow convolutions at half and
full resolution, this is consistent with memory-bound execution, although hardware counters were not measured. In this study, M3 offered the best balance of accuracy and
speed, while M2 was the most accurate.

@table efficiency: Model cost (input {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}},
batch 1; median latency of the forward pass, excluding model loading and image reading; GPU with mixed precision, CPU in
single precision; FPS = 1,000 / latency; training time mean ± sd over three seeds).
Fastest model highlighted.

@fig latency G7 full: Test mIoU (mean ± sd over seeds) against median GPU and CPU latency.

## 4.5 Exploratory Sensitivity Analyses

Three further checks, also performed after the test results were seen and not used to select any model or setting, address the data and
the configuration. Near-duplicates: excluding the {{E.leakage.thresholds.t1.n_removed|int}}
({{E.leakage.thresholds.t2.n_removed|int}}) test images with a training near-duplicate kept M2 − M1 at
{{E.leakage.thresholds.t1.pooled.M2-M1.diff|spct2}} ({{E.leakage.thresholds.t2.pooled.M2-M1.diff|spct2}}) points with
r = {{E.leakage.thresholds.t1.tests.M2-M1.rank_biserial|f2}} ({{E.leakage.thresholds.t2.tests.M2-M1.rank_biserial|f2}}), and all three Holm-corrected comparisons remained
significant. Test images with a frame-adjacent training image did not score higher: their mean per-image mIoU was
lower than that of the other images for every model (M2: {{E.leakage.mean_image_miou_adjacent.M2|pct1}}% versus
{{E.leakage.mean_image_miou_not_adjacent.M2|pct1}}%). On the {{E.leakage.not_adjacent.n_kept|int}} test images without
such a neighbour, the per-image comparisons kept their direction and significance, but the pooled differences shrank
(M2 − M1 {{E.leakage.not_adjacent.pooled.M2-M1.diff|spct2}} points) and their bootstrap intervals included zero.

Original resolution: re-scoring the saved predictions against the original masks (nearest-neighbour upsampling)
changed mIoU by at most {{E.native.max_abs_miou_change|pct2}} points ({{E.native.miou_native.M1|pct2}}%,
{{E.native.miou_native.M2|pct2}}%, and {{E.native.miou_native.M3|pct2}}% for M1, M2, and M3), and the paired differences
were essentially unchanged (M2 − M1 {{E.native.pooled.M2-M1.diff|spct2}}, M3 − M1 {{E.native.pooled.M3-M1.diff|spct2}},
M2 − M3 {{E.native.pooled.M2-M3.diff|spct2}} points). Downsampling preserved {{E.native.gt_pixel_agreement|pct1}}% of
the ground-truth pixels; the IoU between original and restored masks was at least
{{E.native.gt_iou_others_min|pct0}}% for most classes, {{E.native.gt_iou.Pool|pct0}}% for Pool, and
{{E.native.gt_iou.Vehicle|pct0}}% for Vehicle.

Inactive ASPP branch: setting the untrained off-centre taps of the largest-rate branch to zero, so that it behaves as
in training, raised validation mIoU by {{E.aspp_zeroed_val.M2.gain_min|pct2}} to {{E.aspp_zeroed_val.M2.gain_max|pct2}}
points for M2 and by {{E.aspp_zeroed_val.M3.gain_min|pct2}} to {{E.aspp_zeroed_val.M3.gain_max|pct2}} points for M3. The
configuration therefore slightly penalises DeepLabV3+, which makes the head effect conservative, and penalises M3 a
little more than M2, which may inflate the encoder effect by about {{E.aspp_zeroed_val.encoder_bias|pct1}} points (estimated on
validation data).

## 4.6 Qualitative Results and Failure Cases

Fig. {fig:examples} shows predictions for test images chosen automatically at evenly spaced ranks of per-image mIoU.
In these examples, all models recover the overall layout of buildings, roads, trees, and water, and the images at the
higher ranks are nearly complete successes. The differences concentrate on water boundaries, flooded roads, and small objects. Fig. {fig:failures} shows the five lowest-scoring test images for M2.
Inspection of all failure cases on the full {{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}}
images with label overlays showed recurring causes: dense shrubs labelled Grass but predicted
as Tree, because FloodNet has no shrub class; dark, muddy soil predicted as Water; flood water labelled Background;
and one image labelled almost entirely as Water although part of it is lawn, where sun glint on the water surface was
also predicted as Background. Several of these errors are annotation problems rather than model errors, in line with
reports that pixel-level remote-sensing labels are inevitably noisy at class boundaries [@noisyann2025].

@fig examples G6 full: Example test predictions (seed 42) of M1, M2, and M3 with the per-image mIoU. Images and labels
from FloodNet [@rahnemoonfar].

@fig failures G8_M2 full: The five test images (from FloodNet [@rahnemoonfar]) with the lowest mIoU for M2 (seed 42),
with the per-image mIoU and its
mean over seeds.

## 4.7 Discussion and Comparison with the Literature

Table {tab:literature} places the results next to published FloodNet numbers. Direct comparison is not possible: the
studies use nine or ten classes, their own or the official split, validation or test images, and input sizes from
224 × 224 to 713 × 713 pixels, and none of the tabulated studies whose full text we read reports more than one run. Our ten-class scores on the official test set at
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} pixels are lower than several reported
validation scores, but they are measured on the harder, held-out set with the noisy Background class included. On
matched class sets, our gaps ({{X.diff9.M2-M1|pct2}} points for the nine classes of [@khan] and
{{T3.M2-M1.miou_diff|pct2}} points for the ten classes of [@ic2sda2025]) are much smaller than the U-Net deficits of
about eight and thirty points in those single-run comparisons. With a seed-to-seed standard deviation of about one
point, run-to-run variation can explain only a small part of such gaps [@akesson]; differences in input size, split,
class set, and training protocol are more plausible explanations, but they were not tested here.

@table literature: Published FloodNet segmentation results and this study. Numbers are not directly comparable because
classes, splits, evaluation sets, and input sizes differ; the nine-class rows of this study exclude Background
(exploratory, Section 4.3); n/r = not reported.

The study closest in configuration [@aydin2026] agrees with our results on the head and disagrees on the encoder. With
ResNet-34, DeepLabV3+ exceeded U-Net by 13.88 points there and by {{T3.M3-M1.miou_diff|pct2}} points here. Much of the larger
gap comes from Vehicle and Pool, on which the U-Net of that study scored an IoU of zero; averaged over the other eight
classes, its gap is 3.4 points (our calculation from the published per-class values). In contrast, DeepLabV3+ with ResNet-50
was 4.41 points worse than with ResNet-34 there and {{T3.M2-M3.miou_diff|pct2}} points better here. The two studies differ in
split, loss, optimiser settings, batch size, and input size, so the values are not directly comparable. The agreement on the
head and the opposite sign for the encoder are nevertheless consistent with our finding that the head effect is robust,
whereas the encoder effect cannot be separated from training variability.

The contrast with the controlled agricultural study, which found no significant difference between U-Net and
DeepLabV3+ with a shared ResNet-34 encoder [@controlled2026], is informative. Both studies use a shared encoder, three
seeds, and Wilcoxon tests, but the present study tests {{T6.n_images.pixel_fraction_test|int}} paired test images
rather than a small set of tiles, and post-flood scenes contain large water bodies with ambiguous boundaries, where the
DeepLabV3+ head (ASPP with image-level pooling and the low-level skip) appears to help; because the largest atrous
branch was inactive during training, the gain cannot be attributed to the full multi-scale pyramid. The per-class results support this interpretation, because the gains
concentrate on Water, Road Flooded, and Background, whereas the differences on small objects were small and went in
opposite directions (Vehicle favoured DeepLabV3+ ResNet-50 and Pool favoured U-Net). The findings agree with reports that DeepLabV3+ performs well on water segmentation with a fixed
encoder [@mahmoudnia] and that a ResNet-50 backbone is a strong choice for UAS flood delineation [@nhres2025], while the
small encoder effect matches the modest differences reported between architectures in inundation mapping [@kaushik].

The results have practical implications for imagery similar to FloodNet. M2 had the highest observed accuracy and suits
analysis after the event, when speed matters less. M3 suits faster processing on a GPU, because it gives up
{{T3.M2-M3.miou_diff|pct2}} points of mIoU for a latency of {{T4.M3.accel_ms_median|f1}} instead of
{{T4.M2.accel_ms_median|f1}} ms per image. On a CPU, all models need more than half a second per image, so none is suitable
for real-time use there. Because Road Flooded and Vehicle are still segmented imperfectly, the maps should support, not
replace, a human decision about which roads are passable. None of this was tested in a real disaster operation.

The study has limitations. Only two decoders and two encoders were compared, without a U-Net ResNet-50 model, so
the decoder–encoder interaction is unmeasured and the {{X.decoder_share|pct0}}/{{X.encoder_share|pct0}} split applies
only to the path through the ResNet-34 control. All models shared one loss and one set of hyperparameters without
per-model tuning, small batches whose BatchNorm statistics may be noisy, and the library-default ASPP rates, which left
the largest branch inactive during training; a rate setting matched to the crop size was not tested. With three seeds
per model, between-run variation is estimated imprecisely, and the encoder effect is not larger than the seed-to-seed
spread. The official labels contain noise, especially in Background, and were neither audited nor corrected. The
official split is frame-level, so test images are not spatially independent of the training images, and absolute
mIoU values should be read as within-event estimates. Models were trained and evaluated at
{{C.base.preprocess.cache_width|f0}} × {{C.base.preprocess.cache_height|f0}} pixels, latency was measured on a single
laptop GPU, and the analysis without Background and the sensitivity checks are post hoc; on the test images without a
frame-adjacent training image, the pooled M2 − M1 gap was smaller and its CI included zero. Finally, the results cover a single flood event, and cross-domain generalisation remains an
open problem [@aifloodsense2026].

# 5. CONCLUSION AND FUTURE WORK

This study compared U-Net with ResNet-34 (M1) and DeepLabV3+ with ResNet-50 (M2) on the official FloodNet split under one
controlled protocol, and the research questions can be answered directly. For RQ1, M2 reached {{T1.M2.miou_mean|pct2}}%
test mIoU and M1 {{T1.M1.miou_mean|pct2}}%. For RQ2, the difference of {{T3.M2-M1.miou_diff|pct2}} points (95% CI
{{T3.M2-M1.ci_low|pct2}} to {{T3.M2-M1.ci_high|pct2}}) is statistically significant over the test images. For RQ3, along the
path through the DeepLabV3+ ResNet-34 control (M3), about {{X.decoder_share|pct0}}% of the difference came from the
DeepLabV3+ head and about {{X.encoder_share|pct0}}% from the deeper encoder, an effect that, in a post hoc analysis, three
seeds could not separate from training variability. For RQ4, Background, Road Flooded, Vehicle, and Pool were the hardest
classes, and Background predicted as Water was, relative to class size, the largest confusion of every model. For RQ5, M2 was the most accurate but
{{X.ratio_M2_M1.accel_ms_median|x2}} slower than M1 on the GPU, whereas M3 was the fastest
({{T4.M3.accel_ms_median|f1}} ms per image) at {{T1.M3.miou_mean|pct2}}% mIoU.

These conclusions hold for this dataset only: {{T6.n_images.pixel_fraction_test|int}} test images from one flood event,
two decoders, two encoders, and three seeds per model. The size of the advantage also depends on the noisily labelled
Background class, because a post hoc analysis without it reduced the difference to {{X.diff9.M2-M1|pct2}} points. Within
these limits, the DeepLabV3+ head was a more reliable source of improvement than a deeper encoder.

Future work should (i) train U-Net with ResNet-50 to complete the 2 × 2 design, with more seeds per model; (ii) match the
ASPP rates to the crop size; (iii) audit the Background labels and repeat the evaluation with the corrected masks; (iv)
test the trained models on a different flood dataset to measure generalisation; and (v) measure latency on embedded UAV
hardware.

#! ACKNOWLEDGMENT

The authors thank the creators of the FloodNet dataset for making the images and annotations publicly available. This
research received no external funding. The authors used Claude Code (Anthropic), a generative AI coding assistant, to
write and debug the training and analysis code, to draft and edit the manuscript, and to check reference metadata. The
authors reviewed and verified all code, results, and text and take full responsibility for the content.

#! CONFLICTS OF INTEREST

The authors declare no conflicts of interest.

#! ETHICS STATEMENT

This study used only a publicly released dataset of aerial images. It involved no human participants or animals, and no
new personal data were collected; ethical approval and informed consent were therefore not applicable.

#! DATA AVAILABILITY STATEMENT

The FloodNet-Supervised v1.0 dataset [@rahnemoonfar] is available at
https://github.com/BinaLab/FloodNet-Supervised_v1.0. The code, configuration files, per-run results, and the scripts
that generate every table and figure in this paper are in the repository
https://github.com/Fmusaaa/FloodNet-Segmentation. The repository is private during review; access is granted by the
authors on request, and it will be made public upon publication. The repository history, including the commits
that fixed the hypotheses (585d596) and the decision rules (e3c0fd1), can be shared with reviewers on request.

#! REFERENCES
