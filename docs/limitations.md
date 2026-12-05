# Limitations

1. **Synthetic-fixture-only executed results.** The committed numerical results were produced on a locally generated synthetic multiview fixture, not on real CO3D sequences. They validate the pipeline but do not establish CO3D benchmark performance.
2. **No real DINOv2/SigLIP run in this environment.** The code supports DINOv2/SigLIP, but the executed run used a frozen ResNet18 (torchvision) due to package/weight constraints in the execution environment. This is a frozen vision encoder but not the DINO-family/SigLIP-family target named in the subject; results should be interpreted accordingly.
3. **Small scale.** The fixture contains 24 objects × 8 views (192 images), with 18 test objects and 36 test queries. Metrics have high variance and are not statistically robust.
4. **Foreground masks are oracle for synthetic data.** The synthetic fixture includes generated masks, which makes the foreground-removal ablation optimistic compared with real-image segmentation.
5. **Viewpoint gap proxy.** Viewpoint is represented by a synthetic yaw angle. Real CO3D viewpoint metadata should be used for real experiments.
6. **No 3D reconstruction.** Consistent with scope, the method does not reconstruct 3D geometry.
7. **No statistical significance testing.** Single-seed run; confidence intervals/bootstrap not included.
8. **License/terms not legally adjudicated.** Dataset terms were reviewed at a high level; users must verify official CO3D/ObjectNet terms before downloading/using data.
