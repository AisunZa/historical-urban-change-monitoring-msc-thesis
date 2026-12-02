# Deep learning-based building extraction

The submitted thesis compares segmentation approaches including SAM and U-Net-family models, selecting Double Attention U-Net++ with ResNet50. It reports region and boundary metrics. See thesis Chapter 3, pp. 66–89, and Chapter 4, pp. 92–103, 138–139.

![1961 evaluation](../figures/segmentation_1961.png)

![1978 evaluation](../figures/segmentation_1978.png)

Figures 4-8 and 4-9, p. 99. Reported F1: 0.751 and 0.834. Overall accuracy: 96.42% and 96.04%. Boundary F1 for 1978: 0.752 (abstract and p. 139).

The archive contains TensorFlow/Keras inference scripts that load `trained_models/final_model.keras`, process grayscale patches (256 pixels, overlap 128 pixels), stitch predictions, apply morphological cleanup and vectorize masks. The exact final architecture-training source was not identified in the supplied archive. The included notebook builds a basic U-Net, not the selected architecture. `accuracy.py` currently points to a SAM prediction shapefile, so it is not evidence that the final model scores were independently regenerated.

No model training, inference or evaluation was run during preparation. The submitted thesis's own limitations include variable imagery quality, sparse historical ground truth and difficulty extracting small or irregular structures.
