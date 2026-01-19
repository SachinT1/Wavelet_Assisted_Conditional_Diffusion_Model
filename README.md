The following project contains code for implementing the paper "Multi-Resolution Diffusion Models for Time Series Forecasting" (https://openreview.net/pdf?id=mmjnr0G8ZY) and its
wavelet assisted version.


MrDiff Model
mrdiff-original.ipynb contains the runner code. The top few lines change the directory to import particular files and then a change into the working directory. One may change this according to their needs. 
The arguments added are currently set to those used by authors in the paper. One may change the default arguments according to their need or change them during run. 
To run the model just run the mrdiff-original.ipynb file with appropriate args and directories. It should generate checkpoints and model test data photos.

Wavelet Mr Diff
We used wavelet transform for the multi-resolution analysis instead of using average pooling.
Apart from the earlier used arguments, the main running file ( waveletmrdiff.ipynb) also has args describing the Wavelet setting used:
1) Wavelet name: The family of wavelets used in the transform.
2) Wavelet level: Decomposition Levels
3) Detail Weight: The wavelet transform gives us Approximation and Detail Coefficients. In certain situations it may be important to nudge the model to learn the high frequency information which is done by assigning the detail coefficients a higher weight in the loss function.

