HW2-Analytic Geometry

P10. Image Compression with SVD

I used `photo.jpg` for this task The code converts it to grayscale, treats the image as a matrix, and computes its singular value decomposition:

$$
A = U\Sigma V^T
$$

I then reconstructed the image using only the first 1, 5, 20, and 50 singular values. The results are saved in `p10_reconstructions.png`.

What I noticed

The first few singular values are much larger than the rest. In `p10_singular_values.png`, they drop quite quickly at the beginning, then decrease more gradually. This explains why even a low-rank approximation keeps the main shapes in the image.

With `k = 1`, the image loses a lot of detail. Increasing `k` makes the reconstruction clearer, but it also means storing more numbers. The reconstruction error gets smaller as the rank increases.

I compared the measured errors with the values calculated from the singular values and checked these identities:

$$
\|A-A_k\|_F = \sqrt{\sum_{i=k+1}^{r}\sigma_i^2}
$$

$$
\|A\|_2 = \sigma_1
$$

$$
\|A\|_F^2 = \sum_{i=1}^{r}\sigma_i^2
$$

I also calculated the storage ratio for each approximation:

$$
\frac{k(m+n+1)}{mn}
$$

The main trade off is straightforward: a smaller rank saves storage, while a larger rank gives a better-looking image

P11. Principal Component Analysis

For this task, I generated 500 points from the Gaussian distribution given in the lecture. After subtracting the mean, I found the principal components in two ways: using the eigenvectors of the covariance matrix and using SVD

Both methods gave the same directions, apart from possible sign changes. I also checked that the covariance eigenvalues match the squared singular values divided by the number of data points:

$$
\lambda_i = \frac{\sigma_i^2}{N}
$$

What I noticed

The directions found from the sample data are close to the eigenvectors of the original covariance matrix `C`. They are not exactly identical because the points were generated randomly.

In my run, the first principal component explained about 95.23% of the total variance I projected the points onto this direction and compared the reconstructed points with the originals. The average squared reconstruction error was about 0.184584, matching the second eigenvalue of the sample covariance matrix

I also generated points in 10 dimensions that were built mostly from two underlying directions, with a little noise added. The eigenvalue plot shows two large values and eight much smaller ones. That is why the data can be treated as approximately two-dimensional, even though each point has 10 coordinates.

Overall, PCA worked well here because most of the variation was concentrated in one direction for the 2D example, and in two directions for the 10D example


Output files

`p10_singular_values.png`
`p10_reconstructions.png`
`p11_principal_directions.png`
`p11_projection.png`
`p11_10d_eigenvalues.png`

The numerical values above are from the tested run. They may change if the random data or the code is changed
