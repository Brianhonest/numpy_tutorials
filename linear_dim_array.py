import numpy as np
import matplotlib.pyplot as plt
from numpy import linalg


try:
    from scipy.datasets import face
except ImportError:
    from scipy.misc import face

img = face()

type(img)

plt.imshow(img)
# plt.show()


print(img.shape)

print(img.ndim)
print(img[:,:,0].shape)

img_array = img/255

img_max = img_array.max()
img_min = img_array.min()

print(img_min,img_max)

print(img_array.dtype)

red_array = img_array[:,:,0]
green_array = img_array[:,:,1]
blue_array = img_array[:,:,2]


img_gray = img_array @ [0.2126,0.7152,0.0722]
print(img_gray.shape)

plt.imshow(img_gray,cmap='gray')
# plt.show()

U,s,Vt = linalg.svd(img_gray)
print(U.shape,s.shape,Vt.shape)

# print(s @ Vt)

Sigma = np.zeros((U.shape[1],Vt.shape[0]))
np.fill_diagonal(Sigma, s)
print(Sigma.shape)


linalg.norm(img_gray - U @ Sigma @ Vt)
np.allclose(img_gray, U @ Sigma @ Vt)

plt.plot(s)
# plt.show()
k=10

approx = U @ Sigma[:, :k] @ Vt[:k, :]
plt.imshow(approx, cmap="gray")
plt.show()


np.transpose(x, axes=(i, j, k))
img_array_transposed = np.transpose(img_array, (2, 0, 1))
img_array_transposed.shape

U, s, Vt = linalg.svd(img_array_transposed)

U.shape, s.shape, Vt.shape