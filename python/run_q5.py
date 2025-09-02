import os
import numpy as np
import matplotlib
matplotlib.use('agg') 
import matplotlib.pyplot as plt
import matplotlib.patches

import skimage
import skimage.measure
import skimage.color
import skimage.restoration
import skimage.io
import skimage.filters
import skimage.morphology
import skimage.segmentation

import pickle
import string

from nn import *
from q5 import *
# do not include any more libraries here!
# no opencv, no sklearn, etc!
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

img_ind = 1
width = 20
trans = 32
output = []

for img in os.listdir('../images'):
    im1 = skimage.img_as_float(skimage.io.imread(os.path.join('../images',img)))
    _, ax = plt.subplots()
    ax.imshow(im1)

    pad_dim = (width, width)
    im1_padded = skimage.color.rgb2gray(np.pad(im1, pad_width=(pad_dim, pad_dim, (0, 0)), mode='constant'))
    bboxes,bw = findLetters(im1)

    Xs = []
    for bbox in bboxes:
        minr, minc, maxr, maxc = bbox
        rect = matplotlib.patches.Rectangle((minc, minr), maxc - minc, maxr - minr,
                                fill=False, edgecolor='red', linewidth=2)
        plt.gca().add_patch(rect)

        startR = max(minr, maxr)-width
        endR = max(minr, maxr)+width
        startC = max(minc, maxc)-width
        endC = max(minc, maxc)+width

        window = im1_padded[startR:endR, startC:endC]

        if len(window) == 0:
            window = skimage.transform.resize(window, (width, width))
        else:
            window = skimage.transform.resize(window, (trans, trans))
            Xs.append(np.transpose(window).flatten())

    plt.savefig(f'{img_ind}')
  
    letters = np.array([_ for _ in string.ascii_uppercase[:26]] + [str(_) for _ in range(10)])
    params = pickle.load(open('q3_weights.pickle','rb'))

    l1 = forward(np.vstack(Xs), params, name = 'layer1')
    probs = forward(l1, params, name = 'output', activation = softmax) 
    pred = np.argmax(probs, axis = 1)
    output.append(''.join(letters[pred]))
    print(img)
    print(output[img_ind-1])
    img_ind+=1

