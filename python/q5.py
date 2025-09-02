import numpy as np

import skimage
import skimage.measure
import skimage.color
import skimage.restoration
import skimage.filters
import skimage.morphology
import skimage.segmentation

# takes a color image
# returns a list of bounding boxes and black_and_white image
def findLetters(image):
    bboxes = []
    bw = skimage.color.rgb2gray(image)
    # insert processing in here
    # one idea estimate noise -> denoise -> greyscale -> threshold -> morphology -> label -> skip small boxes 
    # this can be 10 to 15 lines of code using skimage functions
    noise_estimate = skimage.filters.gaussian(skimage.color.rgb2gray(image))
    denoise = skimage.restoration.denoise_bilateral(noise_estimate)
    threshold = skimage.filters.threshold_otsu(denoise)
    labeled = skimage.measure.label(denoise < threshold)

    for region in skimage.measure.regionprops(labeled):
        if region.area >= 100:
            minr, minc, maxr, maxc = region.bbox
            bboxes.append([minr, minc, maxr, maxc])

    return bboxes, bw