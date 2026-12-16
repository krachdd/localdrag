#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: David Krach 
         david.krach@mib.uni-stuttgart.de

Copyright 2024 David Krach, Felix Weinhardt

Permission is hereby granted, free of charge, to any person obtaining a 
copy of this software and associated documentation files (the “Software”), 
to deal in the Software without restriction, including without limitation 
the rights to use, copy, modify, merge, publish, distribute, sublicense, 
and/or sell copies of the Software, and to permit persons to whom the 
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included 
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS 
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, 
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL 
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER 
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, 
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN 
THE SOFTWARE.

"""

### HEADER ------------------------------------------------------------------------

import numpy as np
import os
import cv2

###--------------------------------------------------------------------------------

def write2txt(path, fn, prefix, array):
    """
    
    Parameters
    ----------
    path : string
        Path in storage to save file. 
    fn   : string
        Filename.
    prefix : string
        Prefix depending on map to write.
    array : numpy.ndarray
        Array/map to write.

    Returns
    -------
    Nothing.

    
    """
    fn_noPrefix = fn.replace("hx_", "")
    #np.savetxt(f'{path}/{prefix}_shape_{array.shape[0]}_{array.shape[1]}_{fn}.txt', np.flip(array, axis = 0))
    np.savetxt(f'{path}/{prefix}_{fn_noPrefix}.txt', np.flip(array, axis = 0))


def write2pgm(path, fn, array, height = None):
    """

    Parameters
    ----------
    path : string
        Path in storage to save file.
    fn   : string
        Filename.
    array : numpy.ndarray
        Array/map to write.
    height : float [ m ]
        h_Omega of the domain. Gray value 255 corresponds
        to this height. If None, the maximum value present
        in the array is used (only correct if at least one
        voxel reaches the full domain height).

    Returns
    -------
    Nothing.


    """
    #filename = f'{path}/{prefix}_shape_{array.shape[0]}_{array.shape[1]}_{fn}.pgm'
    filename = f'{path}/{fn}.pgm'

    if height is None:
        height = np.max(array)

    # Scale array to range {0 - 255}, 255 = full domain height
    array = np.around((array / height)  * 255)
    # Save as unsigned int8
    array = array.astype(np.uint8)

    cv2.imwrite(filename, array)


def remove_temp_frame(array):
    """
    
    Parameters
    ----------
    array : numpy.ndarray
        2d array 

    Returns
    -------
    array : numpy.ndarray
        Raw geometry without solid frame.
    array.shape : list [int, int]
        Size of array after removing frame. 
    
    Remove the temp solid frame in 2d
    pre-processing method.

    """
    
    array = array[1:array.shape[0]-1, :] 

    return array, array.shape




