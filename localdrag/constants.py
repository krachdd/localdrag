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

###--------------------------------------------------------------------------------

# Factor used in Dumux based on theoretical derivation
DUMUX_PREFACTOR = 12.0

# Gradients with a magnitude below this threshold are treated as exactly
# zero. Physical nonzero height gradients are O(0.1) and larger, while
# floating point noise from the difference stencils is O(1e-15).
GRAD_EPS = 1e-9

# Reynolds number in Stokes Simulations
STOKES_Re = 0.01

# Fluid density in Stokes Simulations
STOKES_rho0 = 1000.

# Stokes Solver File prefixes
STOKES_FILE_PREFIXES = ['geom', 'velx', 'vely', 'velz', 'press']

# Dumux Solver Field
DUMUX_FIELDS_PREFIXES = ['relheight', 'p', 'velocity_liq (m/s)']




